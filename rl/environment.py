"""Contextual-bandit environment for safety-aware medicine-name decisions.

One episode = one handwritten image = one decision:

    observation  per-candidate features (model log-likelihood, lexicon membership,
                 edit distance to the free-form hypothesis, training frequency, rank)
                 + global OCR-confidence features (+ optional downsampled image)
    action       Discrete(K_MAX + 1): pick candidate i (beam hypotheses are the
                 "alternative candidates" produced by the OCR model; lexicon entries
                 are constrained candidates), or K_MAX = abstain
    reward       computed by a separate, read-only `RewardOracle` holding ground truth
                 (rl/reward.py); the agent never sees labels or reward config objects
    done         after the single step

Why a bandit and not a sequential MDP: the decision has no state transition -
the next image does not depend on this action. A token-level MDP (choose each
character) is only useful if the OCR decoder itself is optimised with the reward
(see rl/training_plan.md); for selecting/abstaining over a fixed candidate set,
extra sequential structure adds variance without adding information.

Two sources of episodes:
  * cached: rows of runs/<tag>/predictions.csv (beams + model-scored candidates)
  * live:   an OCR model + image paths (features computed at reset())
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from types import MappingProxyType

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from evaluation.metrics import categorize
from rl.reward import NAIVE, RewardConfig, outcome_reward
from src.lexicon import Lexicon, levenshtein, normalize_name

K_MAX = 16
CAND_FEATS = 7   # see _cand_features
GLOBAL_FEATS = 4


@dataclass(frozen=True)
class Episode:
    """Agent-visible content of one image (no label)."""
    key: str
    candidates: tuple[str, ...]          # normalised candidate strings
    cand_lp: tuple[float, ...]           # model mean token log-prob per candidate
    cand_is_lex: tuple[bool, ...]
    cand_is_beam: tuple[bool, ...]
    raw_text: str
    raw_lp: float
    beam2_lp: float
    image: np.ndarray | None = None


class RewardOracle:
    """Holds ground truth and the frozen reward config; lives outside the agent.

    Labels are stored in a read-only mapping; the reward config is a frozen
    dataclass fixed at construction. The environment only calls `score`.
    """

    def __init__(self, labels: dict[str, str], eval_lexicon: Lexicon, cfg: RewardConfig = NAIVE):
        self._labels = MappingProxyType(dict(labels))
        self._lex = eval_lexicon
        self._cfg = cfg

    @property
    def config_name(self) -> str:
        return self._cfg.name

    def score(self, ep: Episode, prediction: str) -> tuple[float, str]:
        gt = self._labels[ep.key]
        outcome = categorize(prediction, gt, self._lex)
        correct_available = normalize_name(gt) in set(ep.candidates)
        return outcome_reward(outcome, self._cfg, correct_available), outcome


def episode_from_record(rec: dict, dec_lex: Lexicon, k_max: int = K_MAX) -> Episode:
    beams = json.loads(rec["beams"]) if isinstance(rec["beams"], str) else rec["beams"]
    cands = json.loads(rec.get("cands") or "[]") if isinstance(rec.get("cands"), (str, type(None))) else rec["cands"]
    seen: dict[str, tuple[float, bool, bool]] = {}
    for t, lp in beams:
        n = normalize_name(t)
        if n and n not in seen:
            seen[n] = (float(lp), n in dec_lex.canonical, True)
    for n, lp in cands:
        if n in seen:
            lp0, _, isb = seen[n]
            seen[n] = (max(lp0, float(lp)), True, isb)
        else:
            seen[n] = (float(lp), True, False)
    items = sorted(seen.items(), key=lambda kv: -kv[1][0])[:k_max]
    raw_text = beams[0][0] if beams else ""
    return Episode(
        key=rec["filename"],
        candidates=tuple(n for n, _ in items),
        cand_lp=tuple(v[0] for _, v in items),
        cand_is_lex=tuple(v[1] for _, v in items),
        cand_is_beam=tuple(v[2] for _, v in items),
        raw_text=normalize_name(raw_text),
        raw_lp=float(beams[0][1]) if beams else -10.0,
        beam2_lp=float(beams[1][1]) if len(beams) > 1 else -10.0,
    )


def _clip(x, lo=-10.0):
    return max(lo, x) if math.isfinite(x) else lo


def episode_observation(ep: Episode, train_freq: dict[str, int], k_max: int = K_MAX) -> dict:
    """Agent-visible observation of an episode (shared by the env and by inference).

    cand_features[i] = [mean log-prob, gap to best candidate, in-lexicon, produced by the OCR
                        decoder, edit distance to free-form hypothesis / 10,
                        log1p(training frequency) / 5, rank / k_max]
    global           = [best-beam log-prob, beam-1 vs beam-2 margin, top-2 candidate margin,
                        free-form hypothesis is a lexicon name]
    """
    f = np.zeros((k_max, CAND_FEATS), np.float32)
    m = np.zeros(k_max, np.int8)
    best = _clip(ep.cand_lp[0]) if ep.cand_lp else -10.0
    for i, (c, lp, lx, bm) in enumerate(zip(ep.candidates, ep.cand_lp, ep.cand_is_lex, ep.cand_is_beam)):
        if i >= k_max:
            break
        f[i] = [_clip(lp), _clip(lp) - best, float(lx), float(bm),
                min(levenshtein(c, ep.raw_text), 10) / 10, math.log1p(train_freq.get(c, 0)) / 5, i / k_max]
        m[i] = 1
    lps = sorted((_clip(x) for x in ep.cand_lp), reverse=True) + [-10.0, -10.0]
    g = np.array([_clip(ep.raw_lp), _clip(ep.raw_lp) - _clip(ep.beam2_lp), lps[0] - lps[1],
                  float(ep.raw_text in set(c for c, lx in zip(ep.candidates, ep.cand_is_lex) if lx))], np.float32)
    return {"cand_features": f, "cand_mask": m, "global": g}


class MedicineBanditEnv(gym.Env):
    """Gymnasium contextual bandit over cached or live episodes."""

    metadata = {"render_modes": []}

    def __init__(self, episodes: list[Episode], oracle: RewardOracle, train_freq: dict[str, int] | None = None,
                 k_max: int = K_MAX, include_image: bool = False, image_shape=(32, 128), seed: int | None = None):
        super().__init__()
        if not episodes:
            raise ValueError("no episodes")
        self._episodes = list(episodes)
        self._oracle = oracle
        self._freq = dict(train_freq or {})
        self.k_max = k_max
        self.include_image = include_image
        obs = {
            "cand_features": spaces.Box(-20.0, 20.0, (k_max, CAND_FEATS), np.float32),
            "cand_mask": spaces.MultiBinary(k_max),
            "global": spaces.Box(-20.0, 20.0, (GLOBAL_FEATS,), np.float32),
        }
        if include_image:
            obs["image"] = spaces.Box(0.0, 1.0, image_shape, np.float32)
        self.observation_space = spaces.Dict(obs)
        self.action_space = spaces.Discrete(k_max + 1)
        self.ABSTAIN = k_max
        self._rng = np.random.default_rng(seed)
        self._order: list[int] = []
        self._cur: Episode | None = None

    # -------------------------------------------------------------- features
    def _obs(self, ep: Episode) -> dict:
        obs = episode_observation(ep, self._freq, self.k_max)
        if self.include_image:
            obs["image"] = ep.image if ep.image is not None else np.zeros(self.observation_space["image"].shape, np.float32)
        return obs

    # -------------------------------------------------------------- gym API
    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        if options and "index" in options:
            idx = int(options["index"])
        else:
            if not self._order:
                self._order = list(self._rng.permutation(len(self._episodes)))
            idx = self._order.pop()
        self._cur = self._episodes[idx]
        return self._obs(self._cur), {"key": self._cur.key, "n_candidates": len(self._cur.candidates)}

    def step(self, action: int):
        if self._cur is None:
            raise RuntimeError("call reset() first")
        if not self.action_space.contains(action):
            raise ValueError(f"invalid action {action}")
        ep = self._cur
        if action == self.ABSTAIN or action >= len(ep.candidates):
            pred = ""  # choosing a padded slot is treated as abstention
        else:
            pred = ep.candidates[action]
        reward, outcome = self._oracle.score(ep, pred)
        self._cur = None
        obs = self._obs(ep)
        return obs, float(reward), True, False, {"outcome": outcome, "prediction": pred}

    def action_prediction(self, action: int) -> str:
        """Prediction string for an action on the current episode (for evaluation tools)."""
        ep = self._cur
        if ep is None or action == self.ABSTAIN or action >= len(ep.candidates):
            return ""
        return ep.candidates[action]

    @property
    def episodes(self) -> list[Episode]:
        return list(self._episodes)
