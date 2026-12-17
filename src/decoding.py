"""Lexicon-aware, abstention-capable decoding.

Design (see README "Lexicon-aware decoding"):

1. Candidate generation: union of the k nearest lexicon entries (Levenshtein on
   normalised text) to each beam hypothesis, plus exact beam matches.
2. Candidate scoring: each candidate is scored by the OCR model itself
   (teacher-forced log P(candidate | image)); edit distance is only a feature.
3. Policy:
      - If the best lexicon candidate is (nearly) as likely as the model's own best
        free-form hypothesis, output the lexicon candidate.
      - Otherwise keep the free-form hypothesis (the lexicon is open: ~48% of
        validation names never occur in training labels; forcing a lexicon match
        on those produces wrong-but-valid names = dangerous substitutions).
      - Abstain (empty prediction) when the calibrated probability of being
        correct is below a threshold fitted on validation data.

Nothing here ever looks at ground truth; thresholds are passed in.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass

import numpy as np

from src.lexicon import Lexicon, levenshtein, normalize_name


def generate_candidates(beam_texts: list[str], lexicon: Lexicon, k: int = 5, max_total: int = 15) -> list[str]:
    """Normalised lexicon names near any beam hypothesis (ordered, de-duplicated)."""
    out: list[str] = []
    seen = set()
    for t in beam_texts:
        n = normalize_name(t)
        if n in lexicon.canonical and n not in seen:
            out.append(n)
            seen.add(n)
    for t in beam_texts:
        for name, _d in lexicon.nearest(t, k):
            if name not in seen:
                out.append(name)
                seen.add(name)
            if len(out) >= max_total:
                return out
    return out


def surface_forms(norm: str, lexicon: Lexicon, max_forms: int = 3) -> list[str]:
    """Raw spellings to score for a normalised name (case matters to the OCR model)."""
    forms = [lexicon.canonical[norm]] + sorted(lexicon.variants.get(norm, set()) - {lexicon.canonical[norm]})
    return forms[:max_forms]


@dataclass
class SampleFeatures:
    raw_text: str               # best free-form beam
    raw_mean_lp: float          # mean token log-prob of best beam
    beam2_mean_lp: float        # second distinct beam (or -inf)
    cand_norm: str              # best-scoring lexicon candidate ('' if none)
    cand_mean_lp: float         # its mean token log-prob
    cand2_mean_lp: float        # runner-up lexicon candidate
    cand_edit: int              # edit distance raw -> best candidate
    raw_in_lexicon: bool

    @classmethod
    def from_record(cls, rec: dict) -> "SampleFeatures":
        beams = rec["beams"] if isinstance(rec["beams"], list) else json.loads(rec["beams"])
        cands = rec["cands"] if isinstance(rec["cands"], list) else json.loads(rec["cands"] or "[]")
        raw_text, raw_lp = (beams[0][0], beams[0][1]) if beams else ("", -math.inf)
        b2 = beams[1][1] if len(beams) > 1 else -math.inf
        cands = sorted(cands, key=lambda c: -c[1])
        c1 = cands[0] if cands else ("", -math.inf)
        c2 = cands[1][1] if len(cands) > 1 else -math.inf
        return cls(
            raw_text=raw_text,
            raw_mean_lp=float(raw_lp),
            beam2_mean_lp=float(b2),
            cand_norm=c1[0],
            cand_mean_lp=float(c1[1]),
            cand2_mean_lp=float(c2),
            cand_edit=levenshtein(normalize_name(raw_text), c1[0]) if c1[0] else 99,
            raw_in_lexicon=bool(rec.get("raw_in_lexicon", False)),
        )

    def vector(self) -> np.ndarray:
        """Features for the correctness calibrator (all bounded/clipped)."""
        def clip(x, lo=-10.0):
            return max(lo, x) if np.isfinite(x) else lo
        return np.array([
            clip(self.raw_mean_lp),
            clip(self.raw_mean_lp) - clip(self.beam2_mean_lp),
            clip(self.cand_mean_lp),
            clip(self.cand_mean_lp) - clip(self.cand2_mean_lp),
            min(self.cand_edit, 10),
            float(self.raw_in_lexicon),
        ], dtype=float)


def choose(f: SampleFeatures, snap_margin: float) -> tuple[str, str]:
    """Return (prediction_norm_or_raw, source) before abstention.

    Snap to the best lexicon candidate when its mean log-prob is within
    `snap_margin` nats/token of the free-form best beam. snap_margin=-inf never
    snaps (raw OCR); snap_margin=+inf always snaps (nearest-by-model).
    """
    if f.cand_norm and f.cand_mean_lp >= f.raw_mean_lp - snap_margin:
        return f.cand_norm, "lexicon"
    return f.raw_text, "raw"


@dataclass
class DecodingPolicy:
    snap_margin: float = 0.3
    abstain_threshold: float = 0.0    # on calibrated P(correct); 0 disables abstention
    calibrator_coef: list[float] | None = None
    calibrator_intercept: float = 0.0
    # separate (usually stricter) threshold when the output IS a valid lexicon name:
    # only those outputs can be dangerous substitutions. None -> use abstain_threshold.
    abstain_threshold_valid: float | None = None

    def prob_correct(self, f: SampleFeatures, source: str) -> float:
        if self.calibrator_coef is None:
            lp = f.cand_mean_lp if source == "lexicon" else f.raw_mean_lp
            return float(math.exp(lp)) if np.isfinite(lp) else 0.0
        x = np.append(f.vector(), 1.0 if source == "lexicon" else 0.0)
        z = float(np.dot(self.calibrator_coef, x) + self.calibrator_intercept)
        return 1.0 / (1.0 + math.exp(-z))

    def decode(self, f: SampleFeatures, lexicon: Lexicon) -> tuple[str, float, str]:
        """-> (display prediction or '' for abstain, P(correct), source)."""
        pred, source = choose(f, self.snap_margin)
        p = self.prob_correct(f, source)
        n = normalize_name(pred)
        tau = self.abstain_threshold
        if self.abstain_threshold_valid is not None and n in lexicon.canonical:
            tau = self.abstain_threshold_valid
        if not n or p < tau:
            return "", p, "abstain"
        display = lexicon.display(pred) if source == "lexicon" else pred
        return display, p, source

    def to_json(self) -> dict:
        return {
            "snap_margin": self.snap_margin,
            "abstain_threshold": self.abstain_threshold,
            "calibrator_coef": self.calibrator_coef,
            "calibrator_intercept": self.calibrator_intercept,
            "abstain_threshold_valid": self.abstain_threshold_valid,
        }

    @classmethod
    def from_json(cls, d: dict) -> "DecodingPolicy":
        known = {"snap_margin", "abstain_threshold", "calibrator_coef", "calibrator_intercept",
                 "abstain_threshold_valid"}
        return cls(**{k: v for k, v in d.items() if k in known})
