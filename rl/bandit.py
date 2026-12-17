"""Linear softmax contextual-bandit policy trained with REINFORCE.

score(candidate i) = w . cand_features_i
score(abstain)     = v . global_features + b
pi = softmax(scores) over valid candidates + abstain

Bandit feedback: only the sampled action's reward is observed (true RL setting).
`full_information=True` instead uses the expected gradient over all actions
(possible offline because rewards are computable for every action) - this is
cost-sensitive supervised learning, used as a control.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from rl.environment import CAND_FEATS, GLOBAL_FEATS, MedicineBanditEnv


@dataclass
class LinearSoftmaxPolicy:
    w: np.ndarray
    v: np.ndarray
    b: float = 0.0

    @classmethod
    def init(cls, rng: np.random.Generator) -> "LinearSoftmaxPolicy":
        return cls(w=rng.normal(0, 0.01, CAND_FEATS), v=rng.normal(0, 0.01, GLOBAL_FEATS), b=0.0)

    def to_json(self) -> dict:
        return {"type": "linear_selector", "w": [float(x) for x in self.w], "v": [float(x) for x in self.v],
                "b": float(self.b)}

    @classmethod
    def from_json(cls, d: dict) -> "LinearSoftmaxPolicy":
        return cls(w=np.asarray(d["w"], float), v=np.asarray(d["v"], float), b=float(d["b"]))

    def logits(self, obs: dict) -> np.ndarray:
        f, m, g = obs["cand_features"], obs["cand_mask"].astype(bool), obs["global"]
        s = np.full(len(m) + 1, -np.inf)
        s[: len(m)][m] = f[m] @ self.w
        s[-1] = g @ self.v + self.b
        return s

    def probs(self, obs: dict) -> np.ndarray:
        s = self.logits(obs)
        s = s - s[np.isfinite(s)].max()
        e = np.where(np.isfinite(s), np.exp(s), 0.0)
        return e / e.sum()

    def act(self, obs: dict, greedy: bool = True, rng: np.random.Generator | None = None) -> int:
        p = self.probs(obs)
        return int(np.argmax(p)) if greedy else int(rng.choice(len(p), p=p))

    def grad_logp(self, obs: dict, a: int) -> tuple[np.ndarray, np.ndarray, float]:
        """Gradient of log pi(a|obs) w.r.t. (w, v, b)."""
        p = self.probs(obs)
        f, m, g = obs["cand_features"], obs["cand_mask"].astype(bool), obs["global"]
        k = len(m)
        ef = (p[:k][m, None] * f[m]).sum(0)        # E[f] over candidate actions
        gw = (f[a] if a < k else 0.0) - ef
        ind_abs = 1.0 if a == k else 0.0
        gv = (ind_abs - p[k]) * g
        gb = ind_abs - p[k]
        return gw, gv, gb


def train_reinforce(env: MedicineBanditEnv, n_epochs: int = 30, lr: float = 0.05, seed: int = 0,
                    full_information: bool = False, entropy: float = 0.0) -> tuple[LinearSoftmaxPolicy, list[float]]:
    rng = np.random.default_rng(seed)
    pol = LinearSoftmaxPolicy.init(rng)
    n = len(env.episodes)
    baseline = 0.0
    curve = []
    # Adam state
    mw = np.zeros_like(pol.w); vw = np.zeros_like(pol.w)  # noqa: E702
    mv = np.zeros_like(pol.v); vv = np.zeros_like(pol.v)  # noqa: E702
    mb = vb = 0.0
    t = 0
    for _ in range(n_epochs):
        tot = 0.0
        for idx in rng.permutation(n):
            obs, _ = env.reset(options={"index": int(idx)})
            if full_information:
                p = pol.probs(obs)
                rs = np.zeros(len(p))
                for a in np.where(p > 0)[0]:
                    env.reset(options={"index": int(idx)})
                    rs[a] = env.step(int(a))[1]
                exp_r = float(p @ rs)
                gw = np.zeros_like(pol.w); gv = np.zeros_like(pol.v); gb = 0.0  # noqa: E702
                for a in np.where(p > 0)[0]:
                    dw, dv, db = pol.grad_logp(obs, int(a))
                    gw += p[a] * (rs[a] - exp_r) * dw
                    gv += p[a] * (rs[a] - exp_r) * dv
                    gb += p[a] * (rs[a] - exp_r) * db
                tot += exp_r
            else:
                a = pol.act(obs, greedy=False, rng=rng)
                _, r, *_ = env.step(a)
                adv = r - baseline
                baseline += 0.02 * (r - baseline)
                dw, dv, db = pol.grad_logp(obs, a)
                gw, gv, gb = adv * dw, adv * dv, adv * db
                tot += r
            # gradient ascent with Adam
            t += 1
            for name, g in (("w", gw), ("v", gv)):
                m_, v_ = (mw, vw) if name == "w" else (mv, vv)
                m_[:] = 0.9 * m_ + 0.1 * g
                v_[:] = 0.999 * v_ + 0.001 * g * g
                step = lr * (m_ / (1 - 0.9**t)) / (np.sqrt(v_ / (1 - 0.999**t)) + 1e-8)
                if name == "w":
                    pol.w += step
                else:
                    pol.v += step
            mb = 0.9 * mb + 0.1 * gb
            vb = 0.999 * vb + 0.001 * gb * gb
            pol.b += lr * (mb / (1 - 0.9**t)) / (np.sqrt(vb / (1 - 0.999**t)) + 1e-8)
        curve.append(tot / n)
    return pol, curve


def run_policy(env: MedicineBanditEnv, policy) -> list[dict]:
    """Greedy rollout over every episode; returns per-episode outcomes."""
    out = []
    for i in range(len(env.episodes)):
        obs, info = env.reset(options={"index": i})
        a = policy(obs, env) if callable(policy) else policy.act(obs)
        pred = env.action_prediction(a)
        _, r, _, _, inf = env.step(a)
        out.append({"key": info["key"], "action": a, "prediction": pred, "reward": r, "outcome": inf["outcome"]})
    return out
