"""Safety-aware reward for medicine-name recognition.

Outcome categories come from `evaluation.metrics.categorize` (single source of
truth for identity/normalisation):

    correct    exact (normalised) match              -> +10
    abstain    empty prediction                      -> see below
    invalid    wrong, not a lexicon entry             -> -3   (caught by a pharmacist/system check)
    dangerous  wrong, IS another lexicon entry        -> -15  (silent wrong-drug substitution)

Two abstention schemes:
  * v1 / "naive" (the brief's initial hypothesis): every abstention earns +1.
    This is exploitable: a weak model can be beaten by always abstaining.
  * v2 / "hardened": abstention earns +1 only when it is *justified* - no action
    available to the agent would have been correct (ground truth not among the
    candidates). Abstaining when a correct action was available costs -2
    (lost throughput / manual review that was unnecessary).

The reward is computed by the evaluator from ground truth held outside the
agent's reach (see rl/environment.py); the agent only receives the scalar.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

from evaluation.metrics import ABSTAIN, CORRECT, DANGEROUS, INVALID, categorize
from src.lexicon import Lexicon


@dataclass(frozen=True)
class RewardConfig:
    correct: float = 10.0
    abstain: float = 1.0
    invalid: float = -3.0
    dangerous: float = -15.0
    # if not None: abstaining when a correct action was available earns this instead
    unjustified_abstain: float | None = None
    name: str = "v1_naive"

    def as_dict(self) -> dict:
        return asdict(self)


NAIVE = RewardConfig()
HARDENED = RewardConfig(unjustified_abstain=-2.0, name="v2_hardened")
# Deployment utility chosen by the project owner after the reward-weight sweep
# (reports/reward_sweep.csv): a dangerous substitution costs as much as five correct answers.
SAFETY_WEIGHTED = RewardConfig(dangerous=-50.0, unjustified_abstain=-2.0, name="v3_safety_weighted")


def outcome_reward(outcome: str, cfg: RewardConfig, correct_available: bool | None = None) -> float:
    if outcome == CORRECT:
        return cfg.correct
    if outcome == DANGEROUS:
        return cfg.dangerous
    if outcome == INVALID:
        return cfg.invalid
    if outcome == ABSTAIN:
        if cfg.unjustified_abstain is not None and correct_available:
            return cfg.unjustified_abstain
        return cfg.abstain
    raise ValueError(outcome)


def compute_reward(
    pred: str | None,
    gt: str,
    lexicon: Lexicon,
    cfg: RewardConfig = NAIVE,
    correct_available: bool | None = None,
    mode: str = "strict",
) -> float:
    """Scalar reward for one decision. `correct_available` is required for v2."""
    if cfg.unjustified_abstain is not None and correct_available is None:
        raise ValueError("hardened reward needs correct_available")
    return outcome_reward(categorize(pred, gt, lexicon, mode), cfg, correct_available)


def mean_reward(preds, gts, lexicon, cfg=NAIVE, correct_available=None, mode="strict") -> float:
    ca = correct_available if correct_available is not None else [None] * len(gts)
    rs = [compute_reward(p, g, lexicon, cfg, c, mode) for p, g, c in zip(preds, gts, ca)]
    return sum(rs) / len(rs) if rs else float("nan")
