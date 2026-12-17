import dataclasses

import pytest

from rl.reward import HARDENED, NAIVE, RewardConfig, compute_reward, mean_reward
from src.lexicon import Lexicon

LEX = Lexicon.from_names(["Napa", "Nopa", "Algin"])


def test_naive_values_and_priority_order():
    r_correct = compute_reward("Napa", "Napa", LEX)
    r_abstain = compute_reward("", "Napa", LEX)
    r_invalid = compute_reward("Napx", "Napa", LEX)
    r_danger = compute_reward("Nopa", "Napa", LEX)
    assert (r_correct, r_abstain, r_invalid, r_danger) == (10, 1, -3, -15)
    assert r_correct > r_abstain > r_invalid > r_danger


def test_hardened_requires_availability_flag():
    with pytest.raises(ValueError):
        compute_reward("", "Napa", LEX, HARDENED)


def test_hardened_abstention_justified_vs_unjustified():
    assert compute_reward("", "Napa", LEX, HARDENED, correct_available=False) == 1.0
    assert compute_reward("", "Napa", LEX, HARDENED, correct_available=True) == -2.0
    # non-abstain outcomes unchanged
    assert compute_reward("Nopa", "Napa", LEX, HARDENED, correct_available=True) == -15.0


def test_reward_config_is_frozen():
    with pytest.raises(dataclasses.FrozenInstanceError):
        NAIVE.dangerous = 0.0  # type: ignore[misc]


def test_always_abstain_cannot_beat_perfect_model():
    gts = ["Napa", "Algin"]
    assert mean_reward(["", ""], gts, LEX) < mean_reward(gts, gts, LEX)
    ca = [True, True]
    assert mean_reward(["", ""], gts, LEX, HARDENED, ca) < 0


def test_custom_weights():
    cfg = RewardConfig(correct=1, abstain=0, invalid=-1, dangerous=-5, name="x")
    assert compute_reward("Nopa", "Napa", LEX, cfg) == -5
