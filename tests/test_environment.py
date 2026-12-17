import json

import numpy as np
import pytest

from rl.bandit import LinearSoftmaxPolicy, run_policy, train_reinforce
from rl.environment import K_MAX, MedicineBanditEnv, RewardOracle, episode_from_record
from rl.reward import HARDENED
from src.lexicon import Lexicon

LEX = Lexicon.from_names(["Napa", "Nopa", "Algin", "Rolac"])


def _rec(fn, beams, cands):
    return {"filename": fn, "beams": json.dumps(beams), "cands": json.dumps(cands)}


@pytest.fixture
def env():
    recs = [
        _rec("a.jpg", [["Napa", -0.1], ["Nopa", -0.9]], [["napa", -0.1], ["nopa", -0.9]]),
        _rec("b.jpg", [["Algn", -0.5]], [["algin", -0.6]]),
        _rec("c.jpg", [["Zzzz", -2.0]], [["rolac", -4.0]]),
    ]
    eps = [episode_from_record(r, LEX) for r in recs]
    oracle = RewardOracle({"a.jpg": "Napa", "b.jpg": "Algin", "c.jpg": "Unseen"}, LEX, HARDENED)
    return MedicineBanditEnv(eps, oracle, train_freq={"napa": 50}, seed=0)


def test_spaces_and_observation(env):
    obs, info = env.reset(options={"index": 0})
    assert env.observation_space.contains(obs)
    assert env.action_space.n == K_MAX + 1
    assert obs["cand_mask"].sum() == 2
    assert "label" not in info and "gt" not in info


def test_step_rewards_and_termination(env):
    env.reset(options={"index": 0})
    _, r, term, trunc, info = env.step(0)            # "napa" -> correct
    assert (r, term, trunc, info["outcome"]) == (10.0, True, False, "correct")
    env.reset(options={"index": 0})
    _, r, *_ , info = env.step(1)                    # "nopa" -> dangerous
    assert r == -15.0 and info["outcome"] == "dangerous"


def test_abstain_and_padded_slot(env):
    env.reset(options={"index": 2})                  # GT not among candidates -> justified
    _, r, *_ = env.step(env.ABSTAIN)
    assert r == 1.0
    env.reset(options={"index": 0})                  # correct was available -> unjustified
    _, r, *_ = env.step(K_MAX - 1)                   # padded slot == abstain
    assert r == -2.0


def test_step_requires_reset_and_valid_action(env):
    with pytest.raises(RuntimeError):
        env.step(0)
    env.reset(options={"index": 0})
    with pytest.raises(ValueError):
        env.step(K_MAX + 5)


def test_oracle_labels_are_read_only(env):
    with pytest.raises(TypeError):
        env._oracle._labels["a.jpg"] = "Nopa"  # MappingProxyType


def test_reinforce_runs_and_rollout(env):
    pol, curve = train_reinforce(env, n_epochs=5, seed=0)
    assert isinstance(pol, LinearSoftmaxPolicy) and len(curve) == 5
    res = run_policy(env, pol)
    assert len(res) == 3 and all(np.isfinite(r["reward"]) for r in res)
