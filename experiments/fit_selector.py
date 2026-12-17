"""Fit the deployable learned candidate selector on the whole validation block.

The RL-feasibility experiment (reports/rl_feasibility.md) showed that a linear
softmax selector over {candidates, abstain}, trained with FULL-INFORMATION
(cost-sensitive supervised) gradients on the safety-weighted reward v3, beats the
hand-fitted threshold rule out-of-fold. This script refits that selector on all
889 validation images for deployment. Validation is still the only data used.

    python experiments/fit_selector.py --tag trocr-small-ft_gray
-> runs/<tag>/learned_selector.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from evaluation.evaluate import load_run  # noqa: E402
from rl.bandit import train_reinforce  # noqa: E402
from rl.environment import MedicineBanditEnv, RewardOracle, episode_from_record  # noqa: E402
from rl.reward import SAFETY_WEIGHTED  # noqa: E402
from src.config import load_config  # noqa: E402
from src.data import load_train_labels  # noqa: E402
from src.lexicon import Lexicon  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    P = load_config()["paths"]
    eval_lex = Lexicon.from_file(P["lexicon"])
    dec_lex = Lexicon.from_file(ROOT / "data" / "lexicon_trainsplit.txt")
    lab = load_train_labels(P["train_labels"]).merge(pd.read_csv(P["splits"])[["filename", "split"]], on="filename")
    counts = lab[lab.split == "train"]["norm"].value_counts().to_dict()
    df = load_run(a.tag, dec_lex)
    eps = [episode_from_record(r, dec_lex) for r in df.to_dict("records")]
    env = MedicineBanditEnv(eps, RewardOracle(dict(zip(df["filename"], df["gt"])), eval_lex, SAFETY_WEIGHTED),
                            train_freq=counts, seed=a.seed)
    pol, curve = train_reinforce(env, n_epochs=a.epochs, seed=a.seed, full_information=True)
    out = {**pol.to_json(), "trained_on": f"validation block of run '{a.tag}' (n={len(df)})",
           "objective": SAFETY_WEIGHTED.name, "training": "full-information expected gradient (cost-sensitive)",
           "epochs": a.epochs, "seed": a.seed, "final_train_reward": float(np.round(curve[-1], 4)),
           "feature_spec": "rl.environment.episode_observation"}
    p = P["runs"] / a.tag / "learned_selector.json"
    p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
