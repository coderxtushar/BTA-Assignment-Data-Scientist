"""Reward-weight sensitivity: how the dangerous-substitution penalty and the
abstention values select the operating point.

For each reward configuration, the dual-threshold decoding policy is fit to
maximise that reward (cross-fitted on validation halves A/B, no cap) and the
out-of-fold metrics are reported.

    python experiments/reward_sweep.py --tag trocr-small-ft_gray
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from evaluation.evaluate import crossfit_constrained, load_run, rewards  # noqa: E402
from evaluation.metrics import evaluate_predictions  # noqa: E402
from rl.reward import HARDENED, NAIVE, RewardConfig  # noqa: E402
from src.config import load_config  # noqa: E402
from src.lexicon import Lexicon  # noqa: E402

GRID = [
    RewardConfig(10, 1, -3, -15, -2.0, "v2 (-15)"),
    RewardConfig(10, 1, -3, -30, -2.0, "dangerous -30"),
    RewardConfig(10, 1, -3, -50, -2.0, "dangerous -50"),
    RewardConfig(10, 1, -3, -100, -2.0, "dangerous -100"),
    RewardConfig(10, 1, -3, -15, None, "v1 naive (+1 any abstain)"),
    RewardConfig(10, 1, -3, -50, None, "naive abstain, dangerous -50"),
    RewardConfig(10, 0, -3, -15, -2.0, "justified abstain 0"),
    RewardConfig(10, 1, -1, -15, -2.0, "invalid -1"),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    a = ap.parse_args()
    P = load_config()["paths"]
    eval_lex = Lexicon.from_file(P["lexicon"])
    dec_lex = Lexicon.from_file(ROOT / "data" / "lexicon_trainsplit.txt")
    df = load_run(a.tag, dec_lex)
    rows = []
    for cfg in GRID:
        preds, conf, srcs, params = crossfit_constrained(df, dec_lex, eval_lex, cfg, None)
        m = evaluate_predictions(preds, list(df["gt"]), eval_lex)
        rows.append({
            "reward": cfg.name, "dangerous_w": cfg.dangerous, "abstain_w": cfg.abstain,
            "unjustified_abstain_w": cfg.unjustified_abstain, "invalid_w": cfg.invalid,
            "exact_match": m["exact_match"], "dangerous_rate": m["dangerous_rate"],
            "invalid_rate": m["invalid_rate"], "abstention_rate": m["abstention_rate"],
            "selective_accuracy": m["selective_accuracy"],
            "reward_under_own_weights": float(rewards(preds, df, eval_lex, cfg).mean()),
            "reward_v1": float(rewards(preds, df, eval_lex, NAIVE).mean()),
            "reward_v2": float(rewards(preds, df, eval_lex, HARDENED).mean()),
            "snap_margins": [params["fit_on_A"]["snap_margin"], params["fit_on_B"]["snap_margin"]],
        })
        print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in rows[-1].items()}), flush=True)
    out = ROOT / "reports" / "reward_sweep.csv"
    pd.DataFrame(rows).to_csv(out, index=False, float_format="%.4f")
    print("wrote", out)


if __name__ == "__main__":
    main()
