"""Out-of-fold frontier for the 'no snapping' family: output the model's own best
hypothesis; abstain only when it is a valid lexicon name with calibrated
P(correct) < tau_valid. Non-lexicon outputs are always emitted (they are invalid
if wrong, i.e. visibly not a medicine, and are caught downstream).

    python experiments/frontier_no_snap.py --tag trocr-small-ft_gray
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from evaluation.evaluate import apply_margin, fit_calibrator, load_run, rewards  # noqa: E402
from evaluation.metrics import evaluate_predictions  # noqa: E402
from rl.reward import HARDENED  # noqa: E402
from src.config import load_config  # noqa: E402
from src.decoding import DecodingPolicy  # noqa: E402
from src.lexicon import Lexicon, normalize_name  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    a = ap.parse_args()
    P = load_config()["paths"]
    eval_lex = Lexicon.from_file(P["lexicon"])
    dec_lex = Lexicon.from_file(ROOT / "data" / "lexicon_trainsplit.txt")
    df = load_run(a.tag, dec_lex)
    # out-of-fold P(correct) for the raw hypothesis
    p_oof = np.zeros(len(df))
    preds, srcs = apply_margin(df, -math.inf, dec_lex)
    for fit_f, app_f in (("A", "B"), ("B", "A")):
        fit = df[df.fold == fit_f]
        fp, fs = apply_margin(fit, -math.inf, dec_lex)
        coef, icpt = fit_calibrator(fit, fp, fs, eval_lex)
        pol = DecodingPolicy(-math.inf, 0.0, coef, icpt)
        for i in np.where(df.fold == app_f)[0]:
            p_oof[i] = pol.prob_correct(df["feat"].iloc[i], srcs[i])
    valid = np.array([normalize_name(x) in dec_lex.canonical for x in preds])
    rows = []
    for t in [0.0, 0.3, 0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95, 0.99, 1.01]:
        out = [("" if (v and p < t) else x) for x, v, p in zip(preds, valid, p_oof)]
        m = evaluate_predictions(out, list(df["gt"]), eval_lex)
        rows.append({"tau_valid": t, "exact_match": m["exact_match"], "dangerous_rate": m["dangerous_rate"],
                     "invalid_rate": m["invalid_rate"], "abstention_rate": m["abstention_rate"],
                     "selective_accuracy": m["selective_accuracy"],
                     "reward_v2": float(rewards(out, df, eval_lex, HARDENED).mean())})
    res = pd.DataFrame(rows)
    print(res.round(4).to_string(index=False))
    print("share of raw outputs that are valid lexicon names:", round(float(valid.mean()), 4))
    out = P["runs"] / a.tag / "frontier_no_snap.json"
    out.write_text(json.dumps(rows, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
