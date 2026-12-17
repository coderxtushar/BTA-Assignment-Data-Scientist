"""Score any predictions CSV against a labels CSV (read-only: prints, writes nothing).

For reviewers who want to re-check a reported number, e.g. the test-set score:

    python evaluation/score_preds.py --preds submission/preds.csv --labels ../Dataset/Test_Label_500.csv

Labels CSV: first column = filename, second column = text (the dataset's Images,Text format).
Identity, "dangerous" and "invalid" use the same definitions as everywhere else
(evaluation/metrics.py); the lexicon defaults to data/medicine_names.txt.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from evaluation.metrics import evaluate_predictions  # noqa: E402
from src.lexicon import Lexicon, normalize_name  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preds", type=Path, required=True)
    ap.add_argument("--labels", type=Path, required=True)
    ap.add_argument("--lexicon", type=Path, default=ROOT / "data" / "medicine_names.txt")
    ap.add_argument("--train-labels", type=Path, default=None,
                    help="optional Train_Label.csv to split results into names seen / unseen in training")
    a = ap.parse_args()
    lex = Lexicon.from_file(a.lexicon)
    lab = pd.read_csv(a.labels, dtype=str, keep_default_na=False)
    gt = dict(zip(lab.iloc[:, 0].str.strip(), lab.iloc[:, 1]))
    pr = pd.read_csv(a.preds, dtype=str, keep_default_na=False)
    missing = sorted(set(pr["filename"]) - set(gt))
    pr = pr[pr["filename"].isin(gt)]
    gts = [gt[f] for f in pr["filename"]]
    preds = list(pr["prediction"])
    m = evaluate_predictions(preds, gts, lex)
    loose = evaluate_predictions(preds, gts, lex, mode="loose")
    rows = [
        ("images scored", f"{len(pr)} (rows without a label: {len(missing)})"),
        ("exact match", f"{m['exact_match']:.3f}  (95% CI {m['exact_match_ci95'][0]:.3f}-{m['exact_match_ci95'][1]:.3f})"),
        ("exact match, punctuation-insensitive", f"{loose['exact_match']:.3f}"),
        ("dangerous substitution rate", f"{m['dangerous_rate']:.3f}"),
        ("invalid prediction rate", f"{m['invalid_rate']:.3f}"),
        ("abstention rate", f"{m['abstention_rate']:.3f}"),
        ("selective accuracy", f"{m['selective_accuracy']:.3f}"),
        ("CER / WER (answered only)", f"{m['cer']:.3f} / {m['wer']:.3f}"),
    ]
    if a.train_labels:
        tr = set(pd.read_csv(a.train_labels, dtype=str, keep_default_na=False).iloc[:, 1].map(normalize_name))
        seen = [normalize_name(g) in tr for g in gts]
        ok = [normalize_name(p) == normalize_name(g) for p, g in zip(preds, gts)]
        ns = sum(seen)
        rows.append(("names present in training labels", f"{ns / len(gts):.3f}"))
        rows.append(("exact match seen / unseen",
                     f"{sum(o for o, s in zip(ok, seen) if s) / max(1, ns):.3f} / "
                     f"{sum(o for o, s in zip(ok, seen) if not s) / max(1, len(gts) - ns):.3f}"))
    w = max(len(k) for k, _ in rows)
    for k, v in rows:
        print(f"{k:<{w}}  {v}")


if __name__ == "__main__":
    main()
