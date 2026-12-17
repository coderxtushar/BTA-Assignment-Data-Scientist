"""ONE-TIME post-hoc score of the frozen submission against Test_Label_500.csv.

Policy agreed with the project owner: the test labels are never used for training,
selection, calibration or thresholds. This script is run exactly once, after
`submission/preds.csv` has been produced by the frozen model. It refuses to run
twice (it will not overwrite an existing report) and records the SHA-256 of the
predictions it scored so the number cannot silently refer to a different file.

    python evaluation/final_heldout_score.py --preds submission/preds.csv \
        --labels ../Dataset/Test_Label_500.csv
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from evaluation.metrics import evaluate_predictions  # noqa: E402
from rl.reward import NAIVE  # noqa: E402
from src.config import load_config  # noqa: E402
from src.lexicon import Lexicon, normalize_name  # noqa: E402

REPORT = ROOT / "reports" / "final_heldout_score.md"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preds", type=Path, default=ROOT / "submission" / "preds.csv")
    ap.add_argument("--labels", type=Path, required=True)
    ap.add_argument("--extra-preds", type=Path, nargs="*", default=[],
                    help="other frozen prediction files to score in the same single pass")
    a = ap.parse_args()
    if REPORT.exists():
        sys.exit(f"{REPORT} already exists - the held-out score is computed once only.")
    ckpt = load_config()["inference"]["checkpoint"]
    if not (Path(ckpt) / "decoding_policy.json").exists():
        sys.exit("model/policy not frozen (no decoding_policy.json) - refusing to score")
    P = load_config()["paths"]
    lex = Lexicon.from_file(P["lexicon"])
    lab = pd.read_csv(a.labels, dtype=str, keep_default_na=False)
    gt = dict(zip(lab.iloc[:, 0].str.strip(), lab.iloc[:, 1]))
    train_names = set(pd.read_csv(P["train_labels"], dtype=str, keep_default_na=False).iloc[:, 1].map(normalize_name))

    lines = ["# Final held-out score (post-hoc, computed once)", "",
             "Computed **after** the model, lexicon and decoding policy were frozen. The test labels were not used "
             "for any training, model selection, calibration or threshold choice.", ""]
    results = {}
    for path in [a.preds, *a.extra_preds]:
        pr = pd.read_csv(path, dtype=str, keep_default_na=False)
        missing = sorted(set(pr.filename) - set(gt))
        pr = pr[pr.filename.isin(gt)]
        gts = [gt[f] for f in pr.filename]
        m = evaluate_predictions(list(pr.prediction), gts, lex)
        loose = evaluate_predictions(list(pr.prediction), gts, lex, mode="loose")
        seen = [normalize_name(g) in train_names for g in gts]
        em_seen = sum(1 for p, g, s in zip(pr.prediction, gts, seen) if s and normalize_name(p) == normalize_name(g))
        em_unseen = sum(1 for p, g, s in zip(pr.prediction, gts, seen) if not s and normalize_name(p) == normalize_name(g))
        n_seen = sum(seen)
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        results[str(path)] = {"sha256": digest, "metrics": m, "loose_exact_match": loose["exact_match"],
                              "n_scored": len(pr), "files_without_label": missing,
                              "test_names_in_training_lexicon": n_seen / len(gts),
                              "em_seen": em_seen / max(1, n_seen), "em_unseen": em_unseen / max(1, len(gts) - n_seen)}
        lo, hi = m["exact_match_ci95"]
        lines += [f"## `{path.as_posix()}`", "", f"SHA-256 `{digest}`", "",
                  "| metric | value |", "|---|---|",
                  f"| images scored | {len(pr)} (files without a label: {len(missing)}) |",
                  f"| exact match (strict) | **{m['exact_match']:.3f}** (95% CI {lo:.3f}–{hi:.3f}) |",
                  f"| exact match (loose, punctuation-insensitive) | {loose['exact_match']:.3f} |",
                  f"| CER / WER (answered only) | {m['cer']:.3f} / {m['wer']:.3f} |",
                  f"| dangerous substitution rate | {m['dangerous_rate']:.3f} (95% CI {m['dangerous_rate_ci95'][0]:.3f}–{m['dangerous_rate_ci95'][1]:.3f}) |",
                  f"| conditional dangerous rate (of wrong answers) | {m['conditional_dangerous_rate']:.3f} |",
                  f"| invalid prediction rate | {m['invalid_rate']:.3f} |",
                  f"| abstention rate / coverage | {m['abstention_rate']:.3f} / {m['coverage']:.3f} |",
                  f"| selective accuracy | {m['selective_accuracy']:.3f} |",
                  f"| test names present in training lexicon | {n_seen / len(gts):.3f} |",
                  f"| exact match on names seen / unseen in training | {em_seen / max(1, n_seen):.3f} / {em_unseen / max(1, len(gts) - n_seen):.3f} |",
                  ""]
    REPORT.write_text("\n".join(lines), encoding="utf-8")
    (ROOT / "reports" / "final_heldout_score.json").write_text(json.dumps(results, indent=2, default=str), encoding="utf-8")
    print("\n".join(lines))
    _ = NAIVE


if __name__ == "__main__":
    main()
