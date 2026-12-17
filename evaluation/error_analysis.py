"""Error analysis for one run's out-of-fold decoded predictions.

    python evaluation/error_analysis.py --tag <run tag> [--policy rescore_abstain_crossfit]

Writes reports/error_analysis_<tag>.md: dangerous substitutions (gt -> pred),
whether each was a known confusable pair, raw-vs-decoded transitions, and examples
per frequency bucket.
"""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from evaluation.metrics import categorize  # noqa: E402
from src.config import load_config  # noqa: E402
from src.data import load_train_labels  # noqa: E402
from src.lexicon import Lexicon, levenshtein, normalize_name  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--policy", default="rescore_abstain_crossfit")
    a = ap.parse_args()
    P = load_config()["paths"]
    lex = Lexicon.from_file(P["lexicon"])
    lab = load_train_labels(P["train_labels"]).merge(pd.read_csv(P["splits"])[["filename", "split"]], on="filename")
    counts = lab[lab.split == "train"]["norm"].value_counts().to_dict()
    df = pd.read_csv(P["runs"] / a.tag / "decoded_oof.csv", keep_default_na=False)
    df["pred"] = df[a.policy]
    df["outcome"] = [categorize(p, g, lex) for p, g in zip(df.pred, df["gt"])]
    df["raw_outcome"] = [categorize(p, g, lex) for p, g in zip(df.raw, df["gt"])]
    df["train_freq"] = df["gt"].map(lambda g: counts.get(normalize_name(g), 0))
    df["edit"] = [levenshtein(normalize_name(p), normalize_name(g)) if p else -1 for p, g in zip(df.pred, df["gt"])]

    lines = [f"# Error analysis — `{a.tag}` / policy `{a.policy}`", "",
             f"Validation block, n = {len(df)}, out-of-fold predictions. Strict identity.", ""]
    oc = df.outcome.value_counts()
    lines += ["## Outcomes", "", "| outcome | n | share |", "|---|---|---|"]
    lines += [f"| {k} | {v} | {v / len(df):.1%} |" for k, v in oc.items()]
    tr = pd.crosstab(df.raw_outcome, df.outcome)
    lines += ["", "## Raw OCR outcome (rows) → decoded outcome (columns)", "",
              "| raw \\ decoded | " + " | ".join(tr.columns) + " |", "|---" * (len(tr.columns) + 1) + "|"]
    lines += [f"| {i} | " + " | ".join(str(v) for v in row) + " |" for i, row in zip(tr.index, tr.values)]
    lines.append("")

    d = df[df.outcome == "dangerous"]
    pairs = Counter(zip(d["gt"].map(normalize_name), d.pred.map(normalize_name)))
    lines += ["## Dangerous substitutions (ground truth → predicted valid name)", "",
              f"{len(d)} dangerous predictions; edit distance distribution: "
              + ", ".join(f"{k}:{v}" for k, v in sorted(Counter(d.edit).items())), "",
              "| ground truth | predicted | count | edits | GT seen in train | loose-identical (formatting only) |",
              "|---|---|---|---|---|---|"]
    from src.lexicon import loose_key
    for (g, p), n in pairs.most_common(30):
        lines.append(f"| {g} | {p} | {n} | {levenshtein(g, p)} | {counts.get(g, 0) > 0} | {loose_key(g) == loose_key(p)} |")
    n_unseen = int((d.train_freq == 0).sum())
    n_fmt = sum(1 for g, p in zip(d["gt"], d.pred) if loose_key(g) == loose_key(p))
    lines += ["", f"- {n_unseen}/{len(d)} dangerous predictions are on images whose true name never occurs in the "
              "train portion (the policy snapped an unseen name onto a known one).",
              f"- {n_fmt}/{len(d)} differ from the truth only by punctuation/spacing (label-formatting noise).", ""]

    lines += ["## By training frequency of the true name", "", "| bucket | n | correct | abstain | invalid | dangerous |",
              "|---|---|---|---|---|---|"]
    bk = pd.cut(df.train_freq, [-1, 0, 2, 9, 10**9], labels=["unseen", "1-2", "3-9", "10+"])
    for b in bk.cat.categories:
        s = df[bk == b]
        if len(s):
            v = s.outcome.value_counts(normalize=True)
            lines.append(f"| {b} | {len(s)} | {v.get('correct', 0):.1%} | {v.get('abstain', 0):.1%} | "
                         f"{v.get('invalid', 0):.1%} | {v.get('dangerous', 0):.1%} |")
    lines += ["", "## Examples (raw OCR vs decoded)", "", "| file | ground truth | raw OCR | decoded | outcome |",
              "|---|---|---|---|---|"]
    ex = pd.concat([df[df.outcome == o].head(6) for o in ("correct", "dangerous", "invalid", "abstain")])
    for r in ex.itertuples():
        lines.append(f"| {r.filename} | {r.gt} | {r.raw} | {r.pred or '∅'} | {r.outcome} |")
    out = ROOT / "reports" / f"error_analysis_{a.tag}__{a.policy}.md"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
