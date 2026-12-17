"""Create the validation split and lexicon files (training labels only).

Outputs
    data/splits.csv              filename,id,group,split   (no label text)
    data/medicine_names.txt      deployment lexicon: every training label (normalised-unique)
    data/lexicon_trainsplit.txt  lexicon from the train portion only, used at validation
                                 time so that validation mimics unseen test names
    reports/split_summary.json
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import load_config  # noqa: E402
from src.data import load_train_labels, make_split  # noqa: E402
from src.lexicon import Lexicon  # noqa: E402


def lexicon_from(df) -> Lexicon:
    # most frequent raw spelling becomes the display form
    order = df["text"].value_counts().index.tolist()
    return Lexicon.from_names(order)


def main() -> None:
    cfg = load_config()
    p, s = cfg["paths"], cfg["split"]
    df = load_train_labels(p["train_labels"])
    df = make_split(df, p["train_images"], s["val_fraction"], s["near_dup_hamming"])
    p["splits"].parent.mkdir(parents=True, exist_ok=True)
    df[["filename", "id", "group", "split"]].to_csv(p["splits"], index=False)

    full = lexicon_from(df)
    full.save_txt(p["lexicon"])
    tr = df[df.split == "train"]
    va = df[df.split == "val"]
    trlex = lexicon_from(tr)
    trlex.save_txt(ROOT / "data" / "lexicon_trainsplit.txt")

    va_in = va["norm"].isin(trlex.canonical)
    tr_counts = tr["norm"].value_counts()
    va_freq = va["norm"].map(tr_counts).fillna(0)
    summary = {
        "strategy": s["strategy"],
        "val_fraction": s["val_fraction"],
        "n_train": int(len(tr)),
        "n_val": int(len(va)),
        "train_id_range": [int(tr.id.min()), int(tr.id.max())],
        "val_id_range": [int(va.id.min()), int(va.id.max())],
        "near_dup_groups_multi": int((df.groupby("group").size() > 1).sum()),
        "near_dup_groups_moved_into_val_from_after_cutoff": int(
            ((df.split == "val") & (df.id > va.id.min()) & (df.group != df.id)).sum()
        ),
        "lexicon_full_size": len(full),
        "lexicon_trainsplit_size": len(trlex),
        "val_unique_names": int(va["norm"].nunique()),
        "val_samples_name_seen_in_train_split": int(va_in.sum()),
        "val_coverage_by_trainsplit_lexicon": round(float(va_in.mean()), 4),
        "val_samples_by_train_frequency": {
            "unseen(0)": int((va_freq == 0).sum()),
            "rare(1-2)": int(((va_freq >= 1) & (va_freq <= 2)).sum()),
            "mid(3-9)": int(((va_freq >= 3) & (va_freq <= 9)).sum()),
            "frequent(>=10)": int((va_freq >= 10).sum()),
        },
        "loose_key_collisions_full_lexicon": full.loose_collisions(),
        "confusable_pairs_full_lexicon_d1": len(full.confusable_pairs(1)),
        "confusable_pairs_full_lexicon_d2": len(full.confusable_pairs(2)),
    }
    out = ROOT / "reports" / "split_summary.json"
    out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "loose_key_collisions_full_lexicon"}, indent=2))
    print("loose collisions:", len(summary["loose_key_collisions_full_lexicon"]))


if __name__ == "__main__":
    main()
