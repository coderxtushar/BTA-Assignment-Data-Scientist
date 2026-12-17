"""Validation-protocol helpers (single import point).

* `validation_frame`  - validation-block rows (labels from Train_Label.csv only)
* `check_split`       - assert the leakage guarantees of data/splits.csv
* `validate_csv`      - prediction-file schema check (re-exported)

    python evaluation/validation.py     # prints split guarantees
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from evaluation.validate_csv import validate as validate_csv  # noqa: E402,F401
from src.config import load_config  # noqa: E402
from src.data import load_train_labels  # noqa: E402


def validation_frame() -> pd.DataFrame:
    P = load_config()["paths"]
    lab = load_train_labels(P["train_labels"]).merge(pd.read_csv(P["splits"]), on=["filename", "id"])
    return lab[lab.split == "val"].sort_values("id").reset_index(drop=True)


def check_split() -> dict:
    """Leakage guarantees: contiguous ID block, no near-duplicate group on both sides."""
    P = load_config()["paths"]
    sp = pd.read_csv(P["splits"])
    val, tr = sp[sp.split == "val"], sp[sp.split == "train"]
    straddling = sp.groupby("group")["split"].nunique().gt(1).sum()
    out = {
        "n_train": len(tr), "n_val": len(val),
        "val_ids": [int(val.id.min()), int(val.id.max())],
        "train_ids": [int(tr.id.min()), int(tr.id.max())],
        "contiguous_val_block": bool(val.id.max() < tr.id.min()),
        "near_duplicate_groups_straddling_split": int(straddling),
    }
    assert out["contiguous_val_block"] and straddling == 0, out
    return out


if __name__ == "__main__":
    print(check_split())
