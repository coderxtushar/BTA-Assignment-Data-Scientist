import numpy as np
import pandas as pd
from PIL import Image

from src.data import file_id, load_train_labels, make_split


def _make(tmp_path, n=20, dup_pairs=((3, 15),)):
    img_dir = tmp_path / "imgs"
    img_dir.mkdir()
    rng = np.random.default_rng(0)
    rows = []
    arrays = {}
    for i in range(1, n + 1):
        arrays[i] = (rng.random((64, 64)) * 255).astype(np.uint8)
    for a, b in dup_pairs:  # b is a near-copy of a
        arrays[b] = arrays[a].copy()
        arrays[b][0, 0] ^= 1
    for i, a in arrays.items():
        Image.fromarray(a).convert("RGB").save(img_dir / f"P{i:04d}.jpg", quality=95)
        rows.append((f"P{i:04d}.jpg", f"  Med{i % 4}  "))
    csv = tmp_path / "labels.csv"
    pd.DataFrame(rows, columns=["Images", "Text"]).to_csv(csv, index=False)
    return img_dir, csv


def test_load_train_labels_normalises(tmp_path):
    _, csv = _make(tmp_path)
    df = load_train_labels(csv)
    assert list(df.columns) == ["filename", "text", "norm", "id"]
    assert df.text.iloc[0] == "Med1" and df.norm.iloc[0] == "med1"
    assert df.id.iloc[0] == 1 and file_id("P0042.jpg") == 42


def test_split_contiguous_and_groups_not_straddling(tmp_path):
    img_dir, csv = _make(tmp_path)
    df = make_split(load_train_labels(csv), img_dir, val_fraction=0.25, near_dup_thresh=10)
    val_ids = sorted(df[df.split == "val"].id)
    assert val_ids[:5] == [1, 2, 3, 4, 5]
    # P0015 is a near-duplicate of P0003 -> must follow it into validation
    assert df.set_index("id").loc[15, "split"] == "val"
    for _, g in df.groupby("group"):
        assert g.split.nunique() == 1


def test_split_deterministic(tmp_path):
    img_dir, csv = _make(tmp_path)
    a = make_split(load_train_labels(csv), img_dir, 0.25, 10)
    b = make_split(load_train_labels(csv), img_dir, 0.25, 10)
    assert a.split.tolist() == b.split.tolist()
