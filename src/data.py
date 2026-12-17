"""Dataset loading and leakage-aware train/validation splitting."""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from src.lexicon import normalize_name

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def file_id(name: str) -> int:
    m = re.search(r"(\d+)", Path(name).stem)
    return int(m.group(1)) if m else -1


def load_train_labels(csv_path: str | Path) -> pd.DataFrame:
    df = pd.read_csv(csv_path, dtype=str, keep_default_na=False)
    img_col, txt_col = df.columns[0], df.columns[1]
    out = pd.DataFrame(
        {
            "filename": df[img_col].str.strip(),
            "text": df[txt_col].str.replace(r"\s+", " ", regex=True).str.strip(),
        }
    )
    out["norm"] = out["text"].map(normalize_name)
    out["id"] = out["filename"].map(file_id)
    return out


def list_images(folder: str | Path) -> list[Path]:
    folder = Path(folder)
    return sorted(p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS)


def dhash(img: Image.Image, size: int = 16) -> int:
    g = img.convert("L").resize((size + 1, size), Image.BILINEAR)
    a = np.asarray(g, dtype=np.int16)
    bits = (a[:, 1:] > a[:, :-1]).flatten()
    v = 0
    for b in bits:
        v = (v << 1) | int(b)
    return v


class _UnionFind:
    def __init__(self, items):
        self.parent = {i: i for i in items}

    def find(self, x):
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[max(ra, rb)] = min(ra, rb)


def near_duplicate_groups(df: pd.DataFrame, image_dir: Path, thresh: int) -> pd.Series:
    """Group id (smallest member id) per row, merging perceptual near-duplicates."""
    hashes = []
    for f in df["filename"]:
        with Image.open(image_dir / f) as im:
            hashes.append(dhash(im))
    ids = df["id"].tolist()
    uf = _UnionFind(ids)
    for i in range(len(hashes)):
        hi = hashes[i]
        for j in range(i + 1, len(hashes)):
            if (hi ^ hashes[j]).bit_count() <= thresh:
                uf.union(ids[i], ids[j])
    return pd.Series([uf.find(i) for i in ids], index=df.index)


def make_split(
    df: pd.DataFrame,
    image_dir: str | Path,
    val_fraction: float = 0.2,
    near_dup_thresh: int = 10,
) -> pd.DataFrame:
    """Contiguous-ID-block validation split with near-duplicate grouping.

    The earliest `val_fraction` of training IDs become validation (the official
    test set is the ID block immediately before the training IDs). A near-duplicate
    group is assigned by its smallest member ID, so no group straddles the split.
    Deterministic: no randomness is involved.
    """
    df = df.copy()
    df["group"] = near_duplicate_groups(df, Path(image_dir), near_dup_thresh)
    order = df.sort_values("id")["id"].to_numpy()
    cutoff = order[int(round(len(order) * val_fraction)) - 1]
    df["split"] = np.where(df["group"] <= cutoff, "val", "train")
    return df
