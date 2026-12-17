"""Dataset audit for MedScript-Eval.

Reads ONLY the training labels. For the test set it inspects image files
(format, size, hashes) but never opens the test label file.

Usage:
    python experiments/audit_dataset.py --data-dir ../Dataset --out reports/audit
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.lexicon import normalize_name  # noqa: E402


def dhash(img: Image.Image, size: int = 16) -> int:
    """Difference hash (gradient-based perceptual hash), 256 bits for size=16."""
    g = img.convert("L").resize((size + 1, size), Image.BILINEAR)
    a = np.asarray(g, dtype=np.int16)
    bits = (a[:, 1:] > a[:, :-1]).flatten()
    return int("".join("1" if b else "0" for b in bits), 2)


def hamming(a: int, b: int) -> int:
    return (a ^ b).bit_count()


def inspect_images(folder: Path) -> pd.DataFrame:
    rows = []
    for p in sorted(folder.iterdir()):
        if not p.is_file():
            continue
        rec = {"filename": p.name, "bytes": p.stat().st_size, "ok": True, "error": ""}
        raw = p.read_bytes()
        rec["md5"] = hashlib.md5(raw).hexdigest()
        try:
            with Image.open(p) as im:
                im.verify()
            with Image.open(p) as im:
                rec["format"] = im.format
                rec["mode"] = im.mode
                rec["width"], rec["height"] = im.size
                im.load()
                arr = np.asarray(im.convert("L"), dtype=np.float32)
                rec["mean_intensity"] = float(arr.mean())
                rec["std_intensity"] = float(arr.std())
                rec["dark_frac"] = float((arr < 128).mean())
                # Laplacian variance as a blur proxy
                lap = (
                    -4 * arr[1:-1, 1:-1]
                    + arr[:-2, 1:-1]
                    + arr[2:, 1:-1]
                    + arr[1:-1, :-2]
                    + arr[1:-1, 2:]
                )
                rec["laplacian_var"] = float(lap.var())
                rec["dhash"] = dhash(im)
                # is the colour image effectively greyscale?
                if im.mode == "RGB":
                    c = np.asarray(im, dtype=np.int16)
                    rec["chroma_mean"] = float(
                        (np.abs(c[..., 0] - c[..., 1]) + np.abs(c[..., 1] - c[..., 2])).mean()
                    )
        except Exception as e:  # corrupted / unreadable
            rec["ok"] = False
            rec["error"] = f"{type(e).__name__}: {e}"
        rows.append(rec)
    return pd.DataFrame(rows)


def near_duplicates(df: pd.DataFrame, thresh: int) -> list[tuple[str, str, int]]:
    hashes = df.dropna(subset=["dhash"])[["filename", "dhash"]].values.tolist()
    out = []
    for i in range(len(hashes)):
        fi, hi = hashes[i]
        for j in range(i + 1, len(hashes)):
            fj, hj = hashes[j]
            d = hamming(int(hi), int(hj))
            if d <= thresh:
                out.append((fi, fj, d))
    return out


def file_id(name: str) -> int | None:
    m = re.match(r"^[A-Za-z]*(\d+)", name)
    return int(m.group(1)) if m else None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, default=ROOT.parent / "Dataset")
    ap.add_argument("--out", type=Path, default=ROOT / "reports" / "audit")
    ap.add_argument("--near-dup-thresh", type=int, default=10)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    data = args.data_dir
    train_dir, test_dir = data / "Train_Set", data / "Test_Set_500"
    labels = pd.read_csv(data / "Train_Label.csv", dtype=str, keep_default_na=False)

    summary: dict = {}
    summary["files_top_level"] = sorted(p.name for p in data.iterdir())
    summary["train_csv_columns"] = list(labels.columns)
    summary["train_csv_rows"] = len(labels)

    img_col, txt_col = labels.columns[0], labels.columns[1]
    labels["text"] = labels[txt_col]
    summary["train_empty_labels"] = int((labels["text"].str.strip() == "").sum())
    summary["train_duplicate_filename_rows"] = int(labels[img_col].duplicated().sum())
    summary["labels_with_leading_trailing_ws"] = int(
        (labels["text"] != labels["text"].str.strip()).sum()
    )
    summary["labels_with_double_space"] = int(labels["text"].str.contains("  ").sum())

    # ---------------- images
    tr = inspect_images(train_dir)
    te = inspect_images(test_dir)
    tr.to_csv(args.out / "train_images.csv", index=False)
    te.to_csv(args.out / "test_images.csv", index=False)

    train_files = set(tr["filename"])
    label_files = set(labels[img_col])
    summary["train_images"] = len(tr)
    summary["test_images"] = len(te)
    summary["labels_without_image"] = sorted(label_files - train_files)
    summary["images_without_label"] = sorted(train_files - label_files)
    summary["corrupt_train"] = tr.loc[~tr.ok, ["filename", "error"]].values.tolist()
    summary["corrupt_test"] = te.loc[~te.ok, ["filename", "error"]].values.tolist()
    summary["train_test_filename_overlap"] = sorted(train_files & set(te["filename"]))

    for name, df in [("train", tr), ("test", te)]:
        ok = df[df.ok]
        summary[f"{name}_formats"] = ok["format"].value_counts().to_dict()
        summary[f"{name}_modes"] = ok["mode"].value_counts().to_dict()
        summary[f"{name}_width"] = ok["width"].describe().round(1).to_dict()
        summary[f"{name}_height"] = ok["height"].describe().round(1).to_dict()
        summary[f"{name}_aspect"] = (ok["width"] / ok["height"]).describe().round(2).to_dict()
        summary[f"{name}_unique_sizes"] = int(ok.groupby(["width", "height"]).ngroups)
        summary[f"{name}_top_sizes"] = (
            ok.groupby(["width", "height"]).size().sort_values(ascending=False).head(5)
            .reset_index().values.tolist()
        )
        summary[f"{name}_mean_intensity"] = ok["mean_intensity"].describe().round(1).to_dict()
        summary[f"{name}_laplacian_var"] = ok["laplacian_var"].describe().round(1).to_dict()
        if "chroma_mean" in ok:
            summary[f"{name}_chroma_mean"] = ok["chroma_mean"].describe().round(2).to_dict()
        ids = ok["filename"].map(file_id).dropna().astype(int)
        summary[f"{name}_id_range"] = [int(ids.min()), int(ids.max())]

    # ---------------- exact duplicates
    def dup_groups(df):
        g = df.groupby("md5")["filename"].apply(list)
        return [v for v in g if len(v) > 1]

    tr_dups = dup_groups(tr)
    te_dups = dup_groups(te)
    cross = sorted(set(tr["md5"]) & set(te["md5"]))
    lab_map = dict(zip(labels[img_col], labels["text"]))
    summary["exact_dup_groups_train"] = [[(f, lab_map.get(f)) for f in g] for g in tr_dups]
    summary["exact_dup_groups_test"] = te_dups
    summary["exact_dup_train_test_md5"] = len(cross)
    summary["exact_dup_train_test_pairs"] = [
        (tr.loc[tr.md5 == h, "filename"].tolist(), te.loc[te.md5 == h, "filename"].tolist())
        for h in cross
    ]

    # ---------------- near duplicates (perceptual)
    both = pd.concat([tr.assign(split="train"), te.assign(split="test")], ignore_index=True)
    nd = near_duplicates(both[both.ok], args.near_dup_thresh)
    split_of = dict(zip(both.filename + "|" + both.split, both.split))
    _ = split_of
    fsplit = {}
    for f, s in zip(both.filename, both.split):
        fsplit.setdefault(f, s)
    nd_rows = []
    for a, b, d in nd:
        nd_rows.append(
            {
                "a": a, "b": b, "hamming": d,
                "split_a": fsplit[a], "split_b": fsplit[b],
                "label_a": lab_map.get(a, "") if fsplit[a] == "train" else "",
                "label_b": lab_map.get(b, "") if fsplit[b] == "train" else "",
            }
        )
    nd_df = pd.DataFrame(nd_rows)
    nd_df.to_csv(args.out / "near_duplicates.csv", index=False)
    summary["near_dup_pairs_total"] = len(nd_df)
    if len(nd_df):
        summary["near_dup_pairs_by_split"] = (
            nd_df.groupby(["split_a", "split_b"]).size().reset_index().values.tolist()
        )
        tt = nd_df[(nd_df.split_a == "train") & (nd_df.split_b == "train")]
        summary["near_dup_train_pairs_same_label"] = int((tt.label_a == tt.label_b).sum())
        summary["near_dup_train_pairs_diff_label"] = int((tt.label_a != tt.label_b).sum())

    # ---------------- labels
    counts = labels["text"].value_counts()
    counts.rename_axis("label").reset_index(name="count").to_csv(
        args.out / "label_counts.csv", index=False
    )
    summary["unique_labels_raw"] = int(counts.size)
    summary["label_count_stats"] = counts.describe().round(2).to_dict()
    summary["label_count_hist"] = counts.value_counts().sort_index().to_dict()
    summary["top20_labels"] = counts.head(20).to_dict()
    summary["singleton_labels"] = int((counts == 1).sum())

    norm = labels["text"].map(normalize_name)
    labels["norm"] = norm
    summary["unique_labels_normalized"] = int(norm.nunique())
    coll = defaultdict(set)
    for raw, n in zip(labels["text"], norm):
        coll[n].add(raw)
    summary["normalization_collisions"] = {
        k: sorted(v) for k, v in coll.items() if len(v) > 1
    }
    lens = labels["text"].str.len()
    summary["label_length_stats"] = lens.describe().round(2).to_dict()
    summary["labels_with_digits_frac"] = round(float(labels["text"].str.contains(r"\d").mean()), 4)
    summary["labels_multiword_frac"] = round(float(labels["text"].str.strip().str.contains(" ").mean()), 4)
    chars = Counter("".join(labels["text"]))
    summary["charset"] = "".join(sorted(chars))
    summary["charset_size"] = len(chars)

    # ---------------- sequential structure (grouping proxy)
    labels["id"] = labels[img_col].map(file_id)
    seq = labels.sort_values("id")
    ids = seq["id"].values
    gaps = np.diff(ids)
    summary["train_id_gap_counts"] = pd.Series(gaps).value_counts().sort_index().head(15).to_dict()
    # adjacent same-label rate vs chance
    same_adj = float((seq["norm"].values[1:] == seq["norm"].values[:-1]).mean())
    p = (counts / counts.sum()).values
    summary["adjacent_same_label_rate"] = round(same_adj, 4)
    summary["chance_same_label_rate"] = round(float((p**2).sum()), 4)
    # where do repeats of each label sit in ID space?
    spread = seq.groupby("norm")["id"].agg(["min", "max", "count"])
    spread["span"] = spread["max"] - spread["min"]
    summary["label_id_span_stats"] = spread["span"].describe().round(1).to_dict()
    # periodicity check: label at id i vs id i+k
    id2lab = dict(zip(seq["id"], seq["norm"]))
    period_scores = {}
    for k in list(range(1, 11)) + [20, 50, 78, 80, 100, 150, 200, 250, 300, 400, 500]:
        hits = tot = 0
        for i, lab in id2lab.items():
            j = id2lab.get(i + k)
            if j is not None:
                tot += 1
                hits += int(j == lab)
        period_scores[k] = round(hits / tot, 4) if tot else None
    summary["label_match_rate_at_id_offset"] = period_scores
    best = {}
    for k in range(1, 1200):
        hits = tot = 0
        for i, lab in id2lab.items():
            j = id2lab.get(i + k)
            if j is not None:
                tot += 1
                hits += int(j == lab)
        if tot > 200:
            best[k] = hits / tot
    top_offsets = sorted(best.items(), key=lambda kv: -kv[1])[:10]
    summary["top_offsets_label_match"] = [(k, round(v, 4)) for k, v in top_offsets]

    with open(args.out / "audit_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, default=str)
    print(json.dumps(summary, indent=1, default=str)[:20000])


if __name__ == "__main__":
    main()
