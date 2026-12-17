"""Build labelled contact sheets for visual inspection (train labels only)."""

from __future__ import annotations

import argparse
import random
from pathlib import Path

import pandas as pd
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]


def sheet(paths, captions, out, cols=6, tile=256):
    rows = (len(paths) + cols - 1) // cols
    canvas = Image.new("RGB", (cols * tile, rows * (tile + 18)), "white")
    d = ImageDraw.Draw(canvas)
    for i, (p, c) in enumerate(zip(paths, captions)):
        im = Image.open(p).convert("RGB").resize((tile, tile))
        x, y = (i % cols) * tile, (i // cols) * (tile + 18)
        canvas.paste(im, (x, y + 18))
        d.text((x + 4, y + 3), c[:40], fill="red")
        d.rectangle([x, y + 18, x + tile - 1, y + 18 + tile - 1], outline="grey")
    out.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, default=ROOT.parent / "Dataset")
    ap.add_argument("--out", type=Path, default=ROOT / "reports" / "audit" / "figures")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    rng = random.Random(args.seed)
    lab = pd.read_csv(args.data_dir / "Train_Label.csv", dtype=str, keep_default_na=False)
    idx = rng.sample(range(len(lab)), 24)
    sheet([args.data_dir / "Train_Set" / lab.Images[i] for i in idx],
          [f"{lab.Images[i]}: {lab.Text[i]}" for i in idx], args.out / "train_samples.png")
    test_files = sorted((args.data_dir / "Test_Set_500").glob("*.jpg"))
    pick = rng.sample(test_files, 12)
    sheet(pick, [p.name for p in pick], args.out / "test_samples_unlabelled.png")
    nd = pd.read_csv(ROOT / "reports" / "audit" / "near_duplicates.csv").sort_values("hamming")
    paths, caps = [], []
    m = dict(zip(lab.Images, lab.Text))
    for _, r in nd.head(12).iterrows():
        for f in (r.a, r.b):
            paths.append(args.data_dir / "Train_Set" / f)
            caps.append(f"{f}:{m.get(f, '')} h={r.hamming}")
    sheet(paths, caps, args.out / "near_duplicates.png", cols=6)


if __name__ == "__main__":
    main()
