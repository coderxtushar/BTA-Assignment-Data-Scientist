"""Train the CRNN+CTC baseline on the train portion (or all training data).

    python experiments/train_crnn.py --out models/crnn --epochs 80
    python experiments/train_crnn.py --out models/crnn_full --use-all   # final model, no val
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import load_config, resolve_device  # noqa: E402
from src.crnn import CRNN, Charset, H, W  # noqa: E402
from src.data import load_train_labels  # noqa: E402
from src.lexicon import normalize_name  # noqa: E402


def seed_all(s: int):
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    torch.cuda.manual_seed_all(s)


def load_gray(path: Path) -> np.ndarray:
    a = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
    return cv2.resize(a, (W * 2, H * 2), interpolation=cv2.INTER_AREA)  # 128x512 cache


def augment(a: np.ndarray, rng: random.Random) -> np.ndarray:
    h, w = a.shape
    # stroke width: erode (thicker ink on white bg) / dilate (thinner)
    r = rng.random()
    if r < 0.25:
        a = cv2.erode(a, np.ones((2, 2), np.uint8))
    elif r < 0.45:
        a = cv2.dilate(a, np.ones((2, 2), np.uint8))
    # affine: rotation, shear, scale, translation
    ang = rng.uniform(-4, 4)
    sc = rng.uniform(0.85, 1.08)
    sh = rng.uniform(-0.3, 0.3)
    M = cv2.getRotationMatrix2D((w / 2, h / 2), ang, sc)
    M[0, 1] += sh
    M[0, 2] += rng.uniform(-0.06, 0.06) * w - sh * h / 2
    M[1, 2] += rng.uniform(-0.08, 0.08) * h
    a = cv2.warpAffine(a, M, (w, h), borderValue=255, flags=cv2.INTER_LINEAR)
    if rng.random() < 0.3:
        a = cv2.GaussianBlur(a, (3, 3), rng.uniform(0.3, 1.0))
    if rng.random() < 0.3:  # contrast/brightness jitter
        a = np.clip(a.astype(np.float32) * rng.uniform(0.8, 1.1) + rng.uniform(-15, 25), 0, 255).astype(np.uint8)
    return a


class WordDataset(Dataset):
    def __init__(self, arrays, texts, charset, train: bool, seed: int = 0):
        self.arrays, self.texts, self.cs, self.train = arrays, texts, charset, train
        self.rng = random.Random(seed)

    def __len__(self):
        return len(self.arrays)

    def __getitem__(self, i):
        a = self.arrays[i]
        if self.train:
            a = augment(a, self.rng)
        a = cv2.resize(a, (W, H), interpolation=cv2.INTER_AREA)
        x = 1.0 - torch.from_numpy(a.astype(np.float32) / 255.0)[None]
        return x, torch.tensor(self.cs.encode(self.texts[i]), dtype=torch.long)


def collate(batch):
    xs, ys = zip(*batch)
    return torch.stack(xs), torch.cat(ys), torch.tensor([len(y) for y in ys])


def greedy(logits) -> list[list[int]]:
    best = logits.argmax(-1).cpu().numpy()
    out = []
    for row in best:
        seq, prev = [], 0
        for c in row:
            if c != prev and c != 0:
                seq.append(int(c))
            prev = c
        out.append(seq)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=ROOT / "models" / "crnn")
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--use-all", action="store_true", help="train on train+val (final model)")
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()
    seed_all(args.seed)
    cfg = load_config()
    P = cfg["paths"]
    lab = load_train_labels(P["train_labels"]).merge(pd.read_csv(P["splits"])[["filename", "split"]], on="filename")
    tr = lab if args.use_all else lab[lab.split == "train"]
    va = lab[lab.split == "val"]
    chars = "".join(sorted({c for t in lab.text for c in t.casefold()}))
    cs = Charset(chars)
    t0 = time.time()
    tr_arr = [load_gray(P["train_images"] / f) for f in tr.filename]
    va_arr = [load_gray(P["train_images"] / f) for f in va.filename]
    print(f"loaded {len(tr_arr)} train / {len(va_arr)} val in {time.time() - t0:.1f}s; charset={len(cs)}")

    dl = DataLoader(WordDataset(tr_arr, tr.text.tolist(), cs, True, args.seed), batch_size=args.bs,
                    shuffle=True, collate_fn=collate, num_workers=0, drop_last=True,
                    generator=torch.Generator().manual_seed(args.seed))
    vdl = DataLoader(WordDataset(va_arr, va.text.tolist(), cs, False), batch_size=64, collate_fn=collate)
    dev = resolve_device(args.device)
    model = CRNN(len(cs)).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=args.epochs * len(dl), pct_start=0.1)
    args.out.mkdir(parents=True, exist_ok=True)
    log, best = [], -1.0
    for ep in range(args.epochs):
        model.train()
        tl, t1 = 0.0, time.time()
        for x, y, yl in dl:
            x = x.to(dev)
            lp = F.log_softmax(model(x), -1).transpose(0, 1)  # T,B,C
            il = torch.full((x.size(0),), lp.size(0), dtype=torch.long)
            loss = F.ctc_loss(lp.float().cpu() if dev.type == "cpu" else lp.float(), y.to(dev), il.to(dev), yl.to(dev),
                              blank=0, zero_infinity=True)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            sched.step()
            tl += loss.item()
        model.eval()
        preds = []
        with torch.no_grad():
            for x, _, _ in vdl:
                preds += [cs.decode(s) for s in greedy(model(x.to(dev)))]
        acc = float(np.mean([normalize_name(p) == normalize_name(g) for p, g in zip(preds, va.text)])) if len(va) else float("nan")
        rec = {"epoch": ep + 1, "loss": tl / len(dl), "val_exact_greedy": acc, "sec": round(time.time() - t1, 1)}
        log.append(rec)
        print(json.dumps(rec), flush=True)
        # checkpoint policy: last epoch is kept (no val-based early stopping when --use-all)
        if not args.use_all and acc > best:
            best = acc
            torch.save(model.state_dict(), args.out / "crnn_best.pt")
    torch.save(model.state_dict(), args.out / "crnn.pt")
    meta = {"charset": chars, "hidden": 256, "H": H, "W": W, "epochs": args.epochs, "seed": args.seed,
            "lr": args.lr, "bs": args.bs, "use_all": args.use_all, "n_train": len(tr),
            "best_val_exact_greedy": best, "final_val_exact_greedy": log[-1]["val_exact_greedy"],
            "torch": torch.__version__, "device": str(dev)}
    (args.out / "crnn_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    pd.DataFrame(log).to_csv(args.out / "train_log.csv", index=False)


if __name__ == "__main__":
    main()
