"""Fine-tune a TrOCR checkpoint on the supplied handwritten medicine crops.

Fits a GTX 1650 (4 GB) for trocr-small with fp16 autocast, batch 8.
trocr-base needs ~6+ GB for full fine-tuning -> use notebooks/kaggle_trocr_base.ipynb.

    python experiments/train_trocr.py --init models/trocr-small --out models/trocr-small-ft --epochs 15
    python experiments/train_trocr.py ... --use-all     # final model on train+val, fixed epochs

No early stopping: the LAST epoch is saved, so validation numbers are not
optimistically selected. The per-epoch validation curve is logged for reference.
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
from PIL import Image
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from experiments.train_crnn import augment  # noqa: E402  (same augmentation family)
from src.config import load_config, resolve_device  # noqa: E402
from src.data import load_train_labels  # noqa: E402
from src.lexicon import normalize_name  # noqa: E402
from src.model import configure_trocr_special_tokens, trocr_label_ids  # noqa: E402


def seed_all(s):
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    torch.cuda.manual_seed_all(s)


class TrOCRDataset(Dataset):
    def __init__(self, files, texts, processor, tok, train: bool, seed=0, size=384):
        self.files, self.texts, self.proc, self.tok, self.train = files, texts, processor, tok, train
        self.rng = random.Random(seed)
        self.size = size

    def __len__(self):
        return len(self.files)

    def __getitem__(self, i):
        a = cv2.imdecode(np.fromfile(str(self.files[i]), dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
        a = cv2.resize(a, (self.size, self.size), interpolation=cv2.INTER_AREA)
        if self.train:
            a = augment(a, self.rng)
        img = Image.fromarray(a).convert("RGB")
        px = self.proc(images=img, return_tensors="pt").pixel_values[0]
        return px, self.texts[i]


def make_collate(tok):
    def collate(batch):
        px, texts = zip(*batch)
        ids = trocr_label_ids(tok, list(texts))
        L = max(len(x) for x in ids)
        lab = torch.tensor([x + [-100] * (L - len(x)) for x in ids])
        return torch.stack(px), lab, list(texts)
    return collate


@torch.no_grad()
def evaluate(model, dl, tok, dev, fp16, limit_batches=None):
    model.eval()
    preds, gts = [], []
    for b, (px, _, texts) in enumerate(dl):
        if limit_batches and b >= limit_batches:
            break
        px = px.to(dev)
        with torch.autocast("cuda", dtype=torch.float16, enabled=fp16):
            out = model.generate(px, num_beams=1, max_new_tokens=24)
        preds += [t.strip() for t in tok.batch_decode(out, skip_special_tokens=True)]
        gts += texts
    return float(np.mean([normalize_name(p) == normalize_name(g) for p, g in zip(preds, gts)]))


def main():
    from transformers import TrOCRProcessor, VisionEncoderDecoderModel, get_linear_schedule_with_warmup
    from transformers.utils import logging as hf_logging

    hf_logging.set_verbosity_error()
    ap = argparse.ArgumentParser()
    ap.add_argument("--init", type=Path, default=ROOT / "models" / "trocr-small")
    ap.add_argument("--out", type=Path, default=ROOT / "models" / "trocr-small-ft")
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--use-all", action="store_true")
    ap.add_argument("--eval-every", type=int, default=3)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--fp16", action="store_true",
                    help="fp16 autocast. OFF by default: measured 3.4x SLOWER than fp32 on a GTX 1650 "
                         "(experiments/bench_train_step.py); enable on GPUs with fast fp16 (T4, P100, Ampere)")
    ap.add_argument("--log-every", type=int, default=50, help="print progress every N batches (0 = off)")
    args = ap.parse_args()
    seed_all(args.seed)
    cfg = load_config()
    P = cfg["paths"]
    lab = load_train_labels(P["train_labels"]).merge(pd.read_csv(P["splits"])[["filename", "split"]], on="filename")
    tr = lab if args.use_all else lab[lab.split == "train"]
    va = lab[lab.split == "val"]

    dev = resolve_device(args.device)
    fp16 = dev.type == "cuda" and args.fp16
    proc = TrOCRProcessor.from_pretrained(str(args.init), local_files_only=True)
    model = VisionEncoderDecoderModel.from_pretrained(str(args.init), local_files_only=True)
    tok = proc.tokenizer
    configure_trocr_special_tokens(model, tok)
    model.to(dev)

    files = lambda d: [P["train_images"] / f for f in d.filename]  # noqa: E731
    dl = DataLoader(TrOCRDataset(files(tr), tr.text.tolist(), proc, tok, True, args.seed), batch_size=args.bs,
                    shuffle=True, collate_fn=make_collate(tok), num_workers=0, drop_last=True,
                    generator=torch.Generator().manual_seed(args.seed))
    vdl = DataLoader(TrOCRDataset(files(va), va.text.tolist(), proc, tok, False), batch_size=16,
                     collate_fn=make_collate(tok), num_workers=0)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    steps = args.epochs * len(dl) // args.grad_accum
    sched = get_linear_schedule_with_warmup(opt, int(0.06 * steps), steps)
    scaler = torch.amp.GradScaler("cuda", enabled=fp16)
    args.out.mkdir(parents=True, exist_ok=True)
    log = []
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    for ep in range(args.epochs):
        model.train()
        t1, tl, n = time.time(), 0.0, 0
        for i, (px, labels, _) in enumerate(dl):
            with torch.autocast("cuda", dtype=torch.float16, enabled=fp16):
                loss = model(pixel_values=px.to(dev), labels=labels.to(dev)).loss / args.grad_accum
            scaler.scale(loss).backward()
            if (i + 1) % args.grad_accum == 0:
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()
                opt.zero_grad(set_to_none=True)
                sched.step()
            tl += loss.item() * args.grad_accum
            n += 1
            if args.log_every and n % args.log_every == 0:
                print(json.dumps({"epoch": ep + 1, "step": n, "of": len(dl), "loss": round(tl / n, 4),
                                  "sec": round(time.time() - t1, 1)}), flush=True)
        rec = {"epoch": ep + 1, "loss": round(tl / n, 4), "sec": round(time.time() - t1, 1)}
        if not args.use_all and len(va) and ((ep + 1) % args.eval_every == 0 or ep + 1 == args.epochs):
            rec["val_exact_greedy"] = round(evaluate(model, vdl, tok, dev, fp16), 4)
        if torch.cuda.is_available():
            rec["peak_mem_mb"] = round(torch.cuda.max_memory_allocated() / 2**20)
        log.append(rec)
        print(json.dumps(rec), flush=True)
    model.save_pretrained(args.out, safe_serialization=True)
    proc.save_pretrained(args.out)
    meta = {"init": str(args.init), "epochs": args.epochs, "bs": args.bs, "grad_accum": args.grad_accum,
            "lr": args.lr, "seed": args.seed, "fp16": fp16, "use_all": args.use_all, "n_train": len(tr),
            "torch": torch.__version__, "device": str(dev),
            "gpu": torch.cuda.get_device_name(0) if dev.type == "cuda" else "cpu", "log": log}
    (args.out / "train_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
