"""Micro-benchmark TrOCR training-step throughput / memory on synthetic tensors.

Isolates GPU cost from data loading, to choose a configuration that fits a
4 GB WDDM GPU without spilling to system RAM.

    python experiments/bench_train_step.py --init models/trocr-small
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.model import configure_trocr_special_tokens  # noqa: E402


def run(init, bs, freeze_encoder, grad_ckpt, steps=8, fp16=True, unfreeze_last=0):
    from transformers import TrOCRProcessor, VisionEncoderDecoderModel

    proc = TrOCRProcessor.from_pretrained(str(init), local_files_only=True)
    model = VisionEncoderDecoderModel.from_pretrained(str(init), local_files_only=True)
    configure_trocr_special_tokens(model, proc.tokenizer)
    if freeze_encoder:
        for p in model.encoder.parameters():
            p.requires_grad_(False)
        if unfreeze_last:
            for layer in model.encoder.encoder.layer[-unfreeze_last:]:
                for p in layer.parameters():
                    p.requires_grad_(True)
            for p in model.encoder.layernorm.parameters():
                p.requires_grad_(True)
    if grad_ckpt:
        model.encoder.gradient_checkpointing_enable()
        model.decoder.gradient_checkpointing_enable()
    model.cuda().train()
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-5)
    scaler = torch.amp.GradScaler("cuda", enabled=fp16)
    px = torch.randn(bs, 3, 384, 384, device="cuda")
    lab = torch.randint(5, 1000, (bs, 8), device="cuda")
    torch.cuda.reset_peak_memory_stats()
    times = []
    for _ in range(steps):
        torch.cuda.synchronize()
        t = time.perf_counter()
        with torch.autocast("cuda", dtype=torch.float16, enabled=fp16):
            loss = model(pixel_values=px, labels=lab).loss
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        opt.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        times.append(time.perf_counter() - t)
    res = {"bs": bs, "freeze_encoder": freeze_encoder, "grad_ckpt": grad_ckpt, "fp16": fp16,
           "unfreeze_last": unfreeze_last,
           "s_per_step": round(sum(times[2:]) / len(times[2:]), 3),
           "s_per_image": round(sum(times[2:]) / len(times[2:]) / bs, 4),
           "peak_mem_mb": round(torch.cuda.max_memory_allocated() / 2**20),
           "reserved_mb": round(torch.cuda.memory_reserved() / 2**20)}
    del model, opt
    torch.cuda.empty_cache()
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--init", default=str(ROOT / "models" / "trocr-small"))
    a = ap.parse_args()
    from transformers.utils import logging as hf_logging

    hf_logging.set_verbosity_error()
    import os

    cfgs = os.environ.get("BENCH_SET", "base")
    if cfgs == "base":
        grid = [dict(bs=8, freeze_encoder=False, grad_ckpt=False), dict(bs=4, freeze_encoder=False, grad_ckpt=False),
                dict(bs=8, freeze_encoder=True, grad_ckpt=False), dict(bs=8, freeze_encoder=False, grad_ckpt=True)]
    else:
        grid = [dict(bs=8, freeze_encoder=True, grad_ckpt=False, fp16=False),
                dict(bs=8, freeze_encoder=False, grad_ckpt=False, fp16=False),
                dict(bs=8, freeze_encoder=True, grad_ckpt=False, unfreeze_last=3),
                dict(bs=8, freeze_encoder=True, grad_ckpt=False, unfreeze_last=3, fp16=False)]
    for cfg in grid:
        print(json.dumps(run(a.init, **cfg)), flush=True)


if __name__ == "__main__":
    main()
