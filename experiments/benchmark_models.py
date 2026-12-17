"""Run one OCR model on the validation split and store raw outputs.

Stores, per image: ground truth (validation labels only), best raw hypothesis,
beam list, model-scored lexicon candidates (train-split lexicon), timings.
Decoding policies are evaluated afterwards from these stored records
(evaluation/evaluate.py), so the model is run exactly once per configuration.

Example:
    python experiments/benchmark_models.py --model trocr --checkpoint models/trocr-base \
        --tag trocr-base_zs_gray --variant gray
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from pathlib import Path

import pandas as pd
import torch
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from evaluation.metrics import evaluate_predictions  # noqa: E402
from src.config import load_config, resolve_device  # noqa: E402
from src.data import load_train_labels  # noqa: E402
from src.decoding import generate_candidates, surface_forms  # noqa: E402
from src.lexicon import Lexicon, normalize_name  # noqa: E402
from src.model import Timer, gpu_mem_peak_mb, reset_gpu_peak  # noqa: E402
from src.preprocessing import apply_variant, load_image  # noqa: E402


def build_model(kind: str, checkpoint: str, device, fp16: bool, beams: int):
    if kind == "trocr":
        from src.model import TrOCRModel

        return TrOCRModel(checkpoint, device=device, fp16=fp16, num_beams=beams)
    if kind == "crnn":
        from src.crnn import CRNNModel

        return CRNNModel(checkpoint, device=device, num_beams=beams)
    if kind == "florence2":
        from src.vlm import Florence2Model

        return Florence2Model(checkpoint, device=device)
    if kind == "qwen2vl":
        from src.vlm import Qwen2VLModel

        return Qwen2VLModel(checkpoint, device=device)
    raise ValueError(kind)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=["trocr", "crnn", "florence2", "qwen2vl"])
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--variant", default="gray")
    ap.add_argument("--beams", type=int, default=5)
    ap.add_argument("--fp16", action="store_true")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--limit", type=int, default=0, help="first N val images (0 = all)")
    ap.add_argument("--split", default="val")
    ap.add_argument("--no-candidates", action="store_true")
    ap.add_argument("--k", type=int, default=5)
    args = ap.parse_args()

    torch.manual_seed(0)
    cfg = load_config()
    P = cfg["paths"]
    labels = load_train_labels(P["train_labels"])
    split = pd.read_csv(P["splits"])
    df = labels.merge(split[["filename", "split"]], on="filename")
    df = df[df.split == args.split].sort_values("id").reset_index(drop=True)
    if args.limit:
        df = df.head(args.limit)

    eval_lex = Lexicon.from_file(P["lexicon"])                      # all training names
    dec_lex = Lexicon.from_file(ROOT / "data" / "lexicon_trainsplit.txt")  # train portion only

    device = resolve_device(args.device)
    reset_gpu_peak()
    t_load = time.perf_counter()
    model = build_model(args.model, args.checkpoint, device, args.fp16, args.beams)
    t_load = time.perf_counter() - t_load
    can_score = hasattr(model, "score_candidates") and not args.no_candidates

    out_dir = P["runs"] / args.tag
    out_dir.mkdir(parents=True, exist_ok=True)
    recs = []
    t_ocr = t_score = 0.0
    for _, r in tqdm(df.iterrows(), total=len(df), desc=args.tag):
        img = load_image(P["train_images"] / r.filename)
        if img is None:
            recs.append({"filename": r.filename, "gt": r.text, "raw": "", "confidence": float("nan"),
                         "beams": "[]", "cands": "[]", "error": "unreadable"})
            continue
        img = apply_variant(img, args.variant)
        with Timer() as tm:
            res = model.recognize([img])[0]
        t_ocr += tm.dt
        cands = []
        if can_score:
            with Timer() as ts:
                names = generate_candidates([b[0] for b in res.beams], dec_lex, k=args.k)
                forms, owner = [], []
                for n in names:
                    for s in surface_forms(n, dec_lex):
                        forms.append(s)
                        owner.append(n)
                scored = model.score_candidates(img, forms) if forms else []
                best: dict[str, float] = {}
                for o, sc in zip(owner, scored):
                    best[o] = max(best.get(o, -1e9), sc["mean_logprob"])
                cands = sorted(best.items(), key=lambda kv: -kv[1])
            t_score += ts.dt
        near = dec_lex.nearest(res.text, 2) if res.text else []
        recs.append({
            "filename": r.filename,
            "gt": r.text,
            "raw": res.text,
            "confidence": res.confidence,
            "beams": json.dumps(res.beams),
            "cands": json.dumps(cands),
            "raw_in_lexicon": normalize_name(res.text) in dec_lex.canonical,
            "nearest_norm": near[0][0] if near else "",
            "nearest_dist": near[0][1] if near else -1,
            "nearest2_dist": near[1][1] if len(near) > 1 else -1,
            "error": "",
        })
    pred = pd.DataFrame(recs)
    pred.to_csv(out_dir / "predictions.csv", index=False, encoding="utf-8")

    m = evaluate_predictions(pred["raw"].fillna("").tolist(), pred["gt"].tolist(), eval_lex,
                             conf=pred["confidence"].tolist())
    meta = {
        "tag": args.tag, "model": args.model, "checkpoint": str(args.checkpoint),
        "variant": args.variant, "beams": args.beams, "fp16": args.fp16, "split": args.split,
        "n": len(pred), "device": str(device),
        "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "params_m": round(model.n_params() / 1e6, 1) if hasattr(model, "n_params") else None,
        "load_s": round(t_load, 2),
        "ocr_total_s": round(t_ocr, 2), "ocr_ms_per_image": round(1000 * t_ocr / max(1, len(pred)), 1),
        "cand_score_total_s": round(t_score, 2),
        "peak_gpu_mem_mb": round(gpu_mem_peak_mb(), 1),
        "torch": torch.__version__, "python": platform.python_version(), "platform": platform.platform(),
        "raw_metrics_strict": m,
        "raw_metrics_loose": evaluate_predictions(pred["raw"].fillna("").tolist(), pred["gt"].tolist(),
                                                  eval_lex, mode="loose"),
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2, default=str), encoding="utf-8")
    short = {k: (round(v, 4) if isinstance(v, float) else v) for k, v in m.items()
             if k in ("n", "exact_match", "cer", "wer", "invalid_rate", "dangerous_rate", "ece")}
    print(json.dumps({"tag": args.tag, **short, "ms/img": meta["ocr_ms_per_image"],
                      "peak_mb": meta["peak_gpu_mem_mb"]}))


if __name__ == "__main__":
    main()
