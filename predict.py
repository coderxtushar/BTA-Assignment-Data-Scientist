"""MedScript-Eval prediction CLI.

    python predict.py --images <DIR> --lexicon <FILE> --out preds.csv

Writes a UTF-8 CSV with exactly two columns: filename,prediction
  * one row per image file in <DIR> (non-recursive; .jpg .jpeg .png .bmp .tif .tiff .webp)
  * an EMPTY prediction means the system abstained (insufficient confidence) or the
    image could not be read
Weights: loaded from the local checkpoint directory (configs/config.yaml ->
inference.checkpoint). Only if that directory has no model AND a weights repository is
configured (inference.weights_repo) is the checkpoint downloaded once, with a log
message; `--offline` forbids even that. After the weights are present, all model
loading is local-only (HF_HUB_OFFLINE / TRANSFORMERS_OFFLINE are set before loading).
"""

from __future__ import annotations

import argparse
import csv
import logging
import os
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description="Predict handwritten medicine names.")
    ap.add_argument("--images", required=True, type=Path, help="directory of image crops")
    ap.add_argument("--lexicon", required=True, type=Path, help="medicine names (.txt one per line, or .csv)")
    ap.add_argument("--out", required=True, type=Path, help="output CSV path")
    ap.add_argument("--checkpoint", type=Path, default=None, help="model directory (default: config)")
    ap.add_argument("--config", type=Path, default=ROOT / "configs" / "config.yaml")
    ap.add_argument("--device", default=None, help="auto | cpu | cuda (default: config)")
    ap.add_argument("--operating-point", default=None,
                    choices=["safety_weighted", "safety_weighted_threshold", "raw", "reward_v2"],
                    help="decoding operating point stored with the checkpoint (default: safety_weighted)")
    ap.add_argument("--no-abstain", action="store_true", help="always output a name (disables abstention)")
    ap.add_argument("--debug-out", type=Path, default=None,
                    help="optional extra CSV with raw OCR text, source and P(correct)")
    ap.add_argument("--offline", action="store_true",
                    help="never download weights, even if the local checkpoint is missing")
    return ap.parse_args(argv)


def has_model(ckpt: Path) -> bool:
    return (ckpt / "config.json").exists() or (ckpt / "crnn_meta.json").exists()


def _direct_url(url: str) -> str:
    """Google Drive share links -> direct download URL; other URLs unchanged."""
    import re

    m = re.search(r"drive\.google\.com/(?:file/d/|open\?id=|uc\?id=)([\w-]+)", url)
    if m:
        return f"https://drive.usercontent.google.com/download?id={m.group(1)}&export=download&confirm=t"
    return url


def _download_zip(url: str, ckpt: Path, log) -> None:
    import shutil
    import tempfile
    import urllib.request
    import zipfile

    with tempfile.TemporaryDirectory() as tmp:
        z = Path(tmp) / "weights.zip"
        urllib.request.urlretrieve(_direct_url(url), z)
        if not zipfile.is_zipfile(z):
            raise ValueError("downloaded file is not a zip (check the link is shared as 'Anyone with the link')")
        with zipfile.ZipFile(z) as zf:
            zf.extractall(Path(tmp) / "x")
        root = Path(tmp) / "x"
        found = [p.parent for p in [*root.rglob("config.json"), *root.rglob("crnn_meta.json")]]
        if not found:
            raise ValueError("zip contains no model (config.json / crnn_meta.json)")
        ckpt.mkdir(parents=True, exist_ok=True)
        for f in found[0].iterdir():
            shutil.copy2(f, ckpt / f.name)


def ensure_weights(ckpt: Path, inf: dict, offline: bool, log) -> bool:
    """Make sure the checkpoint exists locally; download it once if a source is configured.

    Sources (configs/config.yaml -> inference): weights_url (a zip, e.g. a Drive share link or a
    GitHub release asset) or weights_repo (a Hugging Face model repo).
    """
    if has_model(ckpt):
        return True
    url, repo = inf.get("weights_url"), inf.get("weights_repo")
    if offline or not (url or repo):
        log.error("no model at %s. Download the released checkpoint into that folder "
                  "(README 'Model weights')%s.", ckpt,
                  "" if (url or repo) else ", or set inference.weights_url / weights_repo in configs/config.yaml")
        return False
    src = url or repo
    log.warning("model not found at %s -> downloading released weights from %s (one-time)", ckpt, src)
    try:
        if url:
            _download_zip(url, ckpt, log)
        else:
            from huggingface_hub import snapshot_download

            snapshot_download(repo_id=repo, revision=inf.get("weights_revision"), local_dir=str(ckpt),
                              allow_patterns=["*.json", "*.safetensors", "*.model", "*.txt"])
    except Exception as e:
        log.error("download failed (%s: %s). Download the checkpoint manually into %s.", type(e).__name__, e, ckpt)
        return False
    return has_model(ckpt)


def main(argv=None) -> int:
    args = parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s", stream=sys.stderr)
    log = logging.getLogger("medscript")

    import numpy as np
    import torch

    from src.config import load_config, resolve_device
    from src.inference import Predictor, list_input_images
    from src.lexicon import Lexicon

    random.seed(0)
    np.random.seed(0)
    torch.manual_seed(0)
    torch.use_deterministic_algorithms(False)  # beam search is deterministic in eval mode

    if not args.images.is_dir():
        log.error("--images is not a directory: %s", args.images)
        return 2
    if not args.lexicon.is_file():
        log.error("--lexicon file not found: %s", args.lexicon)
        return 2
    cfg = load_config(args.config)
    inf = cfg.get("inference", {})
    ckpt = Path(args.checkpoint or inf.get("checkpoint"))
    if not ensure_weights(ckpt, inf, args.offline, log):
        return 3
    # from here on nothing may touch the network
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    device = resolve_device(args.device or inf.get("device", "auto"))
    lexicon = Lexicon.from_file(args.lexicon)
    log.info("lexicon: %d names from %s", len(lexicon), args.lexicon)
    images, skipped = list_input_images(args.images)
    for s in skipped:
        log.warning("skipping non-image file: %s", s.name)
    log.info("images: %d | device: %s | checkpoint: %s", len(images), device, ckpt)

    predictor = Predictor(Path(ckpt), lexicon, device, num_beams=int(inf.get("num_beams", 5)),
                          allow_abstain=not args.no_abstain, operating_point=args.operating_point)
    log.info("decoding operating point: %s | abstention %s", predictor.operating_point,
             "on" if not args.no_abstain else "off")
    rows = []
    t0 = time.perf_counter()
    for i, p in enumerate(images, 1):
        try:
            rows.append(predictor.predict_path(p))
        except Exception as e:  # never drop a row
            log.warning("failed on %s (%s: %s) -> empty prediction", p.name, type(e).__name__, e)
            from src.inference import PredictionRow

            rows.append(PredictionRow(p.name, "", 0.0, "error", ""))
        if i % 50 == 0 or i == len(images):
            log.info("%d/%d images (%.2fs/img)", i, len(images), (time.perf_counter() - t0) / i)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["filename", "prediction"])
        for r in rows:
            w.writerow([r.filename, r.prediction])
    if args.debug_out:
        with open(args.debug_out, "w", encoding="utf-8", newline="") as f:
            w = csv.writer(f, lineterminator="\n")
            w.writerow(["filename", "prediction", "raw_ocr", "source", "p_correct"])
            for r in rows:
                w.writerow([r.filename, r.prediction, r.raw, r.source, f"{r.p_correct:.4f}"])

    n_abs = sum(1 for r in rows if not r.prediction)
    assert len(rows) == len(images) and len({r.filename for r in rows}) == len(rows)
    log.info("wrote %s: %d rows, %d empty (abstain/unreadable)", args.out, len(rows), n_abs)
    return 0


if __name__ == "__main__":
    sys.exit(main())
