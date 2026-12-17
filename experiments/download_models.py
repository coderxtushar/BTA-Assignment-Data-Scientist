"""Download open-weight checkpoints into the local model directory.

Checks free disk space before each download. Only public, ungated checkpoints.

    python experiments/download_models.py trocr-small trocr-base
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import load_config  # noqa: E402

REGISTRY = {
    # name: (repo_id, allow_patterns, approx_GB, license)
    "trocr-small": ("microsoft/trocr-small-handwritten", ["*.json", "*.bin", "*.model", "*.txt"], 0.25, "MIT (microsoft/unilm)"),
    "trocr-base": ("microsoft/trocr-base-handwritten", ["*.json", "*.safetensors", "*.txt", "*.model"], 1.3, "MIT"),
    "trocr-large": ("microsoft/trocr-large-handwritten", ["*.json", "*.bin", "*.txt", "*.model"], 2.2, "MIT (microsoft/unilm)"),
    "florence2-base": ("microsoft/Florence-2-base", ["*.json", "*.safetensors", "*.py", "*.txt"], 0.5, "MIT"),
    "qwen2vl-2b": ("Qwen/Qwen2-VL-2B-Instruct", ["*.json", "*.safetensors", "*.txt", "merges.txt"], 4.3, "Apache-2.0"),
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("names", nargs="+", choices=list(REGISTRY))
    ap.add_argument("--min-free-gb", type=float, default=5.0)
    args = ap.parse_args()
    from huggingface_hub import snapshot_download

    model_dir = load_config()["paths"]["model_dir"]
    model_dir.mkdir(parents=True, exist_ok=True)
    for name in args.names:
        repo, patterns, gb, lic = REGISTRY[name]
        free = shutil.disk_usage(model_dir).free / 2**30
        print(f"[{name}] {repo} ({lic}) ~{gb} GB; free disk {free:.1f} GB")
        if free - gb < args.min_free_gb:
            print(f"  SKIP: would leave < {args.min_free_gb} GB free")
            continue
        path = snapshot_download(repo, local_dir=model_dir / name, allow_patterns=patterns)
        print(f"  -> {path}")


if __name__ == "__main__":
    main()
