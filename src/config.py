"""Configuration loading with repo-relative path resolution."""

from __future__ import annotations

import os
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


def load_config(path: str | Path | None = None) -> dict:
    path = Path(path) if path else ROOT / "configs" / "config.yaml"
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    p = cfg.setdefault("paths", {})
    data_dir = Path(os.environ.get("MEDSCRIPT_DATA_DIR", p.get("data_dir", "../Dataset")))
    if not data_dir.is_absolute():
        data_dir = (ROOT / data_dir).resolve()
    p["data_dir"] = data_dir
    for key in ("train_images", "train_labels", "test_images"):
        if key in p:
            v = Path(p[key])
            p[key] = v if v.is_absolute() else data_dir / v
    model_dir = Path(os.environ.get("MEDSCRIPT_MODEL_DIR", p.get("model_dir", "models")))
    p["model_dir"] = model_dir if model_dir.is_absolute() else ROOT / model_dir
    for key in ("lexicon", "splits", "runs"):
        if key in p:
            v = Path(p[key])
            p[key] = v if v.is_absolute() else ROOT / v
    inf = cfg.get("inference", {})
    if "checkpoint" in inf:
        v = Path(inf["checkpoint"])
        inf["checkpoint"] = v if v.is_absolute() else ROOT / v
    return cfg


def resolve_device(pref: str = "auto"):
    import torch

    if pref == "cpu":
        return torch.device("cpu")
    if pref == "cuda" or (pref == "auto" and torch.cuda.is_available()):
        if torch.cuda.is_available():
            return torch.device("cuda")
    return torch.device("cpu")


def free_vram_gb() -> float:
    import torch

    if not torch.cuda.is_available():
        return 0.0
    free, _total = torch.cuda.mem_get_info()
    return free / 2**30
