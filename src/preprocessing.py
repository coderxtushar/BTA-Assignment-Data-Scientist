"""Image loading and preprocessing variants.

The supplied crops are 512x512 RGB with dark ink on a near-white background;
words were stretched to fill the square. Variants are deliberately mild and are
compared on validation (reports/preprocessing_ablation.md) before use.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter, ImageOps

VARIANTS = ("none", "gray", "autocontrast", "inkcrop", "binarize", "denoise")


def load_image(path: str | Path) -> Image.Image | None:
    """Load an image as RGB; return None if unreadable (caller decides fallback)."""
    try:
        with Image.open(path) as im:
            im.load()
            return im.convert("RGB")
    except Exception:
        return None


def ink_bbox(gray: np.ndarray, thresh: int = 160, min_frac: float = 0.002):
    """Bounding box of ink, ignoring rows/cols with almost no ink (stray marks)."""
    ink = gray < thresh
    if not ink.any():
        return None
    h, w = ink.shape
    rows = ink.sum(1) > max(1, min_frac * w)
    cols = ink.sum(0) > max(1, min_frac * h)
    if not rows.any() or not cols.any():
        return None
    y0, y1 = np.where(rows)[0][[0, -1]]
    x0, x1 = np.where(cols)[0][[0, -1]]
    return int(x0), int(y0), int(x1) + 1, int(y1) + 1


def apply_variant(img: Image.Image, variant: str = "gray") -> Image.Image:
    """Return an RGB image transformed by the named variant."""
    if variant == "none":
        return img.convert("RGB")
    g = img.convert("L")
    if variant == "gray":
        return g.convert("RGB")
    if variant == "autocontrast":
        return ImageOps.autocontrast(g, cutoff=1).convert("RGB")
    if variant == "denoise":
        return g.filter(ImageFilter.MedianFilter(3)).convert("RGB")
    if variant == "binarize":
        import cv2

        a = np.asarray(g)
        b = cv2.adaptiveThreshold(a, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 31, 10)
        return Image.fromarray(b).convert("RGB")
    if variant == "inkcrop":
        a = np.asarray(g)
        box = ink_bbox(a)
        if box is None:
            return g.convert("RGB")
        x0, y0, x1, y1 = box
        m = 12
        x0, y0 = max(0, x0 - m), max(0, y0 - m)
        x1, y1 = min(a.shape[1], x1 + m), min(a.shape[0], y1 + m)
        return g.crop((x0, y0, x1, y1)).convert("RGB")
    raise ValueError(f"unknown preprocessing variant: {variant}")


def to_line_tensor(img: Image.Image, height: int = 64, width: int = 256) -> np.ndarray:
    """Grayscale float32 array in [0,1], ink=1, resized to (height,width) for CRNN.

    Resizing the square crop to a 1:4 box approximately undoes the vertical
    stretch applied when the dataset was created.
    """
    g = img.convert("L").resize((width, height), Image.BILINEAR)
    a = np.asarray(g, dtype=np.float32) / 255.0
    return 1.0 - a
