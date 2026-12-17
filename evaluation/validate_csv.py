"""Validate a predictions CSV against an image directory.

    python evaluation/validate_csv.py --csv submission/preds.csv --images ../Dataset/Test_Set_500

Checks: UTF-8 decodable, header exactly `filename,prediction`, exactly two fields
per row, one row per image file, no duplicates, no unknown filenames.
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.inference import list_input_images  # noqa: E402


def validate(csv_path: Path, images_dir: Path) -> list[str]:
    errors: list[str] = []
    raw = Path(csv_path).read_bytes()
    if raw.startswith(b"\xef\xbb\xbf"):
        errors.append("file starts with a UTF-8 BOM")
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as e:
        return [f"not valid UTF-8: {e}"]
    rows = list(csv.reader(text.splitlines()))
    if not rows or rows[0] != ["filename", "prediction"]:
        errors.append(f"header must be exactly filename,prediction (got {rows[0] if rows else None})")
        return errors
    body = rows[1:]
    bad = [i + 2 for i, r in enumerate(body) if len(r) != 2]
    if bad:
        errors.append(f"rows without exactly 2 fields at lines {bad[:10]}")
    names = [r[0] for r in body if r]
    images, _ = list_input_images(images_dir)
    expected = {p.name for p in images}
    if len(names) != len(set(names)):
        errors.append(f"{len(names) - len(set(names))} duplicate filenames")
    missing = expected - set(names)
    extra = set(names) - expected
    if missing:
        errors.append(f"{len(missing)} images missing from CSV, e.g. {sorted(missing)[:5]}")
    if extra:
        errors.append(f"{len(extra)} unknown filenames in CSV, e.g. {sorted(extra)[:5]}")
    if len(body) != len(expected):
        errors.append(f"row count {len(body)} != image count {len(expected)}")
    return errors


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True, type=Path)
    ap.add_argument("--images", required=True, type=Path)
    a = ap.parse_args()
    errs = validate(a.csv, a.images)
    with open(a.csv, encoding="utf-8") as f:
        rows = list(csv.reader(f))[1:]
    n_empty = sum(1 for r in rows if len(r) == 2 and not r[1].strip())
    if errs:
        print("INVALID:\n  " + "\n  ".join(errs))
        sys.exit(1)
    print(f"OK: {len(rows)} rows, {n_empty} empty predictions (abstentions/unreadable)")


if __name__ == "__main__":
    main()
