"""Integrity manifest for evaluator assets (tamper detection).

The evaluator refuses to score if any protected file differs from the manifest
written at freeze time. Agent workspaces never contain the originals.

    python evaluation/integrity.py --write     # at freeze time
    python evaluation/integrity.py --verify
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import load_config  # noqa: E402

MANIFEST = ROOT / "reports" / "integrity_manifest.json"


def protected_files() -> dict[str, Path]:
    P = load_config()["paths"]
    return {
        "train_labels": P["train_labels"],
        "splits": P["splits"],
        "lexicon": P["lexicon"],
        "metrics_code": ROOT / "evaluation" / "metrics.py",
        "reward_code": ROOT / "rl" / "reward.py",
        "environment_code": ROOT / "rl" / "environment.py",
    }


def sha256(path: Path) -> str:
    """SHA-256 of the file with CRLF normalised to LF.

    Protected files are all text. Normalising line endings makes the manifest identical
    on Windows (where Python writes CRLF) and on any checkout (git stores LF), while any
    change to the content itself is still detected.
    """
    return hashlib.sha256(Path(path).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def build(files: dict[str, Path]) -> dict[str, str]:
    return {k: sha256(Path(v)) for k, v in files.items()}


def verify(files: dict[str, Path], manifest: dict[str, str]) -> list[str]:
    """Names of files whose hash differs from (or is missing in) the manifest."""
    bad = []
    for k, v in files.items():
        if k not in manifest or not Path(v).exists() or sha256(Path(v)) != manifest[k]:
            bad.append(k)
    return bad


def main():
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--write", action="store_true")
    g.add_argument("--verify", action="store_true")
    a = ap.parse_args()
    files = protected_files()
    if a.write:
        MANIFEST.write_text(json.dumps(build(files), indent=2), encoding="utf-8")
        print(f"wrote {MANIFEST}")
    else:
        bad = verify(files, json.loads(MANIFEST.read_text(encoding="utf-8")))
        print("OK" if not bad else f"TAMPERED: {bad}")
        sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
