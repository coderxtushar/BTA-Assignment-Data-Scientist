"""Summarise preprocessing ablation runs (runs/ablation_<model>_<variant>/meta.json).

Ablations run inference-only (greedy, no candidate scoring) on the full validation
block with a model whose training preprocessing is fixed ('gray'), so they measure
test-time preprocessing sensitivity, not train-time choices.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import load_config  # noqa: E402


def main():
    P = load_config()["paths"]
    rows = []
    for m in sorted(P["runs"].glob("ablation_*/meta.json")):
        meta = json.loads(m.read_text(encoding="utf-8"))
        s = meta["raw_metrics_strict"]
        rows.append({"model": Path(meta["checkpoint"]).name, "variant": meta["variant"], "n": s["n"],
                     "exact_match": s["exact_match"], "em_ci95": f"{s['exact_match_ci95'][0]:.3f}-{s['exact_match_ci95'][1]:.3f}",
                     "cer": s["cer"], "dangerous_rate": s["dangerous_rate"], "ms_per_image": meta["ocr_ms_per_image"]})
    df = pd.DataFrame(rows).sort_values(["model", "exact_match"], ascending=[True, False])
    df.to_csv(ROOT / "reports" / "preprocessing_ablation.csv", index=False, float_format="%.4f")
    print(df.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
