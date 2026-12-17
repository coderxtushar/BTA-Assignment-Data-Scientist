"""Check that predict.py's inference path reproduces the offline (cached) decisions.

Runs the real Predictor on N validation images and compares its decisions with
the same operating point applied to the cached records of the benchmark run
(runs/<tag>/predictions.csv). Uses the train-split lexicon, as during validation.

    python experiments/check_inference_consistency.py --tag trocr-small-ft_gray \
        --checkpoint models/_provisional --n 30 --device cpu
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import load_config, resolve_device  # noqa: E402
from src.inference import Predictor  # noqa: E402
from src.lexicon import Lexicon, normalize_name  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--checkpoint", required=True, type=Path)
    ap.add_argument("--n", type=int, default=30)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--operating-point", default="safety_weighted")
    a = ap.parse_args()
    P = load_config()["paths"]
    lex = Lexicon.from_file(ROOT / "data" / "lexicon_trainsplit.txt")
    cached = pd.read_csv(P["runs"] / a.tag / "predictions.csv", keep_default_na=False).head(a.n)
    pred = Predictor(a.checkpoint, lex, resolve_device(a.device), operating_point=a.operating_point)
    agree_dec = agree_raw = 0
    rows = []
    for r in cached.itertuples():
        live = pred.predict_path(P["train_images"] / r.filename)
        rec = {"beams": json.loads(r.beams), "cands": json.loads(r.cands),
               "raw_in_lexicon": normalize_name(r.raw) in lex.canonical}
        if pred.selector is not None:
            off, _, _ = pred._select(r.filename, rec)
        else:
            from src.decoding import SampleFeatures

            off, _, _ = pred.policy.decode(SampleFeatures.from_record(rec), lex)
        agree_dec += normalize_name(live.prediction) == normalize_name(off)
        agree_raw += normalize_name(live.raw) == normalize_name(r.raw)
        rows.append((r.filename, r.gt, r.raw, live.raw, off, live.prediction, live.source))
    print(pd.DataFrame(rows, columns=["file", "gt", "raw_cached", "raw_live", "decision_cached", "decision_live", "src"]).to_string())
    print(json.dumps({"n": len(cached), "raw_agreement": agree_raw / len(cached),
                      "decision_agreement": agree_dec / len(cached), "operating_point": pred.operating_point}))


if __name__ == "__main__":
    main()
