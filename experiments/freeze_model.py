"""Freeze the deployed model: copy checkpoint + write its validation-fitted decoding policy.

    python experiments/freeze_model.py --policy-tag <val run tag> --checkpoint models/<final ckpt> \
        --dest models/medscript-trocr

The decoding policy (snap margin, calibrator, abstention threshold) is the one fit on
the whole validation block in `runs/<policy-tag>/decoding_summary.json`
("final_policy_fit_on_all_val"). Nothing here reads test data.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402

from src.config import load_config  # noqa: E402
from src.data import load_train_labels  # noqa: E402


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy-tag", required=True)
    ap.add_argument("--checkpoint", required=True, type=Path)
    ap.add_argument("--dest", type=Path, default=ROOT / "models" / "medscript-trocr")
    ap.add_argument("--default", default="safety_weighted",
                    choices=["safety_weighted", "safety_weighted_threshold", "raw", "reward_v2"])
    ap.add_argument("--counts-from", default="all", choices=["all", "train"],
                    help="labels the deployed model was trained on (all = train+val)")
    a = ap.parse_args()
    P = load_config()["paths"]
    summ = json.loads((P["runs"] / a.policy_tag / "decoding_summary.json").read_text(encoding="utf-8"))
    src, dest = a.checkpoint.resolve(), a.dest.resolve()
    if src != dest:
        if dest.exists():
            shutil.rmtree(dest)
        shutil.copytree(src, dest)
    weights = sorted(p for p in dest.iterdir() if p.suffix in (".safetensors", ".pt", ".bin"))
    finals = summ["final_policies_fit_on_all_val"]
    sel = json.loads((P["runs"] / a.policy_tag / "learned_selector.json").read_text(encoding="utf-8"))
    ops = {
        # owner's operating point = maximise the safety-weighted reward v3; implemented by the
        # learned selector, which beat the threshold rule out-of-fold (reports/rl_feasibility.md)
        "safety_weighted": sel,
        "safety_weighted_threshold": finals["deploy_safety_weighted"],
        "raw": finals["raw_no_abstain"],
        "reward_v2": finals["reward_v2_optimum"],
    }
    # training-frequency prior used by the selector's features, from the labels the deployed
    # model was trained on
    lab = load_train_labels(P["train_labels"]).merge(pd.read_csv(P["splits"])[["filename", "split"]], on="filename")
    counts = (lab if a.counts_from == "all" else lab[lab.split == "train"])["norm"].value_counts().to_dict()
    (dest / "name_counts.json").write_text(json.dumps(counts, ensure_ascii=False, indent=0), encoding="utf-8")
    payload = {
        "default": a.default,
        "operating_points": ops,
        "policy": ops[a.default],
        "provenance": {
            "fit_on": f"validation block (n={summ['n']}) outputs of run '{a.policy_tag}'",
            "objective": summ["objective"],
            "source_checkpoint": str(a.checkpoint),
            "frozen_at": datetime.now().isoformat(timespec="seconds"),
            "weights_sha256": {p.name: sha256(p) for p in weights},
            "note": "thresholds never tuned on test data",
        },
    }
    (dest / "decoding_policy.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
