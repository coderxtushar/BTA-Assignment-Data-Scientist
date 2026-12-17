"""RL feasibility: is there anything for a policy to learn beyond supervised decoding?

Controlled comparison on the validation block, cross-fitted on its two halves
(train any learner on half A, evaluate on half B, and vice versa; pool):

  1. base OCR (top beam)
  2. OCR + lexicon-aware decoding (threshold rule, evaluation/evaluate.py)
  3. contextual-bandit policy trained with REINFORCE (bandit feedback only), 5 seeds
  4. control: same policy class trained with full-information expected gradient
     (= cost-sensitive supervised learning), 5 seeds
  5. always abstain
  6. most frequent medicine
  7. oracle upper bound (correct candidate if one exists, else abstain)

    python experiments/rl_feasibility.py --tag <selected run tag>
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from evaluation.evaluate import load_run, rewards  # noqa: E402
from evaluation.metrics import evaluate_predictions  # noqa: E402
from rl.bandit import run_policy, train_reinforce  # noqa: E402
from rl.environment import MedicineBanditEnv, RewardOracle, episode_from_record  # noqa: E402
from rl.reward import HARDENED, NAIVE, SAFETY_WEIGHTED  # noqa: E402
from src.config import load_config  # noqa: E402
from src.data import load_train_labels  # noqa: E402
from src.lexicon import Lexicon, levenshtein  # noqa: E402

SEEDS = [0, 1, 2, 3, 4]


def metrics(preds, df, lex, mask=None):
    idx = np.arange(len(df)) if mask is None else np.where(mask)[0]
    sub = df.iloc[idx]
    p = [preds[i] for i in idx]
    m = evaluate_predictions(p, list(sub["gt"]), lex)
    return {
        "n": int(len(idx)), "exact_match": m["exact_match"], "dangerous_rate": m["dangerous_rate"],
        "invalid_rate": m["invalid_rate"], "coverage": m["coverage"], "selective_accuracy": m["selective_accuracy"],
        "reward_v1": float(rewards(p, sub, lex, NAIVE).mean()),
        "reward_v2": float(rewards(p, sub, lex, HARDENED).mean()),
        "reward_v3": float(rewards(p, sub, lex, SAFETY_WEIGHTED).mean()),
    }


def ambiguous_mask(episodes) -> np.ndarray:
    """Top-2 lexicon candidates close in model score (<0.5 nats/token) or in spelling (<=2 edits)."""
    out = []
    for ep in episodes:
        lex = [(c, lp) for c, lp, lx in zip(ep.candidates, ep.cand_lp, ep.cand_is_lex) if lx]
        if len(lex) < 2:
            out.append(False)
            continue
        (c1, l1), (c2, l2) = lex[0], lex[1]
        out.append((l1 - l2) < 0.5 or levenshtein(c1, c2) <= 2)
    return np.array(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--train-reward", default="v3", choices=["v2", "v3"],
                    help="reward the bandit is trained on (v3 = deployed safety-weighted utility)")
    args = ap.parse_args()
    train_cfg = SAFETY_WEIGHTED if args.train_reward == "v3" else HARDENED
    P = load_config()["paths"]
    eval_lex = Lexicon.from_file(P["lexicon"])
    dec_lex = Lexicon.from_file(ROOT / "data" / "lexicon_trainsplit.txt")
    lab = load_train_labels(P["train_labels"]).merge(pd.read_csv(P["splits"])[["filename", "split"]], on="filename")
    tr = lab[lab.split == "train"]
    train_counts = tr["norm"].value_counts().to_dict()
    df = load_run(args.tag, dec_lex)
    oof = pd.read_csv(P["runs"] / args.tag / "decoded_oof.csv", keep_default_na=False)
    labels = dict(zip(df["filename"], df["gt"]))
    episodes = [episode_from_record(r, dec_lex) for r in df.to_dict("records")]
    amb = ambiguous_mask(episodes)

    def env_for(mask, cfg=train_cfg, seed=0):
        eps = [e for e, m in zip(episodes, mask) if m]
        return MedicineBanditEnv(eps, RewardOracle(labels, eval_lex, cfg), train_freq=train_counts, seed=seed)

    fold = df["fold"].to_numpy()
    results: dict[str, dict] = {}

    # fixed baselines ------------------------------------------------------------
    preds_raw = list(df["raw"])
    preds_dec = list(oof["deploy_safety_weighted"])
    preds_v2opt = list(oof["safe_dual_uncapped"])
    preds_dec_noabs = list(oof["rescore_crossfit"]) if "rescore_crossfit" in oof else preds_raw
    top = tr["norm"].value_counts().index[0]
    preds_freq = [eval_lex.display(top)] * len(df)
    preds_abs = [""] * len(df)
    preds_oracle = [g if ok else "" for g, ok in zip(df["gt"], df["correct_available"])]
    fixed = {
        "1_base_ocr": preds_raw,
        "2a_lexicon_decoding_no_abstain": preds_dec_noabs,
        "2b_decoding_reward_v2_optimum": preds_v2opt,
        "2c_decoding_deployed_safety_weighted": preds_dec,
        "5_always_abstain": preds_abs,
        "6_most_frequent_medicine": preds_freq,
        "7_oracle_upper_bound": preds_oracle,
    }
    for k, p in fixed.items():
        results[k] = {"all": metrics(p, df, eval_lex), "ambiguous": metrics(p, df, eval_lex, amb)}

    # learned bandit policies (cross-fitted) ------------------------------------------
    curves = {}
    for name, full in (("3_rl_reinforce_bandit", False), ("4_control_full_information", True)):
        per_seed = []
        for s in SEEDS:
            preds = [""] * len(df)
            for fit_f, app_f in (("A", "B"), ("B", "A")):
                pol, curve = train_reinforce(env_for(fold == fit_f, seed=s), n_epochs=args.epochs, seed=s,
                                             full_information=full)
                curves.setdefault(name, []).append(curve)
                app_idx = np.where(fold == app_f)[0]
                env_app = env_for(fold == app_f, seed=s)
                for j, r in zip(app_idx, run_policy(env_app, pol)):
                    preds[j] = r["prediction"]
            per_seed.append({"all": metrics(preds, df, eval_lex), "ambiguous": metrics(preds, df, eval_lex, amb)})
        agg = {}
        for part in ("all", "ambiguous"):
            agg[part] = {k: float(np.nanmean([ps[part][k] for ps in per_seed])) for k in per_seed[0][part]}
            agg[part + "_std"] = {k: float(np.nanstd([ps[part][k] for ps in per_seed])) for k in per_seed[0][part]}
        agg["per_seed"] = per_seed
        results[name] = agg

    summary = {
        "tag": args.tag, "n": len(df), "n_ambiguous": int(amb.sum()), "seeds": SEEDS, "epochs": args.epochs,
        "training_reward": train_cfg.name, "correct_action_available_rate": float(df["correct_available"].mean()),
        "results": results,
        "learning_curves_mean_train_reward": {k: np.mean(np.array(v), 0).round(3).tolist() for k, v in curves.items()},
    }
    (ROOT / "reports" / "rl_feasibility_results.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"n={len(df)} ambiguous={int(amb.sum())} correct_available={summary['correct_action_available_rate']:.3f}")
    print(f"{'policy':40s} {'EM':>6s} {'dang':>6s} {'cov':>6s} {'selAcc':>6s} {'R_v1':>6s} {'R_v2':>6s} {'R_v3':>6s} | {'ambEM':>6s} {'ambDang':>7s} {'ambR3':>6s}")
    for k, v in results.items():
        a, b = v["all"], v["ambiguous"]
        sd = v.get("all_std", {}).get("reward_v3")
        print(f"{k:40s} {a['exact_match']:6.3f} {a['dangerous_rate']:6.3f} {a['coverage']:6.3f} "
              f"{a['selective_accuracy']:6.3f} {a['reward_v1']:6.2f} {a['reward_v2']:6.2f} {a['reward_v3']:6.2f} | "
              f"{b['exact_match']:6.3f} {b['dangerous_rate']:7.3f} {b['reward_v3']:6.2f}"
              + (f"  (R_v3 sd {sd:.2f})" if sd is not None else ""))


if __name__ == "__main__":
    main()
