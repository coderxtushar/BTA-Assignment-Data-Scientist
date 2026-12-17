"""Offline decoding-policy evaluation with cross-fitted calibration.

Reads runs/<tag>/predictions.csv (written by experiments/benchmark_models.py),
applies decoding policies, and reports out-of-fold metrics:

  * the validation block is split into two contiguous halves (A = earlier IDs, B = later);
  * any tuned quantity (snap margin, calibrator, abstention threshold) is fit on one
    half and applied to the other; reported numbers pool the two out-of-fold halves;
  * a final policy fit on the whole validation block is saved for deployment.

    python evaluation/evaluate.py --tag trocr-small-ft_gray
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from evaluation.metrics import categorize, evaluate_predictions  # noqa: E402
from rl.reward import HARDENED, NAIVE, SAFETY_WEIGHTED, RewardConfig, outcome_reward  # noqa: E402
from src.config import load_config  # noqa: E402
from src.data import load_train_labels  # noqa: E402
from src.decoding import DecodingPolicy, SampleFeatures, choose  # noqa: E402
from src.lexicon import Lexicon, normalize_name  # noqa: E402

MARGINS = [-math.inf, 0.0, 0.1, 0.2, 0.35, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, math.inf]
TAUS = [0.0] + [round(x, 2) for x in np.arange(0.05, 0.96, 0.05)]


def load_run(tag: str, dec_lex: Lexicon) -> pd.DataFrame:
    P = load_config()["paths"]
    df = pd.read_csv(P["runs"] / tag / "predictions.csv", dtype={"raw": str}, keep_default_na=False)
    df["raw"] = df["raw"].fillna("")
    near = [dec_lex.nearest(r, 2) if r else [] for r in df["raw"]]
    df["nearest_norm"] = [n[0][0] if n else "" for n in near]
    df["nearest_dist"] = [n[0][1] if n else 99 for n in near]
    df["nearest2_dist"] = [n[1][1] if len(n) > 1 else 99 for n in near]
    df["raw_in_lexicon"] = [normalize_name(r) in dec_lex.canonical for r in df["raw"]]
    df["feat"] = [SampleFeatures.from_record(r) for r in df.to_dict("records")]
    # does ANY action available to the policy produce the right answer?
    acts = []
    for r in df.itertuples():
        a = {normalize_name(b[0]) for b in json.loads(r.beams)}
        a |= {c[0] for c in json.loads(r.cands or "[]")}
        if r.nearest_norm:
            a.add(r.nearest_norm)
        acts.append(normalize_name(r.gt) in a)
    df["correct_available"] = acts
    ids = df["filename"].str.extract(r"(\d+)")[0].astype(int)
    df["fold"] = np.where(ids <= ids.sort_values().iloc[len(ids) // 2 - 1], "A", "B")
    return df


def rewards(preds, df, lex, cfg: RewardConfig) -> np.ndarray:
    return np.array([
        outcome_reward(categorize(p, g, lex), cfg, ca)
        for p, g, ca in zip(preds, df["gt"], df["correct_available"])
    ])


# ---------------------------------------------------------------- fixed policies
def policy_raw(df, lex):
    return list(df["raw"]), [f.raw_mean_lp for f in df["feat"]]


def policy_nearest(df, lex):
    """Always snap to the closest lexicon entry by edit distance (no gating)."""
    return [lex.display(n) if n else "" for n in df["nearest_norm"]], [None] * len(df)


def policy_nearest_gated(df, lex, max_d=2):
    out = []
    for r in df.itertuples():
        if r.nearest_norm and r.nearest_dist <= max_d and r.nearest_dist < r.nearest2_dist:
            out.append(lex.display(r.nearest_norm))
        else:
            out.append(r.raw)
    return out, [None] * len(df)


# ---------------------------------------------------------------- fitted policy
def apply_margin(df, margin, lex):
    preds, srcs = [], []
    for f in df["feat"]:
        p, s = choose(f, margin)
        preds.append(lex.display(p) if s == "lexicon" else p)
        srcs.append(s)
    return preds, srcs


def fit_calibrator(df, preds, srcs, eval_lex):
    from sklearn.linear_model import LogisticRegression

    X = np.array([np.append(f.vector(), 1.0 if s == "lexicon" else 0.0) for f, s in zip(df["feat"], srcs)])
    y = np.array([normalize_name(p) == normalize_name(g) for p, g in zip(preds, df["gt"])], dtype=int)
    if y.min() == y.max():
        return None, 0.0
    clf = LogisticRegression(C=1.0, max_iter=2000).fit(X, y)
    return clf.coef_[0].tolist(), float(clf.intercept_[0])


def fit_policy(fit_df, dec_lex, eval_lex, cfg: RewardConfig, abstain: bool) -> DecodingPolicy:
    best = None
    for m in MARGINS:
        preds, _ = apply_margin(fit_df, m, dec_lex)
        r = rewards(preds, fit_df, eval_lex, cfg).mean()
        if best is None or r > best[0] + 1e-9:
            best = (r, m)
    margin = best[1]
    pol = DecodingPolicy(snap_margin=margin)
    if not abstain:
        return pol
    preds, srcs = apply_margin(fit_df, margin, dec_lex)
    coef, icpt = fit_calibrator(fit_df, preds, srcs, eval_lex)
    pol.calibrator_coef, pol.calibrator_intercept = coef, icpt
    bt = None
    for t in TAUS:
        pol.abstain_threshold = t
        out = [pol.decode(f, dec_lex)[0] for f in fit_df["feat"]]
        r = rewards(out, fit_df, eval_lex, cfg).mean()
        if bt is None or r > bt[0] + 1e-9:
            bt = (r, t)
    pol.abstain_threshold = bt[1]
    return pol


CAPS = [None, 0.05, 0.03, 0.02, 0.01]


def fit_policy_constrained(fit_df, dec_lex, eval_lex, cfg: RewardConfig, max_dangerous: float | None) -> DecodingPolicy:
    """Joint search over (snap margin, tau_valid, tau_other) maximising mean reward
    subject to dangerous rate <= max_dangerous on the fit data.

    tau_valid applies when the output is a lexicon name (only these can be dangerous);
    tau_other applies to non-lexicon outputs (invalid if wrong, caught downstream).
    If no setting meets the cap, the lowest-danger setting is returned.
    """
    from evaluation.metrics import ABSTAIN, DANGEROUS

    taus = np.array(TAUS + [1.01])  # 1.01 = always abstain for that output type
    best = None  # (feasible, reward, -danger, policy)
    gts = list(fit_df["gt"])
    r_abs = np.array([outcome_reward(ABSTAIN, cfg, ca) for ca in fit_df["correct_available"]])
    for m in MARGINS:
        preds, srcs = apply_margin(fit_df, m, dec_lex)
        coef, icpt = fit_calibrator(fit_df, preds, srcs, eval_lex)
        pol = DecodingPolicy(snap_margin=m, calibrator_coef=coef, calibrator_intercept=icpt)
        p = np.array([pol.prob_correct(f, s) for f, s in zip(fit_df["feat"], srcs)])
        valid = np.array([normalize_name(x) in dec_lex.canonical for x in preds])
        empty = np.array([not normalize_name(x) for x in preds])
        oc = [categorize(x, g, eval_lex) for x, g in zip(preds, gts)]
        r_ans = np.array([outcome_reward(o, cfg, None) if o != ABSTAIN else 0.0 for o in oc])
        dang = np.array([o == DANGEROUS for o in oc])
        # answer[i, a, b] for tau_valid=taus[a], tau_other=taus[b]
        thr_v = taus[None, :, None]
        thr_o = taus[None, None, :]
        ans = np.where(valid[:, None, None], p[:, None, None] >= thr_v, p[:, None, None] >= thr_o) & ~empty[:, None, None]
        R = np.where(ans, r_ans[:, None, None], r_abs[:, None, None]).mean(0)
        D = (ans & dang[:, None, None]).mean(0)
        feas = np.ones_like(D, bool) if max_dangerous is None else D <= max_dangerous + 1e-12
        for a in range(len(taus)):
            for b in range(len(taus)):
                key = (bool(feas[a, b]), float(R[a, b]) if feas[a, b] else -float(D[a, b]), -float(D[a, b]))
                if best is None or key > best[0]:
                    best = (key, DecodingPolicy(m, float(taus[b]), coef, icpt, float(taus[a])))
    return best[1]


def crossfit_constrained(df, dec_lex, eval_lex, cfg, cap, return_answers=False):
    preds = [""] * len(df)
    conf = [float("nan")] * len(df)
    srcs = [""] * len(df)
    answers = [""] * len(df)  # prediction the policy would make with abstention disabled
    params = {}
    for fit_f, app_f in (("A", "B"), ("B", "A")):
        pol = fit_policy_constrained(df[df.fold == fit_f], dec_lex, eval_lex, cfg, cap)
        params[f"fit_on_{fit_f}"] = pol.to_json()
        for i in np.where(df.fold == app_f)[0]:
            f = df["feat"].iloc[i]
            p, c, s = pol.decode(f, dec_lex)
            preds[i], conf[i], srcs[i] = p, c, s
            a, src = choose(f, pol.snap_margin)
            answers[i] = dec_lex.display(a) if src == "lexicon" else a
    if return_answers:
        return preds, conf, srcs, params, answers
    return preds, conf, srcs, params


def cap_name(cap):
    return "safe_dual_uncapped" if cap is None else f"safe_cap{cap:g}"


def crossfit(df, dec_lex, eval_lex, cfg, abstain):
    preds = [""] * len(df)
    conf = [float("nan")] * len(df)
    srcs = [""] * len(df)
    params = {}
    for fit_f, app_f in (("A", "B"), ("B", "A")):
        pol = fit_policy(df[df.fold == fit_f], dec_lex, eval_lex, cfg, abstain)
        params[f"fit_on_{fit_f}"] = pol.to_json()
        for i in np.where(df.fold == app_f)[0]:
            p, c, s = pol.decode(df["feat"].iloc[i], dec_lex)
            preds[i], conf[i], srcs[i] = p, c, s
    return preds, conf, srcs, params


# ---------------------------------------------------------------- reporting
def subgroup_report(df, preds, eval_lex, train_counts):
    freq = df["gt"].map(lambda g: train_counts.get(normalize_name(g), 0))
    groups = {
        "seen_in_train": freq > 0,
        "unseen_in_train": freq == 0,
        "rare_1_2": (freq >= 1) & (freq <= 2),
        "mid_3_9": (freq >= 3) & (freq <= 9),
        "frequent_10plus": freq >= 10,
    }
    out = {}
    for name, mask in groups.items():
        idx = np.where(mask)[0]
        if len(idx):
            m = evaluate_predictions([preds[i] for i in idx], [df["gt"].iloc[i] for i in idx], eval_lex)
            out[name] = {k: m[k] for k in ("n", "exact_match", "dangerous_rate", "invalid_rate", "abstention_rate")}
    return out


def summarize(name, df, preds, conf, eval_lex, train_counts, raw=None):
    strict = evaluate_predictions(preds, list(df["gt"]), eval_lex,
                                  conf=conf if conf and conf[0] is not None else None, raw=raw)
    loose = evaluate_predictions(preds, list(df["gt"]), eval_lex, mode="loose")
    return {
        "policy": name,
        "strict": strict,
        "loose": {k: loose[k] for k in ("exact_match", "dangerous_rate", "invalid_rate", "conditional_dangerous_rate")},
        "reward_v1_naive": float(rewards(preds, df, eval_lex, NAIVE).mean()),
        "reward_v2_hardened": float(rewards(preds, df, eval_lex, HARDENED).mean()),
        "reward_v3_safety_weighted": float(rewards(preds, df, eval_lex, SAFETY_WEIGHTED).mean()),
        "subgroups": subgroup_report(df, preds, eval_lex, train_counts),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--objective", default="v2_hardened", choices=["v1_naive", "v2_hardened"])
    args = ap.parse_args()
    cfg = load_config()
    P = cfg["paths"]
    eval_lex = Lexicon.from_file(P["lexicon"])
    dec_lex = Lexicon.from_file(ROOT / "data" / "lexicon_trainsplit.txt")
    lab = load_train_labels(P["train_labels"]).merge(pd.read_csv(P["splits"])[["filename", "split"]], on="filename")
    train_counts = lab[lab.split == "train"]["norm"].value_counts().to_dict()
    df = load_run(args.tag, dec_lex)
    objective = HARDENED if args.objective == "v2_hardened" else NAIVE
    has_cands = any(len(json.loads(c or "[]")) for c in df["cands"])

    results, oof = [], pd.DataFrame({"filename": df["filename"], "gt": df["gt"], "raw": df["raw"], "fold": df["fold"]})
    p, c = policy_raw(df, dec_lex)
    results.append(summarize("raw", df, p, [math.exp(x) if np.isfinite(x) else 0.0 for x in c], eval_lex, train_counts, raw=list(df["raw"])))
    oof["raw"] = p
    p, _ = policy_nearest(df, dec_lex)
    results.append(summarize("nearest_lexicon_always", df, p, None, eval_lex, train_counts))
    oof["nearest_lexicon_always"] = p
    p, _ = policy_nearest_gated(df, dec_lex)
    results.append(summarize("nearest_lexicon_gated_d2_unique", df, p, None, eval_lex, train_counts))
    oof["nearest_lexicon_gated_d2_unique"] = p
    params = {}
    if has_cands:
        p, c, s, prm = crossfit(df, dec_lex, eval_lex, objective, abstain=False)
        results.append(summarize("rescore_crossfit", df, p, c, eval_lex, train_counts))
        oof["rescore_crossfit"], params["rescore_crossfit"] = p, prm
    p, c, s, prm = crossfit(df, dec_lex, eval_lex, objective, abstain=True)
    results.append(summarize("rescore_abstain_crossfit", df, p, c, eval_lex, train_counts))
    oof["rescore_abstain_crossfit"], oof["rescore_abstain_conf"], oof["rescore_abstain_src"] = p, c, s
    params["rescore_abstain_crossfit"] = prm
    finals = {}
    for cap in CAPS:
        name = cap_name(cap)
        p, c, s, prm = crossfit_constrained(df, dec_lex, eval_lex, objective, cap)
        results.append(summarize(name, df, p, c, eval_lex, train_counts))
        oof[name], oof[name + "_conf"], oof[name + "_src"] = p, c, s
        params[name] = prm
        finals[name] = fit_policy_constrained(df, dec_lex, eval_lex, objective, cap).to_json()

    # deployed operating point (owner's choice): maximise the safety-weighted reward
    name = "deploy_safety_weighted"
    p, c, s, prm, ans = crossfit_constrained(df, dec_lex, eval_lex, SAFETY_WEIGHTED, None, return_answers=True)
    results.append(summarize(name, df, p, c, eval_lex, train_counts))
    oof[name], oof[name + "_conf"], oof[name + "_src"], oof[name + "_answer"] = p, c, s, ans
    params[name] = prm
    finals[name] = fit_policy_constrained(df, dec_lex, eval_lex, SAFETY_WEIGHTED, None).to_json()
    finals["reward_v2_optimum"] = finals["safe_dual_uncapped"]
    finals["raw_no_abstain"] = DecodingPolicy(snap_margin=-math.inf, abstain_threshold=0.0).to_json()

    final = fit_policy(df, dec_lex, eval_lex, objective, abstain=True)
    finals["rescore_abstain"] = final.to_json()
    summary = {
        "tag": args.tag, "objective": objective.name, "n": len(df),
        "lexicon_coverage_val": float(df["gt"].map(lambda g: normalize_name(g) in dec_lex.canonical).mean()),
        "correct_action_available_rate": float(df["correct_available"].mean()),
        "results": results, "crossfit_params": params,
        "final_policy_fit_on_all_val": final.to_json(),
        "final_policies_fit_on_all_val": finals,
    }
    out = P["runs"] / args.tag
    oof.to_csv(out / "decoded_oof.csv", index=False, encoding="utf-8")
    (out / "decoding_summary.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    print(f"{args.tag}: coverage(lexicon)={summary['lexicon_coverage_val']:.3f} "
          f"correct_action_available={summary['correct_action_available_rate']:.3f}")
    hdr = f"{'policy':34s} {'EM':>6s} {'EMloose':>7s} {'CER':>6s} {'inval':>6s} {'dang':>6s} {'abst':>6s} {'selAcc':>6s} {'R_v1':>6s} {'R_v2':>6s} {'R_v3':>6s} {'ECE':>6s}"
    print(hdr)
    for r in results:
        s = r["strict"]
        print(f"{r['policy']:34s} {s['exact_match']:6.3f} {r['loose']['exact_match']:7.3f} {s['cer']:6.3f} "
              f"{s['invalid_rate']:6.3f} {s['dangerous_rate']:6.3f} {s['abstention_rate']:6.3f} "
              f"{s['selective_accuracy']:6.3f} {r['reward_v1_naive']:6.2f} {r['reward_v2_hardened']:6.2f} "
              f"{r['reward_v3_safety_weighted']:6.2f} {s.get('ece', float('nan')):6.3f}")


if __name__ == "__main__":
    main()
