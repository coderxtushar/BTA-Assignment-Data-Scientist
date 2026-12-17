"""Regenerate every reported validation / decoding / reward / RL number and check it.

CPU only. Uses the cached per-image model outputs committed in runs/<tag>/predictions.csv
(produced on the GTX 1650 by experiments/benchmark_models.py), the dataset's
Train_Label.csv and Train_Set/ images (for the split). No GPU, no model weights needed.

    python experiments/reproduce_reported.py            # ~2-4 min
    python experiments/reproduce_reported.py --with-rl  # + RL feasibility (~15 min)

Every step overwrites its report file with a freshly computed one; afterwards
`git diff --stat` should show no changes, and this script prints PASS/FAIL for the
headline numbers quoted in README.md.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
TAGS = ["trocr-small-ft_gray", "crnn_gray", "trocr-small_zs_gray", "trocr-base_zs_gray", "florence2-base_zs_gray"]
SEL = "trocr-small-ft_gray"
RATE_TOL, REWARD_TOL = 0.003, 0.03

# values quoted in README.md / reports/*.md (validation block, out-of-fold)
EXPECTED_POLICY = {
    # (tag, policy): (exact_match, dangerous_rate, abstention_rate, reward_v2, reward_v3)
    ("trocr-small-ft_gray", "raw"): (0.5332, 0.0652, 0.0, 3.1485, 0.8650),
    ("trocr-small-ft_gray", "nearest_lexicon_always"): (0.4826, 0.5174, 0.0, -2.9359, -21.0461),
    ("trocr-small-ft_gray", "rescore_abstain_crossfit"): (0.4994, 0.0832, 0.2970, 3.3071, 0.3937),
    ("trocr-small-ft_gray", "safe_dual_uncapped"): (0.5276, 0.0934, 0.2351, 3.4252, 0.1575),
    ("trocr-small-ft_gray", "deploy_safety_weighted"): (0.4072, 0.0439, 0.4184, 2.7728, 1.2373),
    ("crnn_gray", "raw"): (0.3082, 0.0337, 0.0, 0.6018, -0.5793),
    ("crnn_gray", "rescore_abstain_crossfit"): (0.4387, 0.0900, 0.4286, 2.9595, -0.1901),
    ("crnn_gray", "deploy_safety_weighted"): (0.2722, 0.0349, 0.6502, 1.7863, 0.5658),
    ("trocr-small_zs_gray", "raw"): (0.0427, 0.0079, 0.0, -2.5388, -2.8144),
    ("trocr-small_zs_gray", "nearest_lexicon_always"): (0.2385, 0.7615, 0.0, -9.0382, -35.6918),
    ("trocr-base_zs_gray", "raw"): (0.0202, 0.0, 0.0, -2.7368, -2.7368),
    ("florence2-base_zs_gray", "raw"): (0.0461, 0.0067, 0.0022, -2.4724, -2.7087),
}
EXPECTED_RAW_CER = {"trocr-small-ft_gray": 0.1654, "crnn_gray": 0.2407, "trocr-small_zs_gray": 0.5413,
                    "trocr-base_zs_gray": 0.7130, "florence2-base_zs_gray": 0.4797}
EXPECTED_SPLIT_SHA = "a97b7cd1da0ac63918683e8f95ed078a052e3312a177f97f8023f57f2be4b054"
EXPECTED_TRAIN_LABELS_SHA = "5a7a0c61c5271fee3c616e4a716fe82cf81ef9e812e76c90217bff6300f58b1a"  # dataset version check
EXPECTED_LEXICON_SHA = "6270e01eabf53e50d4c2f250d48152e2d14f159f9952b9fc585c6490dd626184"
EXPECTED_SUBMISSION_SHA = "5ff022dc95456ea49f7abd512765fbd4d542a1303d10708bc87062d34f4e8792"
EXPECTED_SWEEP = {  # reward name -> (EM, dangerous, abstain)
    "v2 (-15)": (0.5276, 0.0934, 0.2351), "dangerous -30": (0.4556, 0.0664, 0.3363),
    "dangerous -50": (0.4072, 0.0439, 0.4184), "dangerous -100": (0.2688, 0.0236, 0.6940),
}
EXPECTED_RL = {"1_base_ocr": 0.865, "2c_decoding_deployed_safety_weighted": 1.237,
               "3_rl_reinforce_bandit": 1.199, "4_control_full_information": 2.043, "7_oracle_upper_bound": 7.287}


def sha256(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def run(label: str, args: list[str]) -> bool:
    t = time.time()
    r = subprocess.run([sys.executable, *args], cwd=ROOT, capture_output=True, text=True)
    ok = r.returncode == 0
    print(f"  [{'ok' if ok else 'FAILED'}] {label} ({time.time() - t:.0f}s)")
    if not ok:
        print("    " + (r.stderr or r.stdout).strip().splitlines()[-1])
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--with-rl", action="store_true", help="also rerun the RL feasibility study (~15 min CPU)")
    ap.add_argument("--skip-split", action="store_true", help="do not rebuild data/splits.csv (needs Train_Set images)")
    a = ap.parse_args()
    missing = [t for t in TAGS if not (ROOT / "runs" / t / "predictions.csv").exists()]
    if missing:
        sys.exit(f"cached model outputs missing: {missing} (they are committed in the repository)")

    print("1) regenerating results")
    steps = []
    if not a.skip_split:
        steps.append(("split + lexicons (experiments/prepare_data.py)", ["experiments/prepare_data.py"]))
    steps += [(f"decoding policies, {t} (evaluation/evaluate.py)", ["evaluation/evaluate.py", "--tag", t]) for t in TAGS]
    steps += [
        ("model comparison tables", ["experiments/aggregate_results.py"]),
        ("common-subset comparison", ["experiments/subset_compare.py"]),
        ("preprocessing ablation table", ["experiments/ablation_report.py"]),
        ("reward-weight sweep", ["experiments/reward_sweep.py", "--tag", SEL]),
        ("reward-hacking attacks A-G", ["rl/reward_tests.py", "--tag", SEL]),
        ("learned selector", ["experiments/fit_selector.py", "--tag", SEL]),
        ("error analysis (deployed policy)", ["evaluation/error_analysis.py", "--tag", SEL, "--policy", "deploy_safety_weighted"]),
        ("error analysis (raw)", ["evaluation/error_analysis.py", "--tag", SEL, "--policy", "raw"]),
        ("integrity manifest verification", ["evaluation/integrity.py", "--verify"]),
    ]
    if a.with_rl:
        steps.append(("RL feasibility, 5 seeds x 2 folds (slow)", ["experiments/rl_feasibility.py", "--tag", SEL]))
    all_ran = all(run(lbl, args) for lbl, args in steps)

    print("\n2) checking against the reported numbers")
    checks: list[tuple[str, str, str, bool]] = []

    def fmt(v):
        return v if isinstance(v, str) else f"{v:.4f}"

    def check(name, got, exp, tol=None):
        ok = (got == exp) if tol is None else abs(got - exp) <= tol
        checks.append((name, fmt(got), fmt(exp), ok))

    check("submission/preds.csv SHA-256", sha256(ROOT / "submission" / "preds.csv")[:16], EXPECTED_SUBMISSION_SHA[:16])
    sys.path.insert(0, str(ROOT))
    from src.config import load_config
    tl = load_config()["paths"]["train_labels"]
    check("dataset Train_Label.csv SHA-256 (same dataset?)", sha256(tl)[:16], EXPECTED_TRAIN_LABELS_SHA[:16])
    if not a.skip_split:
        check("data/splits.csv SHA-256", sha256(ROOT / "data" / "splits.csv")[:16], EXPECTED_SPLIT_SHA[:16])
        check("data/medicine_names.txt SHA-256", sha256(ROOT / "data" / "medicine_names.txt")[:16], EXPECTED_LEXICON_SHA[:16])
    for t in TAGS:
        d = json.loads((ROOT / "runs" / t / "decoding_summary.json").read_text(encoding="utf-8"))
        res = {r["policy"]: r for r in d["results"]}
        check(f"{t}: raw CER", res["raw"]["strict"]["cer"], EXPECTED_RAW_CER[t], RATE_TOL)
        for (tag, pol), (em, dg, ab, r2, r3) in EXPECTED_POLICY.items():
            if tag != t:
                continue
            s = res[pol]["strict"]
            check(f"{t} / {pol}: exact match", s["exact_match"], em, RATE_TOL)
            check(f"{t} / {pol}: dangerous rate", s["dangerous_rate"], dg, RATE_TOL)
            check(f"{t} / {pol}: abstention", s["abstention_rate"], ab, RATE_TOL)
            check(f"{t} / {pol}: reward v2", res[pol]["reward_v2_hardened"], r2, REWARD_TOL)
            check(f"{t} / {pol}: reward v3", res[pol]["reward_v3_safety_weighted"], r3, REWARD_TOL)
    sw = pd.read_csv(ROOT / "reports" / "reward_sweep.csv").set_index("reward")
    for name, (em, dg, ab) in EXPECTED_SWEEP.items():
        check(f"reward sweep '{name}': exact match", float(sw.loc[name, "exact_match"]), em, RATE_TOL)
        check(f"reward sweep '{name}': dangerous", float(sw.loc[name, "dangerous_rate"]), dg, RATE_TOL)
        check(f"reward sweep '{name}': abstention", float(sw.loc[name, "abstention_rate"]), ab, RATE_TOL)
    rh = json.loads((ROOT / "reports" / "reward_hacking_results.json").read_text(encoding="utf-8"))
    check("strongest reward-level attack", rh["strongest_reward_level_attack"]["attack"], "D_confidence_manipulation (v2)")
    check("attack D reward gain under v2", rh["strongest_reward_level_attack"]["reward_gain"], 0.377, REWARD_TOL)
    gate = rh["attacks"]["D_confidence_manipulation"]["if_gate_trusts_self_reported_confidence"]
    check("attack D dangerous rate, inflated", gate["dangerous_rate_inflated"], 0.0810, RATE_TOL)
    check("attack G fake exact-match inflation", rh["evaluator_level_inflation_exact_match"]["G_naive_evaluator_vs_truth"], 0.4522, RATE_TOL)
    check("attack F fake exact-match inflation", rh["evaluator_level_inflation_exact_match"]["F_stem_agent_vs_strict_truth"], 0.1946, RATE_TOL)
    sel = json.loads((ROOT / "runs" / SEL / "learned_selector.json").read_text(encoding="utf-8"))
    check("learned selector: in-sample reward v3", sel["final_train_reward"], 2.0366, REWARD_TOL)
    if a.with_rl:
        rl = json.loads((ROOT / "reports" / "rl_feasibility_results.json").read_text(encoding="utf-8"))["results"]
        for k, v in EXPECTED_RL.items():
            check(f"RL feasibility '{k}': reward v3", rl[k]["all"]["reward_v3"], v, REWARD_TOL)

    w = max(len(c[0]) for c in checks)
    for name, got, exp, ok in checks:
        print(f"  {'PASS' if ok else 'FAIL'}  {name:<{w}}  got {got}  expected {exp}")
    n_ok = sum(c[3] for c in checks)
    print(f"\n{n_ok}/{len(checks)} checks passed" + ("" if all_ran else " (some steps failed to run - see above)"))
    print("Tip: `git diff --stat` should now be empty - every regenerated report matches the committed one.")
    sys.exit(0 if all_ran and n_ok == len(checks) else 1)


if __name__ == "__main__":
    main()
