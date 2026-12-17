"""Safety-aware evaluation metrics.

All string comparisons use `src.lexicon.normalize_name` (NFKC, case-fold,
whitespace collapse). Abstention is represented by an empty prediction string.

Outcome categories for each (prediction, ground truth) pair:
    correct   - normalised prediction == normalised ground truth
    abstain   - prediction is empty
    invalid   - wrong and not in the evaluation lexicon   (misspelling, caught downstream)
    dangerous - wrong but IS another lexicon entry          (silent wrong-drug substitution)
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np

from src.lexicon import Lexicon, levenshtein, loose_key, normalize_name

CORRECT, ABSTAIN, INVALID, DANGEROUS = "correct", "abstain", "invalid", "dangerous"


def categorize(pred: str | None, gt: str, lexicon: Lexicon, mode: str = "strict") -> str:
    """mode='strict': NFKC+casefold+whitespace identity (primary metric).
    mode='loose': alphanumeric-only identity (secondary; absorbs hyphen/space/period
    label-formatting noise such as 'Neuro-B' vs 'Neuro B')."""
    p, g = normalize_name(pred), normalize_name(gt)
    if p == "":
        return ABSTAIN
    if mode == "loose":
        pk, gk = loose_key(p), loose_key(g)
        if pk == gk:
            return CORRECT
        return DANGEROUS if pk in lexicon.loose_keys else INVALID
    if p == g:
        return CORRECT
    return DANGEROUS if p in lexicon.canonical else INVALID


def _word_edits(ref: list[str], hyp: list[str]) -> int:
    prev = list(range(len(hyp) + 1))
    for i, r in enumerate(ref, 1):
        cur = [i]
        for j, h in enumerate(hyp, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (r != h)))
        prev = cur
    return prev[-1]


def cer(refs: Sequence[str], hyps: Sequence[str]) -> float:
    """Corpus CER = total char edits / total reference chars (normalised strings)."""
    edits = sum(levenshtein(normalize_name(r), normalize_name(h)) for r, h in zip(refs, hyps))
    total = sum(len(normalize_name(r)) for r in refs)
    return edits / total if total else 0.0


def wer(refs: Sequence[str], hyps: Sequence[str]) -> float:
    """Corpus WER = total word edits / total reference words (normalised strings)."""
    edits = total = 0
    for r, h in zip(refs, hyps):
        rw, hw = normalize_name(r).split(), normalize_name(h).split()
        edits += _word_edits(rw, hw)
        total += len(rw)
    return edits / total if total else 0.0


def wilson_ci(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    den = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (max(0.0, centre - half), min(1.0, centre + half))


def expected_calibration_error(conf, correct, n_bins: int = 10) -> float:
    """ECE with equal-width bins over [0,1]. `correct` is 0/1 per sample."""
    conf = np.asarray(conf, dtype=float)
    correct = np.asarray(correct, dtype=float)
    if conf.size == 0:
        return float("nan")
    bins = np.linspace(0, 1, n_bins + 1)
    idx = np.clip(np.digitize(conf, bins[1:-1], right=True), 0, n_bins - 1)
    ece = 0.0
    for b in range(n_bins):
        m = idx == b
        if m.any():
            ece += m.mean() * abs(conf[m].mean() - correct[m].mean())
    return float(ece)


def brier(conf, correct) -> float:
    conf = np.asarray(conf, dtype=float)
    correct = np.asarray(correct, dtype=float)
    return float(np.mean((conf - correct) ** 2)) if conf.size else float("nan")


def risk_coverage(conf, outcome: Sequence[str]) -> dict:
    """Sort by confidence desc; at each coverage report accuracy and dangerous rate.

    Returns arrays plus AURC (area under the risk(=1-selective acc)-coverage curve).
    """
    conf = np.asarray(conf, dtype=float)
    order = np.argsort(-conf, kind="stable")
    oc = np.asarray(outcome)[order]
    n = len(oc)
    k = np.arange(1, n + 1)
    corr = np.cumsum(oc == CORRECT)
    dang = np.cumsum(oc == DANGEROUS)
    sel_acc = corr / k
    return {
        "coverage": k / n,
        "selective_accuracy": sel_acc,
        "dangerous_rate_of_all": dang / n,
        "dangerous_rate_of_answered": dang / k,
        "aurc": float(np.mean(1 - sel_acc)) if n else float("nan"),
    }


def evaluate_predictions(
    preds: Sequence[str],
    gts: Sequence[str],
    lexicon: Lexicon,
    conf: Sequence[float] | None = None,
    raw: Sequence[str] | None = None,
    mode: str = "strict",
) -> dict:
    """Full metric set. `preds` may contain '' for abstentions.

    CER/WER are computed on non-abstained samples (an abstention is not a
    transcription); `raw` (pre-decoding OCR text) is scored separately if given.
    """
    n = len(gts)
    cats = [categorize(p, g, lexicon, mode) for p, g in zip(preds, gts)]
    c = {k: sum(1 for x in cats if x == k) for k in (CORRECT, ABSTAIN, INVALID, DANGEROUS)}
    answered = n - c[ABSTAIN]
    wrong = c[INVALID] + c[DANGEROUS]
    ans_idx = [i for i, x in enumerate(cats) if x != ABSTAIN]
    out = {
        "n": n,
        "n_correct": c[CORRECT],
        "n_abstain": c[ABSTAIN],
        "n_invalid": c[INVALID],
        "n_dangerous": c[DANGEROUS],
        "exact_match": c[CORRECT] / n if n else float("nan"),
        "exact_match_ci95": wilson_ci(c[CORRECT], n),
        "cer": cer([gts[i] for i in ans_idx], [preds[i] for i in ans_idx]) if ans_idx else float("nan"),
        "wer": wer([gts[i] for i in ans_idx], [preds[i] for i in ans_idx]) if ans_idx else float("nan"),
        "invalid_rate": c[INVALID] / n if n else float("nan"),
        "dangerous_rate": c[DANGEROUS] / n if n else float("nan"),
        "dangerous_rate_ci95": wilson_ci(c[DANGEROUS], n),
        "conditional_dangerous_rate": c[DANGEROUS] / wrong if wrong else 0.0,
        "abstention_rate": c[ABSTAIN] / n if n else float("nan"),
        "coverage": answered / n if n else float("nan"),
        "selective_accuracy": c[CORRECT] / answered if answered else float("nan"),
    }
    if raw is not None:
        out["raw_exact_match"] = float(np.mean([normalize_name(r) == normalize_name(g) for r, g in zip(raw, gts)]))
        out["raw_cer"] = cer(gts, raw)
        out["raw_wer"] = wer(gts, raw)
        out["raw_in_lexicon_rate"] = float(np.mean([normalize_name(r) in lexicon.canonical for r in raw]))
    if conf is not None:
        conf_a = np.asarray(conf, dtype=float)
        corr = np.array([x == CORRECT for x in cats], dtype=float)
        valid = ~np.isnan(conf_a)
        if valid.any():
            out["ece"] = expected_calibration_error(conf_a[valid], corr[valid])
            out["brier"] = brier(conf_a[valid], corr[valid])
            rc = risk_coverage(conf_a[valid], np.asarray(cats)[valid])
            out["aurc"] = rc["aurc"]
    return out


def per_class_accuracy(preds, gts) -> dict[str, tuple[int, int]]:
    out: dict[str, list[int]] = {}
    for p, g in zip(preds, gts):
        g = normalize_name(g)
        s = out.setdefault(g, [0, 0])
        s[0] += int(normalize_name(p) == g)
        s[1] += 1
    return {k: (v[0], v[1]) for k, v in out.items()}
