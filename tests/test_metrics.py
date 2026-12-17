import math

import pytest

from evaluation.metrics import (
    ABSTAIN,
    CORRECT,
    DANGEROUS,
    INVALID,
    categorize,
    cer,
    evaluate_predictions,
    expected_calibration_error,
    risk_coverage,
    wer,
    wilson_ci,
)
from src.lexicon import Lexicon

LEX = Lexicon.from_names(["Napa", "Nopa", "Algin", "Neuro-B", "Napa Extra"])


def test_categorize_four_outcomes():
    assert categorize("napa", "Napa", LEX) == CORRECT
    assert categorize("", "Napa", LEX) == ABSTAIN
    assert categorize("Napx", "Napa", LEX) == INVALID
    # one character from the truth AND a valid medicine -> dangerous despite low CER
    assert categorize("Nopa", "Napa", LEX) == DANGEROUS


def test_categorize_loose_mode_absorbs_formatting_only():
    assert categorize("Neuro B", "Neuro-B", LEX) == INVALID          # strict: not in lexicon
    assert categorize("Neuro B", "Neuro-B", LEX, mode="loose") == CORRECT
    assert categorize("Nopa", "Napa", LEX, mode="loose") == DANGEROUS


def test_cer_wer_known_values():
    assert cer(["napa"], ["napa"]) == 0.0
    assert cer(["napa"], ["nopa"]) == pytest.approx(0.25)
    assert cer(["ab", "cd"], ["ab", "xx"]) == pytest.approx(0.5)  # corpus level: 2/4
    assert wer(["napa extra"], ["napa"]) == pytest.approx(0.5)
    assert wer(["napa extra"], ["napa extra"]) == 0.0


def test_evaluate_rates_and_conditional_dangerous():
    gts = ["Napa", "Napa", "Napa", "Algin"]
    preds = ["Napa", "Nopa", "Napx", ""]
    m = evaluate_predictions(preds, gts, LEX)
    assert m["n"] == 4
    assert m["exact_match"] == 0.25
    assert m["dangerous_rate"] == 0.25
    assert m["invalid_rate"] == 0.25
    assert m["abstention_rate"] == 0.25
    assert m["conditional_dangerous_rate"] == 0.5
    assert m["coverage"] == 0.75
    assert m["selective_accuracy"] == pytest.approx(1 / 3)
    lo, hi = m["exact_match_ci95"]
    assert lo < 0.25 < hi


def test_ece_perfect_and_overconfident():
    assert expected_calibration_error([1.0, 1.0, 0.0, 0.0], [1, 1, 0, 0]) == pytest.approx(0.0)
    assert expected_calibration_error([0.99] * 4, [1, 0, 0, 0]) == pytest.approx(0.74, abs=1e-6)


def test_wilson_ci_bounds():
    lo, hi = wilson_ci(0, 10)
    assert lo == 0.0 and 0 < hi < 0.35
    assert all(math.isnan(x) for x in wilson_ci(0, 0))


def test_risk_coverage_monotone_inputs():
    rc = risk_coverage([0.9, 0.8, 0.1], [CORRECT, CORRECT, DANGEROUS])
    assert rc["selective_accuracy"][1] == 1.0
    assert rc["dangerous_rate_of_all"][-1] == pytest.approx(1 / 3)
