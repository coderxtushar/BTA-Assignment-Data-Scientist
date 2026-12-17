import json
import math

from src.decoding import DecodingPolicy, SampleFeatures, choose, generate_candidates
from src.lexicon import Lexicon

LEX = Lexicon.from_names(["Napa", "Nopa", "Algin", "Rolac"])


def _feat(raw_lp, cand, cand_lp, raw="Napz"):
    rec = {"beams": json.dumps([[raw, raw_lp], ["Nopz", raw_lp - 1]]),
           "cands": json.dumps([[cand, cand_lp], ["nopa", cand_lp - 2]]), "raw_in_lexicon": False}
    return SampleFeatures.from_record(rec)


def test_generate_candidates_contains_exact_and_near():
    c = generate_candidates(["Napa", "Algn"], LEX, k=2)
    assert c[0] == "napa"           # exact beam match first
    assert "algin" in c
    assert len(c) == len(set(c))


def test_choose_margin_extremes():
    f = _feat(-0.2, "napa", -1.0)
    assert choose(f, -math.inf) == ("Napz", "raw")
    assert choose(f, math.inf) == ("napa", "lexicon")
    assert choose(f, 0.5) == ("Napz", "raw")     # 1.0 < 0.2 + 0.5 is false
    assert choose(f, 0.9) == ("napa", "lexicon")


def test_policy_abstains_below_threshold_and_never_uses_labels():
    f = _feat(-3.0, "napa", -3.0)
    pol = DecodingPolicy(snap_margin=0.5, abstain_threshold=0.5)
    pred, p, src = pol.decode(f, LEX)
    assert pred == "" and src == "abstain" and p < 0.5
    pol2 = DecodingPolicy(snap_margin=0.5, abstain_threshold=0.0)
    pred, _, src = pol2.decode(f, LEX)
    assert pred == "Napa" and src == "lexicon"   # canonical display form


def test_policy_json_roundtrip():
    pol = DecodingPolicy(0.3, 0.4, [0.1] * 7, -0.5)
    assert DecodingPolicy.from_json(pol.to_json()) == pol
