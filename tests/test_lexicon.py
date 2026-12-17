from src.lexicon import Lexicon, levenshtein, loose_key, normalize_name


def test_normalize_case_whitespace_nfkc():
    assert normalize_name("  Napa   Extra ") == "napa extra"
    assert normalize_name("NAPA") == normalize_name("napa")
    assert normalize_name("Ｎａｐａ") == "napa"  # full-width -> NFKC
    assert normalize_name(None) == ""


def test_normalize_keeps_identity_bearing_characters():
    # hyphens, digits and periods are part of the identity in strict mode
    assert normalize_name("Neuro-B") != normalize_name("Neuro B")
    assert normalize_name("Napa 500") != normalize_name("Napa")
    assert loose_key("Neuro-B") == loose_key("neuro b")


def test_levenshtein():
    assert levenshtein("napa", "napa") == 0
    assert levenshtein("napa", "napa1") == 1
    assert levenshtein("kitten", "sitting") == 3
    assert levenshtein("", "abc") == 3


def test_lexicon_from_names_dedup_and_display():
    lex = Lexicon.from_names(["Napa", "napa", "NAPA", "Algin"])
    assert len(lex) == 2
    assert "napa" in lex and "NaPa" in lex
    assert lex.display("napa") == "Napa"  # first-seen form is canonical
    assert lex.variants["napa"] == {"Napa", "napa", "NAPA"}


def test_lexicon_from_txt_and_csv(tmp_path):
    t = tmp_path / "lex.txt"
    t.write_text("Napa\n\nAlgin\r\nnapa\n", encoding="utf-8")
    assert len(Lexicon.from_file(t)) == 2
    c = tmp_path / "lex.csv"
    c.write_text("id,medicine_name\n1,Napa\n2,Algin\n3,Rolac\n", encoding="utf-8")
    assert sorted(Lexicon.from_file(c).norms) == ["algin", "napa", "rolac"]


def test_nearest_and_confusables():
    lex = Lexicon.from_names(["Napa", "Nopa", "Algin", "Rolac"])
    near = lex.nearest("napq", 2)
    assert near[0] == ("napa", 1)
    pairs = lex.confusable_pairs(1)
    assert ("napa", "nopa", 1) in pairs


def test_loose_collisions_detected():
    lex = Lexicon.from_names(["Neuro-B", "Neuro B", "Napa"])
    assert lex.loose_collisions() == {"neurob": ["neuro b", "neuro-b"]}
