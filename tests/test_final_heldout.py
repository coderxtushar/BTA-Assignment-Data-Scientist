"""The one-time held-out scorer: correct numbers, refuses a second run, refuses before freeze.
Uses synthetic files only (never the real test labels)."""

import json
import sys

import pytest

import evaluation.final_heldout_score as fhs


@pytest.fixture
def setup(tmp_path, monkeypatch):
    ckpt = tmp_path / "ckpt"
    ckpt.mkdir()
    lex = tmp_path / "lex.txt"
    lex.write_text("Napa\nNopa\nAlgin\n", encoding="utf-8")
    train = tmp_path / "train.csv"
    train.write_text("Images,Text\nx.jpg,Napa\ny.jpg,Nopa\n", encoding="utf-8")
    labels = tmp_path / "test_labels.csv"
    labels.write_text("Images,Text\na.jpg,Napa\nb.jpg,Napa\nc.jpg,Algin\nd.jpg,Zzz\n", encoding="utf-8")
    preds = tmp_path / "preds.csv"
    preds.write_text("filename,prediction\na.jpg,Napa\nb.jpg,Nopa\nc.jpg,\nd.jpg,Zzz\n", encoding="utf-8")
    cfg = {"paths": {"lexicon": lex, "train_labels": train}, "inference": {"checkpoint": ckpt}}
    monkeypatch.setattr(fhs, "load_config", lambda: cfg)
    monkeypatch.setattr(fhs, "REPORT", tmp_path / "report.md")
    monkeypatch.setattr(fhs, "ROOT", tmp_path)
    (tmp_path / "reports").mkdir()
    return ckpt, preds, labels, tmp_path


def _run(monkeypatch, preds, labels):
    monkeypatch.setattr(sys, "argv", ["x", "--preds", str(preds), "--labels", str(labels)])
    fhs.main()


def test_refuses_before_freeze(setup, monkeypatch):
    ckpt, preds, labels, _ = setup
    with pytest.raises(SystemExit):
        _run(monkeypatch, preds, labels)


def test_scores_once_then_refuses(setup, monkeypatch):
    ckpt, preds, labels, tmp = setup
    (ckpt / "decoding_policy.json").write_text("{}", encoding="utf-8")
    _run(monkeypatch, preds, labels)
    res = json.loads((tmp / "reports" / "final_heldout_score.json").read_text(encoding="utf-8"))
    m = res[str(preds)]["metrics"]
    assert m["n"] == 4 and m["exact_match"] == 0.5          # a.jpg, d.jpg correct
    assert m["n_dangerous"] == 1 and m["n_abstain"] == 1     # b.jpg Nopa, c.jpg empty
    assert res[str(preds)]["test_names_in_training_lexicon"] == 0.5
    with pytest.raises(SystemExit):                          # second run refused
        _run(monkeypatch, preds, labels)
