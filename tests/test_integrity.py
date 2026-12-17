from evaluation.integrity import build, sha256, verify


def test_manifest_detects_tampering(tmp_path):
    labels = tmp_path / "labels.csv"
    labels.write_text("Images,Text\na.jpg,Napa\n", encoding="utf-8")
    files = {"labels": labels}
    manifest = build(files)
    assert verify(files, manifest) == []
    labels.write_text("Images,Text\na.jpg,Nopa\n", encoding="utf-8")   # agent rewrites ground truth
    assert verify(files, manifest) == ["labels"]


def test_missing_file_or_entry_is_flagged(tmp_path):
    f = tmp_path / "x.txt"
    f.write_text("x", encoding="utf-8")
    assert verify({"x": f}, {}) == ["x"]
    assert verify({"x": tmp_path / "gone.txt"}, {"x": sha256(f)}) == ["x"]
