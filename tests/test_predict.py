"""End-to-end tests of predict.py using a tiny randomly initialised CRNN checkpoint.

No network and no released weights are needed. A separate test runs the real
selected checkpoint if it is present locally.
"""

import csv
import json
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

import predict
from evaluation.validate_csv import validate
from src.crnn import CRNN, Charset
from src.inference import list_input_images

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def tiny_ckpt(tmp_path):
    chars = "abcdefghijklmnopqrstuvwxyz0123456789 -."
    torch.manual_seed(0)
    m = CRNN(len(Charset(chars)), hidden=32)
    d = tmp_path / "ckpt"
    d.mkdir()
    torch.save(m.state_dict(), d / "crnn.pt")
    (d / "crnn_meta.json").write_text(json.dumps({"charset": chars, "hidden": 32}), encoding="utf-8")
    return d


@pytest.fixture
def image_dir(tmp_path):
    d = tmp_path / "imgs"
    d.mkdir()
    rng = np.random.default_rng(0)
    for name in ["b.jpg", "a.png", "c d.jpeg"]:  # unsorted + a space in a filename
        arr = (rng.random((64, 128)) > 0.9).astype(np.uint8) * 255
        Image.fromarray(255 - arr).convert("RGB").save(d / name)
    (d / "broken.jpg").write_bytes(b"not a jpeg")   # corrupt image -> empty prediction
    (d / "notes.txt").write_text("ignore me")        # non-image file -> skipped
    return d


@pytest.fixture
def lexicon(tmp_path):
    p = tmp_path / "lex.txt"
    p.write_text("Napa\nAlgin\nRolac\n", encoding="utf-8")
    return p


def _read(out):
    with open(out, encoding="utf-8", newline="") as f:
        return list(csv.reader(f))


def test_predict_cli_schema_and_rows(tiny_ckpt, image_dir, lexicon, tmp_path):
    out = tmp_path / "preds.csv"
    rc = predict.main(["--images", str(image_dir), "--lexicon", str(lexicon), "--out", str(out),
                       "--checkpoint", str(tiny_ckpt), "--device", "cpu"])
    assert rc == 0
    rows = _read(out)
    assert rows[0] == ["filename", "prediction"]
    body = rows[1:]
    assert [r[0] for r in body] == ["a.png", "b.jpg", "broken.jpg", "c d.jpeg"]  # sorted, all images
    assert all(len(r) == 2 for r in body)
    assert dict(body)["broken.jpg"] == ""                                      # graceful failure
    assert validate(out, image_dir) == []
    assert not out.read_bytes().startswith(b"\xef\xbb\xbf")                      # no BOM


def test_predict_is_deterministic(tiny_ckpt, image_dir, lexicon, tmp_path):
    outs = []
    for i in range(2):
        o = tmp_path / f"p{i}.csv"
        predict.main(["--images", str(image_dir), "--lexicon", str(lexicon), "--out", str(o),
                      "--checkpoint", str(tiny_ckpt), "--device", "cpu"])
        outs.append(o.read_bytes())
    assert outs[0] == outs[1]


def test_missing_weights_fails_cleanly_without_network(image_dir, lexicon, tmp_path):
    import yaml

    empty = tmp_path / "no_model"
    empty.mkdir()
    cfg = yaml.safe_load((ROOT / "configs" / "config.yaml").read_text(encoding="utf-8"))
    cfg["inference"].update({"weights_url": None, "weights_repo": None})   # no download source
    cfg_path = tmp_path / "cfg.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    runs = [["--config", str(cfg_path)],                                    # no source configured
            ["--offline"]]                                                  # default config, download forbidden
    for extra in runs:
        rc = predict.main(["--images", str(image_dir), "--lexicon", str(lexicon), "--out", str(tmp_path / "o.csv"),
                           "--checkpoint", str(empty), "--device", "cpu", *extra])
        assert rc == 3
    assert not (tmp_path / "o.csv").exists() and not any(empty.iterdir())


def test_weights_downloaded_from_zip_url_when_missing(tiny_ckpt, image_dir, lexicon, tmp_path):
    import shutil

    import yaml

    zip_base = shutil.make_archive(str(tmp_path / "release"), "zip", root_dir=tiny_ckpt.parent, base_dir=tiny_ckpt.name)
    target = tmp_path / "downloaded_ckpt"
    cfg = yaml.safe_load((ROOT / "configs" / "config.yaml").read_text(encoding="utf-8"))
    cfg["inference"].update({"checkpoint": str(target), "weights_url": Path(zip_base).as_uri(), "device": "cpu"})
    cfg_path = tmp_path / "cfg.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    out = tmp_path / "p.csv"
    rc = predict.main(["--images", str(image_dir), "--lexicon", str(lexicon), "--out", str(out), "--config", str(cfg_path)])
    assert rc == 0 and (target / "crnn.pt").exists() and validate(out, image_dir) == []
    # --offline must refuse to download into an empty folder
    shutil.rmtree(target)
    assert predict.main(["--images", str(image_dir), "--lexicon", str(lexicon), "--out", str(out),
                         "--config", str(cfg_path), "--offline"]) == 3


def test_drive_share_link_is_converted():
    from predict import _direct_url

    assert _direct_url("https://drive.google.com/file/d/AbC_123-x/view?usp=sharing") == \
        "https://drive.usercontent.google.com/download?id=AbC_123-x&export=download&confirm=t"
    assert _direct_url("https://example.org/w.zip") == "https://example.org/w.zip"


def test_predict_rejects_bad_paths(tiny_ckpt, lexicon, tmp_path):
    assert predict.main(["--images", str(tmp_path / "nope"), "--lexicon", str(lexicon),
                         "--out", str(tmp_path / "o.csv"), "--checkpoint", str(tiny_ckpt)]) == 2


def test_validate_catches_schema_errors(image_dir, tmp_path):
    bad = tmp_path / "bad.csv"
    bad.write_text("file,pred\na.png,x\n", encoding="utf-8")
    assert any("header" in e for e in validate(bad, image_dir))
    missing = tmp_path / "missing.csv"
    missing.write_text("filename,prediction\na.png,Napa\na.png,Napa\n", encoding="utf-8")
    errs = validate(missing, image_dir)
    assert any("duplicate" in e for e in errs) and any("missing" in e for e in errs)


def _write_policy(ckpt, abstain_bias):
    sel = {"type": "linear_selector", "w": [1.0, 1.0, 0.5, 0.2, -1.0, 0.1, -0.5], "v": [0.0, 0.0, 0.0, 0.0],
           "b": abstain_bias}
    payload = {"default": "safety_weighted",
               "operating_points": {"safety_weighted": sel,
                                    "raw": {"snap_margin": float("-inf"), "abstain_threshold": 0.0}},
               "policy": sel}
    (ckpt / "decoding_policy.json").write_text(json.dumps(payload), encoding="utf-8")
    (ckpt / "name_counts.json").write_text(json.dumps({"napa": 5}), encoding="utf-8")


@pytest.mark.parametrize("op,abstain_bias,expect_all_empty", [
    ("safety_weighted", 100.0, True),    # selector strongly prefers abstain
    ("safety_weighted", -100.0, False),  # selector never abstains
    ("raw", 100.0, False),               # raw operating point ignores the selector
])
def test_operating_points(tiny_ckpt, image_dir, lexicon, tmp_path, op, abstain_bias, expect_all_empty):
    _write_policy(tiny_ckpt, abstain_bias)
    out = tmp_path / "p.csv"
    rc = predict.main(["--images", str(image_dir), "--lexicon", str(lexicon), "--out", str(out),
                       "--checkpoint", str(tiny_ckpt), "--device", "cpu", "--operating-point", op])
    assert rc == 0 and validate(out, image_dir) == []
    preds = {r[0]: r[1] for r in _read(out)[1:]}
    readable = [v for k, v in preds.items() if k != "broken.jpg"]
    if expect_all_empty:
        assert all(v == "" for v in readable)
    # (a random-weight CRNN may legitimately emit empty text, so no assertion in the other cases)


def test_no_abstain_overrides_selector(tiny_ckpt, image_dir, lexicon, tmp_path):
    _write_policy(tiny_ckpt, 100.0)
    out = tmp_path / "p.csv"
    predict.main(["--images", str(image_dir), "--lexicon", str(lexicon), "--out", str(out),
                  "--checkpoint", str(tiny_ckpt), "--device", "cpu", "--no-abstain", "--debug-out",
                  str(tmp_path / "dbg.csv")])
    dbg = _read(tmp_path / "dbg.csv")
    assert all(r[3] != "abstain" for r in dbg[1:])


def test_list_input_images_filters_extensions(image_dir):
    imgs, other = list_input_images(image_dir)
    assert [p.name for p in imgs] == ["a.png", "b.jpg", "broken.jpg", "c d.jpeg"]
    assert [p.name for p in other] == ["notes.txt"]


SELECTED = ROOT / "models" / "medscript-trocr"


@pytest.mark.skipif(not (SELECTED / "config.json").exists(), reason="selected checkpoint not downloaded")
def test_selected_checkpoint_offline(image_dir, tmp_path):
    out = tmp_path / "preds.csv"
    rc = predict.main(["--images", str(image_dir), "--lexicon", str(ROOT / "data" / "medicine_names.txt"),
                       "--out", str(out), "--device", "cpu"])
    assert rc == 0 and validate(out, image_dir) == []
