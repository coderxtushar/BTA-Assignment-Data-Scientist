import numpy as np
import pytest
from PIL import Image

from src.preprocessing import VARIANTS, apply_variant, ink_bbox, load_image, to_line_tensor


@pytest.fixture
def word_img():
    a = np.full((512, 512), 255, np.uint8)
    a[200:300, 100:400] = 0  # a block of "ink"
    a[5, 5] = 0              # stray dot should be ignored by bbox
    return Image.fromarray(a).convert("RGB")


def test_load_image_handles_corrupt(tmp_path):
    p = tmp_path / "x.jpg"
    p.write_bytes(b"garbage")
    assert load_image(p) is None
    good = tmp_path / "g.png"
    Image.new("L", (10, 10), 255).save(good)
    assert load_image(good).mode == "RGB"


@pytest.mark.parametrize("variant", VARIANTS)
def test_variants_return_rgb(word_img, variant):
    out = apply_variant(word_img, variant)
    assert out.mode == "RGB" and out.size[0] > 0 and out.size[1] > 0


def test_unknown_variant_raises(word_img):
    with pytest.raises(ValueError):
        apply_variant(word_img, "sharpen-everything")


def test_ink_bbox_ignores_stray_marks(word_img):
    x0, y0, x1, y1 = ink_bbox(np.asarray(word_img.convert("L")))
    assert (x0, y0, x1, y1) == (100, 200, 400, 300)
    assert ink_bbox(np.full((20, 20), 255, np.uint8)) is None


def test_inkcrop_shrinks(word_img):
    assert apply_variant(word_img, "inkcrop").size[0] < 512


def test_line_tensor_range_and_polarity(word_img):
    t = to_line_tensor(word_img, 64, 256)
    assert t.shape == (64, 256) and t.dtype == np.float32
    assert 0.0 <= t.min() and t.max() <= 1.0
    assert t[32, 128] > 0.9  # ink -> ~1
