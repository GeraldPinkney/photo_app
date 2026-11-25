from __future__ import annotations

import pytest
from PIL import Image, ImageDraw, ImageFilter

from photo_app.analyzers.quality import (
    admission_reject,
    analyze_quality,
    mean_luma,
    needs_backdrop,
    sharpness,
    sharpness_weights,
)
from photo_app.models import AdmissionConfig


def _checkerboard(size: tuple[int, int], step: int = 8) -> Image.Image:
    img = Image.new("RGB", size, color=(0, 0, 0))
    draw = ImageDraw.Draw(img)
    width, height = size
    for y in range(0, height, step):
        for x in range(0, width, step):
            if ((x // step) + (y // step)) % 2 == 0:
                draw.rectangle((x, y, x + step - 1, y + step - 1), fill=(255, 255, 255))
    return img


def test_mean_luma_bounds() -> None:
    assert mean_luma(Image.new("RGB", (32, 32), (0, 0, 0))) == pytest.approx(0.0)
    assert mean_luma(Image.new("RGB", (32, 32), (128, 128, 128))) == pytest.approx(128.0)
    assert mean_luma(Image.new("RGB", (32, 32), (255, 255, 255))) == pytest.approx(255.0)


def test_sharpness_ranks_sharp_above_blurred_and_flat() -> None:
    crisp = _checkerboard((512, 384), step=16)
    blurred = crisp.filter(ImageFilter.GaussianBlur(radius=6))
    flat = Image.new("RGB", (512, 384), (120, 120, 120))
    black = Image.new("RGB", (512, 384), (0, 0, 0))

    assert sharpness(crisp) > sharpness(blurred) > sharpness(flat)
    assert sharpness(black) == pytest.approx(0.0)


def test_sharpness_weights_empty_single_ranked_and_tied() -> None:
    assert sharpness_weights({}) == {}
    assert sharpness_weights({"only.jpg": 42.0}) == {"only.jpg": 1.0}

    weights = sharpness_weights({"a.jpg": 10.0, "b.jpg": 50.0, "c.jpg": 90.0})
    assert weights["a.jpg"] == pytest.approx(0.6)
    assert weights["b.jpg"] == pytest.approx(0.8)
    assert weights["c.jpg"] == pytest.approx(1.0)

    tied = sharpness_weights({"a.jpg": 10.0, "b.jpg": 50.0, "c.jpg": 50.0, "d.jpg": 90.0})
    assert tied["a.jpg"] == pytest.approx(0.6)
    assert tied["b.jpg"] == pytest.approx(tied["c.jpg"])
    assert tied["b.jpg"] == pytest.approx(0.8)
    assert tied["d.jpg"] == pytest.approx(1.0)


def test_needs_backdrop_rules_and_validation() -> None:
    assert needs_backdrop(1920, 1200) is False
    assert needs_backdrop(1600, 1200) is True  # long side < 1920
    assert needs_backdrop(2400, 1000) is True  # aspect 2.4 > 2.2
    assert needs_backdrop(2200, 1000) is False  # aspect == 2.2

    with pytest.raises(ValueError, match="positive"):
        needs_backdrop(0, 1200)
    with pytest.raises(ValueError, match="positive"):
        needs_backdrop(1200, -10)


def test_admission_reject_rules_and_custom_config() -> None:
    assert admission_reject("photo.jpg", 1920, 1200, luma=120.0) is None
    assert admission_reject("small.jpg", 1199, 800, luma=120.0) == "too_small"
    assert admission_reject("tall.jpg", 600, 1400, luma=120.0) == "aspect"
    assert admission_reject("pano.jpg", 3000, 1000, luma=120.0) == "aspect"
    assert admission_reject("capture.PNG", 1920, 1200, luma=100.0) == "screenshot"
    assert admission_reject("capture.webp", 1920, 1200, luma=100.0) == "screenshot"
    assert admission_reject("white_page.jpg", 1920, 1200, luma=240.0) == "screenshot"
    assert admission_reject("bright_snow.jpg", 1600, 1200, luma=245.0) is None  # 4:3, not 16:10

    relaxed = AdmissionConfig(min_long_side=800, screenshot_extensions=())
    assert admission_reject("small.png", 900, 600, luma=120.0, config=relaxed) is None


def test_analyze_quality_returns_complete_report() -> None:
    img = _checkerboard((1600, 1200), step=16)
    report = analyze_quality(img, rel_path="trip/view.jpg")

    assert report.width == 1600
    assert report.height == 1200
    assert report.aspect == pytest.approx(4 / 3)
    assert report.luma == pytest.approx(127.5, abs=2.0)
    assert report.sharpness > 0.0
    assert report.sharpness_weight is None
    assert report.admission_reject is None
    assert report.needs_backdrop is True  # long side 1600 < 1920
