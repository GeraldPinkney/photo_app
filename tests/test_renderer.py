"""Unit tests for Waveshare 10-inch 1920x1200 slide renderer."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

import pytest
from PIL import Image

from photo_app.renderer import (
    CANVAS,
    DIPTYCH_GUTTER,
    DIPTYCH_HALF,
    DisplayConfig,
    backdrop,
    caption_lines,
    cover,
    cover_box,
    diptych,
    draw_caption,
    place_name,
    render_key,
    render_slide,
    save_jpeg,
    slide_name,
)


def test_cover_box_uses_head_safe_vertical_centering() -> None:
    # Tall source 1000x1000 cropped to 16:10 (1000x625) at cy=0.42:
    # slack = 375, top = round(375 * 0.42) = 158
    box = cover_box((1000, 1000), (1920, 1200), (0.5, 0.42))
    assert box == (0, 158, 1000, 783)

    with pytest.raises(ValueError, match="positive"):
        cover_box((0, 100), (1920, 1200), (0.5, 0.42))


def test_single_backdrop_and_diptych_render_exact_1920x1200_geometry() -> None:
    assert CANVAS == (1920, 1200)
    assert DIPTYCH_HALF == 956
    assert DIPTYCH_GUTTER == 8
    assert DIPTYCH_HALF * 2 + DIPTYCH_GUTTER == 1920

    landscape = Image.new("RGB", (2400, 1600), (30, 120, 210))
    single_img = cover(landscape)
    assert single_img.mode == "RGB"
    assert single_img.size == (1920, 1200)

    portrait = Image.new("RGB", (1200, 1600), (200, 80, 40))
    bg_img = backdrop(portrait)
    assert bg_img.mode == "RGB"
    assert bg_img.size == (1920, 1200)
    # Center subject is brighter than dimmed blurred edge
    center_px = bg_img.getpixel((960, 600))
    edge_px = bg_img.getpixel((20, 600))
    assert isinstance(center_px, tuple) and isinstance(edge_px, tuple)
    assert center_px[0] > edge_px[0]

    left_p = Image.new("RGB", (1200, 1600), (220, 10, 10))
    right_p = Image.new("RGB", (1200, 1600), (10, 10, 220))
    pair_img = diptych(left_p, right_p)
    assert pair_img.mode == "RGB"
    assert pair_img.size == (1920, 1200)
    # Left half ends at x=955, pure black 8px gutter spans x=956..963, right half starts at x=964
    assert pair_img.getpixel((955, 600)) == (220, 10, 10)
    for gutter_x in range(956, 964):
        assert pair_img.getpixel((gutter_x, 600)) == (0, 0, 0)
    assert pair_img.getpixel((964, 600)) == (10, 10, 220)


def test_place_name_and_caption_lines_suppress_generic_and_date_paths() -> None:
    assert place_name("photo.jpg") is None
    assert place_name("2026/06/photo.jpg") is None
    assert place_name("2026/photo.jpg") is None
    assert place_name("DCIM/IMG_001.jpg") is None
    assert place_name("Camera/IMG_001.jpg") is None
    assert place_name("Photos/IMG_001.jpg") is None
    assert place_name("Screenshots/screen.png") is None
    assert place_name("2026/Cornwall/beach.jpg") == "Cornwall"
    assert place_name("Cornwall/beach.jpg") == "Cornwall"

    dt = datetime(2026, 6, 5, 14, 30, 0)
    assert caption_lines(None, "Cornwall/beach.jpg") == ()
    assert caption_lines(dt, "DCIM/IMG_001.jpg") == ("5 June 2026",)
    assert caption_lines(dt, "2026/06/IMG_001.jpg") == ("5 June 2026",)
    assert caption_lines(dt, "2026/Cornwall/beach.jpg") == ("5 June 2026", "Cornwall")


def test_render_slide_and_draw_caption_handle_missing_font_fallback() -> None:
    # Missing font path simulates Windows CI / minimal container without DejaVuSans.ttf
    cfg = DisplayConfig(caption_font_path="/nonexistent/DejaVuSans.ttf")
    img = Image.new("RGB", (600, 400), (180, 180, 180))

    rendered = render_slide(
        "single",
        [img],
        datetime(2026, 6, 5, 12, 0),
        "2026/Cornwall/beach.jpg",
        config=cfg,
    )
    assert rendered.mode == "RGB"
    assert rendered.size == (1920, 1200)
    # Bottom scrim darkens bottom pixels compared to top pixels
    top_px = rendered.getpixel((960, 20))
    bottom_px = rendered.getpixel((960, 1190))
    assert isinstance(top_px, tuple) and isinstance(bottom_px, tuple)
    assert bottom_px[0] < top_px[0]

    # Empty lines leaves canvas unchanged
    untouched = draw_caption(Image.new("RGB", (100, 100), (50, 60, 70)), (), config=cfg)
    assert untouched.getpixel((50, 95)) == (50, 60, 70)


def test_slide_name_render_key_and_progressive_jpeg_fallback(tmp_path: Path) -> None:
    assert slide_name("single", ["0123456789-beach.jpg"]) == "0123456789-beach.jpg"
    assert slide_name("backdrop", ["0123456789-tall.jpg"]) == "0123456789-tall.jpg"
    assert slide_name("pair", ["bbbbbbbbbb-2.jpg", "aaaaaaaaaa-1.jpg"]) == (
        "pair-aaaaaaaaaa-bbbbbbbbbb.jpg"
    )

    k1 = render_key("single", ["a.jpg"], ['"etag-1"'], "2026-06-05")
    k2 = render_key("single", ["a.jpg"], ['"etag-1"'], "2026-06-05")
    k3 = render_key("single", ["a.jpg"], ['"etag-2"'], "2026-06-05")
    assert len(k1) == 64
    assert k1 == k2
    assert k1 != k3

    # Build a high-entropy noisy image to test progressive JPEG saving & quality fallback
    raw_bytes = bytes((i * 73 + (i // 3) * 19) % 256 for i in range(640 * 400 * 3))
    noisy = Image.frombytes("RGB", (640, 400), raw_bytes)

    out_high = tmp_path / "slide_high.jpg"
    size_high = save_jpeg(noisy, out_high)
    assert size_high == out_high.stat().st_size
    assert [p.name for p in tmp_path.iterdir()] == ["slide_high.jpg"]  # no stray .tmp
    with Image.open(out_high) as saved:
        assert saved.format == "JPEG"
        assert saved.info.get("progressive") == 1

    # Force fallback path by setting jpeg_max_bytes below the quality=82 byte size
    fallback_cfg = DisplayConfig(jpeg_max_bytes=max(1, size_high - 1))
    out_low = tmp_path / "slide_low.jpg"
    size_low = save_jpeg(noisy, out_low, config=fallback_cfg)
    assert size_low < size_high
    with Image.open(out_low) as saved_low:
        assert saved_low.info.get("progressive") == 1


def test_location_caption_lines_render_key_and_slide_rendering() -> None:
    dt = datetime(2026, 5, 15, 14, 30, 0)
    # Geotagged photo in YYYY/MM folder displays both date and resolved location
    assert caption_lines(dt, "2026/05/IMG_0001.jpg", location="St Ives, United Kingdom") == (
        "15 May 2026",
        "St Ives, United Kingdom",
    )
    # Undated but geotagged photo displays its location
    assert caption_lines(None, "2026/05/IMG_0001.jpg", location="St Ives, United Kingdom") == (
        "St Ives, United Kingdom",
    )
    # Missing location falls back to non-date folder place_name
    assert caption_lines(dt, "2026/Cornwall/beach.jpg", location=None) == (
        "15 May 2026",
        "Cornwall",
    )
    # Resolved GPS location overrides generic or named folder label
    assert caption_lines(dt, "2026/Holiday/beach.jpg", location="Edinburgh, United Kingdom") == (
        "15 May 2026",
        "Edinburgh, United Kingdom",
    )

    # render_key invalidates when caption_location is added or changed
    k_none = render_key("single", ["a.jpg"], ['"e1"'], "2026-05-15")
    k_loc1 = render_key(
        "single", ["a.jpg"], ['"e1"'], "2026-05-15", caption_location="St Ives, United Kingdom"
    )
    k_loc2 = render_key(
        "single", ["a.jpg"], ['"e1"'], "2026-05-15", caption_location="Penzance, United Kingdom"
    )
    assert k_none != k_loc1
    assert k_loc1 != k_loc2

    # render_slide accepts location and draws bottom caption scrim cleanly
    cfg = DisplayConfig(caption_font_path="/nonexistent/DejaVuSans.ttf")
    img = Image.new("RGB", (600, 400), (180, 180, 180))
    rendered = render_slide(
        "single",
        [img],
        dt,
        "2026/05/IMG_0001.jpg",
        location="St Ives, United Kingdom",
        config=cfg,
    )
    assert rendered.size == (1920, 1200)
    top_px = rendered.getpixel((960, 20))
    bottom_px = rendered.getpixel((960, 1190))
    assert isinstance(top_px, tuple) and isinstance(bottom_px, tuple)
    assert bottom_px[0] < top_px[0]


def test_caption_lines_and_render_key_support_cross_year_secondary_date() -> None:
    dt_2022 = datetime(2022, 5, 15, 14, 0, 0)
    dt_2026 = datetime(2026, 5, 18, 16, 0, 0)

    # Different years render chronological "earlier · later" date line with location underneath
    assert caption_lines(
        dt_2022,
        "2022/05/IMG_1.jpg",
        location="St Ives, United Kingdom",
        captured_at_secondary=dt_2026,
    ) == ("15 May 2022 \u00b7 18 May 2026", "St Ives, United Kingdom")

    # Even if passed reversed, chronological order is preserved
    assert caption_lines(
        dt_2026,
        "2026/05/IMG_2.jpg",
        location="St Ives, United Kingdom",
        captured_at_secondary=dt_2022,
    ) == ("15 May 2022 \u00b7 18 May 2026", "St Ives, United Kingdom")

    # Same year stays a single date line (existing behavior preserved)
    assert caption_lines(
        dt_2026,
        "2026/05/IMG_2.jpg",
        location="St Ives, United Kingdom",
        captured_at_secondary=datetime(2026, 5, 19, 10, 0, 0),
    ) == ("18 May 2026", "St Ives, United Kingdom")

    # render_key invalidates when caption_date_secondary_iso is added or changed
    k_single_date = render_key(
        "pair",
        ["a.jpg", "b.jpg"],
        ['"e1"', '"e2"'],
        "2022-05-15",
        caption_location="St Ives, United Kingdom",
    )
    k_cross_year = render_key(
        "pair",
        ["a.jpg", "b.jpg"],
        ['"e1"', '"e2"'],
        "2022-05-15",
        caption_date_secondary_iso="2026-05-18",
        caption_location="St Ives, United Kingdom",
    )
    assert k_single_date != k_cross_year

    # render_slide accepts captured_at_secondary for pair slides
    cfg = DisplayConfig(caption_font_path="/nonexistent/DejaVuSans.ttf")
    left = Image.new("RGB", (600, 900), (140, 140, 140))
    right = Image.new("RGB", (600, 900), (160, 160, 160))
    rendered = render_slide(
        "pair",
        [left, right],
        dt_2022,
        "2022/05/IMG_1.jpg",
        location="St Ives, United Kingdom",
        captured_at_secondary=dt_2026,
        config=cfg,
    )
    assert rendered.size == (1920, 1200)
