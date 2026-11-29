from __future__ import annotations

import os
import sys
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import pytest
from PIL import Image

from photo_app.analyzers import exif as exif_mod
from photo_app.analyzers.exif import (
    extract_exif,
    load_upright_rgb,
    parse_exif_datetime,
    parse_filename_timestamp,
    register_heif_opener,
    to_rgb,
)

EXIF_IFD_TAG = 0x8769
GPS_IFD_TAG = 0x8825
DATETIME_ORIGINAL_TAG = 36867
DATETIME_TAG = 306
MAKE_TAG = 271
MODEL_TAG = 272
ORIENTATION_TAG = 274


def _save_jpeg(
    path: Path,
    size: tuple[int, int] = (200, 100),
    *,
    exif: Image.Exif | None = None,
) -> Path:
    img = Image.new("RGB", size, color=(64, 128, 192))
    if exif is not None:
        img.save(path, format="JPEG", exif=exif)
    else:
        img.save(path, format="JPEG")
    return path


def test_extract_exif_prefers_sub_ifd_datetime_original_over_ifd0_datetime(
    tmp_path: Path,
) -> None:
    exif = Image.Exif()
    exif[DATETIME_TAG] = "2025:01:02 03:04:05"
    exif.get_ifd(EXIF_IFD_TAG)[DATETIME_ORIGINAL_TAG] = "2023:08:19 14:22:33"
    exif[MAKE_TAG] = "Canon\x00"
    exif[MODEL_TAG] = "EOS R6 "

    path = _save_jpeg(tmp_path / "photo.jpg", size=(320, 240), exif=exif)
    meta = extract_exif(path)

    assert meta.captured_at == datetime(2023, 8, 19, 14, 22, 33)
    assert meta.width == 320
    assert meta.height == 240
    assert meta.camera_make == "Canon"
    assert meta.camera_model == "EOS R6"


def test_extract_exif_falls_back_to_ifd0_datetime(tmp_path: Path) -> None:
    exif = Image.Exif()
    exif[DATETIME_TAG] = "2024:05:10 08:15:00"
    path = _save_jpeg(tmp_path / "ifd0_only.jpg", exif=exif)

    meta = extract_exif(path)
    assert meta.captured_at == datetime(2024, 5, 10, 8, 15, 0)


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        (b"2024:06:20 14:30:45\x00", datetime(2024, 6, 20, 14, 30, 45)),
        ("2024:06:20 14:30:45\x00  ", datetime(2024, 6, 20, 14, 30, 45)),
        (b"\x00\x00", None),
        ("not-a-date", None),
        (12345, None),
    ],
)
def test_parse_exif_datetime_handles_null_terminated_bytes_and_invalid(
    raw: object,
    expected: datetime | None,
) -> None:
    assert parse_exif_datetime(raw) == expected


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("26-10-22 08-45-18 0555.jpg", datetime(2026, 10, 22, 8, 45, 18)),
        ("a1b2c3d4e5-26-10-22_08-45-18_0555.jpg", datetime(2026, 10, 22, 8, 45, 18)),
        ("2025-07-04 19-30-00.jpg", datetime(2025, 7, 4, 19, 30, 0)),
        ("IMG_20250615_143022.jpg", datetime(2025, 6, 15, 14, 30, 22)),
        ("PXL_20241225_091500123.jpg", datetime(2024, 12, 25, 9, 15, 0)),
        ("26-13-40 99-00-00.jpg", None),
        ("penguin-waddle.jpg", None),
    ],
)
def test_parse_filename_timestamp_patterns(name: str, expected: datetime | None) -> None:
    assert parse_filename_timestamp(name) == expected


def test_extract_exif_falls_back_to_filename_and_never_uses_mtime(tmp_path: Path) -> None:
    dated_name = _save_jpeg(tmp_path / "26-10-22 08-45-18 0555.jpg")
    undated_name = _save_jpeg(tmp_path / "penguin-waddle.jpg")

    # Set an explicit modern mtime to confirm mtime is never used as captured_at.
    recent_ts = datetime(2026, 1, 1, 12, 0, 0).timestamp()
    os.utime(undated_name, (recent_ts, recent_ts))

    assert extract_exif(dated_name).captured_at == datetime(2026, 10, 22, 8, 45, 18)
    assert extract_exif(undated_name).captured_at is None


def test_extract_exif_applies_exif_transpose_for_upright_dimensions(tmp_path: Path) -> None:
    exif = Image.Exif()
    exif[ORIENTATION_TAG] = 6  # Rotate 90 CW
    path = _save_jpeg(tmp_path / "rotated.jpg", size=(300, 150), exif=exif)

    meta = extract_exif(path)
    assert meta.orientation == 6
    assert meta.width == 150
    assert meta.height == 300

    with load_upright_rgb(path) as upright:
        assert upright.size == (150, 300)
        assert upright.mode == "RGB"


def test_extract_exif_parses_gps_coordinates_and_ignores_malformed(tmp_path: Path) -> None:
    exif = Image.Exif()
    gps = exif.get_ifd(GPS_IFD_TAG)
    gps[1] = "S"
    gps[2] = (33.0, 52.0, 7.68)
    gps[3] = "E"
    gps[4] = (151.0, 12.0, 33.48)
    path = _save_jpeg(tmp_path / "sydney.jpg", exif=exif)

    meta = extract_exif(path)
    assert meta.latitude == pytest.approx(-33.8688, abs=1e-4)
    assert meta.longitude == pytest.approx(151.2093, abs=1e-4)

    bad_exif = Image.Exif()
    bad_gps = bad_exif.get_ifd(GPS_IFD_TAG)
    bad_gps[1] = "Z"  # invalid hemisphere ref
    bad_gps[2] = (95.0, 0.0, 0.0)  # out of range latitude
    bad_gps[3] = "E"
    bad_gps[4] = (200.0, 0.0, 0.0)  # out of range longitude
    bad_path = _save_jpeg(tmp_path / "bad_gps.jpg", exif=bad_exif)

    bad_meta = extract_exif(bad_path)
    assert bad_meta.latitude is None
    assert bad_meta.longitude is None
    assert exif_mod._parse_gps_coord("malformed", "N", max_abs=90.0) is None
    assert exif_mod._parse_gps_coord(((1, 0), (0, 1), (0, 1)), "N", max_abs=90.0) is None


def test_to_rgb_flattens_alpha_onto_black() -> None:
    rgba = Image.new("RGBA", (4, 4), color=(255, 255, 255, 0))
    rgba.putpixel((0, 0), (200, 100, 50, 255))

    rgb = to_rgb(rgba)
    assert rgb.mode == "RGB"
    assert rgb.getpixel((0, 0)) == (200, 100, 50)
    assert rgb.getpixel((2, 2)) == (0, 0, 0)

    grey = Image.new("L", (4, 4), color=120)
    assert to_rgb(grey).mode == "RGB"


def test_extract_exif_never_raises_on_corrupt_or_missing_files(tmp_path: Path) -> None:
    corrupt = tmp_path / "25-03-14 09-26-53.jpg"
    corrupt.write_bytes(b"not a valid jpeg")

    corrupt_meta = extract_exif(corrupt)
    assert corrupt_meta.width is None
    assert corrupt_meta.height is None
    assert corrupt_meta.captured_at == datetime(2025, 3, 14, 9, 26, 53)

    missing_meta = extract_exif(tmp_path / "missing.jpg")
    assert missing_meta.width is None
    assert missing_meta.captured_at is None


def test_register_heif_opener_is_optional_and_idempotent(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = 0

    def fake_register() -> None:
        nonlocal calls
        calls += 1

    monkeypatch.setattr(exif_mod, "_heif_registered", None)
    monkeypatch.setitem(
        sys.modules,
        "pillow_heif",
        SimpleNamespace(register_heif_opener=fake_register),
    )

    assert register_heif_opener() is True
    assert register_heif_opener() is True
    assert calls == 1

    monkeypatch.setattr(exif_mod, "_heif_registered", None)
    monkeypatch.setitem(sys.modules, "pillow_heif", None)
    assert register_heif_opener() is False


def test_extract_exif_and_image_accepts_raw_bytes_preserving_gps() -> None:
    import io

    from photo_app.analyzers.exif import extract_exif_and_image

    exif = Image.Exif()
    exif.get_ifd(0x8769)[36867] = "2026:05:15 14:30:00"
    gps_ifd = exif.get_ifd(0x8825)
    gps_ifd[1] = "N"
    gps_ifd[2] = (50.0, 12.0, 45.0)
    gps_ifd[3] = "W"
    gps_ifd[4] = (5.0, 28.0, 48.0)

    buf = io.BytesIO()
    Image.new("RGB", (64, 48), color=(40, 120, 180)).save(buf, format="JPEG", exif=exif)
    raw_bytes = buf.getvalue()

    meta, img, err = extract_exif_and_image(raw_bytes, name_hint="2026/05/IMG_0001.jpg")
    assert err is None
    assert img is not None
    img.close()
    assert meta.captured_at == datetime(2026, 5, 15, 14, 30, 0)
    assert meta.date_source == "exif"
    assert meta.latitude == pytest.approx(50.2125, abs=1e-4)
    assert meta.longitude == pytest.approx(-5.48, abs=1e-4)


@pytest.mark.parametrize(
    ("rel_path", "expected"),
    [
        ("2024/2024-06-21 Family/IMG_0001.jpg", datetime(2024, 6, 21, 0, 0, 0)),
        ("2024/06/21/IMG_0001.jpg", datetime(2024, 6, 21, 0, 0, 0)),
        ("2024/06/2024-06-21 Family/IMG_0001.jpg", datetime(2024, 6, 21, 0, 0, 0)),
        ("2024/2024_06_21_Holiday/IMG_0001.jpg", datetime(2024, 6, 21, 0, 0, 0)),
        ("Photos/2023/12/25/2024-06-21 Family/IMG_0001.jpg", datetime(2024, 6, 21, 0, 0, 0)),
        ("2024/06/IMG_0001.jpg", datetime(2024, 6, 1, 0, 0, 0)),
        ("2024/2024-06 Cornwall/IMG_0001.jpg", datetime(2024, 6, 1, 0, 0, 0)),
        ("2024/Holiday/IMG_0001.jpg", None),
        ("2024/IMG_0001.jpg", None),
        ("Holiday/IMG_0001.jpg", None),
        ("2024/2024-02-31 Broken/IMG_0001.jpg", None),
        ("2024/13/IMG_0001.jpg", None),
        ("2024-06-21.jpg", None),
    ],
)
def test_parse_folder_date_patterns(rel_path: str, expected: datetime | None) -> None:
    from photo_app.analyzers.exif import parse_folder_date

    assert parse_folder_date(rel_path) == expected


def test_extract_exif_date_source_precedence_and_folder_fallback(tmp_path: Path) -> None:
    # 1. EXIF wins over both filename timestamp and dated folder
    exif = Image.Exif()
    exif.get_ifd(EXIF_IFD_TAG)[DATETIME_ORIGINAL_TAG] = "2023:08:19 14:22:33"
    exif_path = _save_jpeg(tmp_path / "2025-07-04 19-30-00.jpg", exif=exif)
    exif_meta = extract_exif(exif_path, name_hint="2024/2024-06-21 Family/2025-07-04 19-30-00.jpg")
    assert exif_meta.captured_at == datetime(2023, 8, 19, 14, 22, 33)
    assert exif_meta.date_source == "exif"

    # 2. Filename timestamp wins over dated folder when EXIF is absent
    fname_path = _save_jpeg(tmp_path / "IMG_20250615_143022.jpg")
    fname_meta = extract_exif(
        fname_path, name_hint="2024/2024-06-21 Family/IMG_20250615_143022.jpg"
    )
    assert fname_meta.captured_at == datetime(2025, 6, 15, 14, 30, 22)
    assert fname_meta.date_source == "filename"

    # 3. Folder date inherited when EXIF and filename have no timestamp (mtime still ignored)
    folder_path = _save_jpeg(tmp_path / "IMG_0001.jpg")
    recent_ts = datetime(2026, 11, 29, 12, 0, 0).timestamp()
    os.utime(folder_path, (recent_ts, recent_ts))
    folder_meta = extract_exif(folder_path, name_hint="2024/2024-06-21 Family/IMG_0001.jpg")
    assert folder_meta.captured_at == datetime(2024, 6, 21, 0, 0, 0)
    assert folder_meta.date_source == "folder"

    # 4. Month-only folder resolves to 1st of month with date_source="folder"
    month_meta = extract_exif(folder_path, name_hint="2024/06/IMG_0001.jpg")
    assert month_meta.captured_at == datetime(2024, 6, 1, 0, 0, 0)
    assert month_meta.date_source == "folder"

    # 5. Year-only folder (2024/Holiday/) stays undated with date_source=None
    year_only_meta = extract_exif(folder_path, name_hint="2024/Holiday/IMG_0001.jpg")
    assert year_only_meta.captured_at is None
    assert year_only_meta.date_source is None

    # 6. Corrupt file preserves folder-inherited date and date_source="folder"
    corrupt = tmp_path / "corrupt.jpg"
    corrupt.write_bytes(b"not-a-jpeg")
    corrupt_meta = extract_exif(corrupt, name_hint="2024/2024-06-21 Family/corrupt.jpg")
    assert corrupt_meta.captured_at == datetime(2024, 6, 21, 0, 0, 0)
    assert corrupt_meta.date_source == "folder"
