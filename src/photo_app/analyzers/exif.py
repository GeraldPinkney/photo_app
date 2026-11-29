"""Stage 1 EXIF capture metadata, upright orientation, and RGB normalization."""

from __future__ import annotations

import importlib
import math
import re
from collections.abc import Mapping, Sequence
from datetime import datetime
from pathlib import Path, PurePosixPath
from typing import Any

from PIL import Image, ImageOps

from photo_app.models import DateSource, ExifMetadata

_EXIF_IFD_TAG = 0x8769
_GPS_IFD_TAG = 0x8825
_EXIF_DATETIME_ORIGINAL_TAG = 36867
_EXIF_DATETIME_TAG = 306
_EXIF_MAKE_TAG = 271
_EXIF_MODEL_TAG = 272
_EXIF_ORIENTATION_TAG = 274

_GPS_LAT_REF_TAG = 1
_GPS_LAT_TAG = 2
_GPS_LON_REF_TAG = 3
_GPS_LON_TAG = 4

# Optional 10-hex cache prefix, then YY-MM-DD[ _]HH-MM-SS (e.g. Nextcloud iOS uploads).
_SHORT_YEAR_RE = re.compile(
    r"^(?:[0-9a-f]{10}-)?(\d{2})-(\d{2})-(\d{2})[ _](\d{2})-(\d{2})-(\d{2})(?:\D|$)"
)
# Four-digit year: YYYY-MM-DD[ _]HH-MM-SS (with optional cache prefix).
_ISO_FILENAME_RE = re.compile(
    r"^(?:[0-9a-f]{10}-)?(\d{4})-(\d{2})-(\d{2})[ _](\d{2})-(\d{2})-(\d{2})(?:\D|$)"
)
# Compact phone camera names: IMG_20250615_143022, PXL_20241225_091500123, 20250615_143022.
_COMPACT_FILENAME_RE = re.compile(
    r"^(?:(?:IMG|PXL|VID|MVIMG)_)?(\d{4})(\d{2})(\d{2})_(\d{2})(\d{2})(\d{2})(?:\D|\d|$)"
)
# Folder-segment date patterns (parent directories only; bare YYYY/ stays undated).
_FOLDER_YMD_RE = re.compile(r"(?<!\d)((?:19|20)\d{2})[-_](\d{2})[-_](\d{2})(?!\d)")
_FOLDER_YM_RE = re.compile(r"(?<!\d)((?:19|20)\d{2})[-_](\d{2})(?![-_]\d)(?!\d)")
_YEAR_SEG_RE = re.compile(r"^(?:19|20)\d{2}$")
_TWO_DIGIT_SEG_RE = re.compile(r"^\d{2}$")

_heif_registered: bool | None = None


def register_heif_opener() -> bool:
    """Lazily register ``pillow_heif`` with Pillow if installed.

    Returns ``True`` when HEIF/HEIC decoding is available, ``False`` otherwise.
    """
    global _heif_registered
    if _heif_registered is not None:
        return _heif_registered
    try:
        heif_module = importlib.import_module("pillow_heif")
    except ImportError:
        _heif_registered = False
        return False
    register_fn = getattr(heif_module, "register_heif_opener", None)
    if callable(register_fn):
        register_fn()
        _heif_registered = True
    else:
        _heif_registered = False
    return _heif_registered


def _clean_text(raw: object) -> str | None:
    if isinstance(raw, bytes):
        raw = raw.decode("ascii", errors="ignore")
    if not isinstance(raw, str):
        return None
    cleaned = raw.strip().rstrip("\x00").strip()
    return cleaned or None


def parse_exif_datetime(raw: object) -> datetime | None:
    """Parse an EXIF timestamp string or null-terminated bytes into naive ``datetime``."""
    cleaned = _clean_text(raw)
    if cleaned is None:
        return None
    try:
        return datetime.strptime(cleaned, "%Y:%m:%d %H:%M:%S")
    except ValueError:
        return None


def parse_filename_timestamp(name: str) -> datetime | None:
    """Extract a naive local capture timestamp from common phone/cache filenames."""
    base_name = Path(name).name

    for pattern, year_offset in (
        (_ISO_FILENAME_RE, 0),
        (_SHORT_YEAR_RE, 2000),
        (_COMPACT_FILENAME_RE, 0),
    ):
        match = pattern.match(base_name)
        if not match:
            continue
        year, month, day, hour, minute, second = (int(part) for part in match.groups())
        try:
            return datetime(year + year_offset, month, day, hour, minute, second)
        except ValueError:
            return None
    return None


def parse_folder_date(path_hint: str) -> datetime | None:
    """Inherit a date-only midnight ``datetime`` from date-shaped parent folder segments.

    Precedence (most specific wins; deepest parent wins on ties):
      1. Full date in a parent segment (``YYYY-MM-DD`` / ``YYYY_MM_DD``, e.g.
         ``2024/2024-06-21 Family/``) or slash hierarchy (``YYYY/MM/DD``).
      2. Year-month in a parent segment (``YYYY-MM`` / ``YYYY_MM``) or slash hierarchy
         (``YYYY/MM``), resolved to day ``1`` of that month.
    Bare year folders such as ``2024/Holiday/`` return ``None`` rather than guessing a month.
    """
    normalized = path_hint.replace("\\", "/")
    parent_parts = [
        part for part in PurePosixPath(normalized).parent.parts if part not in ("", ".", "/")
    ]
    if not parent_parts:
        return None

    # Tier 1: full YYYY-MM-DD / YYYY_MM_DD segment or YYYY/MM/DD hierarchy (deepest wins).
    for idx in range(len(parent_parts) - 1, -1, -1):
        seg = parent_parts[idx]
        matches = list(_FOLDER_YMD_RE.finditer(seg))
        for match in reversed(matches):
            year, month, day = (int(group) for group in match.groups())
            try:
                return datetime(year, month, day)
            except ValueError:
                continue
        if idx >= 2:
            y_seg, m_seg, d_seg = parent_parts[idx - 2], parent_parts[idx - 1], seg
            if (
                _YEAR_SEG_RE.match(y_seg)
                and _TWO_DIGIT_SEG_RE.match(m_seg)
                and _TWO_DIGIT_SEG_RE.match(d_seg)
            ):
                try:
                    return datetime(int(y_seg), int(m_seg), int(d_seg))
                except ValueError:
                    pass

    # Tier 2: month-level YYYY-MM / YYYY_MM segment or YYYY/MM hierarchy -> day 1 (deepest wins).
    for idx in range(len(parent_parts) - 1, -1, -1):
        seg = parent_parts[idx]
        matches = list(_FOLDER_YM_RE.finditer(seg))
        for match in reversed(matches):
            year, month = (int(group) for group in match.groups())
            try:
                return datetime(year, month, 1)
            except ValueError:
                continue
        if idx >= 1:
            y_seg, m_seg = parent_parts[idx - 1], seg
            if _YEAR_SEG_RE.match(y_seg) and _TWO_DIGIT_SEG_RE.match(m_seg):
                try:
                    return datetime(int(y_seg), int(m_seg), 1)
                except ValueError:
                    pass

    return None


def _rational_to_float(value: Any) -> float | None:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        result = float(value)
    elif isinstance(value, Sequence) and not isinstance(value, (str, bytes)) and len(value) == 2:
        try:
            num = float(value[0])
            den = float(value[1])
            if den == 0.0:
                return None
            result = num / den
        except (TypeError, ValueError):
            return None
    else:
        try:
            result = float(value)
        except (TypeError, ValueError, ZeroDivisionError):
            return None

    if math.isnan(result) or math.isinf(result):
        return None
    return result


def _parse_gps_coord(raw_dms: object, raw_ref: object, *, max_abs: float) -> float | None:
    ref = _clean_text(raw_ref)
    if ref is None:
        return None
    ref_upper = ref.upper()
    if ref_upper not in ("N", "S", "E", "W"):
        return None
    if not isinstance(raw_dms, Sequence) or isinstance(raw_dms, (str, bytes)) or len(raw_dms) != 3:
        return None

    parts = [_rational_to_float(item) for item in raw_dms]
    if any(part is None for part in parts):
        return None
    deg, minutes, seconds = (parts[0], parts[1], parts[2])
    assert deg is not None and minutes is not None and seconds is not None
    decimal = deg + (minutes / 60.0) + (seconds / 3600.0)
    decimal = -abs(decimal) if ref_upper in ("S", "W") else abs(decimal)
    if abs(decimal) > max_abs:
        return None
    return decimal


def to_rgb(image: Image.Image) -> Image.Image:
    """Normalize an image to RGB, flattening any alpha channel onto solid black."""
    if image.mode == "RGB":
        return image
    if image.mode in ("RGBA", "LA", "PA") or (image.mode == "P" and "transparency" in image.info):
        rgba = image.convert("RGBA")
        background = Image.new("RGB", rgba.size, (0, 0, 0))
        background.paste(rgba, mask=rgba.split()[3])
        return background
    return image.convert("RGB")


def _extract_fields_from_exif(
    exif: Image.Exif | None,
    *,
    name_hint: str,
    width: int | None,
    height: int | None,
) -> ExifMetadata:
    captured_at: datetime | None = None
    date_source: DateSource | None = None
    orientation: int | None = None
    camera_make: str | None = None
    camera_model: str | None = None
    latitude: float | None = None
    longitude: float | None = None

    if exif:
        try:
            exif_ifd: Mapping[int, Any] = exif.get_ifd(_EXIF_IFD_TAG)
        except Exception:
            exif_ifd = {}
        captured_at = parse_exif_datetime(exif_ifd.get(_EXIF_DATETIME_ORIGINAL_TAG))
        if captured_at is None:
            captured_at = parse_exif_datetime(exif.get(_EXIF_DATETIME_TAG))
        if captured_at is not None:
            date_source = "exif"

        raw_orientation = exif.get(_EXIF_ORIENTATION_TAG)
        if isinstance(raw_orientation, int) and not isinstance(raw_orientation, bool):
            orientation = raw_orientation

        camera_make = _clean_text(exif.get(_EXIF_MAKE_TAG))
        camera_model = _clean_text(exif.get(_EXIF_MODEL_TAG))

        try:
            gps_ifd: Mapping[int, Any] = exif.get_ifd(_GPS_IFD_TAG)
        except Exception:
            gps_ifd = {}
        if gps_ifd:
            latitude = _parse_gps_coord(
                gps_ifd.get(_GPS_LAT_TAG),
                gps_ifd.get(_GPS_LAT_REF_TAG),
                max_abs=90.0,
            )
            longitude = _parse_gps_coord(
                gps_ifd.get(_GPS_LON_TAG),
                gps_ifd.get(_GPS_LON_REF_TAG),
                max_abs=180.0,
            )

    if captured_at is None:
        captured_at = parse_filename_timestamp(name_hint)
        if captured_at is not None:
            date_source = "filename"

    if captured_at is None:
        captured_at = parse_folder_date(name_hint)
        if captured_at is not None:
            date_source = "folder"

    return ExifMetadata(
        captured_at=captured_at,
        date_source=date_source,
        width=width,
        height=height,
        orientation=orientation,
        camera_make=camera_make,
        camera_model=camera_model,
        latitude=latitude,
        longitude=longitude,
    )


def load_upright_rgb(path: Path) -> Image.Image:
    """Open an image, orient upright via EXIF transpose, and normalize to RGB."""
    register_heif_opener()
    opened = Image.open(path)
    transposed: Image.Image | None = None
    rgb: Image.Image | None = None
    try:
        transposed = ImageOps.exif_transpose(opened)
        rgb = to_rgb(transposed)
        rgb.load()
        if rgb is opened:
            return opened.copy()
        return rgb
    finally:
        if transposed is not None and transposed is not opened and transposed is not rgb:
            transposed.close()
        opened.close()


def extract_exif_and_image(
    source: Path | bytes,
    *,
    name_hint: str | None = None,
) -> tuple[ExifMetadata, Image.Image | None, str | None]:
    """Decode ``source`` (file path or raw bytes) once to return EXIF metadata and upright RGB.

    Never raises on corrupt or missing inputs; returns ``(meta, None, error)``
    with filename-fallback ``captured_at`` preserved when possible.
    """
    import io

    hint = name_hint if name_hint is not None else (source.name if isinstance(source, Path) else "")
    register_heif_opener()
    opened: Image.Image | None = None
    transposed: Image.Image | None = None
    rgb: Image.Image | None = None
    try:
        opened = Image.open(io.BytesIO(source)) if isinstance(source, bytes) else Image.open(source)
        raw_exif = opened.getexif()
        transposed = ImageOps.exif_transpose(opened)
        rgb = to_rgb(transposed)
        rgb.load()
        if rgb is opened:
            rgb = opened.copy()
        meta = _extract_fields_from_exif(
            raw_exif,
            name_hint=hint,
            width=rgb.width,
            height=rgb.height,
        )
        return meta, rgb, None
    except Exception as exc:
        meta = _extract_fields_from_exif(None, name_hint=hint, width=None, height=None)
        error_msg = str(exc) or type(exc).__name__
        return meta, None, error_msg
    finally:
        if transposed is not None and transposed is not opened and transposed is not rgb:
            transposed.close()
        if opened is not None:
            opened.close()


def extract_exif(path: Path, *, name_hint: str | None = None) -> ExifMetadata:
    """Extract capture metadata and upright dimensions from ``path``.

    Resolution order for ``captured_at`` (recorded in ``date_source``):
      1. Exif Sub-IFD ``0x8769`` ``DateTimeOriginal`` (36867) -> ``"exif"``
      2. IFD0 ``DateTime`` (306) -> ``"exif"``
      3. Phone/cache filename timestamp -> ``"filename"``
      4. Date-shaped parent folder in ``name_hint`` (``YYYY-MM-DD``/``YYYY/MM/DD``, then
         ``YYYY-MM``/``YYYY/MM`` -> day 1; bare ``YYYY/`` stays undated) -> ``"folder"``

    File or WebDAV ``mtime`` is never used. Never raises on corrupt, EXIF-less, or missing files.
    """
    hint = name_hint if name_hint is not None else path.name
    register_heif_opener()
    try:
        with Image.open(path) as opened:
            raw_exif = opened.getexif()
            transposed = ImageOps.exif_transpose(opened)
            try:
                width, height = transposed.size
            finally:
                if transposed is not opened:
                    transposed.close()
            return _extract_fields_from_exif(
                raw_exif,
                name_hint=hint,
                width=width,
                height=height,
            )
    except Exception:
        return _extract_fields_from_exif(None, name_hint=hint, width=None, height=None)
