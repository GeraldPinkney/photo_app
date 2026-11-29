"""Pure Waveshare 10-inch 1920x1200 slide renderer: cover, backdrop, diptych, captions, JPEG."""

from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path, PurePosixPath
from typing import Literal

from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageFont, ImageOps

from photo_app.analyzers.exif import to_rgb

FORMAT_VERSION = 1
CANVAS = (1920, 1200)
DIPTYCH_GUTTER = 8
DIPTYCH_HALF = 956  # (1920 - 8) // 2 so 956 + 8 + 956 == 1920
COVER_CENTRE = (0.5, 0.42)  # 42% from top: heads survive vertical cropping
BACKDROP_BLUR_RADIUS = 48
BACKDROP_BRIGHTNESS = 0.55
BACKDROP_SUBJECT_HEIGHT_RATIO = 0.70
CAPTION_INSET = 56
CAPTION_FONT_SIZE = 38
CAPTION_FONT_PATH = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
CAPTION_FILL = (255, 255, 255)
CAPTION_FILL_ALPHA = round(255 * 0.92)
CAPTION_SHADOW_OFFSET = 2
CAPTION_SHADOW_ALPHA = 102  # 40% black
SCRIM_HEIGHT_RATIO = 0.16
SCRIM_MAX_ALPHA = 115  # 45% black at the bottom edge
JPEG_QUALITY = 82
JPEG_QUALITY_FALLBACK = 72
JPEG_MAX_BYTES = 1_200_000

_MONTH_NAMES = (
    "",
    "January",
    "February",
    "March",
    "April",
    "May",
    "June",
    "July",
    "August",
    "September",
    "October",
    "November",
    "December",
)
_GENERIC_FOLDERS = frozenset({"photos", "camera", "dcim", "screenshots"})
_DATE_FOLDER_RE = re.compile(r"^[0-9]{4}(/[0-9]{2})*$")


@dataclass(frozen=True, slots=True)
class DisplayConfig:
    """Configurable slide rendering parameters defaulting to Waveshare 10.1" 1920x1200 specs."""

    width: int = CANVAS[0]
    height: int = CANVAS[1]
    diptych_gutter: int = DIPTYCH_GUTTER
    cover_centre: tuple[float, float] = COVER_CENTRE
    backdrop_blur_radius: float = BACKDROP_BLUR_RADIUS
    backdrop_brightness: float = BACKDROP_BRIGHTNESS
    backdrop_subject_height_ratio: float = BACKDROP_SUBJECT_HEIGHT_RATIO
    caption_inset: int = CAPTION_INSET
    caption_font_size: int = CAPTION_FONT_SIZE
    caption_font_path: str = CAPTION_FONT_PATH
    caption_fill: tuple[int, int, int] = CAPTION_FILL
    caption_fill_alpha: int = CAPTION_FILL_ALPHA
    caption_shadow_offset: int = CAPTION_SHADOW_OFFSET
    caption_shadow_alpha: int = CAPTION_SHADOW_ALPHA
    scrim_height_ratio: float = SCRIM_HEIGHT_RATIO
    scrim_max_alpha: int = SCRIM_MAX_ALPHA
    jpeg_quality: int = JPEG_QUALITY
    jpeg_quality_fallback: int = JPEG_QUALITY_FALLBACK
    jpeg_max_bytes: int = JPEG_MAX_BYTES
    format_version: int = FORMAT_VERSION

    def __post_init__(self) -> None:
        if self.width <= 0 or self.height <= 0:
            raise ValueError("Display width and height must be positive")
        if self.diptych_gutter < 0 or self.diptych_gutter >= self.width:
            raise ValueError("diptych_gutter must be in [0, width)")
        if not (1 <= self.jpeg_quality <= 100) or not (1 <= self.jpeg_quality_fallback <= 100):
            raise ValueError("JPEG qualities must be in [1, 100]")
        if self.jpeg_max_bytes <= 0:
            raise ValueError("jpeg_max_bytes must be positive")

    @property
    def canvas(self) -> tuple[int, int]:
        """Target ``(width, height)`` canvas size."""
        return (self.width, self.height)

    @property
    def diptych_half(self) -> int:
        """Width of each side-by-side portrait pane so ``2 * half + gutter <= width``."""
        return (self.width - self.diptych_gutter) // 2


DEFAULT_DISPLAY_CONFIG = DisplayConfig()


def cover_box(
    src_size: tuple[int, int],
    dst_size: tuple[int, int],
    centring: tuple[float, float],
) -> tuple[int, int, int, int]:
    """Compute the integer source crop rectangle ``ImageOps.fit`` uses without exceeding source."""
    src_w, src_h = src_size
    dst_w, dst_h = dst_size
    if src_w <= 0 or src_h <= 0 or dst_w <= 0 or dst_h <= 0:
        raise ValueError("source and destination dimensions must be positive")
    cx = max(0.0, min(1.0, centring[0]))
    cy = max(0.0, min(1.0, centring[1]))

    src_ratio = src_w / src_h
    dst_ratio = dst_w / dst_h
    if src_ratio >= dst_ratio:
        crop_w = min(src_w, max(1, round(dst_ratio * src_h)))
        crop_h = src_h
    else:
        crop_w = src_w
        crop_h = min(src_h, max(1, round(src_w / dst_ratio)))

    left = max(0, min(src_w - crop_w, round((src_w - crop_w) * cx)))
    top = max(0, min(src_h - crop_h, round((src_h - crop_h) * cy)))
    return (left, top, left + crop_w, top + crop_h)


def cover(
    image: Image.Image,
    *,
    config: DisplayConfig = DEFAULT_DISPLAY_CONFIG,
) -> Image.Image:
    """Scale and head-safe crop ``image`` to fill ``config.canvas``."""
    rgb = to_rgb(image)
    return ImageOps.fit(
        rgb,
        config.canvas,
        method=Image.Resampling.LANCZOS,
        centering=config.cover_centre,
    )


def backdrop(
    image: Image.Image,
    *,
    config: DisplayConfig = DEFAULT_DISPLAY_CONFIG,
) -> Image.Image:
    """Render a dimmed blurred cover base with the full subject centered at 70% canvas height."""
    rgb = to_rgb(image)
    base = cover(rgb, config=config).filter(ImageFilter.GaussianBlur(config.backdrop_blur_radius))
    base = ImageEnhance.Brightness(base).enhance(config.backdrop_brightness)

    ratio = max(0.0, min(1.0, config.backdrop_subject_height_ratio))
    target_h = max(1, round(config.height * ratio))
    target_w = max(1, round(rgb.width * (target_h / rgb.height)))
    if target_w > config.width:
        scale = config.width / target_w
        target_w = config.width
        target_h = max(1, round(target_h * scale))
    subject = rgb.resize((target_w, target_h), Image.Resampling.LANCZOS)

    x = (config.width - target_w) // 2
    y = (config.height - target_h) // 2
    base.paste(subject, (x, y))
    return base


def diptych(
    left: Image.Image,
    right: Image.Image,
    *,
    config: DisplayConfig = DEFAULT_DISPLAY_CONFIG,
) -> Image.Image:
    """Compose two portraits side-by-side on ``config.canvas`` separated by a pure black gutter."""
    half_w = config.diptych_half
    canvas = Image.new("RGB", config.canvas, (0, 0, 0))
    left_half = ImageOps.fit(
        to_rgb(left),
        (half_w, config.height),
        method=Image.Resampling.LANCZOS,
        centering=config.cover_centre,
    )
    right_half = ImageOps.fit(
        to_rgb(right),
        (half_w, config.height),
        method=Image.Resampling.LANCZOS,
        centering=config.cover_centre,
    )
    canvas.paste(left_half, (0, 0))
    canvas.paste(right_half, (half_w + config.diptych_gutter, 0))
    return canvas


def place_name(rel_path: str) -> str | None:
    """Return the folder name as a display label, or ``None`` for root/date/generic paths."""
    cleaned = rel_path.lstrip("/")
    if not cleaned:
        return None
    parent = PurePosixPath(cleaned).parent
    parent_str = parent.as_posix()
    if not parent_str or parent_str == ".":
        return None
    if _DATE_FOLDER_RE.match(parent_str):
        return None
    segment = parent.name
    if not segment or segment.lower() in _GENERIC_FOLDERS:
        return None
    return segment


def _format_caption_date(dt: datetime) -> str:
    return f"{dt.day} {_MONTH_NAMES[dt.month]} {dt.year}"


def caption_lines(
    captured_at: datetime | None,
    rel_path: str,
    *,
    location: str | None = None,
    captured_at_secondary: datetime | None = None,
) -> tuple[str, ...]:
    """Return locale-independent date and optional place caption lines.

    When ``location`` (e.g. resolved from EXIF GPS) is supplied it takes precedence over
    folder-derived :func:`place_name`, and even undated photos display their resolved location.
    When ``captured_at_secondary`` is supplied from a different year (e.g. a cross-year
    same-location diptych), the date line formats both dates chronologically as
    ``"D Mon YYYY · D Mon YYYY"``.
    """
    cleaned_loc = location.strip() if location else ""
    if captured_at is None:
        return (cleaned_loc,) if cleaned_loc else ()
    if captured_at_secondary is not None and captured_at_secondary.year != captured_at.year:
        first_dt, second_dt = sorted((captured_at, captured_at_secondary))
        date_line = f"{_format_caption_date(first_dt)} \u00b7 {_format_caption_date(second_dt)}"
    else:
        date_line = _format_caption_date(captured_at)
    place = cleaned_loc or place_name(rel_path)
    if place:
        return (date_line, place)
    return (date_line,)


def _load_caption_font(config: DisplayConfig) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    try:
        return ImageFont.truetype(config.caption_font_path, config.caption_font_size)
    except OSError:
        return ImageFont.load_default(size=config.caption_font_size)


def _font_line_height(font: ImageFont.FreeTypeFont | ImageFont.ImageFont) -> int:
    if isinstance(font, ImageFont.FreeTypeFont):
        ascent, descent = font.getmetrics()
        return int(ascent + descent)
    bbox = font.getbbox("Ag")
    return int(bbox[3] - bbox[1])


def draw_caption(
    canvas: Image.Image,
    lines: Sequence[str],
    *,
    config: DisplayConfig = DEFAULT_DISPLAY_CONFIG,
) -> Image.Image:
    """Composite a bottom gradient scrim and shadowed bottom-left caption lines onto ``canvas``."""
    if not lines:
        return canvas

    width, height = canvas.size
    scrim_h = max(1, round(height * config.scrim_height_ratio))
    ramp = Image.new("L", (1, scrim_h))
    ramp.putdata(
        [round(config.scrim_max_alpha * row / max(1, scrim_h - 1)) for row in range(scrim_h)]
    )
    alpha_band = ramp.resize((width, scrim_h), Image.Resampling.NEAREST)
    scrim_band = Image.new("RGBA", (width, scrim_h), (0, 0, 0, 0))
    scrim_band.putalpha(alpha_band)
    scrim_overlay = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    scrim_overlay.paste(scrim_band, (0, height - scrim_h))

    composed = Image.alpha_composite(to_rgb(canvas).convert("RGBA"), scrim_overlay)

    font = _load_caption_font(config)
    line_height = _font_line_height(font)
    shadow_overlay = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    shadow_draw = ImageDraw.Draw(shadow_overlay)
    text_overlay = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    text_draw = ImageDraw.Draw(text_overlay)
    shadow_fill = (0, 0, 0, config.caption_shadow_alpha)
    text_fill = (*config.caption_fill, config.caption_fill_alpha)

    total_lines = len(lines)
    for idx, line in enumerate(lines):
        y = height - config.caption_inset - (total_lines - idx) * line_height
        shadow_draw.text(
            (
                config.caption_inset + config.caption_shadow_offset,
                y + config.caption_shadow_offset,
            ),
            line,
            font=font,
            fill=shadow_fill,
        )
        text_draw.text((config.caption_inset, y), line, font=font, fill=text_fill)

    composed = Image.alpha_composite(composed, shadow_overlay)
    composed = Image.alpha_composite(composed, text_overlay)
    return composed.convert("RGB")


def render_slide(
    kind: Literal["single", "pair", "backdrop"],
    images: Sequence[Image.Image],
    captured_at: datetime | None,
    rel_path: str,
    *,
    location: str | None = None,
    captured_at_secondary: datetime | None = None,
    config: DisplayConfig = DEFAULT_DISPLAY_CONFIG,
) -> Image.Image:
    """Render a full RGB slide of ``config.canvas`` dimensions and apply its caption once."""
    if kind == "single":
        if len(images) != 1:
            raise ValueError(f"single slide requires 1 image, got {len(images)}")
        canvas = cover(images[0], config=config)
    elif kind == "backdrop":
        if len(images) != 1:
            raise ValueError(f"backdrop slide requires 1 image, got {len(images)}")
        canvas = backdrop(images[0], config=config)
    elif kind == "pair":
        if len(images) != 2:
            raise ValueError(f"pair slide requires 2 images, got {len(images)}")
        canvas = diptych(images[0], images[1], config=config)
    else:
        raise ValueError(f"unknown slide kind: {kind!r}")

    return draw_caption(
        canvas,
        caption_lines(
            captured_at,
            rel_path,
            location=location,
            captured_at_secondary=captured_at_secondary,
        ),
        config=config,
    )


def slide_name(kind: str, cache_names: Sequence[str]) -> str:
    """Return the deterministic output JPEG filename for a rendered slide."""
    if kind in ("single", "backdrop"):
        if len(cache_names) != 1:
            raise ValueError(f"{kind} slide requires 1 cache_name, got {len(cache_names)}")
        name = cache_names[0]
        if not name:
            raise ValueError("cache_name must be non-empty")
        return name
    if kind == "pair":
        if len(cache_names) != 2:
            raise ValueError(f"pair slide requires 2 cache_names, got {len(cache_names)}")
        if not cache_names[0] or not cache_names[1]:
            raise ValueError("cache_name must be non-empty")
        first, second = sorted(cache_names)
        return f"pair-{first[:10]}-{second[:10]}.jpg"
    raise ValueError(f"unknown slide kind: {kind!r}")


def render_key(
    kind: str,
    names: Sequence[str],
    etags: Sequence[str],
    caption_date_iso: str | None,
    *,
    caption_location: str | None = None,
    caption_date_secondary_iso: str | None = None,
    format_version: int = FORMAT_VERSION,
) -> str:
    """Return a deterministic SHA-256 cache key covering inputs, etags, dates, and location."""
    parts: list[object] = [format_version, kind, list(names), list(etags), caption_date_iso]
    cleaned_loc = caption_location.strip() if caption_location else ""
    if cleaned_loc:
        parts.append(cleaned_loc)
    cleaned_secondary = caption_date_secondary_iso.strip() if caption_date_secondary_iso else ""
    if cleaned_secondary:
        parts.append(f"date2:{cleaned_secondary}")
    payload = json.dumps(parts, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def save_jpeg(
    image: Image.Image,
    path: Path,
    *,
    config: DisplayConfig = DEFAULT_DISPLAY_CONFIG,
) -> int:
    """Atomically write an RGB image as a stripped progressive 4:2:0 JPEG and return byte size."""
    path.parent.mkdir(parents=True, exist_ok=True)
    rgb = to_rgb(image)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as tmp_file:
            tmp_path = Path(tmp_file.name)
        rgb.save(
            tmp_path,
            format="JPEG",
            quality=config.jpeg_quality,
            progressive=True,
            subsampling="4:2:0",
            optimize=True,
        )
        size = tmp_path.stat().st_size
        if size > config.jpeg_max_bytes:
            rgb.save(
                tmp_path,
                format="JPEG",
                quality=config.jpeg_quality_fallback,
                progressive=True,
                subsampling="4:2:0",
                optimize=True,
            )
            size = tmp_path.stat().st_size
        os.replace(tmp_path, path)
        tmp_path = None
        return size
    finally:
        if rgb is not image:
            rgb.close()
        if tmp_path is not None and tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
