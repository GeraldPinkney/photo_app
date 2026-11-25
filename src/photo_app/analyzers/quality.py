"""Stage 1 pure-Pillow image quality metrics, display admission, and backdrop routing."""

from __future__ import annotations

from collections.abc import Mapping

from PIL import Image, ImageFilter, ImageStat

from photo_app.models import AdmissionConfig, QualityReport, RejectReason

DEFAULT_ADMISSION_CONFIG = AdmissionConfig()
_LAPLACIAN_KERNEL = ImageFilter.Kernel((3, 3), (0, -1, 0, -1, 4, -1, 0, -1, 0), scale=1)
_SHARPNESS_LONG_SIDE = 256


def mean_luma(image: Image.Image) -> float:
    """Measure average greyscale brightness (0..255)."""
    grey = image.convert("L")
    return float(ImageStat.Stat(grey).mean[0])


def sharpness(image: Image.Image) -> float:
    """Estimate focus using 4-neighbour Laplacian variance at a fixed 256 px long side."""
    grey = image.convert("L")
    width, height = grey.size
    if width >= height:
        target_size = (_SHARPNESS_LONG_SIDE, max(1, round(height * _SHARPNESS_LONG_SIDE / width)))
    else:
        target_size = (max(1, round(width * _SHARPNESS_LONG_SIDE / height)), _SHARPNESS_LONG_SIDE)
    if grey.size != target_size:
        grey = grey.resize(target_size, Image.Resampling.LANCZOS)
    laplacian = grey.filter(_LAPLACIAN_KERNEL)
    return float(ImageStat.Stat(laplacian).var[0])


def sharpness_weights(values: Mapping[str, float]) -> dict[str, float]:
    """Map raw sharpness values to tie-safe average-rank percentiles in ``[0.6, 1.0]``."""
    total = len(values)
    if total == 0:
        return {}
    if total == 1:
        only_name = next(iter(values))
        return {only_name: 1.0}

    ordered = sorted(values.items(), key=lambda item: (item[1], item[0]))
    weights: dict[str, float] = {}
    idx = 0
    while idx < total:
        group_end = idx + 1
        while group_end < total and ordered[group_end][1] == ordered[idx][1]:
            group_end += 1
        mean_rank = (idx + group_end - 1) / 2.0
        percentile = mean_rank / (total - 1)
        weight = 0.6 + 0.4 * percentile
        for pos in range(idx, group_end):
            weights[ordered[pos][0]] = weight
        idx = group_end
    return weights


def needs_backdrop(
    width: int,
    height: int,
    config: AdmissionConfig = DEFAULT_ADMISSION_CONFIG,
) -> bool:
    """Return True when a photo requires backdrop treatment instead of full-bleed cover."""
    if width <= 0 or height <= 0:
        raise ValueError("width and height must be positive")
    return (
        max(width, height) < config.cover_min_long_side
        or (width / height) > config.single_max_aspect
    )


def admission_reject(
    rel_path: str,
    width: int,
    height: int,
    luma: float,
    config: AdmissionConfig = DEFAULT_ADMISSION_CONFIG,
) -> RejectReason | None:
    """Return a rejection reason if a photo fails display admission rules, else ``None``."""
    if width <= 0 or height <= 0:
        return "too_small"
    if max(width, height) < config.min_long_side:
        return "too_small"
    aspect = width / height
    if aspect < config.min_aspect or aspect > config.max_aspect:
        return "aspect"

    lower_path = rel_path.lower()
    is_screen_ext = bool(config.screenshot_extensions) and lower_path.endswith(
        config.screenshot_extensions
    )
    is_white_target = (
        abs(aspect - config.screenshot_target_aspect) <= config.screenshot_aspect_tolerance
        and luma >= config.screenshot_min_luma
    )
    if is_screen_ext or is_white_target:
        return "screenshot"
    return None


def analyze_quality(
    image: Image.Image,
    *,
    rel_path: str,
    config: AdmissionConfig = DEFAULT_ADMISSION_CONFIG,
) -> QualityReport:
    """Compute Stage 1 quality metrics, admission status, and backdrop routing for an image."""
    width, height = image.size
    luma_val = mean_luma(image)
    sharpness_val = sharpness(image)
    reject_reason = admission_reject(rel_path, width, height, luma_val, config=config)
    backdrop = needs_backdrop(width, height, config=config)
    return QualityReport(
        width=width,
        height=height,
        luma=luma_val,
        sharpness=sharpness_val,
        sharpness_weight=None,
        admission_reject=reject_reason,
        needs_backdrop=backdrop,
    )
