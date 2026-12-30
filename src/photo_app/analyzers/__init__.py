"""Stage 1 fast local analyzers: EXIF metadata, quality metrics, and burst deduplication."""

from photo_app.analyzers.dedup import (
    DEFAULT_DEDUPLICATION_CONFIG,
    BurstCandidate,
    cluster,
    dhash,
    hamming_distance,
    select_representatives,
)
from photo_app.analyzers.exif import (
    extract_exif,
    extract_exif_and_image,
    load_upright_rgb,
    parse_exif_datetime,
    parse_filename_timestamp,
    parse_folder_date,
    register_heif_opener,
    to_rgb,
)
from photo_app.analyzers.faces import (
    FaceBox,
    FaceSmileAnalyzer,
    OnnxFaceSmileAnalyzer,
    OnnxFaceSmileConfig,
)
from photo_app.analyzers.location import (
    LocationResolver,
    NullLocationResolver,
    OfflineCityLocationResolver,
    default_location_resolver,
)
from photo_app.analyzers.quality import (
    DEFAULT_ADMISSION_CONFIG,
    admission_reject,
    analyze_quality,
    mean_luma,
    needs_backdrop,
    sharpness,
    sharpness_weights,
)

__all__ = [
    "DEFAULT_ADMISSION_CONFIG",
    "DEFAULT_DEDUPLICATION_CONFIG",
    "BurstCandidate",
    "FaceBox",
    "FaceSmileAnalyzer",
    "LocationResolver",
    "NullLocationResolver",
    "OfflineCityLocationResolver",
    "OnnxFaceSmileAnalyzer",
    "OnnxFaceSmileConfig",
    "admission_reject",
    "analyze_quality",
    "cluster",
    "default_location_resolver",
    "dhash",
    "extract_exif",
    "extract_exif_and_image",
    "hamming_distance",
    "load_upright_rgb",
    "mean_luma",
    "needs_backdrop",
    "parse_exif_datetime",
    "parse_filename_timestamp",
    "parse_folder_date",
    "register_heif_opener",
    "select_representatives",
    "sharpness",
    "sharpness_weights",
    "to_rgb",
]
