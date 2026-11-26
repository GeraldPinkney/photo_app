"""photo_app package."""

from photo_app.catalog import (
    CatalogEntry,
    PhotoCache,
    PhotoCatalog,
    cache_name,
    is_valid_cached_jpeg,
)
from photo_app.classifiers import Classifier
from photo_app.curator import (
    CurationConfig,
    CuratorCandidate,
    Selection,
    Slide,
    day_order,
    select_slides,
)
from photo_app.models import (
    AdmissionConfig,
    AdmissionStatus,
    ClassificationResult,
    DeduplicationConfig,
    ExifMetadata,
    Photo,
    PhotoAnalysis,
    PhotoFingerprint,
    QualityReport,
    RejectReason,
    UserOverride,
)
from photo_app.pipeline import PhotoPipeline, classify_directory
from photo_app.renderer import (
    DisplayConfig,
    render_key,
    render_slide,
    save_jpeg,
    slide_name,
)
from photo_app.scanner import SUPPORTED_EXTENSIONS, scan_photos

__version__ = "0.1.0"

__all__ = [
    "SUPPORTED_EXTENSIONS",
    "AdmissionConfig",
    "AdmissionStatus",
    "CatalogEntry",
    "ClassificationResult",
    "Classifier",
    "CurationConfig",
    "CuratorCandidate",
    "DeduplicationConfig",
    "DisplayConfig",
    "ExifMetadata",
    "Photo",
    "PhotoAnalysis",
    "PhotoCache",
    "PhotoCatalog",
    "PhotoFingerprint",
    "PhotoPipeline",
    "QualityReport",
    "RejectReason",
    "Selection",
    "Slide",
    "UserOverride",
    "__version__",
    "cache_name",
    "classify_directory",
    "day_order",
    "is_valid_cached_jpeg",
    "render_key",
    "render_slide",
    "save_jpeg",
    "scan_photos",
    "select_slides",
    "slide_name",
]
