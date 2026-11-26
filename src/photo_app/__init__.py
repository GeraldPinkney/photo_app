"""photo_app package."""

from photo_app.catalog import (
    CatalogEntry,
    PhotoCache,
    PhotoCatalog,
    cache_name,
    is_valid_cached_jpeg,
)
from photo_app.classifiers import Classifier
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
from photo_app.scanner import SUPPORTED_EXTENSIONS, scan_photos

__version__ = "0.1.0"

__all__ = [
    "SUPPORTED_EXTENSIONS",
    "AdmissionConfig",
    "AdmissionStatus",
    "CatalogEntry",
    "ClassificationResult",
    "Classifier",
    "DeduplicationConfig",
    "ExifMetadata",
    "Photo",
    "PhotoAnalysis",
    "PhotoCache",
    "PhotoCatalog",
    "PhotoFingerprint",
    "PhotoPipeline",
    "QualityReport",
    "RejectReason",
    "UserOverride",
    "__version__",
    "cache_name",
    "classify_directory",
    "is_valid_cached_jpeg",
    "scan_photos",
]
