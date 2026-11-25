"""photo_app package."""

from photo_app.classifiers import Classifier
from photo_app.models import (
    AdmissionConfig,
    ClassificationResult,
    DeduplicationConfig,
    ExifMetadata,
    Photo,
    PhotoAnalysis,
    PhotoFingerprint,
    QualityReport,
    RejectReason,
)
from photo_app.pipeline import PhotoPipeline, classify_directory
from photo_app.scanner import SUPPORTED_EXTENSIONS, scan_photos

__version__ = "0.1.0"

__all__ = [
    "SUPPORTED_EXTENSIONS",
    "AdmissionConfig",
    "ClassificationResult",
    "Classifier",
    "DeduplicationConfig",
    "ExifMetadata",
    "Photo",
    "PhotoAnalysis",
    "PhotoFingerprint",
    "PhotoPipeline",
    "QualityReport",
    "RejectReason",
    "__version__",
    "classify_directory",
    "scan_photos",
]
