"""photo_app package."""

from photo_app.classifiers import Classifier
from photo_app.models import ClassificationResult, Photo, PhotoAnalysis, PhotoFingerprint
from photo_app.pipeline import PhotoPipeline, classify_directory
from photo_app.scanner import SUPPORTED_EXTENSIONS, scan_photos

__version__ = "0.1.0"

__all__ = [
    "SUPPORTED_EXTENSIONS",
    "ClassificationResult",
    "Classifier",
    "Photo",
    "PhotoAnalysis",
    "PhotoFingerprint",
    "PhotoPipeline",
    "__version__",
    "classify_directory",
    "scan_photos",
]
