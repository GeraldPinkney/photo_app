"""Pluggable photo classifiers."""

from photo_app.classifiers.base import Classifier
from photo_app.classifiers.calibration import (
    CalibrationReport,
    ExclusionMetrics,
    GoldenExample,
    evaluate_golden_set,
    format_calibration_report,
    load_golden_set,
)
from photo_app.classifiers.onnx_clip import (
    KNOWN_MODELS,
    ImageEncoderSession,
    ModelArtifact,
    OnnxClipClassifier,
    OnnxImageEncoder,
    OnnxSessionConfig,
    PreprocessConfig,
    PromptEmbeddingStore,
    ScoringConfig,
    fetch_model_artifact,
    preprocess_image,
    verify_sha256,
)

__all__ = [
    "KNOWN_MODELS",
    "CalibrationReport",
    "Classifier",
    "ExclusionMetrics",
    "GoldenExample",
    "ImageEncoderSession",
    "ModelArtifact",
    "OnnxClipClassifier",
    "OnnxImageEncoder",
    "OnnxSessionConfig",
    "PreprocessConfig",
    "PromptEmbeddingStore",
    "ScoringConfig",
    "evaluate_golden_set",
    "fetch_model_artifact",
    "format_calibration_report",
    "load_golden_set",
    "preprocess_image",
    "verify_sha256",
]
