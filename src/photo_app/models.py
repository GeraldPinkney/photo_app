"""Leaf-only typed domain models for photo_app."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path, PurePosixPath
from typing import Literal

RejectReason = Literal["too_small", "aspect", "screenshot"]
AdmissionStatus = Literal["admitted", "rejected", "error"]
UserOverride = Literal["favorite", "exclude"]
DateSource = Literal["exif", "filename", "folder"]


@dataclass(frozen=True, slots=True)
class PhotoFingerprint:
    """Lightweight file/source fingerprint for incremental caching."""

    size: int | None = None
    mtime: float | None = None
    etag: str | None = None


@dataclass(frozen=True, slots=True)
class Photo:
    """Discovered photo identified by local path and library-relative POSIX path."""

    path: Path
    rel_path: str
    fingerprint: PhotoFingerprint | None = None

    def __post_init__(self) -> None:
        if not self.rel_path:
            raise ValueError("rel_path must be non-empty")
        if self.rel_path.startswith("/") or "\\" in self.rel_path:
            raise ValueError(f"rel_path must be a POSIX relative path: {self.rel_path!r}")
        if ".." in PurePosixPath(self.rel_path).parts:
            raise ValueError(f"rel_path must not traverse parent directories: {self.rel_path!r}")


@dataclass(frozen=True, slots=True)
class ExifMetadata:
    """Stage 1 capture metadata and upright dimensions extracted from EXIF/filename/folder."""

    captured_at: datetime | None = None
    date_source: DateSource | None = None
    width: int | None = None
    height: int | None = None
    orientation: int | None = None
    camera_make: str | None = None
    camera_model: str | None = None
    latitude: float | None = None
    longitude: float | None = None


@dataclass(frozen=True, slots=True)
class AdmissionConfig:
    """Configurable thresholds for 1920x1200 display admission and backdrop routing."""

    min_long_side: int = 1200
    min_aspect: float = 0.55
    max_aspect: float = 2.4
    cover_min_long_side: int = 1920
    single_max_aspect: float = 2.2
    screenshot_extensions: tuple[str, ...] = (".png", ".webp")
    screenshot_min_luma: float = 235.0
    screenshot_target_aspect: float = 1.6
    screenshot_aspect_tolerance: float = 0.01


DEFAULT_DEDUP_MAX_HAMMING = 12
DEFAULT_DEDUP_MAX_GAP_SECONDS = 90.0
DEFAULT_MIN_SMILE_RATIO = 0.6


@dataclass(frozen=True, slots=True)
class DeduplicationConfig:
    """Configurable thresholds for burst and near-duplicate clustering."""

    max_hamming: int = DEFAULT_DEDUP_MAX_HAMMING
    max_gap_seconds: float = DEFAULT_DEDUP_MAX_GAP_SECONDS


@dataclass(frozen=True, slots=True)
class QualityReport:
    """Stage 1 image quality, admission, and backdrop metrics."""

    width: int
    height: int
    luma: float
    sharpness: float
    sharpness_weight: float | None = None
    admission_reject: RejectReason | None = None
    needs_backdrop: bool = False

    @property
    def aspect(self) -> float:
        """Return width / height aspect ratio."""
        return self.width / self.height


@dataclass(frozen=True, slots=True)
class ClassificationResult:
    """Visual classification output separating positive labels from exclusions."""

    categories: tuple[str, ...] = ()
    tags: tuple[str, ...] = ()
    scores: Mapping[str, float] = field(default_factory=dict)
    exclusions: tuple[str, ...] = ()
    exclusion_scores: Mapping[str, float] = field(default_factory=dict)
    model_version: str | None = None
    interest_score: float | None = None

    @property
    def is_excluded(self) -> bool:
        """Return True when one or more exclusion labels were triggered."""
        return bool(self.exclusions)

    @property
    def top_category(self) -> str | None:
        """Return the highest-ranked positive category, if any."""
        return self.categories[0] if self.categories else None


@dataclass(frozen=True, slots=True)
class FaceSummary:
    """Per-photo detected face and smiling counts for people-photo curation gating."""

    face_count: int
    smiling_count: int
    backend_version: str | None = None

    def __post_init__(self) -> None:
        if self.face_count < 0:
            raise ValueError("face_count must be non-negative")
        if self.smiling_count < 0:
            raise ValueError("smiling_count must be non-negative")
        if self.smiling_count > self.face_count:
            raise ValueError(
                f"smiling_count ({self.smiling_count}) cannot exceed face_count ({self.face_count})"
            )

    @property
    def smile_ratio(self) -> float | None:
        """Return ``smiling_count / face_count``, or ``None`` when no faces were detected."""
        if self.face_count == 0:
            return None
        return self.smiling_count / self.face_count

    def passes_smile_threshold(self, min_ratio: float = DEFAULT_MIN_SMILE_RATIO) -> bool:
        """Return True when no faces exist or strictly more than ``min_ratio`` are smiling."""
        if self.face_count == 0:
            return True
        return (self.smiling_count / self.face_count) > min_ratio


@dataclass(frozen=True, slots=True)
class PhotoAnalysis:
    """Aggregated analysis output for a single photo across pipeline stages."""

    photo: Photo
    classification: ClassificationResult | None = None
    exif: ExifMetadata | None = None
    quality: QualityReport | None = None
    dhash: int | None = None
    cluster_id: int | None = None
    is_cluster_representative: bool = True
    faces: FaceSummary | None = None
    error: str | None = None
