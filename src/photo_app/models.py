"""Leaf-only typed domain models for photo_app."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath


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
class ClassificationResult:
    """Visual classification output separating positive labels from exclusions."""

    categories: tuple[str, ...] = ()
    tags: tuple[str, ...] = ()
    scores: Mapping[str, float] = field(default_factory=dict)
    exclusions: tuple[str, ...] = ()
    exclusion_scores: Mapping[str, float] = field(default_factory=dict)
    model_version: str | None = None

    @property
    def is_excluded(self) -> bool:
        """Return True when one or more exclusion labels were triggered."""
        return bool(self.exclusions)

    @property
    def top_category(self) -> str | None:
        """Return the highest-ranked positive category, if any."""
        return self.categories[0] if self.categories else None


@dataclass(frozen=True, slots=True)
class PhotoAnalysis:
    """Aggregated analysis output for a single photo across pipeline stages."""

    photo: Photo
    classification: ClassificationResult | None = None
