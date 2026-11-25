"""Core photo analysis pipeline orchestration."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

from photo_app.classifiers.base import Classifier
from photo_app.models import Photo, PhotoAnalysis
from photo_app.scanner import scan_photos


class PhotoPipeline:
    """Orchestrates photo discovery and optional visual classification."""

    def __init__(
        self,
        classifier: Classifier | None = None,
        *,
        categories: Sequence[str] = (),
        tags: Sequence[str] = (),
        exclusions: Sequence[str] = (),
    ) -> None:
        self._classifier = classifier
        self._categories = tuple(categories)
        self._tags = tuple(tags)
        self._exclusions = tuple(exclusions)

    def analyze_photo(self, photo: Photo) -> PhotoAnalysis:
        """Analyze a single photo with configured pipeline stages."""
        if self._classifier is None:
            return PhotoAnalysis(photo=photo)
        classification = self._classifier.classify(
            photo,
            categories=self._categories,
            tags=self._tags,
            exclusions=self._exclusions,
        )
        return PhotoAnalysis(photo=photo, classification=classification)

    def analyze_directory(
        self,
        root: Path,
        *,
        recursive: bool = True,
    ) -> list[PhotoAnalysis]:
        """Scan ``root`` and analyze all discovered photos in deterministic order."""
        photos = scan_photos(root, recursive=recursive)
        return [self.analyze_photo(photo) for photo in photos]


def classify_directory(
    root: Path,
    classifier: Classifier | None = None,
    *,
    categories: Sequence[str] = (),
    tags: Sequence[str] = (),
    exclusions: Sequence[str] = (),
    recursive: bool = True,
) -> list[PhotoAnalysis]:
    """Convenience wrapper around :class:`PhotoPipeline` for directory analysis."""
    pipeline = PhotoPipeline(
        classifier,
        categories=categories,
        tags=tags,
        exclusions=exclusions,
    )
    return pipeline.analyze_directory(root, recursive=recursive)
