"""Classifier protocol shared across pluggable visual backends."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol, runtime_checkable

from photo_app.models import ClassificationResult, Photo


@runtime_checkable
class Classifier(Protocol):
    """Protocol implemented by visual photo classification backends."""

    @property
    def model_version(self) -> str:
        """Identifier for the underlying model/prompt version."""
        ...

    def classify(
        self,
        photo: Photo,
        *,
        categories: Sequence[str] = (),
        tags: Sequence[str] = (),
        exclusions: Sequence[str] = (),
    ) -> ClassificationResult:
        """Classify a photo against optional candidate categories, tags, and exclusions."""
        ...
