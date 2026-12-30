"""Pluggable face detection and smile classification interface with lazy ONNX support.

Designed for 100% local/offline execution on constrained hardware (4 GB Raspberry Pi):
- Keeps ``onnxruntime`` and ``numpy`` lazily imported so importing ``photo_app`` and running
  fake-based unit tests requires zero ML runtime dependencies or downloaded weights.
- Prefers the 1920 px normalized local JPEG cache when provided.
"""

from __future__ import annotations

import importlib
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Protocol, runtime_checkable

from PIL import Image

from photo_app.analyzers.exif import load_upright_rgb
from photo_app.models import FaceSummary, Photo

if TYPE_CHECKING:
    from photo_app.catalog import PhotoCache

FaceBox = tuple[int, int, int, int]  # (x1, y1, x2, y2) in pixel coordinates


@runtime_checkable
class FaceSmileAnalyzer(Protocol):
    """Protocol for pluggable per-photo face-count and smile-count analyzers."""

    @property
    def backend_version(self) -> str:
        """Stable version identifier persisted in the catalog for resumable backfills."""
        ...

    def analyze(self, photo: Photo) -> FaceSummary:
        """Return detected face and smiling counts for ``photo``."""
        ...


@dataclass(frozen=True, slots=True)
class OnnxFaceSmileConfig:
    """Bounded runtime options and thresholds for local ONNX face/smile analysis."""

    min_face_size: int = 32
    smile_threshold: float = 0.5
    intra_op_num_threads: int = 2
    inter_op_num_threads: int = 1
    enable_cpu_mem_arena: bool = False
    enable_mem_pattern: bool = False
    providers: tuple[str, ...] = ("CPUExecutionProvider",)

    def __post_init__(self) -> None:
        if self.min_face_size < 0:
            raise ValueError("min_face_size must be non-negative")
        if not (0.0 <= self.smile_threshold <= 1.0):
            raise ValueError("smile_threshold must be in [0.0, 1.0]")
        if self.intra_op_num_threads <= 0:
            raise ValueError("intra_op_num_threads must be positive")
        if self.inter_op_num_threads <= 0:
            raise ValueError("inter_op_num_threads must be positive")
        if not self.providers:
            raise ValueError("providers must be non-empty")


def _crop_face(image: Image.Image, box: FaceBox, *, min_face_size: int) -> Image.Image | None:
    """Clamp ``box`` to ``image`` bounds and return crop if it meets ``min_face_size``."""
    img_w, img_h = image.size
    x1, y1, x2, y2 = box
    clamped_x1 = max(0, min(img_w, x1))
    clamped_y1 = max(0, min(img_h, y1))
    clamped_x2 = max(0, min(img_w, x2))
    clamped_y2 = max(0, min(img_h, y2))
    width = clamped_x2 - clamped_x1
    height = clamped_y2 - clamped_y1
    if width <= 0 or height <= 0:
        return None
    if min(width, height) < min_face_size:
        return None
    return image.crop((clamped_x1, clamped_y1, clamped_x2, clamped_y2))


def load_onnxruntime_optional() -> object:
    """Lazy-load ``onnxruntime`` only when concrete ONNX inference is invoked."""
    try:
        return importlib.import_module("onnxruntime")
    except ImportError as exc:
        raise RuntimeError(
            "ONNX face/smile analysis requires optional 'onnxruntime' and 'numpy' packages. "
            "Install with: uv sync --extra onnx"
        ) from exc


class OnnxFaceSmileAnalyzer:
    """Two-step local face-detector + smile-classifier implementing :class:`FaceSmileAnalyzer`.

    Both ``detector`` and ``smile_scorer`` are injectable so unit tests run 100% offline with
    in-memory fakes and zero downloaded model weights.
    """

    def __init__(
        self,
        *,
        detector: Callable[[Image.Image], Sequence[FaceBox]],
        smile_scorer: Callable[[Image.Image], float],
        backend_version: str = "onnx-face-smile-v1",
        config: OnnxFaceSmileConfig | None = None,
        cache: PhotoCache | None = None,
    ) -> None:
        self._detector = detector
        self._smile_scorer = smile_scorer
        self._backend_version = backend_version
        self._config = config or OnnxFaceSmileConfig()
        self._cache = cache

    @property
    def backend_version(self) -> str:
        """Stable version identifier for the configured face/smile pipeline."""
        return self._backend_version

    def resolve_image_path(self, photo: Photo) -> Path:
        """Prefer a valid normalized 1920 px cached JPEG when ``cache`` is configured."""
        if self._cache is not None and self._cache.is_valid(photo.rel_path):
            return self._cache.path_for(photo.rel_path)
        return photo.path

    def analyze(self, photo: Photo) -> FaceSummary:
        """Detect faces meeting ``min_face_size`` and count those scoring above threshold."""
        image_path = self.resolve_image_path(photo)
        image = load_upright_rgb(image_path)
        try:
            boxes = self._detector(image)
            face_count = 0
            smiling_count = 0
            for box in boxes:
                crop = _crop_face(image, box, min_face_size=self._config.min_face_size)
                if crop is None:
                    continue
                try:
                    score = float(self._smile_scorer(crop))
                finally:
                    crop.close()
                face_count += 1
                if score >= self._config.smile_threshold:
                    smiling_count += 1
        finally:
            image.close()

        return FaceSummary(
            face_count=face_count,
            smiling_count=smiling_count,
            backend_version=self._backend_version,
        )
