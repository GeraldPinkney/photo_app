"""Stage 2 local visual classifier backend using quantized ONNX CLIP / MobileCLIP.

Designed for low-RAM offline execution (e.g., 4 GB Raspberry Pi sharing RAM with Chromium
or a lightweight Docker container):
- Loads only the vision encoder ONNX model at runtime using precomputed prompt text embeddings.
- Lazy-loads ``onnxruntime`` (and optional ``numpy``) so importing ``photo_app`` and running
  default unit tests requires zero ML runtime dependencies.
- Separates positive category/tag scoring from calibrated positive-vs-negative margin exclusions.
"""

from __future__ import annotations

import ast
import hashlib
import importlib
import json
import math
import os
import shutil
import struct
import tempfile
import urllib.request
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

from PIL import Image

from photo_app.analyzers.exif import load_upright_rgb, to_rgb
from photo_app.catalog import PhotoCache
from photo_app.models import ClassificationResult, Photo

CLIP_MEAN: tuple[float, float, float] = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD: tuple[float, float, float] = (0.26862954, 0.26130258, 0.27577711)
IMAGENET_MEAN: tuple[float, float, float] = (0.485, 0.456, 0.406)
IMAGENET_STD: tuple[float, float, float] = (0.229, 0.224, 0.225)

_NPY_MAGIC = b"\x93NUMPY"
_NPY_FLOAT_FORMATS: dict[str, tuple[str, int]] = {
    "<f4": ("<f", 4),
    ">f4": (">f", 4),
    "=f4": ("=f", 4),
    "<f8": ("<d", 8),
    ">f8": (">d", 8),
    "=f8": ("=d", 8),
}


@dataclass(frozen=True, slots=True)
class PreprocessConfig:
    """Image preprocessing parameters matching a specific CLIP/MobileCLIP vision tower."""

    image_size: int = 224
    mean: tuple[float, float, float] = CLIP_MEAN
    std: tuple[float, float, float] = CLIP_STD

    def __post_init__(self) -> None:
        if self.image_size <= 0:
            raise ValueError("image_size must be positive")
        if any(s <= 0.0 for s in self.std):
            raise ValueError("std values must all be positive")


@dataclass(frozen=True, slots=True)
class OnnxSessionConfig:
    """Bounded ONNX Runtime session options for 4 GB Raspberry Pi / CPU-only safety."""

    intra_op_num_threads: int = 2
    inter_op_num_threads: int = 1
    enable_cpu_mem_arena: bool = False
    enable_mem_pattern: bool = False
    providers: tuple[str, ...] = ("CPUExecutionProvider",)

    def __post_init__(self) -> None:
        if self.intra_op_num_threads <= 0:
            raise ValueError("intra_op_num_threads must be positive")
        if self.inter_op_num_threads <= 0:
            raise ValueError("inter_op_num_threads must be positive")
        if not self.providers:
            raise ValueError("providers must be non-empty")


@dataclass(frozen=True, slots=True)
class ScoringConfig:
    """Calibrated cosine-similarity and margin thresholds separating positives from exclusions."""

    category_min_score: float = 0.22
    tag_min_score: float = 0.24
    exclusion_min_score: float = 0.25
    exclusion_min_margin: float = 0.03
    max_categories: int | None = None
    interest_temperature: float = 10.0

    def __post_init__(self) -> None:
        if self.max_categories is not None and self.max_categories <= 0:
            raise ValueError("max_categories must be positive when set")
        if self.interest_temperature <= 0.0:
            raise ValueError("interest_temperature must be positive")


@dataclass(frozen=True, slots=True)
class ModelArtifact:
    """Pinned provenance record for a vision-only ONNX model artifact stored in ``models/``."""

    name: str
    filename: str
    url: str
    sha256: str
    embedding_dim: int
    preprocess: PreprocessConfig
    description: str


KNOWN_MODELS: Mapping[str, ModelArtifact] = {
    "clip-vit-b32-int8": ModelArtifact(
        name="clip-vit-b32-int8",
        filename="clip-vit-b32-vision-int8.onnx",
        url=(
            "https://huggingface.co/Xenova/clip-vit-base-patch32/resolve/"
            "d15189d/onnx/vision_model_int8.onnx"
        ),
        sha256="0ab0c1b3ace708e539633af1744d5a95247fe4e14d3e08ff197ef82a6cb9bd93",
        embedding_dim=512,
        preprocess=PreprocessConfig(image_size=224, mean=CLIP_MEAN, std=CLIP_STD),
        description="Quantized INT8 OpenAI CLIP ViT-B/32 vision encoder (~89 MB, MIT).",
    ),
    "mobileclip2-s0-vision": ModelArtifact(
        name="mobileclip2-s0-vision",
        filename="mobileclip2-s0-vision.onnx",
        url=(
            "https://huggingface.co/felixhrdyn/mobileclip2-s0-onnx/resolve/"
            "2a3c993e1c582fa684fbd0f4f9872d46c5b67b41/vision_model.onnx"
        ),
        sha256="13d20ebfa8a8f63890eb2727fe4dc63009ff970f43e0f7d9d2ed999659f70c8a",
        embedding_dim=512,
        preprocess=PreprocessConfig(image_size=256, mean=IMAGENET_MEAN, std=IMAGENET_STD),
        description="MobileCLIP2-S0 FastViT vision encoder (~46 MB, 256x256, MIT).",
    ),
}


def compute_sha256(path: Path) -> str:
    """Compute the lowercase hex SHA-256 digest of ``path`` in streaming chunks."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def verify_sha256(path: Path, expected_sha256: str) -> bool:
    """Return True if ``path`` exists as a file and matches ``expected_sha256``."""
    if not path.is_file():
        return False
    return compute_sha256(path).lower() == expected_sha256.strip().lower()


def _default_download(url: str, dest: Path) -> None:
    if not url.startswith("https://"):
        raise ValueError(f"Only https:// model URLs are permitted: {url!r}")
    with urllib.request.urlopen(url, timeout=60) as response, dest.open("wb") as out:  # noqa: S310
        shutil.copyfileobj(response, out)


def fetch_model_artifact(
    artifact: ModelArtifact,
    dest_dir: Path,
    *,
    force: bool = False,
    downloader: Callable[[str, Path], None] | None = None,
) -> Path:
    """Download ``artifact`` into ``dest_dir``, verifying its SHA-256 before atomic install."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest_path = dest_dir / artifact.filename
    if not force and verify_sha256(dest_path, artifact.sha256):
        return dest_path

    fetch_fn = downloader if downloader is not None else _default_download
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=dest_dir,
            prefix=f".{artifact.filename}.",
            suffix=".tmp",
            delete=False,
        ) as tmp_file:
            tmp_path = Path(tmp_file.name)
        fetch_fn(artifact.url, tmp_path)
        actual_hash = compute_sha256(tmp_path)
        if actual_hash.lower() != artifact.sha256.strip().lower():
            raise ValueError(
                f"SHA-256 mismatch for {artifact.name}: "
                f"expected {artifact.sha256}, got {actual_hash}"
            )
        os.replace(tmp_path, dest_path)
        tmp_path = None
    finally:
        if tmp_path is not None and tmp_path.exists():
            tmp_path.unlink(missing_ok=True)

    return dest_path


def l2_normalize(vector: Sequence[float]) -> tuple[float, ...]:
    """Return the L2-normalized unit vector for ``vector``."""
    if not vector:
        raise ValueError("Cannot normalize an empty embedding vector")
    floats = [float(v) for v in vector]
    norm = math.sqrt(math.fsum(v * v for v in floats))
    if norm <= 0.0 or math.isnan(norm) or math.isinf(norm):
        raise ValueError("Cannot normalize a zero or non-finite embedding vector")
    return tuple(v / norm for v in floats)


def cosine_similarity(a: Sequence[float], b: Sequence[float]) -> float:
    """Compute cosine similarity between two equal-length vectors."""
    if len(a) != len(b):
        raise ValueError(f"Embedding dimension mismatch: {len(a)} != {len(b)}")
    if not a:
        raise ValueError("Cannot compute cosine similarity on empty vectors")
    dot = math.fsum(float(x) * float(y) for x, y in zip(a, b, strict=True))
    norm_a = math.sqrt(math.fsum(float(x) * float(x) for x in a))
    norm_b = math.sqrt(math.fsum(float(y) * float(y) for y in b))
    if norm_a <= 0.0 or norm_b <= 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


def average_normalized_vectors(vectors: Sequence[Sequence[float]]) -> tuple[float, ...]:
    """L2-normalize each prompt embedding, average the ensemble, and re-normalize."""
    if not vectors:
        raise ValueError("At least one embedding vector is required")
    normalized = [l2_normalize(vec) for vec in vectors]
    dim = len(normalized[0])
    if any(len(vec) != dim for vec in normalized):
        raise ValueError("All vectors in a prompt ensemble must have the same dimension")
    summed = [math.fsum(vec[i] for vec in normalized) / len(normalized) for i in range(dim)]
    return l2_normalize(summed)


def load_npy_matrix(path: Path) -> list[tuple[float, ...]]:
    """Read a C-contiguous 1D or 2D float32/float64 ``.npy`` file using stdlib only."""
    data = path.read_bytes()
    if len(data) < 10 or not data.startswith(_NPY_MAGIC):
        raise ValueError(f"Not a valid .npy file: {path}")
    major = data[6]
    minor = data[7]
    if major == 1 and minor == 0:
        header_len = struct.unpack_from("<H", data, 8)[0]
        offset = 10
    elif major == 2 and minor == 0:
        header_len = struct.unpack_from("<I", data, 8)[0]
        offset = 12
    else:
        raise ValueError(f"Unsupported .npy format version: {major}.{minor}")

    header_end = offset + header_len
    header_raw = data[offset:header_end].decode("latin1").strip()
    header = ast.literal_eval(header_raw)
    if not isinstance(header, dict):
        raise ValueError(f"Invalid .npy header in {path}")
    if header.get("fortran_order"):
        raise ValueError(f"Fortran-order .npy arrays are not supported: {path}")

    descr = str(header.get("descr", ""))
    if descr not in _NPY_FLOAT_FORMATS:
        raise ValueError(f"Unsupported .npy dtype {descr!r}; expected float32 or float64")
    fmt_char, itemsize = _NPY_FLOAT_FORMATS[descr]

    shape = header.get("shape")
    if not isinstance(shape, tuple) or len(shape) not in (1, 2):
        raise ValueError(f"Expected 1D or 2D .npy embedding array, got shape {shape!r}")
    if len(shape) == 1:
        rows, cols = 1, int(shape[0])
    else:
        rows, cols = int(shape[0]), int(shape[1])

    expected_bytes = rows * cols * itemsize
    payload = data[header_end:]
    if len(payload) < expected_bytes:
        raise ValueError(f"Truncated .npy payload in {path}")

    endian = fmt_char[0]
    code = fmt_char[1]
    row_struct = struct.Struct(f"{endian}{cols}{code}")
    return [
        tuple(float(v) for v in row_struct.unpack_from(payload, row_idx * cols * itemsize))
        for row_idx in range(rows)
    ]


def _coerce_prompt_vectors(raw: object) -> tuple[tuple[float, ...], ...]:
    if not isinstance(raw, Sequence) or isinstance(raw, (str, bytes)) or not raw:
        raise ValueError("Prompt embedding must be a non-empty vector or list of vectors")
    first = raw[0]
    if isinstance(first, (int, float)) and not isinstance(first, bool):
        return (l2_normalize([float(x) for x in raw]),)
    return tuple(l2_normalize([float(x) for x in vec]) for vec in raw)


class PromptEmbeddingStore:
    """In-memory bank of precomputed unit-norm prompt prototypes and negative anchors."""

    def __init__(
        self,
        *,
        model_version: str,
        prototypes: Mapping[str, tuple[float, ...]],
        negative_anchors: Sequence[tuple[float, ...]] = (),
        exclusion_negative_anchors: Mapping[str, Sequence[tuple[float, ...]]] | None = None,
    ) -> None:
        if not prototypes:
            raise ValueError("PromptEmbeddingStore requires at least one prompt prototype")
        dims = {len(vec) for vec in prototypes.values()}
        if len(dims) != 1:
            raise ValueError(f"All prompt prototypes must share one dimension, got {dims}")
        dim = next(iter(dims))

        for anchor in negative_anchors:
            if len(anchor) != dim:
                raise ValueError(f"Negative anchor dimension {len(anchor)} != {dim}")

        per_excl: dict[str, tuple[tuple[float, ...], ...]] = {}
        if exclusion_negative_anchors:
            for label, vecs in exclusion_negative_anchors.items():
                normalized_vecs = tuple(l2_normalize(v) for v in vecs)
                for vec in normalized_vecs:
                    if len(vec) != dim:
                        raise ValueError(
                            f"Exclusion negative anchor for {label!r} has dim {len(vec)} != {dim}"
                        )
                per_excl[label] = normalized_vecs

        self._model_version = model_version
        self._dim = dim
        self._prototypes: dict[str, tuple[float, ...]] = {
            label: l2_normalize(vec) for label, vec in prototypes.items()
        }
        self._lower_lookup: dict[str, str] = {label.lower(): label for label in self._prototypes}
        self._negative_anchors: tuple[tuple[float, ...], ...] = tuple(
            l2_normalize(vec) for vec in negative_anchors
        )
        self._exclusion_negative_anchors = per_excl

    @property
    def model_version(self) -> str:
        """Identifier of the text-embedding bank / prompt version."""
        return self._model_version

    @property
    def dim(self) -> int:
        """Embedding vector dimensionality."""
        return self._dim

    @property
    def labels(self) -> tuple[str, ...]:
        """All available prompt labels in insertion order."""
        return tuple(self._prototypes.keys())

    def prototype_for(self, label: str) -> tuple[float, ...] | None:
        """Return the unit prototype vector for ``label`` (exact or case-insensitive match)."""
        if label in self._prototypes:
            return self._prototypes[label]
        canonical = self._lower_lookup.get(label.lower())
        return self._prototypes[canonical] if canonical is not None else None

    def specific_negative_anchors_for(self, label: str) -> tuple[tuple[float, ...], ...]:
        """Return only label-specific negative anchor embeddings (excluding shared anchors)."""
        specific = self._exclusion_negative_anchors.get(label)
        if specific is None:
            for key, value in self._exclusion_negative_anchors.items():
                if key.lower() == label.lower():
                    specific = value
                    break
        return specific or ()

    def negative_anchors_for(self, exclusion_label: str) -> tuple[tuple[float, ...], ...]:
        """Return per-exclusion and shared negative/personal-photo anchor embeddings."""
        specific = self.specific_negative_anchors_for(exclusion_label)
        if specific:
            return (*specific, *self._negative_anchors)
        return self._negative_anchors

    @classmethod
    def from_prompts(
        cls,
        prompts: Mapping[str, Sequence[float] | Sequence[Sequence[float]]],
        *,
        model_version: str = "custom-prompts",
        negative_anchors: Sequence[Sequence[float]] = (),
        exclusion_negative_anchors: Mapping[str, Sequence[Sequence[float]]] | None = None,
    ) -> PromptEmbeddingStore:
        """Build a store from raw single-vector or multi-prompt ensemble mappings."""
        prototypes: dict[str, tuple[float, ...]] = {}
        for label, raw_vecs in prompts.items():
            coerced = _coerce_prompt_vectors(raw_vecs)
            prototypes[label] = average_normalized_vectors(coerced)
        norm_neg = tuple(l2_normalize(vec) for vec in negative_anchors)
        norm_excl_neg: dict[str, tuple[tuple[float, ...], ...]] = {}
        if exclusion_negative_anchors:
            for label, vecs in exclusion_negative_anchors.items():
                norm_excl_neg[label] = tuple(l2_normalize(v) for v in vecs)
        return cls(
            model_version=model_version,
            prototypes=prototypes,
            negative_anchors=norm_neg,
            exclusion_negative_anchors=norm_excl_neg,
        )

    @classmethod
    def from_json(cls, path: Path) -> PromptEmbeddingStore:
        """Load precomputed prompt embeddings from a JSON file."""
        payload = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(payload, dict) or not isinstance(payload.get("prompts"), dict):
            raise ValueError(f"Expected JSON object with 'prompts' mapping in {path}")
        model_version = str(payload.get("model_version") or path.stem)
        raw_prompts = payload["prompts"]
        raw_neg = payload.get("negative_anchors", ())
        raw_excl_neg = payload.get("exclusion_negative_anchors")
        return cls.from_prompts(
            raw_prompts,
            model_version=model_version,
            negative_anchors=raw_neg,
            exclusion_negative_anchors=raw_excl_neg,
        )

    @classmethod
    def from_npy(cls, npy_path: Path, index_path: Path) -> PromptEmbeddingStore:
        """Load precomputed prompt embeddings from a ``.npy`` matrix and sidecar index JSON."""
        matrix = load_npy_matrix(npy_path)
        meta = json.loads(index_path.read_text(encoding="utf-8"))
        if not isinstance(meta, dict):
            raise ValueError(f"Expected JSON object in embedding index {index_path}")
        model_version = str(meta.get("model_version") or npy_path.stem)

        label_indices = meta.get("label_indices")
        labels_list = meta.get("labels")
        prototypes: dict[str, tuple[float, ...]] = {}
        if isinstance(label_indices, dict):
            for label, indices in label_indices.items():
                vecs = [matrix[int(idx)] for idx in indices]
                prototypes[str(label)] = average_normalized_vectors(vecs)
        elif isinstance(labels_list, list):
            if len(labels_list) != len(matrix):
                raise ValueError(
                    f"Index labels length ({len(labels_list)}) != .npy rows ({len(matrix)})"
                )
            for label, vec in zip(labels_list, matrix, strict=True):
                prototypes[str(label)] = l2_normalize(vec)
        else:
            raise ValueError(f"Index {index_path} must define 'label_indices' or 'labels'")

        neg_indices = meta.get("negative_anchor_indices", ())
        neg_anchors = tuple(l2_normalize(matrix[int(idx)]) for idx in neg_indices)

        excl_neg: dict[str, tuple[tuple[float, ...], ...]] = {}
        raw_excl_indices = meta.get("exclusion_negative_anchor_indices")
        if isinstance(raw_excl_indices, dict):
            for label, indices in raw_excl_indices.items():
                excl_neg[str(label)] = tuple(l2_normalize(matrix[int(idx)]) for idx in indices)

        return cls(
            model_version=model_version,
            prototypes=prototypes,
            negative_anchors=neg_anchors,
            exclusion_negative_anchors=excl_neg,
        )

    @classmethod
    def load(cls, path: Path) -> PromptEmbeddingStore:
        """Load precomputed prompt embeddings from ``.json`` or ``.npy`` (+ sidecar index)."""
        suffix = path.suffix.lower()
        if suffix == ".json":
            return cls.from_json(path)
        if suffix == ".npy":
            candidates = (
                path.with_suffix(".index.json"),
                path.with_suffix(".json"),
            )
            for candidate in candidates:
                if candidate.is_file():
                    return cls.from_npy(path, candidate)
            raise FileNotFoundError(
                f"No sidecar index JSON found for {path} "
                f"(expected {candidates[0].name} or {candidates[1].name})"
            )
        raise ValueError(f"Unsupported embedding file extension: {path.suffix!r}")


def preprocess_image(
    source: Path | Image.Image,
    config: PreprocessConfig = PreprocessConfig(),
) -> Any:
    """Preprocess an image into a ``(1, 3, H, W)`` normalized CHW float32 tensor.

    Uses ``numpy`` when installed for vectorized speed, falling back to pure-Python nested
    lists so default offline unit tests run with zero ML/numeric runtime dependencies.
    """
    owns_image = not isinstance(source, Image.Image)
    rgb = load_upright_rgb(source) if isinstance(source, Path) else to_rgb(source)
    resized: Image.Image | None = None
    cropped: Image.Image | None = None
    try:
        width, height = rgb.size
        short_side = min(width, height)
        target = config.image_size
        scale = target / short_side
        new_w = max(target, round(width * scale))
        new_h = max(target, round(height * scale))
        resized = rgb.resize((new_w, new_h), Image.Resampling.BICUBIC)

        left = (new_w - target) // 2
        top = (new_h - target) // 2
        cropped = resized.crop((left, top, left + target, top + target))

        try:
            np = importlib.import_module("numpy")
        except ImportError:
            np = None

        if np is not None:
            arr = np.asarray(cropped, dtype=np.float32) / 255.0
            mean = np.asarray(config.mean, dtype=np.float32)
            std = np.asarray(config.std, dtype=np.float32)
            norm = (arr - mean) / std
            chw = np.transpose(norm, (2, 0, 1))
            return np.expand_dims(chw, axis=0)

        raw_bytes = cropped.tobytes()
        m0, m1, m2 = config.mean
        s0, s1, s2 = config.std
        inv255 = 1.0 / 255.0
        ch_r: list[list[float]] = []
        ch_g: list[list[float]] = []
        ch_b: list[list[float]] = []
        row_stride = target * 3
        for y in range(target):
            row_start = y * row_stride
            row_r: list[float] = []
            row_g: list[float] = []
            row_b: list[float] = []
            for x in range(target):
                idx = row_start + (x * 3)
                row_r.append((raw_bytes[idx] * inv255 - m0) / s0)
                row_g.append((raw_bytes[idx + 1] * inv255 - m1) / s1)
                row_b.append((raw_bytes[idx + 2] * inv255 - m2) / s2)
            ch_r.append(row_r)
            ch_g.append(row_g)
            ch_b.append(row_b)
        return [[ch_r, ch_g, ch_b]]
    finally:
        if cropped is not None:
            cropped.close()
        if resized is not None:
            resized.close()
        if owns_image or rgb is not source:
            rgb.close()


@runtime_checkable
class ImageEncoderSession(Protocol):
    """Minimal protocol wrapping an ONNX vision encoder inference session."""

    def encode_image(self, pixel_values: Any) -> Sequence[float]:
        """Run forward pass on a ``(1, 3, H, W)`` tensor and return the image embedding."""
        ...


def build_onnx_session(
    model_path: Path,
    config: OnnxSessionConfig = OnnxSessionConfig(),
) -> Any:
    """Lazily import ``onnxruntime`` and create a memory/thread-bounded ``InferenceSession``."""
    if not model_path.is_file():
        raise FileNotFoundError(f"ONNX model file not found: {model_path}")
    try:
        ort = importlib.import_module("onnxruntime")
    except ImportError as exc:
        raise RuntimeError(
            "onnxruntime is required for ONNX CLIP inference. "
            "Install optional dependencies with: uv sync --extra onnx"
        ) from exc

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = config.intra_op_num_threads
    opts.inter_op_num_threads = config.inter_op_num_threads
    opts.enable_cpu_mem_arena = config.enable_cpu_mem_arena
    opts.enable_mem_pattern = config.enable_mem_pattern
    execution_mode = getattr(ort, "ExecutionMode", None)
    if execution_mode is not None and hasattr(execution_mode, "ORT_SEQUENTIAL"):
        opts.execution_mode = execution_mode.ORT_SEQUENTIAL

    return ort.InferenceSession(
        str(model_path),
        sess_options=opts,
        providers=list(config.providers),
    )


def _flatten_single_embedding(raw_output: Any) -> tuple[float, ...]:
    """Flatten a 1D ``(D,)`` or 2D ``(1, D)`` ONNX output array into a float tuple."""
    if hasattr(raw_output, "tolist"):
        raw_output = raw_output.tolist()
    if isinstance(raw_output, Sequence) and not isinstance(raw_output, (str, bytes)):
        if raw_output and isinstance(raw_output[0], Sequence):
            return tuple(float(v) for v in raw_output[0])
        return tuple(float(v) for v in raw_output)
    raise TypeError(f"Unsupported ONNX embedding output type: {type(raw_output)!r}")


class OnnxImageEncoder:
    """Lazy ``onnxruntime`` image-only encoder session."""

    def __init__(
        self,
        model_path: Path,
        *,
        session_config: OnnxSessionConfig = OnnxSessionConfig(),
    ) -> None:
        self._model_path = model_path
        self._session_config = session_config
        self._session: Any | None = None
        self._input_name: str | None = None
        self._output_name: str | None = None

    def _ensure_session(self) -> Any:
        if self._session is None:
            session = build_onnx_session(self._model_path, self._session_config)
            inputs = session.get_inputs()
            if not inputs:
                raise RuntimeError(f"ONNX model {self._model_path} defines no inputs")
            outputs = session.get_outputs()
            if not outputs:
                raise RuntimeError(f"ONNX model {self._model_path} defines no outputs")
            self._input_name = str(inputs[0].name)
            preferred = next(
                (
                    str(out.name)
                    for out in outputs
                    if str(out.name) in ("image_embeds", "image_features", "pooler_output")
                ),
                str(outputs[0].name),
            )
            self._output_name = preferred
            self._session = session
        return self._session

    def encode_image(self, pixel_values: Any) -> Sequence[float]:
        """Run image-only ONNX inference and return the raw visual embedding vector."""
        session = self._ensure_session()
        assert self._input_name is not None and self._output_name is not None
        try:
            np = importlib.import_module("numpy")
        except ImportError:
            np = None
        if np is not None and not isinstance(pixel_values, np.ndarray):
            pixel_values = np.asarray(pixel_values, dtype=np.float32)
        outputs = session.run([self._output_name], {self._input_name: pixel_values})
        return _flatten_single_embedding(outputs[0])


class OnnxClipClassifier:
    """Image-only quantized ONNX CLIP / MobileCLIP backend implementing ``Classifier``."""

    def __init__(
        self,
        embeddings: PromptEmbeddingStore,
        *,
        session: ImageEncoderSession | None = None,
        model_path: Path | None = None,
        model_name: str = "onnx-clip",
        preprocess_config: PreprocessConfig | None = None,
        session_config: OnnxSessionConfig | None = None,
        scoring_config: ScoringConfig | None = None,
        cache: PhotoCache | None = None,
    ) -> None:
        if session is None and model_path is None:
            raise ValueError("Provide either an ImageEncoderSession or a local model_path")
        self._embeddings = embeddings
        self._session: ImageEncoderSession = (
            session
            if session is not None
            else OnnxImageEncoder(
                model_path,  # type: ignore[arg-type]
                session_config=session_config or OnnxSessionConfig(),
            )
        )
        self._model_name = model_name
        self._preprocess_config = preprocess_config or PreprocessConfig()
        self._scoring_config = scoring_config or ScoringConfig()
        self._cache = cache

    @property
    def model_version(self) -> str:
        """Combined identifier for the vision model and precomputed prompt bank."""
        prefix = f"{self._model_name}:"
        if self._embeddings.model_version.startswith(prefix):
            return self._embeddings.model_version
        return f"{prefix}{self._embeddings.model_version}"

    def resolve_image_path(self, photo: Photo) -> Path:
        """Prefer a valid normalized 1920 px cached JPEG when ``cache`` is configured."""
        if self._cache is not None and self._cache.is_valid(photo.rel_path):
            return self._cache.path_for(photo.rel_path)
        return photo.path

    def embed_image(self, source: Photo | Path | Image.Image) -> tuple[float, ...]:
        """Compute an L2-normalized visual embedding for ``source``."""
        img_source: Path | Image.Image = (
            self.resolve_image_path(source) if isinstance(source, Photo) else source
        )
        tensor = preprocess_image(img_source, self._preprocess_config)
        raw_embedding = self._session.encode_image(tensor)
        if len(raw_embedding) != self._embeddings.dim:
            raise ValueError(
                f"Vision encoder output dim ({len(raw_embedding)}) != "
                f"prompt embedding dim ({self._embeddings.dim})"
            )
        return l2_normalize(raw_embedding)

    def score_exclusions(
        self,
        image_embedding: Sequence[float],
        exclusions: Sequence[str],
    ) -> tuple[tuple[str, ...], dict[str, float], dict[str, float]]:
        """Score semantic exclusions using calibrated positive-vs-negative anchor margins.

        Returns ``(triggered_exclusions, raw_cosine_scores, margins)``.
        """
        raw_scores: dict[str, float] = {}
        margins: dict[str, float] = {}
        triggered: list[tuple[float, str]] = []

        for label in exclusions:
            proto = self._embeddings.prototype_for(label)
            if proto is None:
                continue
            pos_sim = cosine_similarity(image_embedding, proto)
            anchors = self._embeddings.negative_anchors_for(label)
            neg_sim = (
                max(cosine_similarity(image_embedding, anchor) for anchor in anchors)
                if anchors
                else 0.0
            )
            margin = pos_sim - neg_sim
            raw_scores[label] = pos_sim
            margins[label] = margin
            if (
                pos_sim >= self._scoring_config.exclusion_min_score
                and margin >= self._scoring_config.exclusion_min_margin
            ):
                triggered.append((pos_sim, label))

        triggered.sort(key=lambda item: (-item[0], item[1]))
        return tuple(label for _, label in triggered), raw_scores, margins

    def score_interest(
        self,
        image_embedding: Sequence[float],
        *,
        label: str = "wall_worthy",
    ) -> float | None:
        """Compute a ``[0.0, 1.0]`` wall-worthiness score from ``image_embedding``."""
        proto = self._embeddings.prototype_for(label)
        if proto is None:
            return None
        pos_sim = cosine_similarity(image_embedding, proto)
        neg_anchors = self._embeddings.specific_negative_anchors_for(label)
        neg_sim = (
            max(cosine_similarity(image_embedding, anchor) for anchor in neg_anchors)
            if neg_anchors
            else 0.0
        )
        margin = pos_sim - neg_sim
        logit = max(-60.0, min(60.0, self._scoring_config.interest_temperature * margin))
        return 1.0 / (1.0 + math.exp(-logit))

    def classify(
        self,
        photo: Photo,
        *,
        categories: Sequence[str] = (),
        tags: Sequence[str] = (),
        exclusions: Sequence[str] = (),
    ) -> ClassificationResult:
        """Classify ``photo`` with separated positive category/tag and margin-gated exclusions."""
        image_embedding = self.embed_image(photo)

        scores: dict[str, float] = {}
        matched_categories: list[tuple[float, str]] = []
        for label in categories:
            proto = self._embeddings.prototype_for(label)
            if proto is None:
                continue
            sim = cosine_similarity(image_embedding, proto)
            scores[label] = sim
            if sim >= self._scoring_config.category_min_score:
                matched_categories.append((sim, label))
        matched_categories.sort(key=lambda item: (-item[0], item[1]))
        if self._scoring_config.max_categories is not None:
            matched_categories = matched_categories[: self._scoring_config.max_categories]

        matched_tags: list[tuple[float, str]] = []
        for label in tags:
            proto = self._embeddings.prototype_for(label)
            if proto is None:
                continue
            sim = cosine_similarity(image_embedding, proto)
            scores[label] = sim
            if sim >= self._scoring_config.tag_min_score:
                matched_tags.append((sim, label))
        matched_tags.sort(key=lambda item: (-item[0], item[1]))

        triggered_exclusions, exclusion_scores, _ = self.score_exclusions(
            image_embedding,
            exclusions,
        )
        interest_score = self.score_interest(image_embedding)

        return ClassificationResult(
            categories=tuple(label for _, label in matched_categories),
            tags=tuple(label for _, label in matched_tags),
            scores=scores,
            exclusions=triggered_exclusions,
            exclusion_scores=exclusion_scores,
            model_version=self.model_version,
            interest_score=interest_score,
        )
