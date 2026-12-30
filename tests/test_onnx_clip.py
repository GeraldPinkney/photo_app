"""Unit tests for Stage 2 quantized ONNX CLIP / MobileCLIP classifier backend."""

from __future__ import annotations

import ast
import hashlib
import math
import struct
import sys
import types
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest
from PIL import Image

from photo_app.catalog import PhotoCache
from photo_app.classifiers.base import Classifier
from photo_app.classifiers.onnx_clip import (
    CLIP_MEAN,
    CLIP_STD,
    KNOWN_MODELS,
    ModelArtifact,
    OnnxClipClassifier,
    OnnxImageEncoder,
    OnnxSessionConfig,
    PreprocessConfig,
    PromptEmbeddingStore,
    ScoringConfig,
    build_onnx_session,
    cosine_similarity,
    fetch_model_artifact,
    l2_normalize,
    load_npy_matrix,
    preprocess_image,
    verify_sha256,
)
from photo_app.models import Photo


class _FakeImageEncoder:
    """In-memory fake ONNX image encoder returning deterministic embeddings."""

    def __init__(self, embedding_by_call: Sequence[Sequence[float]]) -> None:
        self._embeddings = [tuple(float(x) for x in vec) for vec in embedding_by_call]
        self.received_shapes: list[tuple[int, int, int, int]] = []
        self._idx = 0

    def encode_image(self, pixel_values: Any) -> Sequence[float]:
        batch = len(pixel_values)
        channels = len(pixel_values[0])
        height = len(pixel_values[0][0])
        width = len(pixel_values[0][0][0])
        self.received_shapes.append((batch, channels, height, width))
        vec = self._embeddings[min(self._idx, len(self._embeddings) - 1)]
        self._idx += 1
        return vec


def _write_solid_image(
    path: Path,
    size: tuple[int, int] = (400, 300),
    color: tuple[int, int, int] = (128, 64, 255),
    *,
    orientation: int | None = None,
) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    img = Image.new("RGB", size, color)
    try:
        if orientation is not None:
            exif = Image.Exif()
            exif[274] = orientation
            img.save(path, format="JPEG", quality=95, exif=exif.tobytes())
        else:
            img.save(path, format="JPEG", quality=95)
    finally:
        img.close()
    return path


def _write_npy_float32(path: Path, rows: Sequence[Sequence[float]]) -> Path:
    """Write a standard NumPy v1.0 C-contiguous float32 .npy file using stdlib only."""
    num_rows = len(rows)
    num_cols = len(rows[0]) if rows else 0
    header = f"{{'descr': '<f4', 'fortran_order': False, 'shape': ({num_rows}, {num_cols}), }}"
    header_bytes = header.encode("latin1")
    # Pad header + newline so total preamble (6 + 2 + 2 + len) is divisible by 64
    pad_len = (64 - ((10 + len(header_bytes) + 1) % 64)) % 64
    padded_header = header_bytes + (b" " * pad_len) + b"\n"
    payload = b"".join(struct.pack(f"<{num_cols}f", *row) for row in rows)
    path.write_bytes(
        b"\x93NUMPY\x01\x00" + struct.pack("<H", len(padded_header)) + padded_header + payload
    )
    return path


def test_preprocess_image_resizes_center_crops_and_normalizes(tmp_path: Path) -> None:
    # Wide rectangular image (400x200) -> shorter edge resized to 16 (32x16), center-cropped 16x16
    img = Image.new("RGB", (400, 200), (255, 0, 128))
    cfg = PreprocessConfig(image_size=16, mean=CLIP_MEAN, std=CLIP_STD)
    tensor = preprocess_image(img, cfg)

    assert len(tensor) == 1
    assert len(tensor[0]) == 3
    assert len(tensor[0][0]) == 16
    assert len(tensor[0][0][0]) == 16

    expected_r = (1.0 - CLIP_MEAN[0]) / CLIP_STD[0]
    expected_g = (0.0 - CLIP_MEAN[1]) / CLIP_STD[1]
    expected_b = ((128.0 / 255.0) - CLIP_MEAN[2]) / CLIP_STD[2]
    assert float(tensor[0][0][8][8]) == pytest.approx(expected_r, abs=1e-3)
    assert float(tensor[0][1][8][8]) == pytest.approx(expected_g, abs=1e-3)
    assert float(tensor[0][2][8][8]) == pytest.approx(expected_b, abs=1e-3)

    # EXIF-rotated file + RGBA transparency flattened to black
    rotated = _write_solid_image(tmp_path / "rot.jpg", size=(300, 200), orientation=6)
    rot_tensor = preprocess_image(rotated, cfg)
    assert len(rot_tensor[0][0]) == 16
    assert len(rot_tensor[0][0][0]) == 16

    rgba = Image.new("RGBA", (64, 64), (200, 100, 50, 0))
    rgba_tensor = preprocess_image(
        rgba, PreprocessConfig(image_size=8, mean=(0.0, 0.0, 0.0), std=(1.0, 1.0, 1.0))
    )
    assert float(rgba_tensor[0][0][4][4]) == pytest.approx(0.0, abs=1e-5)


def test_prompt_embedding_store_loads_json_ensembles_and_npy_matrices(tmp_path: Path) -> None:
    # 1. JSON with multi-prompt ensemble + negative anchors
    json_path = tmp_path / "prompts.json"
    json_path.write_text(
        """
        {
          "model_version": "clip-vit-b32-prompts-v1",
          "prompts": {
            "family": [[1.0, 0.0, 0.0], [0.8, 0.6, 0.0]],
            "receipt": [0.0, 0.0, 2.0]
          },
          "negative_anchors": [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
          "exclusion_negative_anchors": {
            "receipt": [[0.5, 0.5, 0.0]]
          }
        }
        """,
        encoding="utf-8",
    )

    store = PromptEmbeddingStore.load(json_path)
    assert store.model_version == "clip-vit-b32-prompts-v1"
    assert store.dim == 3

    fam_proto = store.prototype_for("family")
    assert fam_proto is not None
    assert math.isclose(math.sqrt(sum(v * v for v in fam_proto)), 1.0, rel_tol=1e-6)
    # Ensemble average of (1,0,0) and (0.8,0.6,0) points along (1.8, 0.6, 0) normalized
    expected_fam = l2_normalize((1.8, 0.6, 0.0))
    for actual, exp in zip(fam_proto, expected_fam, strict=True):
        assert actual == pytest.approx(exp, abs=1e-6)

    receipt_proto = store.prototype_for("receipt")
    assert receipt_proto == pytest.approx((0.0, 0.0, 1.0), abs=1e-6)
    assert len(store.negative_anchors_for("receipt")) == 3  # 1 per-exclusion + 2 shared

    # 2. Binary .npy + sidecar index JSON
    npy_path = _write_npy_float32(
        tmp_path / "bank.npy",
        [
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [0.7, 0.7, 0.0],
        ],
    )
    matrix = load_npy_matrix(npy_path)
    assert len(matrix) == 4
    assert matrix[0] == pytest.approx((1.0, 0.0, 0.0), abs=1e-6)

    index_path = tmp_path / "bank.index.json"
    index_path.write_text(
        """
        {
          "model_version": "mobileclip2-bank-v1",
          "label_indices": {
            "travel": [0, 3],
            "pets": [1],
            "document": [2]
          },
          "negative_anchor_indices": [0, 1]
        }
        """,
        encoding="utf-8",
    )
    npy_store = PromptEmbeddingStore.load(npy_path)
    assert npy_store.model_version == "mobileclip2-bank-v1"
    assert npy_store.dim == 3
    assert npy_store.prototype_for("pets") == pytest.approx((0.0, 1.0, 0.0), abs=1e-6)
    assert npy_store.prototype_for("document") == pytest.approx((0.0, 0.0, 1.0), abs=1e-6)
    assert len(npy_store.negative_anchors_for("document")) == 2


def test_calibrated_scoring_separates_exclusions_and_prevents_false_positives(
    tmp_path: Path,
) -> None:
    # 4-D orthogonal semantic space:
    # dim 0: family/personal anchor
    # dim 1: travel/beach
    # dim 2: sunset tag
    # dim 3: receipt exclusion
    store = PromptEmbeddingStore.from_prompts(
        prompts={
            "family": (1.0, 0.0, 0.0, 0.0),
            "travel": (0.0, 1.0, 0.0, 0.0),
            "sunset": (0.0, 0.0, 1.0, 0.0),
            "receipt": (0.0, 0.0, 0.0, 1.0),
        },
        negative_anchors=((1.0, 0.0, 0.0, 0.0), (0.0, 1.0, 0.0, 0.0)),
        model_version="test-bank-v1",
    )

    photo_path = _write_solid_image(tmp_path / "photo.jpg", size=(64, 64))
    photo = Photo(path=photo_path, rel_path="photo.jpg")

    # Case 1: Personal travel + sunset photo with slight spurious receipt similarity (0.28).
    # Personal anchor similarity (0.85) >> receipt (0.28), so margin is negative -> NOT excluded.
    travel_emb = l2_normalize((0.1, 0.85, 0.55, 0.28))
    # Case 2: Clear receipt: high receipt sim (0.92), low personal anchors (0.1) -> EXCLUDED.
    receipt_emb = l2_normalize((0.1, 0.05, 0.0, 0.92))
    # Case 3: Ambiguous weak photo: receipt=0.27 vs personal=0.26 (margin 0.01 < 0.05) -> kept.
    ambiguous_emb = l2_normalize((0.26, 0.0, 0.92, 0.27))

    encoder = _FakeImageEncoder([travel_emb, receipt_emb, ambiguous_emb])
    classifier = OnnxClipClassifier(
        store,
        session=encoder,
        model_name="clip-vit-b32-int8",
        preprocess_config=PreprocessConfig(image_size=16),
        scoring_config=ScoringConfig(
            category_min_score=0.25,
            tag_min_score=0.25,
            exclusion_min_score=0.25,
            exclusion_min_margin=0.05,
        ),
    )

    assert isinstance(classifier, Classifier)
    assert classifier.model_version == "clip-vit-b32-int8:test-bank-v1"

    res_travel = classifier.classify(
        photo,
        categories=("family", "travel"),
        tags=("sunset",),
        exclusions=("receipt",),
    )
    assert res_travel.is_excluded is False
    assert res_travel.categories == ("travel",)
    assert res_travel.tags == ("sunset",)
    assert res_travel.scores["travel"] > res_travel.scores["family"]
    assert res_travel.exclusion_scores["receipt"] == pytest.approx(
        cosine_similarity(travel_emb, (0.0, 0.0, 0.0, 1.0)), abs=1e-5
    )

    res_receipt = classifier.classify(
        photo,
        categories=("family", "travel"),
        tags=("sunset",),
        exclusions=("receipt",),
    )
    assert res_receipt.is_excluded is True
    assert res_receipt.exclusions == ("receipt",)
    assert res_receipt.exclusion_scores["receipt"] > 0.85

    res_ambiguous = classifier.classify(
        photo,
        categories=("family", "travel"),
        tags=("sunset",),
        exclusions=("receipt",),
    )
    assert res_ambiguous.is_excluded is False
    assert res_ambiguous.exclusions == ()


def test_classifier_uses_normalized_photo_cache_and_exposes_unit_embedding(tmp_path: Path) -> None:
    store = PromptEmbeddingStore.from_prompts(
        prompts={"landscape": (1.0, 0.0)},
        model_version="v1",
    )
    cache = PhotoCache(tmp_path / "cache")
    raw_path = _write_solid_image(tmp_path / "raw.jpg", size=(300, 200))
    cache.write_normalized(raw_path, "album/raw.jpg")

    # Point Photo.path to a missing path to prove classifier reads from PhotoCache instead.
    photo = Photo(path=tmp_path / "missing_raw.jpg", rel_path="album/raw.jpg")
    encoder = _FakeImageEncoder([(3.0, 4.0)])
    classifier = OnnxClipClassifier(
        store,
        session=encoder,
        preprocess_config=PreprocessConfig(image_size=16),
        cache=cache,
    )

    assert classifier.resolve_image_path(photo) == cache.path_for("album/raw.jpg")
    emb = classifier.embed_image(photo)
    assert emb == pytest.approx((0.6, 0.8), abs=1e-6)
    assert encoder.received_shapes == [(1, 3, 16, 16)]


def test_build_onnx_session_configures_bounded_session_options(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict[str, Any] = {}

    class _FakeSessionOptions:
        def __init__(self) -> None:
            self.intra_op_num_threads = -1
            self.inter_op_num_threads = -1
            self.enable_cpu_mem_arena = True
            self.enable_mem_pattern = True
            self.execution_mode: Any = None

    class _FakeExecutionMode:
        ORT_SEQUENTIAL = "ORT_SEQUENTIAL"

    class _FakeInferenceSession:
        def __init__(
            self,
            model_path: str,
            *,
            sess_options: _FakeSessionOptions,
            providers: list[str],
        ) -> None:
            captured["model_path"] = model_path
            captured["sess_options"] = sess_options
            captured["providers"] = providers

    fake_ort = types.SimpleNamespace(
        SessionOptions=_FakeSessionOptions,
        ExecutionMode=_FakeExecutionMode,
        InferenceSession=_FakeInferenceSession,
    )
    monkeypatch.setitem(sys.modules, "onnxruntime", fake_ort)

    model_file = tmp_path / "vision_model_int8.onnx"
    model_file.write_bytes(b"fake-onnx-model")

    cfg = OnnxSessionConfig(
        intra_op_num_threads=2,
        inter_op_num_threads=1,
        enable_cpu_mem_arena=False,
        enable_mem_pattern=False,
        providers=("CPUExecutionProvider",),
    )
    build_onnx_session(model_file, cfg)

    assert captured["model_path"] == str(model_file)
    assert captured["providers"] == ["CPUExecutionProvider"]
    opts = captured["sess_options"]
    assert opts.intra_op_num_threads == 2
    assert opts.inter_op_num_threads == 1
    assert opts.enable_cpu_mem_arena is False
    assert opts.enable_mem_pattern is False
    assert opts.execution_mode == "ORT_SEQUENTIAL"


def test_model_provenance_fetch_and_sha256_verification(tmp_path: Path) -> None:
    assert "clip-vit-b32-int8" in KNOWN_MODELS
    assert "mobileclip2-s0-vision" in KNOWN_MODELS
    for artifact in KNOWN_MODELS.values():
        assert len(artifact.sha256) == 64
        assert artifact.url.startswith("https://")

    payload = b"quantized-onnx-weights-payload"
    good_hash = hashlib.sha256(payload).hexdigest()
    artifact = ModelArtifact(
        name="test-clip",
        filename="test_vision.onnx",
        url="https://example.invalid/test_vision.onnx",
        sha256=good_hash,
        embedding_dim=512,
        preprocess=PreprocessConfig(),
        description="Test artifact",
    )

    downloads: list[str] = []

    def _fake_downloader(url: str, dest: Path) -> None:
        downloads.append(url)
        dest.write_bytes(payload)

    fetched = fetch_model_artifact(artifact, tmp_path / "models", downloader=_fake_downloader)
    assert fetched.is_file()
    assert verify_sha256(fetched, good_hash) is True
    assert downloads == [artifact.url]

    # Second fetch reuses verified file without re-downloading
    reused = fetch_model_artifact(artifact, tmp_path / "models", downloader=_fake_downloader)
    assert reused == fetched
    assert len(downloads) == 1

    # Corrupt download fails SHA-256 check and leaves no corrupt file or temp file
    bad_dir = tmp_path / "bad_models"

    def _corrupt_downloader(url: str, dest: Path) -> None:
        dest.write_bytes(b"corrupted-bytes")

    with pytest.raises(ValueError, match="SHA-256"):
        fetch_model_artifact(artifact, bad_dir, downloader=_corrupt_downloader)
    assert not (bad_dir / artifact.filename).exists()
    assert list(bad_dir.iterdir()) == []


def test_core_modules_and_onnx_clip_have_no_top_level_onnxruntime_imports() -> None:
    src_root = Path(__file__).resolve().parents[1] / "src" / "photo_app"
    files_to_check = [
        src_root / "models.py",
        src_root / "scanner.py",
        src_root / "pipeline.py",
        src_root / "catalog.py",
        src_root / "classifiers" / "onnx_clip.py",
        src_root / "classifiers" / "prompts.py",
    ]
    forbidden = {"onnxruntime", "torch", "transformers", "timm"}

    for file_path in files_to_check:
        tree = ast.parse(file_path.read_text(encoding="utf-8"))
        # Top-level statements only (lazy imports inside functions are allowed in onnx_clip.py).
        top_level_imports: set[str] = set()
        for node in tree.body:
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top_level_imports.add(alias.name.split(".")[0])
            elif isinstance(node, ast.ImportFrom) and node.module:
                top_level_imports.add(node.module.split(".")[0])
        assert top_level_imports.isdisjoint(forbidden), (
            f"Top-level ML import found in {file_path.name}: {top_level_imports & forbidden}"
        )


def test_onnx_image_encoder_lazy_session_and_edge_cases(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[tuple[list[str], list[str]]] = []

    class _FakeSessionOptions:
        pass

    class _FakeNode:
        def __init__(self, name: str) -> None:
            self.name = name

    class _FakeInferenceSession:
        def __init__(self, model_path: str, *, sess_options: Any, providers: list[str]) -> None:
            self.model_path = model_path

        def get_inputs(self) -> list[_FakeNode]:
            return [_FakeNode("pixel_values")]

        def get_outputs(self) -> list[_FakeNode]:
            return [_FakeNode("last_hidden_state"), _FakeNode("image_embeds")]

        def run(self, output_names: list[str], feed: dict[str, Any]) -> list[Any]:
            calls.append((output_names, list(feed.keys())))
            return [[[0.6, 0.8, 0.0]]]

    fake_ort = types.SimpleNamespace(
        SessionOptions=_FakeSessionOptions,
        InferenceSession=_FakeInferenceSession,
    )
    monkeypatch.setitem(sys.modules, "onnxruntime", fake_ort)

    model_file = tmp_path / "vision.onnx"
    model_file.write_bytes(b"fake")
    encoder = OnnxImageEncoder(model_file)

    store = PromptEmbeddingStore.from_prompts(
        prompts={
            "family": (1.0, 0.0, 0.0),
            "travel": (0.0, 1.0, 0.0),
            "pets": (0.0, 0.0, 1.0),
        },
        model_version="v1",
    )
    clf = OnnxClipClassifier(
        store,
        model_path=model_file,
        preprocess_config=PreprocessConfig(image_size=8),
        scoring_config=ScoringConfig(category_min_score=0.5, max_categories=1),
    )
    # No ONNX session created until first inference call (lazy init)
    assert calls == []

    photo = Photo(path=_write_solid_image(tmp_path / "p.jpg", size=(32, 32)), rel_path="p.jpg")
    # Also exercise OnnxImageEncoder directly
    direct = encoder.encode_image([[[[0.0]]]])
    assert direct == pytest.approx((0.6, 0.8, 0.0))

    res = clf.classify(photo, categories=("family", "travel", "pets"))
    assert calls[-1] == (["image_embeds"], ["pixel_values"])
    # Both travel (0.8) and family (0.6) exceed 0.5, but max_categories=1 caps to top match
    assert res.categories == ("travel",)
    assert set(res.scores.keys()) == {"family", "travel", "pets"}

    # Validation checks
    with pytest.raises(ValueError, match="session|model_path"):
        OnnxClipClassifier(store)
    with pytest.raises(ValueError, match="image_size"):
        PreprocessConfig(image_size=0)
    with pytest.raises(ValueError, match="intra_op_num_threads"):
        OnnxSessionConfig(intra_op_num_threads=0)
    with pytest.raises(ValueError, match="max_categories"):
        ScoringConfig(max_categories=0)

    # Dimension mismatch between encoder output and prompt bank raises ValueError
    wrong_dim_clf = OnnxClipClassifier(
        store,
        session=_FakeImageEncoder([(1.0, 0.0)]),
        preprocess_config=PreprocessConfig(image_size=8),
    )
    with pytest.raises(ValueError, match="dim"):
        wrong_dim_clf.embed_image(photo)


def test_prompt_pack_builds_embedding_bank_and_scores_wall_worthiness_without_extra_vision_pass(
    tmp_path: Path,
) -> None:
    from photo_app.classifiers.prompts import (
        DEFAULT_PROMPT_PACK,
        WALL_WORTHY_LABEL,
        TextEncoder,
        write_prompt_embedding_bank,
    )

    # 1. Default prompt pack includes required positive categories, expanded utilitarian exclusions,
    # and contrastive wall-worthiness prompts.
    assert set(DEFAULT_PROMPT_PACK.categories.keys()) >= {
        "family_people",
        "pets",
        "landscape_nature",
        "travel_architecture",
        "celebration",
    }
    assert set(DEFAULT_PROMPT_PACK.exclusions.keys()) >= {
        "receipt",
        "document",
        "screenshot",
        "whiteboard",
        "product_label",
        "reference_snapshot",
    }
    assert DEFAULT_PROMPT_PACK.wall_worthy_positive
    assert DEFAULT_PROMPT_PACK.wall_worthy_negative

    # Deterministic 4-D fake text encoder:
    # dim 0 = wall-worthy / positive photo, dim 1 = mundane snapshot,
    # dim 2 = utilitarian clutter (receipt/spec plate/screenshot), dim 3 = baseline
    class _FakeTextEncoder:
        def encode_texts(self, texts: Sequence[str]) -> list[tuple[float, ...]]:
            vecs: list[tuple[float, ...]] = []
            for text in texts:
                low = text.lower()
                if any(
                    k in low
                    for k in (
                        "receipt",
                        "invoice",
                        "document",
                        "screenshot",
                        "whiteboard",
                        "barcode",
                        "serial",
                        "spec",
                        "meter",
                        "reference",
                        "reminder",
                        "utilitarian",
                        "wiring",
                        "parking",
                        "text",
                        "screen",
                        "price tag",
                    )
                ):
                    vecs.append((0.0, 0.1, 0.99, 0.05))
                elif any(
                    k in low
                    for k in ("mundane", "errand", "windowsill", "shelf", "clutter", "casual")
                ):
                    vecs.append((0.05, 0.99, 0.05, 0.05))
                else:
                    vecs.append((0.99, 0.05, 0.0, 0.05))
            return vecs

    encoder = _FakeTextEncoder()
    assert isinstance(encoder, TextEncoder)

    bank_path = write_prompt_embedding_bank(
        DEFAULT_PROMPT_PACK,
        encoder,
        tmp_path / "prompt_bank.json",
    )
    store = PromptEmbeddingStore.load(bank_path)
    assert WALL_WORTHY_LABEL in store.labels

    photo_path = _write_solid_image(tmp_path / "sample.jpg", (32, 32), (100, 140, 180))
    photo = Photo(path=photo_path, rel_path="sample.jpg")

    # 2. Classify wall-worthy, mundane, and utilitarian embeddings — 1 vision pass per photo
    fake_session = _FakeImageEncoder(
        [
            (0.99, 0.05, 0.0, 0.05),  # wall-worthy photo
            (0.05, 0.99, 0.05, 0.05),  # mundane "plant in window" snapshot
            (0.0, 0.1, 0.99, 0.05),  # receipt / spec plate
        ]
    )
    clf = OnnxClipClassifier(
        store,
        session=fake_session,
        preprocess_config=PreprocessConfig(image_size=8),
    )

    exclusions = tuple(DEFAULT_PROMPT_PACK.exclusions.keys())
    categories = tuple(DEFAULT_PROMPT_PACK.categories.keys())

    res_wall = clf.classify(photo, categories=categories, exclusions=exclusions)
    res_mundane = clf.classify(photo, categories=categories, exclusions=exclusions)
    res_clutter = clf.classify(photo, categories=categories, exclusions=exclusions)

    assert len(fake_session.received_shapes) == 3  # exactly 1 vision forward pass per photo
    assert res_wall.is_excluded is False
    assert res_wall.interest_score is not None and res_wall.interest_score > 0.75
    assert res_mundane.is_excluded is False
    assert res_mundane.interest_score is not None and res_mundane.interest_score < 0.25
    assert res_wall.interest_score > res_mundane.interest_score
    assert res_clutter.is_excluded is True
    assert set(res_clutter.exclusions) & {"receipt", "product_label", "screenshot"}

    # 3. Prompt bank without wall_worthy yields interest_score=None (backwards compatibility)
    plain_store = PromptEmbeddingStore.from_prompts({"family_people": [1.0, 0.0, 0.0, 0.0]})
    plain_clf = OnnxClipClassifier(
        plain_store,
        session=_FakeImageEncoder([(1.0, 0.0, 0.0, 0.0)]),
        preprocess_config=PreprocessConfig(image_size=8),
    )
    assert plain_clf.classify(photo, categories=("family_people",)).interest_score is None


def test_transformers_clip_text_encoder_handles_tensor_and_model_output(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from photo_app.classifiers.prompts import TransformersClipTextEncoder

    class _FakeTensor:
        def __init__(self, rows: list[list[float]]) -> None:
            self._rows = rows

        def __bool__(self) -> bool:
            raise RuntimeError("Boolean value of Tensor with more than one value is ambiguous")

        def cpu(self) -> _FakeTensor:
            return self

        def tolist(self) -> list[list[float]]:
            return self._rows

    class _FakeModelOutput:
        def __init__(
            self,
            *,
            text_embeds: _FakeTensor | None = None,
            pooler_output: _FakeTensor | None = None,
        ) -> None:
            self.text_embeds = text_embeds
            self.pooler_output = pooler_output

    class _FakeNoGrad:
        def __enter__(self) -> None:
            return None

        def __exit__(self, *args: object) -> None:
            return None

    fake_torch = types.SimpleNamespace(Tensor=_FakeTensor, no_grad=_FakeNoGrad)
    returned_output: list[Any] = []

    class _FakeProcessor:
        @classmethod
        def from_pretrained(cls, model_id: str) -> _FakeProcessor:
            return cls()

        def __call__(self, **kwargs: Any) -> dict[str, Any]:
            return {"input_ids": [[1, 2, 3]]}

    class _FakeModel:
        @classmethod
        def from_pretrained(cls, model_id: str) -> _FakeModel:
            return cls()

        def eval(self) -> None:
            return None

        def get_text_features(self, **kwargs: Any) -> Any:
            return returned_output[0]

    fake_transformers = types.SimpleNamespace(
        CLIPProcessor=_FakeProcessor,
        CLIPModel=_FakeModel,
    )

    real_import_module = __import__("importlib").import_module

    def _fake_import(name: str, package: str | None = None) -> Any:
        if name == "torch":
            return fake_torch
        if name == "transformers":
            return fake_transformers
        return real_import_module(name, package)

    monkeypatch.setattr("photo_app.classifiers.prompts.importlib.import_module", _fake_import)

    encoder = TransformersClipTextEncoder("fake/clip")

    # transformers 4.x: returns Tensor directly
    returned_output[:] = [_FakeTensor([[1.0, 2.0], [3.0, 4.0]])]
    assert encoder.encode_texts(["a", "b"]) == [(1.0, 2.0), (3.0, 4.0)]

    # transformers 5.x: returns ModelOutput with pooler_output
    returned_output[:] = [_FakeModelOutput(pooler_output=_FakeTensor([[5.0, 6.0]]))]
    assert encoder.encode_texts(["a"]) == [(5.0, 6.0)]

    # ModelOutput with text_embeds (must not evaluate Tensor truthiness)
    returned_output[:] = [_FakeModelOutput(text_embeds=_FakeTensor([[7.0, 8.0]]))]
    assert encoder.encode_texts(["a"]) == [(7.0, 8.0)]


def test_onnx_clip_classifier_model_version_deduplicates_model_prefix() -> None:
    session = _FakeImageEncoder([(1.0, 0.0)])

    prefixed_store = PromptEmbeddingStore.from_prompts(
        {"family_people": [1.0, 0.0]},
        model_version="clip-vit-b32-int8:wall-worthy-v1",
    )
    prefixed_clf = OnnxClipClassifier(
        prefixed_store,
        session=session,
        model_name="clip-vit-b32-int8",
    )
    assert prefixed_clf.model_version == "clip-vit-b32-int8:wall-worthy-v1"

    plain_store = PromptEmbeddingStore.from_prompts(
        {"family_people": [1.0, 0.0]},
        model_version="wall-worthy-v1",
    )
    plain_clf = OnnxClipClassifier(
        plain_store,
        session=session,
        model_name="clip-vit-b32-int8",
    )
    assert plain_clf.model_version == "clip-vit-b32-int8:wall-worthy-v1"

    other_store = PromptEmbeddingStore.from_prompts(
        {"family_people": [1.0, 0.0]},
        model_version="other-model:v1",
    )
    other_clf = OnnxClipClassifier(
        other_store,
        session=session,
        model_name="clip-vit-b32-int8",
    )
    assert other_clf.model_version == "clip-vit-b32-int8:other-model:v1"


@pytest.mark.slow
@pytest.mark.onnx
def test_real_onnx_runtime_smoke_opt_in() -> None:
    pytest.importorskip("onnxruntime")
    model_path = Path("models") / KNOWN_MODELS["clip-vit-b32-int8"].filename
    if not model_path.is_file():
        pytest.skip(f"Local ONNX weights not present at {model_path}")
    session = build_onnx_session(model_path)
    assert session is not None
