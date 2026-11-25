import ast
import sys
from dataclasses import FrozenInstanceError
from pathlib import Path

import pytest

from photo_app.models import ClassificationResult, Photo, PhotoAnalysis, PhotoFingerprint


def test_photo_with_fingerprint_and_immutability() -> None:
    fingerprint = PhotoFingerprint(size=2048, mtime=1700000000.5, etag='"etag-1"')
    photo = Photo(
        path=Path("library/2025/beach.jpg"), rel_path="2025/beach.jpg", fingerprint=fingerprint
    )

    assert photo.path == Path("library/2025/beach.jpg")
    assert photo.rel_path == "2025/beach.jpg"
    assert photo.fingerprint == fingerprint
    assert photo.fingerprint is not None
    assert photo.fingerprint.size == 2048
    assert photo.fingerprint.mtime == 1700000000.5
    assert photo.fingerprint.etag == '"etag-1"'

    with pytest.raises(FrozenInstanceError):
        photo.rel_path = "other.jpg"  # type: ignore[misc]


@pytest.mark.parametrize(
    "bad_rel_path",
    [
        "",
        "/leading/slash.jpg",
        r"windows\backslash.jpg",
        "../escape.jpg",
        "nested/../escape.jpg",
    ],
)
def test_photo_rejects_invalid_rel_path(bad_rel_path: str) -> None:
    with pytest.raises(ValueError, match="rel_path"):
        Photo(path=Path("img.jpg"), rel_path=bad_rel_path)


def test_classification_result_defaults_and_properties() -> None:
    empty = ClassificationResult()
    assert empty.categories == ()
    assert empty.tags == ()
    assert empty.scores == {}
    assert empty.exclusions == ()
    assert empty.exclusion_scores == {}
    assert empty.model_version is None
    assert empty.is_excluded is False
    assert empty.top_category is None

    positive = ClassificationResult(
        categories=("travel", "landscape"),
        tags=("beach", "sunset"),
        scores={"travel": 0.91, "landscape": 0.74, "beach": 0.88},
        model_version="onnx-clip-v1",
    )
    assert positive.is_excluded is False
    assert positive.top_category == "travel"
    assert positive.model_version == "onnx-clip-v1"

    excluded = ClassificationResult(
        categories=(),
        scores={"travel": 0.12},
        exclusions=("receipt",),
        exclusion_scores={"receipt": 0.89},
        model_version="onnx-clip-v1",
    )
    assert excluded.is_excluded is True
    assert excluded.top_category is None
    assert excluded.exclusion_scores["receipt"] == 0.89


def test_photo_analysis_container() -> None:
    photo = Photo(path=Path("img.jpg"), rel_path="img.jpg")
    unclassified = PhotoAnalysis(photo=photo)
    assert unclassified.photo == photo
    assert unclassified.classification is None

    result = ClassificationResult(categories=("family",), scores={"family": 0.95})
    classified = PhotoAnalysis(photo=photo, classification=result)
    assert classified.classification == result


def test_models_module_is_leaf_only_stdlib() -> None:
    models_path = Path(__file__).resolve().parents[1] / "src" / "photo_app" / "models.py"
    tree = ast.parse(models_path.read_text(encoding="utf-8"))

    imported_roots: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported_roots.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom):
            if node.level > 0:
                pytest.fail("models.py must not perform relative internal imports")
            if node.module:
                imported_roots.add(node.module.split(".")[0])

    forbidden = {"photo_app", "sqlite3", "PIL", "onnxruntime"}
    assert imported_roots.isdisjoint(forbidden)
    assert imported_roots.issubset(sys.stdlib_module_names)
