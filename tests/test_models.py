import ast
import sys
from dataclasses import FrozenInstanceError
from datetime import datetime
from pathlib import Path

import pytest

from photo_app.models import (
    AdmissionConfig,
    ClassificationResult,
    DeduplicationConfig,
    ExifMetadata,
    Photo,
    PhotoAnalysis,
    PhotoFingerprint,
    QualityReport,
)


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
    assert classified.exif is None
    assert classified.quality is None
    assert classified.dhash is None
    assert classified.cluster_id is None
    assert classified.is_cluster_representative is True
    assert classified.error is None


def test_stage1_models_defaults_and_properties() -> None:
    exif = ExifMetadata(
        captured_at=datetime(2025, 6, 15, 10, 30, 0),
        width=4032,
        height=3024,
        orientation=1,
        camera_make="Apple",
        camera_model="iPhone 15",
        latitude=37.7749,
        longitude=-122.4194,
    )
    assert exif.width == 4032
    assert exif.camera_model == "iPhone 15"

    quality = QualityReport(
        width=1920,
        height=1200,
        luma=128.5,
        sharpness=412.0,
        sharpness_weight=0.85,
        admission_reject=None,
        needs_backdrop=False,
    )
    assert quality.aspect == pytest.approx(1.6)
    assert quality.admission_reject is None

    admission = AdmissionConfig()
    assert admission.min_long_side == 1200
    assert admission.min_aspect == pytest.approx(0.55)
    assert admission.max_aspect == pytest.approx(2.4)
    assert admission.cover_min_long_side == 1920
    assert admission.single_max_aspect == pytest.approx(2.2)
    assert admission.screenshot_extensions == (".png", ".webp")
    assert admission.screenshot_min_luma == pytest.approx(235.0)

    dedup = DeduplicationConfig()
    assert dedup.max_hamming == 12
    assert dedup.max_gap_seconds == pytest.approx(90.0)

    with pytest.raises(FrozenInstanceError):
        admission.min_long_side = 800  # type: ignore[misc]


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
