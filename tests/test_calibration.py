"""Unit tests for local golden-set prompt calibration helper."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path

import pytest
from PIL import Image

from photo_app.classifiers.calibration import (
    GoldenExample,
    evaluate_golden_set,
    format_calibration_report,
    load_golden_set,
)
from photo_app.models import ClassificationResult, Photo


class _StubCalibrationClassifier:
    def __init__(self, outputs: Mapping[str, ClassificationResult]) -> None:
        self._outputs = outputs

    @property
    def model_version(self) -> str:
        return "stub-cal-v1"

    def classify(
        self,
        photo: Photo,
        *,
        categories: Sequence[str] = (),
        tags: Sequence[str] = (),
        exclusions: Sequence[str] = (),
    ) -> ClassificationResult:
        return self._outputs[photo.rel_path]


def _make_jpeg(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    img = Image.new("RGB", (32, 32), (80, 120, 160))
    try:
        img.save(path, format="JPEG")
    finally:
        img.close()


def test_load_golden_set_from_csv_and_json(tmp_path: Path) -> None:
    csv_path = tmp_path / "golden.csv"
    csv_path.write_text(
        "rel_path,expected_exclude,expected_category\n"
        "2025/beach.jpg,false,travel\n"
        "2025/receipt.jpg,true,\n"
        "2025/dog.jpg,0,pets\n",
        encoding="utf-8",
    )
    from_csv = load_golden_set(csv_path)
    assert from_csv == [
        GoldenExample(
            rel_path="2025/beach.jpg", expected_exclude=False, expected_category="travel"
        ),
        GoldenExample(rel_path="2025/receipt.jpg", expected_exclude=True, expected_category=None),
        GoldenExample(rel_path="2025/dog.jpg", expected_exclude=False, expected_category="pets"),
    ]

    json_path = tmp_path / "golden.json"
    json_path.write_text(
        """
        {
          "examples": [
            {
              "rel_path": "2025/beach.jpg",
              "expected_exclude": false,
              "expected_category": "travel"
            },
            {"rel_path": "2025/receipt.jpg", "expected_exclude": true}
          ]
        }
        """,
        encoding="utf-8",
    )
    from_json = load_golden_set(json_path)
    assert from_json == from_csv[:2]


def test_evaluate_golden_set_computes_precision_recall_and_confusion(tmp_path: Path) -> None:
    photos_dir = tmp_path / "photos"
    for rel in ("keep_ok.jpg", "keep_fp.jpg", "bad_tp.jpg", "bad_fn.jpg"):
        _make_jpeg(photos_dir / rel)

    examples = [
        GoldenExample(rel_path="keep_ok.jpg", expected_exclude=False, expected_category="travel"),
        GoldenExample(rel_path="keep_fp.jpg", expected_exclude=False, expected_category="family"),
        GoldenExample(rel_path="bad_tp.jpg", expected_exclude=True, expected_category=None),
        GoldenExample(rel_path="bad_fn.jpg", expected_exclude=True, expected_category=None),
        GoldenExample(rel_path="missing.jpg", expected_exclude=False, expected_category="pets"),
    ]

    classifier = _StubCalibrationClassifier(
        {
            "keep_ok.jpg": ClassificationResult(
                categories=("travel",), scores={"travel": 0.9}, model_version="stub-cal-v1"
            ),
            "keep_fp.jpg": ClassificationResult(
                categories=("travel",),
                scores={"travel": 0.6},
                exclusions=("receipt",),
                exclusion_scores={"receipt": 0.4},
                model_version="stub-cal-v1",
            ),
            "bad_tp.jpg": ClassificationResult(
                exclusions=("receipt",),
                exclusion_scores={"receipt": 0.85},
                model_version="stub-cal-v1",
            ),
            "bad_fn.jpg": ClassificationResult(
                categories=("family",), scores={"family": 0.3}, model_version="stub-cal-v1"
            ),
        }
    )

    report = evaluate_golden_set(
        classifier,
        photos_dir,
        examples,
        categories=("family", "travel", "pets"),
        exclusions=("receipt",),
    )

    assert report.model_version == "stub-cal-v1"
    assert report.total == 4
    assert report.missing_files == ("missing.jpg",)

    m = report.exclusion_metrics
    assert (m.tp, m.fp, m.tn, m.fn) == (1, 1, 1, 1)
    assert m.precision == pytest.approx(0.5)
    assert m.recall == pytest.approx(0.5)
    assert m.f1 == pytest.approx(0.5)
    assert report.false_positives == ("keep_fp.jpg",)
    assert report.false_negatives == ("bad_fn.jpg",)

    assert report.category_total == 2
    assert report.category_correct == 1
    assert report.category_accuracy == pytest.approx(0.5)
    assert report.category_confusion == {
        "travel": {"travel": 1},
        "family": {"travel": 1},
    }

    text = format_calibration_report(report)
    assert "stub-cal-v1" in text
    assert "Precision: 50.0%" in text
    assert "Recall: 50.0%" in text
    assert "keep_fp.jpg" in text
    assert "Category Accuracy: 1/2 (50.0%)" in text


def test_calibration_evaluates_wall_worthiness_and_low_interest_threshold(tmp_path: Path) -> None:
    photos_dir = tmp_path / "photos"
    for rel in ("sunset.jpg", "window_plant.jpg", "shelf_item.jpg", "receipt.jpg"):
        _make_jpeg(photos_dir / rel)

    csv_path = tmp_path / "golden_interest.csv"
    csv_path.write_text(
        "rel_path,expected_exclude,expected_category,expected_low_interest\n"
        "sunset.jpg,false,landscape_nature,false\n"
        "window_plant.jpg,false,,true\n"
        "shelf_item.jpg,false,,true\n"
        "receipt.jpg,true,,false\n",
        encoding="utf-8",
    )
    examples = load_golden_set(csv_path)
    assert [e.expected_low_interest for e in examples] == [False, True, True, False]

    classifier = _StubCalibrationClassifier(
        {
            "sunset.jpg": ClassificationResult(
                categories=("landscape_nature",),
                scores={"landscape_nature": 0.45},
                interest_score=0.88,
                model_version="clip-vit-b32-int8:v1",
            ),
            "window_plant.jpg": ClassificationResult(
                categories=(),
                interest_score=0.22,
                model_version="clip-vit-b32-int8:v1",
            ),
            "shelf_item.jpg": ClassificationResult(
                categories=(),
                interest_score=0.52,
                model_version="clip-vit-b32-int8:v1",
            ),
            "receipt.jpg": ClassificationResult(
                exclusions=("receipt",),
                exclusion_scores={"receipt": 0.85},
                interest_score=0.10,
                model_version="clip-vit-b32-int8:v1",
            ),
        }
    )

    report = evaluate_golden_set(
        classifier,
        photos_dir,
        examples,
        categories=("landscape_nature",),
        exclusions=("receipt",),
        min_interest_score=0.40,
    )
    assert report.interest_summary is not None
    assert report.interest_summary.kept_mean == pytest.approx(0.88)
    assert report.interest_summary.low_interest_mean == pytest.approx((0.22 + 0.52) / 2.0)
    assert report.interest_summary.threshold == pytest.approx(0.40)
    assert report.interest_summary.metrics is not None
    # window_plant caught (TP=1), shelf_item missed (FN=1), sunset kept (TN=1), FP=0
    assert (
        report.interest_summary.metrics.tp,
        report.interest_summary.metrics.fp,
        report.interest_summary.metrics.tn,
        report.interest_summary.metrics.fn,
    ) == (1, 0, 1, 1)

    text = format_calibration_report(report)
    assert "Wall-Worthiness" in text
    assert "0.40" in text
    assert "shelf_item.jpg" in text
