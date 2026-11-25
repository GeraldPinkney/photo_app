from collections.abc import Sequence
from pathlib import Path

import pytest

from photo_app.classifiers import Classifier
from photo_app.models import ClassificationResult, Photo
from photo_app.pipeline import PhotoPipeline, classify_directory


class FakeClassifier:
    """In-memory fake classifier for offline unit tests."""

    def __init__(self, version: str = "fake-v1") -> None:
        self._version = version
        self.calls: list[tuple[str, tuple[str, ...], tuple[str, ...], tuple[str, ...]]] = []

    @property
    def model_version(self) -> str:
        return self._version

    def classify(
        self,
        photo: Photo,
        *,
        categories: Sequence[str] = (),
        tags: Sequence[str] = (),
        exclusions: Sequence[str] = (),
    ) -> ClassificationResult:
        cat_tuple = tuple(categories)
        tag_tuple = tuple(tags)
        exc_tuple = tuple(exclusions)
        self.calls.append((photo.rel_path, cat_tuple, tag_tuple, exc_tuple))

        if "receipt" in photo.rel_path.lower() and "receipt" in exc_tuple:
            return ClassificationResult(
                categories=(),
                tags=(),
                scores={"travel": 0.08},
                exclusions=("receipt",),
                exclusion_scores={"receipt": 0.91},
                model_version=self._version,
            )

        matched_category = cat_tuple[0] if cat_tuple else "uncategorized"
        matched_tags = (tag_tuple[0],) if tag_tuple else ()
        return ClassificationResult(
            categories=(matched_category,),
            tags=matched_tags,
            scores={matched_category: 0.94},
            exclusions=(),
            exclusion_scores={"receipt": 0.05} if "receipt" in exc_tuple else {},
            model_version=self._version,
        )


def _touch(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"img")
    return path


def test_fake_classifier_satisfies_protocol() -> None:
    fake = FakeClassifier()
    assert isinstance(fake, Classifier)


def test_pipeline_analyzes_directory_with_fake_classifier(tmp_path: Path) -> None:
    _touch(tmp_path / "01_beach.jpg")
    _touch(tmp_path / "docs" / "02_receipt.png")
    fake = FakeClassifier(version="fake-clip-1")

    pipeline = PhotoPipeline(
        fake,
        categories=["travel", "family"],
        tags=["outdoor", "indoor"],
        exclusions=["receipt", "screenshot"],
    )
    analyses = pipeline.analyze_directory(tmp_path)

    assert [a.photo.rel_path for a in analyses] == ["01_beach.jpg", "docs/02_receipt.png"]
    assert len(fake.calls) == 2
    assert fake.calls[0] == (
        "01_beach.jpg",
        ("travel", "family"),
        ("outdoor", "indoor"),
        ("receipt", "screenshot"),
    )

    first = analyses[0].classification
    assert first is not None
    assert first.top_category == "travel"
    assert first.tags == ("outdoor",)
    assert first.is_excluded is False
    assert first.model_version == "fake-clip-1"

    second = analyses[1].classification
    assert second is not None
    assert second.is_excluded is True
    assert second.exclusions == ("receipt",)
    assert second.exclusion_scores["receipt"] == 0.91


def test_pipeline_without_classifier_returns_unclassified_analyses(tmp_path: Path) -> None:
    _touch(tmp_path / "sunset.jpg")

    analyses = PhotoPipeline(classifier=None).analyze_directory(tmp_path)

    assert len(analyses) == 1
    assert analyses[0].photo.rel_path == "sunset.jpg"
    assert analyses[0].classification is None


def test_pipeline_empty_directory_does_not_call_classifier(tmp_path: Path) -> None:
    fake = FakeClassifier()
    analyses = PhotoPipeline(fake, categories=["family"]).analyze_directory(tmp_path)

    assert analyses == []
    assert fake.calls == []


def test_pipeline_invalid_directory_propagates_errors(tmp_path: Path) -> None:
    pipeline = PhotoPipeline(FakeClassifier())

    with pytest.raises(FileNotFoundError):
        pipeline.analyze_directory(tmp_path / "missing")

    single_file = _touch(tmp_path / "not_a_dir.jpg")
    with pytest.raises(NotADirectoryError):
        pipeline.analyze_directory(single_file)


def test_classify_directory_convenience_helper(tmp_path: Path) -> None:
    _touch(tmp_path / "trip.jpg")
    fake = FakeClassifier()

    analyses = classify_directory(
        tmp_path,
        fake,
        categories=["travel"],
        tags=["mountain"],
        exclusions=["receipt"],
    )

    assert len(analyses) == 1
    assert analyses[0].classification is not None
    assert analyses[0].classification.top_category == "travel"
    assert analyses[0].classification.tags == ("mountain",)
