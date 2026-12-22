"""Local golden-set prompt and threshold calibration helper."""

from __future__ import annotations

import csv
import json
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from photo_app.classifiers.base import Classifier
from photo_app.models import Photo

_TRUTHY = frozenset({"1", "true", "yes", "y", "exclude"})
_FALSY = frozenset({"0", "false", "no", "n", "keep", ""})


@dataclass(frozen=True, slots=True)
class GoldenExample:
    """Single labeled ground-truth example in a local calibration golden set."""

    rel_path: str
    expected_exclude: bool
    expected_category: str | None = None
    expected_low_interest: bool = False


@dataclass(frozen=True, slots=True)
class ExclusionMetrics:
    """Binary classification metrics for semantic exclusion calibration."""

    tp: int
    fp: int
    tn: int
    fn: int

    @property
    def precision(self) -> float:
        """Fraction of predicted exclusions that were truly expected exclusions."""
        denom = self.tp + self.fp
        return self.tp / denom if denom > 0 else 0.0

    @property
    def recall(self) -> float:
        """Fraction of truly expected exclusions successfully caught."""
        denom = self.tp + self.fn
        return self.tp / denom if denom > 0 else 0.0

    @property
    def f1(self) -> float:
        """Harmonic mean of exclusion precision and recall."""
        p = self.precision
        r = self.recall
        return (2.0 * p * r / (p + r)) if (p + r) > 0.0 else 0.0


@dataclass(frozen=True, slots=True)
class InterestCalibrationSummary:
    """Wall-worthiness / interest score summary across non-excluded golden examples."""

    kept_count: int
    kept_mean: float | None
    low_interest_count: int
    low_interest_mean: float | None
    threshold: float | None = None
    metrics: ExclusionMetrics | None = None
    false_positives: tuple[str, ...] = ()
    false_negatives: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class CalibrationReport:
    """Summary of golden-set exclusion precision/recall and category confusion."""

    model_version: str
    total: int
    missing_files: tuple[str, ...]
    exclusion_metrics: ExclusionMetrics
    false_positives: tuple[str, ...]
    false_negatives: tuple[str, ...]
    category_total: int
    category_correct: int
    category_confusion: Mapping[str, Mapping[str, int]]
    interest_summary: InterestCalibrationSummary | None = None

    @property
    def category_accuracy(self) -> float:
        """Top-1 category accuracy across examples with an ``expected_category``."""
        return self.category_correct / self.category_total if self.category_total > 0 else 0.0


def _parse_bool(raw: object) -> bool:
    if isinstance(raw, bool):
        return raw
    if isinstance(raw, (int, float)) and not isinstance(raw, bool):
        return bool(raw)
    text = str(raw).strip().lower()
    if text in _TRUTHY:
        return True
    if text in _FALSY:
        return False
    raise ValueError(f"Unable to parse boolean value for expected_exclude: {raw!r}")


def _clean_category(raw: object) -> str | None:
    if raw is None:
        return None
    text = str(raw).strip()
    return text or None


def load_golden_set(path: Path) -> list[GoldenExample]:
    """Load golden-set calibration examples from a CSV or JSON file."""
    suffix = path.suffix.lower()
    if suffix == ".csv":
        examples: list[GoldenExample] = []
        with path.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            if reader.fieldnames is None or "rel_path" not in reader.fieldnames:
                raise ValueError(f"Golden-set CSV {path} must contain a 'rel_path' header")
            for row in reader:
                rel_path = (row.get("rel_path") or "").strip()
                if not rel_path:
                    continue
                examples.append(
                    GoldenExample(
                        rel_path=rel_path,
                        expected_exclude=_parse_bool(row.get("expected_exclude", "")),
                        expected_category=_clean_category(row.get("expected_category")),
                        expected_low_interest=_parse_bool(row.get("expected_low_interest", "")),
                    )
                )
        return examples

    if suffix == ".json":
        payload = json.loads(path.read_text(encoding="utf-8"))
        raw_items = payload.get("examples") if isinstance(payload, dict) else payload
        if not isinstance(raw_items, list):
            raise ValueError(f"Golden-set JSON {path} must be a list or contain an 'examples' list")
        return [
            GoldenExample(
                rel_path=str(item["rel_path"]).strip(),
                expected_exclude=_parse_bool(item.get("expected_exclude", False)),
                expected_category=_clean_category(item.get("expected_category")),
                expected_low_interest=_parse_bool(item.get("expected_low_interest", False)),
            )
            for item in raw_items
            if isinstance(item, dict) and str(item.get("rel_path", "")).strip()
        ]

    raise ValueError(f"Unsupported golden-set format {suffix!r}; expected .csv or .json")


def evaluate_golden_set(
    classifier: Classifier,
    photos_dir: Path,
    examples: Sequence[GoldenExample],
    *,
    categories: Sequence[str] = (),
    tags: Sequence[str] = (),
    exclusions: Sequence[str] = (),
    min_interest_score: float | None = None,
) -> CalibrationReport:
    """Evaluate ``classifier`` against labeled local photos and compute summary metrics."""
    tp = fp = tn = fn = 0
    false_positives: list[str] = []
    false_negatives: list[str] = []
    missing_files: list[str] = []
    category_total = 0
    category_correct = 0
    confusion: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    evaluated = 0
    kept_interest: list[float] = []
    low_interest: list[float] = []
    li_tp = li_fp = li_tn = li_fn = 0
    li_fps: list[str] = []
    li_fns: list[str] = []
    saw_interest = False

    for example in examples:
        photo_path = photos_dir / example.rel_path
        if not photo_path.is_file():
            missing_files.append(example.rel_path)
            continue

        photo = Photo(path=photo_path, rel_path=example.rel_path)
        result = classifier.classify(
            photo,
            categories=categories,
            tags=tags,
            exclusions=exclusions,
        )
        evaluated += 1

        predicted_exclude = result.is_excluded
        if example.expected_exclude and predicted_exclude:
            tp += 1
        elif not example.expected_exclude and predicted_exclude:
            fp += 1
            false_positives.append(example.rel_path)
        elif example.expected_exclude and not predicted_exclude:
            fn += 1
            false_negatives.append(example.rel_path)
        else:
            tn += 1

        if example.expected_category is not None:
            category_total += 1
            predicted_cat = result.top_category or "<none>"
            confusion[example.expected_category][predicted_cat] += 1
            if predicted_cat == example.expected_category:
                category_correct += 1

        if result.interest_score is not None and not example.expected_exclude:
            saw_interest = True
            score = result.interest_score
            if example.expected_low_interest:
                low_interest.append(score)
            else:
                kept_interest.append(score)
            if min_interest_score is not None:
                pred_low = score < min_interest_score
                if example.expected_low_interest and pred_low:
                    li_tp += 1
                elif not example.expected_low_interest and pred_low:
                    li_fp += 1
                    li_fps.append(example.rel_path)
                elif example.expected_low_interest and not pred_low:
                    li_fn += 1
                    li_fns.append(example.rel_path)
                else:
                    li_tn += 1

    frozen_confusion: dict[str, dict[str, int]] = {
        expected: dict(sorted(preds.items())) for expected, preds in sorted(confusion.items())
    }
    interest_summary: InterestCalibrationSummary | None = None
    if saw_interest:
        interest_summary = InterestCalibrationSummary(
            kept_count=len(kept_interest),
            kept_mean=(sum(kept_interest) / len(kept_interest)) if kept_interest else None,
            low_interest_count=len(low_interest),
            low_interest_mean=(sum(low_interest) / len(low_interest)) if low_interest else None,
            threshold=min_interest_score,
            metrics=(
                ExclusionMetrics(tp=li_tp, fp=li_fp, tn=li_tn, fn=li_fn)
                if min_interest_score is not None
                else None
            ),
            false_positives=tuple(li_fps),
            false_negatives=tuple(li_fns),
        )
    return CalibrationReport(
        model_version=classifier.model_version,
        total=evaluated,
        missing_files=tuple(missing_files),
        exclusion_metrics=ExclusionMetrics(tp=tp, fp=fp, tn=tn, fn=fn),
        false_positives=tuple(false_positives),
        false_negatives=tuple(false_negatives),
        category_total=category_total,
        category_correct=category_correct,
        category_confusion=frozen_confusion,
        interest_summary=interest_summary,
    )


def format_calibration_report(report: CalibrationReport) -> str:
    """Format a ``CalibrationReport`` as a concise console summary."""
    m = report.exclusion_metrics
    lines = [
        f"Calibration Report ({report.model_version})",
        f"Evaluated: {report.total} photos (missing: {len(report.missing_files)})",
        (
            f"Exclusions — TP: {m.tp} | FP: {m.fp} | TN: {m.tn} | FN: {m.fn} | "
            f"Precision: {m.precision * 100:.1f}% | Recall: {m.recall * 100:.1f}% | "
            f"F1: {m.f1 * 100:.1f}%"
        ),
    ]
    if report.false_positives:
        lines.append(
            "False Positives (kept photos wrongly excluded): " + ", ".join(report.false_positives)
        )
    if report.false_negatives:
        lines.append("False Negatives (missed exclusions): " + ", ".join(report.false_negatives))
    if report.category_total > 0:
        lines.append(
            f"Category Accuracy: {report.category_correct}/{report.category_total} "
            f"({report.category_accuracy * 100:.1f}%)"
        )
        lines.append("Category Confusion (expected -> predicted):")
        for expected, preds in report.category_confusion.items():
            pred_summary = ", ".join(f"{pred}={count}" for pred, count in preds.items())
            lines.append(f"  {expected}: {pred_summary}")
    if report.interest_summary is not None:
        summary = report.interest_summary
        kept_desc = (
            f"{summary.kept_mean:.2f} (n={summary.kept_count})"
            if summary.kept_mean is not None
            else "n=0"
        )
        low_desc = (
            f"{summary.low_interest_mean:.2f} (n={summary.low_interest_count})"
            if summary.low_interest_mean is not None
            else "n=0"
        )
        lines.append(f"Wall-Worthiness — kept mean: {kept_desc} | mundane mean: {low_desc}")
        if summary.threshold is not None and summary.metrics is not None:
            lm = summary.metrics
            lines.append(
                f"Low-Interest Floor (< {summary.threshold:.2f}) — "
                f"TP: {lm.tp} | FP: {lm.fp} | TN: {lm.tn} | FN: {lm.fn} | "
                f"Precision: {lm.precision * 100:.1f}% | Recall: {lm.recall * 100:.1f}%"
            )
            if summary.false_positives:
                lines.append(
                    "Low-Interest False Positives (wall-worthy filtered): "
                    + ", ".join(summary.false_positives)
                )
            if summary.false_negatives:
                lines.append(
                    "Low-Interest False Negatives (mundane kept): "
                    + ", ".join(summary.false_negatives)
                )
    return "\n".join(lines)
