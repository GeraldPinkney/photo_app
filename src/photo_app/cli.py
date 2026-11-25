"""Thin CLI entrypoint for photo_app."""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import TextIO

from photo_app.classifiers.base import Classifier
from photo_app.models import ClassificationResult, PhotoAnalysis
from photo_app.pipeline import PhotoPipeline


def parse_csv_labels(values: Sequence[str] | None) -> tuple[str, ...]:
    """Parse one or more comma-separated label strings into deduplicated ordered tuples."""
    if not values:
        return ()
    seen: set[str] = set()
    parsed: list[str] = []
    for raw in values:
        for piece in raw.split(","):
            label = piece.strip()
            if label and label not in seen:
                seen.add(label)
                parsed.append(label)
    return tuple(parsed)


def build_parser() -> argparse.ArgumentParser:
    """Build the command-line argument parser for ``photo-app``."""
    parser = argparse.ArgumentParser(
        prog="photo-app",
        description="Analyze and classify a local directory of photos.",
    )
    parser.add_argument(
        "directory",
        type=Path,
        help="Path to the directory of photos to analyze.",
    )
    parser.add_argument(
        "--labels",
        action="append",
        metavar="CSV",
        help="Comma-separated candidate category labels (e.g. family,travel,pets).",
    )
    parser.add_argument(
        "--tags",
        action="append",
        metavar="CSV",
        help="Comma-separated open-vocabulary scene tags.",
    )
    parser.add_argument(
        "--exclusions",
        action="append",
        metavar="CSV",
        help="Comma-separated semantic exclusion labels (e.g. receipt,screenshot).",
    )
    parser.add_argument(
        "--no-recursive",
        action="store_true",
        help="Scan only the top-level directory without descending into subdirectories.",
    )
    parser.add_argument(
        "--skip-rejected",
        action="store_true",
        help="Skip Stage 2 classification for Stage 1 rejected or non-representative photos.",
    )
    return parser


def _format_status(analysis: PhotoAnalysis) -> str:
    if analysis.error is not None:
        return "error"
    if analysis.quality is None:
        return "-"
    if analysis.quality.admission_reject is not None:
        return f"reject:{analysis.quality.admission_reject}"
    if analysis.quality.needs_backdrop:
        return "ok (backdrop)"
    return "ok"


def _format_burst(analysis: PhotoAnalysis) -> str:
    if analysis.cluster_id is None:
        return "-"
    suffix = "*" if analysis.is_cluster_representative else ""
    return f"#{analysis.cluster_id}{suffix}"


def _format_classification(result: ClassificationResult | None) -> str:
    if result is None:
        return "-"
    if result.is_excluded:
        parts = [
            f"{label} ({result.exclusion_scores[label]:.2f})"
            if label in result.exclusion_scores
            else label
            for label in result.exclusions
        ]
        return "EXCLUDED: " + ", ".join(parts)
    if result.categories:
        top = result.categories[0]
        label = f"{top} ({result.scores[top]:.2f})" if top in result.scores else top
        if result.tags:
            label = f"{label} [{', '.join(result.tags)}]"
        return label
    if result.tags:
        return ", ".join(result.tags)
    return "-"


def format_summary_table(analyses: Sequence[PhotoAnalysis]) -> str:
    """Format Stage 1 (and optional Stage 2) analysis results as a console summary table."""
    if not analyses:
        return ""

    show_classification = any(item.classification is not None for item in analyses)
    headers = ["Photo", "Captured", "Size", "Luma", "Sharp", "Status", "Burst"]
    right_align = {2, 3, 4}
    if show_classification:
        headers.append("Classification")

    rows: list[list[str]] = []
    admitted = 0
    reject_counts: Counter[str] = Counter()
    errors = 0
    cluster_ids: set[int] = set()
    rep_count = 0
    classified_count = 0
    excluded_count = 0

    for item in analyses:
        captured = (
            item.exif.captured_at.strftime("%Y-%m-%d %H:%M")
            if item.exif is not None and item.exif.captured_at is not None
            else "-"
        )
        if item.quality is not None:
            size_str = f"{item.quality.width}x{item.quality.height}"
            luma_str = f"{item.quality.luma:.1f}"
            sharp_str = f"{item.quality.sharpness:.1f}"
            if item.quality.admission_reject is None:
                admitted += 1
            else:
                reject_counts[item.quality.admission_reject] += 1
        else:
            size_str = "-"
            luma_str = "-"
            sharp_str = "-"

        if item.error is not None:
            errors += 1

        if item.cluster_id is not None:
            cluster_ids.add(item.cluster_id)
            if item.is_cluster_representative:
                rep_count += 1

        if item.classification is not None:
            classified_count += 1
            if item.classification.is_excluded:
                excluded_count += 1

        row = [
            item.photo.rel_path,
            captured,
            size_str,
            luma_str,
            sharp_str,
            _format_status(item),
            _format_burst(item),
        ]
        if show_classification:
            row.append(_format_classification(item.classification))
        rows.append(row)

    widths = [
        max(len(headers[col]), *(len(row[col]) for row in rows)) for col in range(len(headers))
    ]

    def _render_row(cells: Sequence[str]) -> str:
        formatted = [
            cell.rjust(widths[col]) if col in right_align else cell.ljust(widths[col])
            for col, cell in enumerate(cells)
        ]
        return "  ".join(formatted).rstrip()

    lines = [
        _render_row(headers),
        "  ".join("-" * width for width in widths),
        *(_render_row(row) for row in rows),
    ]

    rejected_total = sum(reject_counts.values())
    if reject_counts:
        breakdown = ", ".join(
            f"{reason}={count}" for reason, count in sorted(reject_counts.items())
        )
        rejected_part = f"{rejected_total} rejected ({breakdown})"
    else:
        rejected_part = "0 rejected"

    summary_parts = [
        f"{len(analyses)} photos",
        f"{admitted} admitted",
        rejected_part,
        f"{len(cluster_ids)} bursts ({rep_count} reps)",
        f"{errors} errors",
    ]
    if show_classification:
        summary_parts.append(f"{classified_count} classified, {excluded_count} excluded")

    lines.append("")
    lines.append("Summary: " + " | ".join(summary_parts))
    return "\n".join(lines)


def run_cli(
    argv: Sequence[str] | None = None,
    *,
    classifier: Classifier | None = None,
    stdout: TextIO | None = None,
    stderr: TextIO | None = None,
) -> int:
    """Parse CLI arguments, execute the pipeline, and print the formatted output."""
    out = stdout if stdout is not None else sys.stdout
    err = stderr if stderr is not None else sys.stderr

    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    pipeline = PhotoPipeline(
        classifier=classifier,
        categories=parse_csv_labels(args.labels),
        tags=parse_csv_labels(args.tags),
        exclusions=parse_csv_labels(args.exclusions),
        skip_stage2_if_rejected=args.skip_rejected,
    )

    try:
        analyses = pipeline.analyze_directory(
            args.directory,
            recursive=not args.no_recursive,
        )
    except FileNotFoundError:
        err.write(f"Error: directory not found: {args.directory}\n")
        return 2
    except NotADirectoryError:
        err.write(f"Error: path is not a directory: {args.directory}\n")
        return 2
    except OSError as exc:
        err.write(f"Error: unable to scan {args.directory}: {exc}\n")
        return 2

    if not analyses:
        out.write(f"No supported photos found in {args.directory}.\n")
        return 0

    out.write(format_summary_table(analyses) + "\n")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """Console script entrypoint for ``photo-app`` and ``python -m photo_app``."""
    return run_cli(argv)
