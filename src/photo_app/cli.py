"""Thin CLI entrypoint for photo_app."""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import TextIO

from photo_app.classifiers.base import Classifier
from photo_app.classifiers.calibration import (
    evaluate_golden_set,
    format_calibration_report,
    load_golden_set,
)
from photo_app.classifiers.onnx_clip import (
    KNOWN_MODELS,
    OnnxClipClassifier,
    PromptEmbeddingStore,
    fetch_model_artifact,
    verify_sha256,
)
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


def _add_onnx_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--onnx-model",
        type=Path,
        default=None,
        help="Path to a local quantized ONNX vision encoder model (e.g. models/*.onnx).",
    )
    parser.add_argument(
        "--embeddings",
        type=Path,
        default=None,
        help="Path to precomputed prompt text embeddings (.json or .npy with sidecar index).",
    )
    parser.add_argument(
        "--model-preset",
        choices=sorted(KNOWN_MODELS.keys()),
        default=None,
        help="Optional known model preset to select matching preprocessing parameters.",
    )


def build_parser() -> argparse.ArgumentParser:
    """Build the command-line argument parser for ``photo-app``."""
    parser = argparse.ArgumentParser(
        prog="photo-app",
        description=(
            "Analyze and classify a local directory of photos. "
            "Subcommands: 'photo-app models' and 'photo-app calibrate'."
        ),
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
    _add_onnx_arguments(parser)
    return parser


def build_models_parser() -> argparse.ArgumentParser:
    """Build the argument parser for ``photo-app models``."""
    parser = argparse.ArgumentParser(
        prog="photo-app models",
        description="List, fetch, and verify pinned local ONNX vision models.",
    )
    sub = parser.add_subparsers(dest="action", required=True)

    sub.add_parser("list", help="List pinned ONNX vision model artifacts.")

    fetch_p = sub.add_parser("fetch", help="Download and SHA-256 verify a pinned ONNX model.")
    fetch_p.add_argument("name", choices=sorted(KNOWN_MODELS.keys()), help="Pinned model name.")
    fetch_p.add_argument(
        "--models-dir",
        type=Path,
        default=Path("models"),
        help="Target directory for downloaded model files (default: models/).",
    )
    fetch_p.add_argument(
        "--force",
        action="store_true",
        help="Re-download even if a verified local copy already exists.",
    )

    verify_p = sub.add_parser("verify", help="Verify SHA-256 checksums of local ONNX models.")
    verify_p.add_argument(
        "name",
        nargs="?",
        choices=sorted(KNOWN_MODELS.keys()),
        default=None,
        help="Specific model name to verify (default: verify all pinned models).",
    )
    verify_p.add_argument(
        "--models-dir",
        type=Path,
        default=Path("models"),
        help="Directory containing local model files (default: models/).",
    )
    return parser


def build_calibrate_parser() -> argparse.ArgumentParser:
    """Build the argument parser for ``photo-app calibrate``."""
    parser = argparse.ArgumentParser(
        prog="photo-app calibrate",
        description="Evaluate prompt sets and thresholds against a local golden-set CSV/JSON.",
    )
    parser.add_argument(
        "golden_file",
        type=Path,
        help="Path to golden-set CSV or JSON fixture.",
    )
    parser.add_argument(
        "--photos-dir",
        type=Path,
        required=True,
        help="Root directory containing the golden-set photos.",
    )
    parser.add_argument(
        "--labels",
        action="append",
        metavar="CSV",
        help="Comma-separated candidate category labels.",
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
        help="Comma-separated semantic exclusion labels.",
    )
    _add_onnx_arguments(parser)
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


def _resolve_classifier(
    *,
    injected: Classifier | None,
    onnx_model: Path | None,
    embeddings_path: Path | None,
    model_preset: str | None,
    err: TextIO,
) -> tuple[Classifier | None, int | None]:
    if injected is not None:
        return injected, None
    if onnx_model is None and embeddings_path is None:
        return None, None
    if onnx_model is None or embeddings_path is None:
        err.write("Error: --onnx-model and --embeddings must be provided together.\n")
        return None, 2
    try:
        store = PromptEmbeddingStore.load(embeddings_path)
    except Exception as exc:
        err.write(f"Error: unable to load prompt embeddings {embeddings_path}: {exc}\n")
        return None, 2
    artifact = KNOWN_MODELS.get(model_preset) if model_preset else None
    preprocess = artifact.preprocess if artifact is not None else None
    model_name = artifact.name if artifact is not None else onnx_model.stem
    return (
        OnnxClipClassifier(
            store,
            model_path=onnx_model,
            model_name=model_name,
            preprocess_config=preprocess,
        ),
        None,
    )


def _run_models_cli(argv: Sequence[str], *, out: TextIO, err: TextIO) -> int:
    args = build_models_parser().parse_args(list(argv))
    if args.action == "list":
        for name, artifact in sorted(KNOWN_MODELS.items()):
            out.write(
                f"{name}  {artifact.filename}  sha256:{artifact.sha256[:12]}...  "
                f"{artifact.description}\n"
            )
        return 0

    if args.action == "fetch":
        artifact = KNOWN_MODELS[args.name]
        try:
            dest = fetch_model_artifact(artifact, args.models_dir, force=args.force)
        except Exception as exc:
            err.write(f"Error: failed to fetch {artifact.name}: {exc}\n")
            return 1
        out.write(f"Verified {artifact.name} at {dest}\n")
        return 0

    if args.action == "verify":
        targets = [KNOWN_MODELS[args.name]] if args.name else list(KNOWN_MODELS.values())
        all_ok = True
        for artifact in targets:
            path = args.models_dir / artifact.filename
            if not path.is_file():
                out.write(f"MISSING  {artifact.name}  ({path})\n")
                all_ok = False
            elif verify_sha256(path, artifact.sha256):
                out.write(f"OK       {artifact.name}  ({path})\n")
            else:
                out.write(f"MISMATCH {artifact.name}  ({path})\n")
                all_ok = False
        return 0 if all_ok else 1

    return 2


def _run_calibrate_cli(
    argv: Sequence[str],
    *,
    classifier: Classifier | None,
    out: TextIO,
    err: TextIO,
) -> int:
    args = build_calibrate_parser().parse_args(list(argv))
    resolved_clf, rc = _resolve_classifier(
        injected=classifier,
        onnx_model=args.onnx_model,
        embeddings_path=args.embeddings,
        model_preset=args.model_preset,
        err=err,
    )
    if rc is not None:
        return rc
    if resolved_clf is None:
        err.write(
            "Error: calibrate requires --onnx-model and --embeddings (or an injected classifier).\n"
        )
        return 2

    try:
        examples = load_golden_set(args.golden_file)
    except Exception as exc:
        err.write(f"Error: unable to load golden set {args.golden_file}: {exc}\n")
        return 2

    report = evaluate_golden_set(
        resolved_clf,
        args.photos_dir,
        examples,
        categories=parse_csv_labels(args.labels),
        tags=parse_csv_labels(args.tags),
        exclusions=parse_csv_labels(args.exclusions),
    )
    out.write(format_calibration_report(report) + "\n")
    return 0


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

    raw_argv = list(argv) if argv is not None else sys.argv[1:]
    if (
        raw_argv
        and raw_argv[0] == "models"
        and (len(raw_argv) == 1 or raw_argv[1] in ("list", "fetch", "verify", "-h", "--help"))
    ):
        return _run_models_cli(raw_argv[1:], out=out, err=err)
    if raw_argv and raw_argv[0] == "calibrate":
        return _run_calibrate_cli(raw_argv[1:], classifier=classifier, out=out, err=err)

    parser = build_parser()
    args = parser.parse_args(raw_argv)

    resolved_clf, rc = _resolve_classifier(
        injected=classifier,
        onnx_model=args.onnx_model,
        embeddings_path=args.embeddings,
        model_preset=args.model_preset,
        err=err,
    )
    if rc is not None:
        return rc

    pipeline = PhotoPipeline(
        classifier=resolved_clf,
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
