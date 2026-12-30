"""Thin CLI entrypoint for photo_app."""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from collections.abc import Sequence
from datetime import date
from pathlib import Path
from typing import TextIO
from urllib.parse import urlparse

from photo_app.catalog import PhotoCatalog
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
from photo_app.classifiers.prompts import (
    DEFAULT_HF_CLIP_TEXT_MODEL,
    DEFAULT_PROMPT_PACK,
    TransformersClipTextEncoder,
    write_prompt_embedding_bank,
)
from photo_app.curator import CurationConfig
from photo_app.dedup_calibration import (
    DEFAULT_BASELINE_SETTING,
    DEFAULT_COMPARE_SETTING,
    DEFAULT_SWEEP_GAP_SECONDS,
    DEFAULT_SWEEP_HAMMING,
    DedupSetting,
    find_marginal_clusters,
    format_marginal_clusters,
    format_sweep_table,
    load_candidates_from_catalog,
    load_candidates_from_directory,
    parse_dedup_setting,
    render_contact_sheets,
    report_to_dict,
    sweep_dedup_settings,
)
from photo_app.models import DEFAULT_MIN_SMILE_RATIO, ClassificationResult, PhotoAnalysis
from photo_app.pipeline import PhotoPipeline
from photo_app.publishers import DEFAULT_MIN_SLIDES, RemoteTarget, sync_and_publish
from photo_app.sources import (
    LocalFolderSource,
    NextcloudConfig,
    NextcloudWebDAVSource,
    PhotoSource,
    load_env_file,
)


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
            "Subcommands: 'photo-app models', 'photo-app calibrate', "
            "'photo-app calibrate-dedup', 'photo-app override', and 'photo-app publish'."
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
        "--allow-unclassified-filters",
        action="store_true",
        help=(
            "Allow --labels/--tags/--exclusions without a Stage 2 classifier "
            "(semantic filtering will remain off)."
        ),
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

    build_p = sub.add_parser(
        "build-embeddings",
        help="Generate the curated CLIP prompt-embedding JSON bank offline.",
    )
    build_p.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Output path for the generated prompt-embedding JSON bank.",
    )
    build_p.add_argument(
        "--hf-model",
        type=str,
        default=DEFAULT_HF_CLIP_TEXT_MODEL,
        help=(
            f"Hugging Face CLIP text model ID matching the vision tower "
            f"(default: {DEFAULT_HF_CLIP_TEXT_MODEL})."
        ),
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
    parser.add_argument(
        "--min-interest-score",
        type=float,
        default=None,
        help="Optional wall-worthiness floor in [0.0, 1.0] to evaluate on mundane examples.",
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


def _validate_classifier_filters(
    *,
    classifier: Classifier | None,
    categories: Sequence[str],
    tags: Sequence[str],
    exclusions: Sequence[str],
    allow_unclassified_filters: bool,
    err: TextIO,
) -> int | None:
    if classifier is not None or allow_unclassified_filters:
        return None
    supplied: list[str] = []
    if categories:
        supplied.append("--labels")
    if tags:
        supplied.append("--tags")
    if exclusions:
        supplied.append("--exclusions")
    if not supplied:
        return None
    flags_str = ", ".join(supplied)
    verb = "requires" if len(supplied) == 1 else "require"
    err.write(
        f"Error: {flags_str} {verb} a classifier (--onnx-model and --embeddings); "
        "pass both or add --allow-unclassified-filters to run with semantic filtering off.\n"
    )
    return 2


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

    if args.action == "build-embeddings":
        try:
            encoder = TransformersClipTextEncoder(args.hf_model)
            dest = write_prompt_embedding_bank(DEFAULT_PROMPT_PACK, encoder, args.output)
        except Exception as exc:
            err.write(f"Error: failed to build prompt embeddings: {exc}\n")
            return 1
        out.write(
            f"Wrote prompt embeddings ({DEFAULT_PROMPT_PACK.model_name}:"
            f"{DEFAULT_PROMPT_PACK.prompt_version}) to {dest}\n"
        )
        return 0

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
    if args.min_interest_score is not None and not (0.0 <= args.min_interest_score <= 1.0):
        err.write("Error: --min-interest-score must be in [0.0, 1.0].\n")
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
        min_interest_score=args.min_interest_score,
    )
    out.write(format_calibration_report(report) + "\n")
    return 0


def build_calibrate_dedup_parser() -> argparse.ArgumentParser:
    """Build the argument parser for ``photo-app calibrate-dedup``."""
    default_hamming = ",".join(str(v) for v in DEFAULT_SWEEP_HAMMING)
    default_gaps = ",".join(str(int(v)) for v in DEFAULT_SWEEP_GAP_SECONDS)
    default_base = DedupSetting(*DEFAULT_BASELINE_SETTING).format_short()
    default_cmp = DedupSetting(*DEFAULT_COMPARE_SETTING).format_short()

    parser = argparse.ArgumentParser(
        prog="photo-app calibrate-dedup",
        description=(
            "Sweep burst-dedup (max_hamming, max_gap_seconds) settings against a photo catalog "
            "or local photo directory and optionally render marginal-cluster contact sheets."
        ),
    )
    source_group = parser.add_mutually_exclusive_group(required=True)
    source_group.add_argument(
        "--catalog-db",
        type=Path,
        default=None,
        help="Path to an existing SQLite catalog.db (read-only calibration, zero re-hashing).",
    )
    source_group.add_argument(
        "--photos-dir",
        type=Path,
        default=None,
        help="Path to a local photo directory to scan read-only with Stage 1 analyzers.",
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=None,
        help="Optional normalized JPEG cache directory when using --catalog-db.",
    )
    parser.add_argument(
        "--no-recursive",
        action="store_true",
        help="Scan only the top-level directory when using --photos-dir.",
    )
    parser.add_argument(
        "--hamming",
        type=str,
        default=default_hamming,
        help=f"Comma-separated max_hamming values to sweep (default: {default_hamming}).",
    )
    parser.add_argument(
        "--gaps",
        type=str,
        default=default_gaps,
        help=f"Comma-separated max_gap_seconds values to sweep (default: {default_gaps}).",
    )
    parser.add_argument(
        "--today",
        type=str,
        default=None,
        help="Reference date (YYYY-MM-DD) for deterministic curation scoring (default: today).",
    )
    parser.add_argument(
        "--baseline",
        type=str,
        default=default_base,
        help=f"Baseline HAMMING:GAP setting to mark and diff against (default: {default_base}).",
    )
    parser.add_argument(
        "--compare",
        type=str,
        default=default_cmp,
        help=(
            f"Target HAMMING:GAP setting for marginal-cluster inspection (default: {default_cmp})."
        ),
    )
    parser.add_argument(
        "--show-marginal",
        action="store_true",
        help="Print marginal clusters newly merged between --baseline and --compare.",
    )
    parser.add_argument(
        "--contact-sheets",
        type=Path,
        default=None,
        help="Directory where marginal-cluster JPEG contact sheets should be rendered.",
    )
    parser.add_argument(
        "--max-sheets",
        type=int,
        default=20,
        help="Maximum number of marginal-cluster contact sheets to render (default: 20).",
    )
    parser.add_argument(
        "--per-day-top",
        type=int,
        default=0,
        help="Also print top N busiest days' post-dedup counts across swept settings.",
    )
    parser.add_argument(
        "--json-out",
        type=Path,
        default=None,
        help="Optional path to write full JSON sweep and marginal-cluster output.",
    )
    return parser


def _parse_int_csv(raw: str, *, flag: str) -> list[int]:
    values: list[int] = []
    for piece in raw.split(","):
        cleaned = piece.strip()
        if not cleaned:
            continue
        val = int(cleaned)
        if val < 0:
            raise ValueError(f"{flag} values must be non-negative: {val}")
        values.append(val)
    if not values:
        raise ValueError(f"{flag} must include at least one integer value")
    return values


def _parse_float_csv(raw: str, *, flag: str) -> list[float]:
    values: list[float] = []
    for piece in raw.split(","):
        cleaned = piece.strip()
        if not cleaned:
            continue
        val = float(cleaned)
        if val < 0.0:
            raise ValueError(f"{flag} values must be non-negative: {val}")
        values.append(val)
    if not values:
        raise ValueError(f"{flag} must include at least one numeric value")
    return values


def _run_calibrate_dedup_cli(
    argv: Sequence[str],
    *,
    out: TextIO,
    err: TextIO,
) -> int:
    args = build_calibrate_dedup_parser().parse_args(list(argv))

    try:
        hamming_values = _parse_int_csv(args.hamming, flag="--hamming")
        gap_values = _parse_float_csv(args.gaps, flag="--gaps")
    except ValueError as exc:
        err.write(f"Error: {exc}\n")
        return 2

    try:
        baseline = parse_dedup_setting(args.baseline)
    except ValueError as exc:
        err.write(f"Error: invalid --baseline setting: {exc}\n")
        return 2

    try:
        compare = parse_dedup_setting(args.compare)
    except ValueError as exc:
        err.write(f"Error: invalid --compare setting: {exc}\n")
        return 2

    try:
        ref_today = date.fromisoformat(args.today) if args.today else date.today()
    except ValueError as exc:
        err.write(f"Error: invalid --today date {args.today!r}: {exc}\n")
        return 2

    if args.catalog_db is not None:
        if not args.catalog_db.is_file():
            err.write(f"Error: catalog database not found: {args.catalog_db}\n")
            return 2
        with PhotoCatalog(args.catalog_db, cache_dir=args.cache_dir) as catalog:
            candidates, image_paths = load_candidates_from_catalog(catalog)
    else:
        assert args.photos_dir is not None
        try:
            candidates, image_paths = load_candidates_from_directory(
                args.photos_dir,
                recursive=not args.no_recursive,
            )
        except FileNotFoundError:
            err.write(f"Error: directory not found: {args.photos_dir}\n")
            return 2
        except NotADirectoryError:
            err.write(f"Error: path is not a directory: {args.photos_dir}\n")
            return 2
        except OSError as exc:
            err.write(f"Error: unable to scan {args.photos_dir}: {exc}\n")
            return 2

    if not candidates:
        out.write("No analyzable photos found for dedup calibration.\n")
        return 0

    settings = [
        DedupSetting(max_hamming=h, max_gap_seconds=g) for h in hamming_values for g in gap_values
    ]
    rows = sweep_dedup_settings(candidates, settings, today=ref_today)
    out.write(
        format_sweep_table(rows, baseline=baseline, include_per_day_top=args.per_day_top) + "\n"
    )

    want_marginal = (
        args.show_marginal or args.contact_sheets is not None or args.json_out is not None
    )
    marginal = (
        find_marginal_clusters(candidates, baseline=baseline, target=compare)
        if want_marginal
        else []
    )

    if args.show_marginal:
        out.write(
            f"\nMarginal diff ({baseline.format_short()} -> {compare.format_short()}):\n"
            + format_marginal_clusters(marginal, limit=args.max_sheets)
            + "\n"
        )

    if args.contact_sheets is not None:
        written = render_contact_sheets(
            marginal,
            image_paths,
            args.contact_sheets,
            max_sheets=args.max_sheets,
        )
        out.write(f"Rendered {len(written)} contact sheet(s) to {args.contact_sheets}\n")

    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        payload = report_to_dict(
            rows,
            baseline=baseline,
            compare=compare,
            marginal_clusters=marginal,
        )
        args.json_out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    return 0


def build_publish_parser() -> argparse.ArgumentParser:
    """Build the argument parser for ``photo-app publish``."""
    parser = argparse.ArgumentParser(
        prog="photo-app publish",
        description="Sync, curate, render 1920x1200 slides, and publish to kitchen-display.",
    )
    source_group = parser.add_mutually_exclusive_group(required=True)
    source_group.add_argument(
        "--source-dir",
        type=Path,
        default=None,
        help="Local photo directory to sync and publish.",
    )
    source_group.add_argument(
        "--nextcloud",
        action="store_true",
        help="Read photos from Nextcloud WebDAV (using NEXTCLOUD_PHOTO_* env vars).",
    )
    parser.add_argument(
        "--env-file",
        type=Path,
        default=None,
        help="Optional KEY=VALUE env file loaded before reading NEXTCLOUD_PHOTO_* variables.",
    )
    parser.add_argument(
        "--catalog-db",
        type=Path,
        default=Path("data/catalog.db"),
        help="Path to the SQLite incremental catalog (default: data/catalog.db).",
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=None,
        help="Path to normalized 1920 px JPEG cache (default: <catalog-db dir>/cache).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Local publish directory (or staging directory when --remote-target is set).",
    )
    parser.add_argument(
        "--remote-target",
        type=str,
        default=None,
        help="Optional SSH/rsync target '[user@]host[:remote_dir]' to push rendered slides.",
    )
    parser.add_argument(
        "--ssh-identity",
        type=Path,
        default=None,
        help="Optional SSH private key path for --remote-target.",
    )
    parser.add_argument(
        "--ssh-port",
        type=int,
        default=None,
        help="Optional SSH port for --remote-target.",
    )
    parser.add_argument(
        "--verify-url",
        type=str,
        default=None,
        help="Optional URL (e.g. http://<pi-host>:8788/photos/manifest.json) to verify HTTP 200.",
    )
    parser.add_argument(
        "--include-heic",
        action="store_true",
        help="Include .heic files instead of skipping and counting them.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Plan publish actions and diff against existing manifest without mutating files.",
    )
    parser.add_argument(
        "--min-slides",
        type=int,
        default=DEFAULT_MIN_SLIDES,
        metavar="N",
        help=(
            f"Minimum slide count required before publishing or pruning "
            f"(default: {DEFAULT_MIN_SLIDES})."
        ),
    )
    parser.add_argument(
        "--allow-empty-deck",
        action="store_true",
        help=(
            "Explicit escape hatch allowing publication/pruning of an empty or below-floor "
            "deck (for intentional teardown only)."
        ),
    )
    parser.add_argument("--labels", action="append", metavar="CSV", help="Candidate categories.")
    parser.add_argument("--tags", action="append", metavar="CSV", help="Candidate scene tags.")
    parser.add_argument(
        "--exclusions", action="append", metavar="CSV", help="Semantic exclusion labels."
    )
    parser.add_argument(
        "--min-interest-score",
        type=float,
        default=None,
        help=(
            "Optional wall-worthiness floor in [0.0, 1.0] below which Stage 2 photos are filtered."
        ),
    )
    parser.add_argument(
        "--min-smile-ratio",
        type=float,
        default=DEFAULT_MIN_SMILE_RATIO,
        help=(
            "Require strictly more than this fraction of detected faces smiling in [0.0, 1.0) "
            f"(default: {DEFAULT_MIN_SMILE_RATIO})."
        ),
    )
    parser.add_argument(
        "--disable-smile-filter",
        action="store_true",
        help="Disable the >60%% smiling filter for photos with detected people.",
    )
    parser.add_argument(
        "--allow-unclassified-filters",
        action="store_true",
        help=(
            "Allow --labels/--tags/--exclusions without a Stage 2 classifier "
            "(semantic filtering will remain off)."
        ),
    )
    _add_onnx_arguments(parser)
    return parser


def _run_publish_cli(
    argv: Sequence[str],
    *,
    classifier: Classifier | None,
    out: TextIO,
    err: TextIO,
) -> int:
    args = build_publish_parser().parse_args(list(argv))
    if args.min_slides < 0:
        err.write("Error: --min-slides must be non-negative.\n")
        return 2

    resolved_clf, rc = _resolve_classifier(
        injected=classifier,
        onnx_model=args.onnx_model,
        embeddings_path=args.embeddings,
        model_preset=args.model_preset,
        err=err,
    )
    if rc is not None:
        return rc

    categories = parse_csv_labels(args.labels)
    tags = parse_csv_labels(args.tags)
    exclusions = parse_csv_labels(args.exclusions)
    filter_rc = _validate_classifier_filters(
        classifier=resolved_clf,
        categories=categories,
        tags=tags,
        exclusions=exclusions,
        allow_unclassified_filters=args.allow_unclassified_filters,
        err=err,
    )
    if filter_rc is not None:
        return filter_rc
    if args.min_interest_score is not None and not (0.0 <= args.min_interest_score <= 1.0):
        err.write("Error: --min-interest-score must be in [0.0, 1.0].\n")
        return 2
    min_smile_ratio: float | None = None if args.disable_smile_filter else args.min_smile_ratio
    if min_smile_ratio is not None and not (0.0 <= min_smile_ratio < 1.0):
        err.write("Error: --min-smile-ratio must be in [0.0, 1.0).\n")
        return 2
    curation_config = CurationConfig(
        min_interest_score=args.min_interest_score,
        min_smile_ratio=min_smile_ratio,
    )

    remote_target: RemoteTarget | None = None
    if args.remote_target:
        try:
            remote_target = RemoteTarget.parse(
                args.remote_target,
                identity_file=args.ssh_identity,
                port=args.ssh_port,
            )
        except ValueError as exc:
            err.write(f"Error: invalid --remote-target: {exc}\n")
            return 2

    nc_source: NextcloudWebDAVSource | None = None
    source: PhotoSource
    if args.nextcloud:
        load_env_file(args.env_file)
        try:
            nc_cfg = NextcloudConfig.from_env(include_heic=args.include_heic)
        except ValueError as exc:
            err.write(f"Error: {exc}\n")
            return 2
        nc_source = NextcloudWebDAVSource(nc_cfg)
        source = nc_source
        parsed = urlparse(nc_cfg.base_url)
        origin = parsed.hostname or parsed.netloc or "nextcloud"
    else:
        assert args.source_dir is not None
        source = LocalFolderSource(args.source_dir, include_heic=args.include_heic)
        origin = args.source_dir.name or "local"

    try:
        with PhotoCatalog(args.catalog_db, cache_dir=args.cache_dir) as catalog:
            result = sync_and_publish(
                source=source,
                catalog=catalog,
                output_dir=args.output_dir,
                origin=origin,
                classifier=resolved_clf,
                categories=categories,
                tags=tags,
                exclusions=exclusions,
                curation_config=curation_config,
                remote_target=remote_target,
                dry_run=args.dry_run,
                min_slides=args.min_slides,
                allow_empty_deck=args.allow_empty_deck,
                verify_url=args.verify_url,
            )
    except Exception as exc:
        err.write(f"Error: publish failed: {exc}\n")
        return 1
    finally:
        if nc_source is not None:
            nc_source.close()

    semantic_filters = result.manifest["selection"].get(
        "semantic_filters",
        "on" if resolved_clf is not None else "off",
    )
    skipped_part = (
        f", skipped_collections={len(result.skipped_collections)}"
        if result.skipped_collections
        else ""
    )
    if result.dry_run:
        out.write(
            f"DRY-RUN: {result.manifest['count']} slide(s) planned "
            f"(render={result.rendered_count}, reuse={result.reused_count}, "
            f"prune={len(result.pruned)}, semantic_filters={semantic_filters}{skipped_part})\n"
        )
        if result.guard is not None and not result.guard.allowed:
            out.write(f"DRY-RUN WOULD REFUSE: {result.guard.reason}\n")
        if result.diff is not None:
            out.write(f"Diff: {result.diff.format_summary()}\n")
        for action in result.actions:
            out.write(f"  {action}\n")
    else:
        dest_desc = (
            f"{remote_target.ssh_destination}:{remote_target.remote_dir}"
            if remote_target is not None
            else str(args.output_dir)
        )
        out.write(
            f"Published {result.manifest['count']} slide(s) to {dest_desc} "
            f"(rendered={result.rendered_count}, reused={result.reused_count}, "
            f"pruned={len(result.pruned)}, semantic_filters={semantic_filters}{skipped_part})\n"
        )
    return 0


def _build_override_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="photo-app override",
        description="Manage explicit favorite/exclude user overrides in catalog.db.",
    )
    sub = parser.add_subparsers(dest="action", required=True)

    def _add_db_arg(subparser: argparse.ArgumentParser) -> None:
        subparser.add_argument(
            "--catalog-db",
            type=Path,
            default=Path("data/catalog.db"),
            help="Path to the SQLite catalog database (default: data/catalog.db).",
        )

    for action_name, help_text in (
        ("exclude", "Permanently exclude a photo from curated decks."),
        ("favorite", "Mark a photo as a favorite (boosts score and bypasses semantic exclusions)."),
    ):
        p = sub.add_parser(action_name, help=help_text)
        p.add_argument("rel_path", help="Catalog relative path of the photo.")
        p.add_argument(
            "--note", default=None, help="Optional human-readable note for the override."
        )
        _add_db_arg(p)

    p_clear = sub.add_parser("clear", help="Remove any explicit user override for a photo.")
    p_clear.add_argument("rel_path", help="Catalog relative path of the photo.")
    _add_db_arg(p_clear)

    p_list = sub.add_parser("list", help="List all active user overrides in catalog.db.")
    _add_db_arg(p_list)
    return parser


def _run_override_cli(
    argv: Sequence[str],
    *,
    out: TextIO,
    err: TextIO,
) -> int:
    args = _build_override_parser().parse_args(list(argv))
    db_path: Path = args.catalog_db
    if not db_path.is_file():
        err.write(f"Error: catalog database not found: {db_path}\n")
        return 2

    with PhotoCatalog(db_path) as catalog:
        if args.action == "list":
            entries = [e for e in catalog.list_entries() if e.user_override is not None]
            if not entries:
                out.write("No user overrides configured.\n")
                return 0
            headers = ["Override", "Photo", "Note"]
            rows = [
                [entry.user_override or "", entry.rel_path, entry.override_note or ""]
                for entry in entries
            ]
            widths = [
                max(len(headers[i]), *(len(row[i]) for row in rows)) for i in range(len(headers))
            ]
            out.write("  ".join(headers[i].ljust(widths[i]) for i in range(3)).rstrip() + "\n")
            out.write("  ".join("-" * width for width in widths) + "\n")
            for row in rows:
                out.write("  ".join(row[i].ljust(widths[i]) for i in range(3)).rstrip() + "\n")
            return 0

        try:
            if args.action == "clear":
                catalog.set_user_override(args.rel_path, None, note=None)
                out.write(f"Cleared override for {args.rel_path}\n")
            else:
                catalog.set_user_override(args.rel_path, args.action, note=args.note)
                note_suffix = f" ({args.note})" if args.note else ""
                out.write(f"Set override '{args.action}' for {args.rel_path}{note_suffix}\n")
        except KeyError:
            err.write(f"Error: photo not found in catalog: {args.rel_path}\n")
            return 2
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
        and (
            len(raw_argv) == 1
            or raw_argv[1] in ("list", "fetch", "verify", "build-embeddings", "-h", "--help")
        )
    ):
        return _run_models_cli(raw_argv[1:], out=out, err=err)
    if raw_argv and raw_argv[0] == "calibrate":
        return _run_calibrate_cli(raw_argv[1:], classifier=classifier, out=out, err=err)
    if raw_argv and raw_argv[0] == "calibrate-dedup":
        return _run_calibrate_dedup_cli(raw_argv[1:], out=out, err=err)
    if raw_argv and raw_argv[0] == "override":
        return _run_override_cli(raw_argv[1:], out=out, err=err)
    if raw_argv and raw_argv[0] == "publish":
        return _run_publish_cli(raw_argv[1:], classifier=classifier, out=out, err=err)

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

    categories = parse_csv_labels(args.labels)
    tags = parse_csv_labels(args.tags)
    exclusions = parse_csv_labels(args.exclusions)
    filter_rc = _validate_classifier_filters(
        classifier=resolved_clf,
        categories=categories,
        tags=tags,
        exclusions=exclusions,
        allow_unclassified_filters=args.allow_unclassified_filters,
        err=err,
    )
    if filter_rc is not None:
        return filter_rc

    pipeline = PhotoPipeline(
        classifier=resolved_clf,
        categories=categories,
        tags=tags,
        exclusions=exclusions,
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
