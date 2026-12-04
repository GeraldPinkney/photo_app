"""Repeatable headless calibration harness and contact-sheet renderer for Stage 1 burst dedup."""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import date, datetime
from pathlib import Path, PurePosixPath
from statistics import median
from typing import Any

from PIL import Image, ImageDraw, ImageFont, ImageOps

from photo_app.analyzers.dedup import (
    BurstCandidate,
    cluster,
    dhash,
    hamming_distance,
    select_representatives,
)
from photo_app.analyzers.exif import extract_exif_and_image, register_heif_opener, to_rgb
from photo_app.analyzers.quality import admission_reject, analyze_quality
from photo_app.catalog import PhotoCatalog
from photo_app.curator import CurationConfig, CuratorCandidate, select_slides
from photo_app.models import (
    DEFAULT_DEDUP_MAX_GAP_SECONDS,
    DEFAULT_DEDUP_MAX_HAMMING,
    AdmissionConfig,
    DeduplicationConfig,
)
from photo_app.scanner import scan_photos

DEFAULT_SWEEP_HAMMING: tuple[int, ...] = (6, 8, 10, 12, 16, 20)
DEFAULT_SWEEP_GAP_SECONDS: tuple[float, ...] = (60.0, 90.0, 180.0, 300.0)
DEFAULT_BASELINE_SETTING = (DEFAULT_DEDUP_MAX_HAMMING, DEFAULT_DEDUP_MAX_GAP_SECONDS)
DEFAULT_COMPARE_SETTING = (16, 180.0)
_DEFAULT_ADMISSION_CONFIG = AdmissionConfig()
_DEFAULT_CURATION_CONFIG = CurationConfig()


@dataclass(frozen=True, slots=True)
class DedupSetting:
    """Single ``(max_hamming, max_gap_seconds)`` point in a burst-dedup calibration sweep."""

    max_hamming: int
    max_gap_seconds: float

    def __post_init__(self) -> None:
        if self.max_hamming < 0:
            raise ValueError("max_hamming must be non-negative")
        if not math.isfinite(self.max_gap_seconds) or self.max_gap_seconds < 0.0:
            raise ValueError("max_gap_seconds must be non-negative and finite")

    def format_short(self) -> str:
        """Return compact ``H:G`` label such as ``'8:90'``."""
        gap_str = (
            str(int(self.max_gap_seconds))
            if self.max_gap_seconds.is_integer()
            else f"{self.max_gap_seconds:.1f}"
        )
        return f"{self.max_hamming}:{gap_str}"


def parse_dedup_setting(raw: str) -> DedupSetting:
    """Parse a ``'H:G'`` setting string (e.g. ``'8:90'``) into a ``DedupSetting``."""
    parts = raw.strip().split(":")
    if len(parts) != 2:
        raise ValueError(f"Expected 'HAMMING:GAP_SECONDS' format, got {raw!r}")
    try:
        max_hamming = int(parts[0].strip())
        max_gap_seconds = float(parts[1].strip())
    except ValueError as exc:
        raise ValueError(f"Invalid numeric values in setting {raw!r}") from exc
    return DedupSetting(max_hamming=max_hamming, max_gap_seconds=max_gap_seconds)


@dataclass(frozen=True, slots=True)
class SweepRow:
    """Measured burst-dedup and downstream curation stats for one ``DedupSetting``."""

    setting: DedupSetting
    admitted: int
    dated_admitted: int
    undated_admitted: int
    clusters: int
    multi_photo_clusters: int
    duplicate_rejected: int
    day_ceiling_rejected: int
    slides: int
    days_covered: int
    days_total: int
    max_photos_per_day: int
    median_photos_per_day: float
    per_day_counts: Mapping[str, int]


@dataclass(frozen=True, slots=True)
class MarginalClusterMember:
    """Single photo inside a marginal burst cluster merged under a looser setting."""

    rel_path: str
    captured_at: datetime | None
    sharpness: float
    dhash: int
    hamming_to_rep: int
    gap_to_rep_seconds: float | None
    is_representative: bool
    baseline_cluster_id: int


@dataclass(frozen=True, slots=True)
class MarginalCluster:
    """Target burst cluster combining two or more clusters that stayed separate at baseline."""

    target_cluster_id: int
    baseline_cluster_ids: tuple[int, ...]
    members: tuple[MarginalClusterMember, ...]
    max_pairwise_hamming: int
    max_time_gap_seconds: float | None


def _is_semantically_excluded(cand: CuratorCandidate, config: CurationConfig) -> bool:
    if cand.user_override == "favorite":
        return False
    if cand.excluded:
        return True
    if not cand.exclusions or not config.excluded_labels:
        return False
    lower_excluded = {label.lower() for label in config.excluded_labels}
    return any(label.lower() in lower_excluded for label in cand.exclusions)


def _admitted_candidates(
    candidates: Sequence[CuratorCandidate],
    config: CurationConfig,
) -> list[CuratorCandidate]:
    admitted: list[CuratorCandidate] = []
    for cand in candidates:
        if cand.user_override == "exclude":
            continue
        reason = admission_reject(
            cand.rel_path,
            cand.width,
            cand.height,
            cand.luma,
            config=config.admission,
        )
        if reason is not None:
            continue
        if _is_semantically_excluded(cand, config):
            continue
        admitted.append(cand)
    return admitted


def load_candidates_from_catalog(
    catalog: PhotoCatalog,
) -> tuple[list[CuratorCandidate], dict[str, Path]]:
    """Load complete catalog entries and available cached JPEG paths without modifying state."""
    candidates: list[CuratorCandidate] = []
    image_paths: dict[str, Path] = {}
    for entry in catalog.list_entries():
        cand = CuratorCandidate.from_catalog_entry(entry)
        if cand is None:
            continue
        candidates.append(cand)
        if entry.local_cache_name:
            cached = catalog.cache.cache_dir / entry.local_cache_name
            if cached.is_file():
                image_paths[cand.rel_path] = cached
    return candidates, image_paths


def load_candidates_from_directory(
    photos_dir: Path,
    *,
    recursive: bool = True,
    admission_config: AdmissionConfig = _DEFAULT_ADMISSION_CONFIG,
) -> tuple[list[CuratorCandidate], dict[str, Path]]:
    """Scan ``photos_dir`` read-only and compute Stage 1 EXIF, quality, and dHash metrics."""
    photos = scan_photos(photos_dir, recursive=recursive)
    candidates: list[CuratorCandidate] = []
    image_paths: dict[str, Path] = {}
    for photo in photos:
        exif_meta, image, error = extract_exif_and_image(photo.path, name_hint=photo.rel_path)
        if image is None or error is not None:
            continue
        try:
            quality = analyze_quality(image, rel_path=photo.rel_path, config=admission_config)
            photo_dhash = dhash(image)
        finally:
            image.close()
        candidates.append(
            CuratorCandidate(
                rel_path=photo.rel_path,
                width=quality.width,
                height=quality.height,
                captured_at=exif_meta.captured_at,
                luma=quality.luma,
                sharpness=quality.sharpness,
                dhash=photo_dhash,
                latitude=exif_meta.latitude,
                longitude=exif_meta.longitude,
            )
        )
        image_paths[photo.rel_path] = photo.path
    return candidates, image_paths


def sweep_dedup_settings(
    candidates: Sequence[CuratorCandidate],
    settings: Sequence[DedupSetting],
    *,
    today: date,
    base_config: CurationConfig = _DEFAULT_CURATION_CONFIG,
) -> list[SweepRow]:
    """Evaluate burst dedup and downstream curation metrics across ``settings``."""
    admitted = _admitted_candidates(candidates, base_config)
    dated_admitted = sum(1 for cand in admitted if cand.captured_at is not None)
    undated_admitted = len(admitted) - dated_admitted
    by_rel = {cand.rel_path: cand for cand in admitted}
    burst_inputs = [
        BurstCandidate(
            rel_path=cand.rel_path,
            dhash=cand.dhash,
            captured_at=cand.captured_at,
            sharpness=cand.sharpness,
        )
        for cand in admitted
    ]

    rows: list[SweepRow] = []
    for setting in settings:
        dedup_cfg = DeduplicationConfig(
            max_hamming=setting.max_hamming,
            max_gap_seconds=setting.max_gap_seconds,
        )
        cfg = replace(base_config, dedup=dedup_cfg)
        cluster_ids = cluster(burst_inputs, config=dedup_cfg)
        cluster_sizes = Counter(cluster_ids.values())
        reps = select_representatives(burst_inputs, cluster_ids)

        day_counts: Counter[str] = Counter()
        for rep_rel in reps.values():
            cand = by_rel[rep_rel]
            day_key = (
                cand.captured_at.date().isoformat() if cand.captured_at is not None else "undated"
            )
            day_counts[day_key] += 1

        dated_day_values = [count for day_key, count in day_counts.items() if day_key != "undated"]
        max_per_day = max(dated_day_values) if dated_day_values else 0
        median_per_day = float(median(dated_day_values)) if dated_day_values else 0.0

        selection = select_slides(candidates, today=today, config=cfg)
        rows.append(
            SweepRow(
                setting=setting,
                admitted=len(admitted),
                dated_admitted=dated_admitted,
                undated_admitted=undated_admitted,
                clusters=len(cluster_sizes),
                multi_photo_clusters=sum(1 for size in cluster_sizes.values() if size >= 2),
                duplicate_rejected=selection.rejected["duplicate"],
                day_ceiling_rejected=selection.rejected["day_ceiling"],
                slides=len(selection.slides),
                days_covered=selection.days_covered,
                days_total=selection.days_total,
                max_photos_per_day=max_per_day,
                median_photos_per_day=median_per_day,
                per_day_counts=dict(sorted(day_counts.items())),
            )
        )
    return rows


def find_marginal_clusters(
    candidates: Sequence[CuratorCandidate],
    *,
    baseline: DedupSetting,
    target: DedupSetting,
    base_config: CurationConfig = _DEFAULT_CURATION_CONFIG,
) -> list[MarginalCluster]:
    """Return every ``target`` cluster that merges two or more distinct ``baseline`` clusters."""
    admitted = _admitted_candidates(candidates, base_config)
    if not admitted:
        return []

    by_rel = {cand.rel_path: cand for cand in admitted}
    burst_inputs = [
        BurstCandidate(
            rel_path=cand.rel_path,
            dhash=cand.dhash,
            captured_at=cand.captured_at,
            sharpness=cand.sharpness,
        )
        for cand in admitted
    ]
    baseline_clusters = cluster(
        burst_inputs,
        config=DeduplicationConfig(
            max_hamming=baseline.max_hamming,
            max_gap_seconds=baseline.max_gap_seconds,
        ),
    )
    target_clusters = cluster(
        burst_inputs,
        config=DeduplicationConfig(
            max_hamming=target.max_hamming,
            max_gap_seconds=target.max_gap_seconds,
        ),
    )
    target_reps = select_representatives(burst_inputs, target_clusters)

    grouped: dict[int, list[CuratorCandidate]] = {}
    for cand in admitted:
        grouped.setdefault(target_clusters[cand.rel_path], []).append(cand)

    marginal: list[MarginalCluster] = []
    for target_cid, members in grouped.items():
        base_ids = tuple(sorted({baseline_clusters[cand.rel_path] for cand in members}))
        if len(base_ids) < 2:
            continue

        rep_rel = target_reps[target_cid]
        rep = by_rel[rep_rel]
        max_hamming = 0
        for idx, left in enumerate(members):
            for right in members[idx + 1 :]:
                max_hamming = max(max_hamming, hamming_distance(left.dhash, right.dhash))

        dated_times = [cand.captured_at for cand in members if cand.captured_at is not None]
        max_gap: float | None = None
        if len(dated_times) >= 2:
            max_gap = (max(dated_times) - min(dated_times)).total_seconds()

        ordered_members = sorted(
            members,
            key=lambda c: (
                0 if c.rel_path == rep_rel else 1,
                c.captured_at or datetime.min,
                c.rel_path,
            ),
        )
        member_rows: list[MarginalClusterMember] = []
        for cand in ordered_members:
            gap_to_rep: float | None = None
            if cand.captured_at is not None and rep.captured_at is not None:
                gap_to_rep = abs((cand.captured_at - rep.captured_at).total_seconds())
            member_rows.append(
                MarginalClusterMember(
                    rel_path=cand.rel_path,
                    captured_at=cand.captured_at,
                    sharpness=cand.sharpness,
                    dhash=cand.dhash,
                    hamming_to_rep=hamming_distance(cand.dhash, rep.dhash),
                    gap_to_rep_seconds=gap_to_rep,
                    is_representative=(cand.rel_path == rep_rel),
                    baseline_cluster_id=baseline_clusters[cand.rel_path],
                )
            )

        marginal.append(
            MarginalCluster(
                target_cluster_id=target_cid,
                baseline_cluster_ids=base_ids,
                members=tuple(member_rows),
                max_pairwise_hamming=max_hamming,
                max_time_gap_seconds=max_gap,
            )
        )

    marginal.sort(
        key=lambda item: (
            -len(item.members),
            item.max_pairwise_hamming,
            item.members[0].rel_path,
        )
    )
    return marginal


def format_sweep_table(
    rows: Sequence[SweepRow],
    *,
    baseline: DedupSetting | None = None,
    include_per_day_top: int = 0,
) -> str:
    """Format sweep rows as an aligned console comparison table."""
    if not rows:
        return "No calibration rows evaluated."

    sample = rows[0]
    header = (
        f"Burst Dedup Calibration Sweep "
        f"(admitted={sample.admitted}: dated={sample.dated_admitted}, "
        f"undated={sample.undated_admitted}, days_total={sample.days_total})"
    )
    columns = (
        f"{'':1s} {'Hamming':>7s}  {'Gap(s)':>6s}  {'Clusters':>8s}  {'Multi':>5s}  "
        f"{'DupRej':>6s}  {'DayCeil':>7s}  {'Slides':>6s}  {'Days':>9s}  "
        f"{'Max/Day':>7s}  {'Med/Day':>7s}"
    )
    sep = "-" * len(columns)
    lines = [header, sep, columns, sep]
    for row in rows:
        marker = "*" if baseline is not None and row.setting == baseline else " "
        gap_str = (
            f"{int(row.setting.max_gap_seconds)}"
            if row.setting.max_gap_seconds.is_integer()
            else f"{row.setting.max_gap_seconds:.1f}"
        )
        days_str = f"{row.days_covered}/{row.days_total}"
        lines.append(
            f"{marker} {row.setting.max_hamming:7d}  {gap_str:>6s}  {row.clusters:8d}  "
            f"{row.multi_photo_clusters:5d}  {row.duplicate_rejected:6d}  "
            f"{row.day_ceiling_rejected:7d}  {row.slides:6d}  {days_str:>9s}  "
            f"{row.max_photos_per_day:7d}  {row.median_photos_per_day:7.1f}"
        )
    lines.append(sep)
    if baseline is not None:
        lines.append(f"* baseline = {baseline.format_short()}")

    if include_per_day_top > 0:
        ref_row = next((r for r in rows if baseline is not None and r.setting == baseline), rows[0])
        busiest = sorted(
            ((day, count) for day, count in ref_row.per_day_counts.items() if day != "undated"),
            key=lambda pair: (-pair[1], pair[0]),
        )[:include_per_day_top]
        if busiest:
            lines.append("")
            lines.append(f"Top {len(busiest)} busiest days (post-dedup survivors across sweep):")
            setting_labels = [row.setting.format_short() for row in rows]
            day_header = f"{'Day':12s}  " + "  ".join(f"{lbl:>7s}" for lbl in setting_labels)
            lines.append(day_header)
            lines.append("-" * len(day_header))
            for day, _ in busiest:
                counts_str = "  ".join(f"{row.per_day_counts.get(day, 0):7d}" for row in rows)
                lines.append(f"{day:12s}  {counts_str}")

    return "\n".join(lines)


def format_marginal_clusters(
    clusters: Sequence[MarginalCluster],
    *,
    limit: int = 20,
) -> str:
    """Format marginal burst clusters into a readable console report."""
    if not clusters:
        return "Marginal clusters: none (baseline and target produce identical burst groups)."

    shown = clusters[: max(0, limit)]
    lines = [
        f"Marginal clusters newly merged: {len(clusters)} (showing {len(shown)})",
    ]
    for idx, item in enumerate(shown, start=1):
        span = (
            f"{item.max_time_gap_seconds:.1f}s"
            if item.max_time_gap_seconds is not None
            else "undated"
        )
        lines.append(
            f"  [{idx}] {len(item.members)} frames | merges {len(item.baseline_cluster_ids)} "
            f"baseline clusters | max_dH={item.max_pairwise_hamming} | span={span}"
        )
        for member in item.members:
            badge = "KEEP" if member.is_representative else "DROP"
            dt_str = (
                member.captured_at.strftime("%Y-%m-%d %H:%M:%S")
                if member.captured_at is not None
                else "undated"
            )
            gap_str = (
                f"{member.gap_to_rep_seconds:.1f}s"
                if member.gap_to_rep_seconds is not None
                else "n/a"
            )
            lines.append(
                f"      {badge}  {member.rel_path}  "
                f"dt={dt_str}  sharp={member.sharpness:.1f}  "
                f"dH={member.hamming_to_rep}  dt_rep={gap_str}"
            )
    return "\n".join(lines)


def report_to_dict(
    rows: Sequence[SweepRow],
    *,
    baseline: DedupSetting,
    compare: DedupSetting | None = None,
    marginal_clusters: Sequence[MarginalCluster] = (),
) -> dict[str, Any]:
    """Serialize sweep rows and marginal clusters into a JSON-friendly dictionary."""
    return {
        "baseline": {
            "max_hamming": baseline.max_hamming,
            "max_gap_seconds": baseline.max_gap_seconds,
        },
        "compare": (
            {
                "max_hamming": compare.max_hamming,
                "max_gap_seconds": compare.max_gap_seconds,
            }
            if compare is not None
            else None
        ),
        "sweep": [
            {
                "max_hamming": row.setting.max_hamming,
                "max_gap_seconds": row.setting.max_gap_seconds,
                "admitted": row.admitted,
                "dated_admitted": row.dated_admitted,
                "undated_admitted": row.undated_admitted,
                "clusters": row.clusters,
                "multi_photo_clusters": row.multi_photo_clusters,
                "duplicate_rejected": row.duplicate_rejected,
                "day_ceiling_rejected": row.day_ceiling_rejected,
                "slides": row.slides,
                "days_covered": row.days_covered,
                "days_total": row.days_total,
                "max_photos_per_day": row.max_photos_per_day,
                "median_photos_per_day": row.median_photos_per_day,
                "per_day_counts": dict(row.per_day_counts),
            }
            for row in rows
        ],
        "marginal_clusters": [
            {
                "target_cluster_id": mc.target_cluster_id,
                "baseline_cluster_ids": list(mc.baseline_cluster_ids),
                "max_pairwise_hamming": mc.max_pairwise_hamming,
                "max_time_gap_seconds": mc.max_time_gap_seconds,
                "members": [
                    {
                        "rel_path": m.rel_path,
                        "captured_at": m.captured_at.isoformat() if m.captured_at else None,
                        "sharpness": m.sharpness,
                        "dhash": f"{m.dhash:016x}",
                        "hamming_to_rep": m.hamming_to_rep,
                        "gap_to_rep_seconds": m.gap_to_rep_seconds,
                        "is_representative": m.is_representative,
                        "baseline_cluster_id": m.baseline_cluster_id,
                    }
                    for m in mc.members
                ],
            }
            for mc in marginal_clusters
        ],
    }


def _load_upright_thumbnail(path: Path, thumb_size: tuple[int, int]) -> Image.Image:
    register_heif_opener()
    with Image.open(path) as opened:
        transposed = ImageOps.exif_transpose(opened)
        rgb = to_rgb(transposed)
        rgb.load()
        thumb = ImageOps.contain(rgb, thumb_size, method=Image.Resampling.LANCZOS)
        if transposed is not opened and transposed is not rgb:
            transposed.close()
        if rgb is not opened and rgb is not thumb:
            rgb.close()
        return thumb


def render_contact_sheets(
    clusters: Sequence[MarginalCluster],
    image_paths: Mapping[str, Path],
    output_dir: Path,
    *,
    max_sheets: int = 20,
    thumb_size: tuple[int, int] = (320, 240),
    columns: int = 4,
) -> list[Path]:
    """Render headless Pillow JPEG contact sheets for marginal clusters."""
    if not clusters or max_sheets <= 0:
        return []
    if columns <= 0:
        raise ValueError("columns must be positive")

    output_dir.mkdir(parents=True, exist_ok=True)
    font = ImageFont.load_default()
    tw, th = thumb_size
    pad = 16
    caption_h = 68
    header_h = 44
    tile_w = tw
    tile_h = th + caption_h

    written: list[Path] = []
    for idx, item in enumerate(clusters[:max_sheets], start=1):
        count = len(item.members)
        cols = min(columns, max(1, count))
        rows = math.ceil(count / cols)
        sheet_w = pad + cols * (tile_w + pad)
        sheet_h = header_h + pad + rows * (tile_h + pad)

        canvas = Image.new("RGB", (sheet_w, sheet_h), (24, 24, 28))
        draw = ImageDraw.Draw(canvas)

        span_label = (
            f"{item.max_time_gap_seconds:.0f}s"
            if item.max_time_gap_seconds is not None
            else "undated"
        )
        header_text = (
            f"Marginal Cluster #{idx} | {count} frames | "
            f"merges {len(item.baseline_cluster_ids)} baseline clusters | "
            f"max dH={item.max_pairwise_hamming} | span={span_label}"
        )
        draw.rectangle([(0, 0), (sheet_w, header_h)], fill=(38, 40, 48))
        draw.text((pad, 14), header_text, fill=(240, 242, 246), font=font)

        for pos, member in enumerate(item.members):
            row_i, col_i = divmod(pos, cols)
            x0 = pad + col_i * (tile_w + pad)
            y0 = header_h + pad + row_i * (tile_h + pad)

            # Thumbnail frame box
            draw.rectangle([(x0, y0), (x0 + tw, y0 + th)], fill=(12, 12, 16))
            img_path = image_paths.get(member.rel_path)
            rendered_thumb = False
            if img_path is not None and img_path.is_file():
                try:
                    thumb = _load_upright_thumbnail(img_path, thumb_size)
                except Exception:
                    thumb = None
                if thumb is not None:
                    try:
                        ox = x0 + (tw - thumb.width) // 2
                        oy = y0 + (th - thumb.height) // 2
                        canvas.paste(thumb, (ox, oy))
                        rendered_thumb = True
                    finally:
                        thumb.close()
            if not rendered_thumb:
                draw.rectangle(
                    [(x0 + 2, y0 + 2), (x0 + tw - 2, y0 + th - 2)], outline=(90, 90, 100)
                )
                draw.text(
                    (x0 + 16, y0 + th // 2 - 6),
                    "(source unavailable)",
                    fill=(170, 170, 180),
                    font=font,
                )

            # KEEP / DROP badge in top-left corner of thumbnail
            badge_text = "KEEP" if member.is_representative else "DROP"
            badge_color = (34, 139, 54) if member.is_representative else (186, 56, 46)
            draw.rectangle([(x0 + 6, y0 + 6), (x0 + 54, y0 + 24)], fill=badge_color)
            draw.text((x0 + 12, y0 + 10), badge_text, fill=(255, 255, 255), font=font)

            # Metadata caption below thumbnail
            cy = y0 + th + 6
            name_label = PurePosixPath(member.rel_path).name
            if len(name_label) > 38:
                name_label = name_label[:35] + "..."
            dt_label = (
                member.captured_at.strftime("%Y-%m-%d %H:%M:%S")
                if member.captured_at is not None
                else "undated"
            )
            gap_label = (
                f"{member.gap_to_rep_seconds:.1f}s"
                if member.gap_to_rep_seconds is not None
                else "n/a"
            )
            draw.text((x0 + 2, cy), name_label, fill=(235, 238, 242), font=font)
            draw.text((x0 + 2, cy + 16), f"dt: {dt_label}", fill=(185, 190, 200), font=font)
            draw.text(
                (x0 + 2, cy + 32),
                f"sharp: {member.sharpness:.1f} | dH={member.hamming_to_rep} | dt_rep={gap_label}",
                fill=(185, 190, 200),
                font=font,
            )

        gap_tag = (
            f"g{int(round(item.max_time_gap_seconds))}s"
            if item.max_time_gap_seconds is not None
            else "undated"
        )
        out_path = output_dir / f"cluster_{idx:03d}_h{item.max_pairwise_hamming}_{gap_tag}.jpg"
        try:
            canvas.save(out_path, format="JPEG", quality=88)
        finally:
            canvas.close()
        written.append(out_path)

    return written
