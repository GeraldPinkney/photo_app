"""kitchen-display schema-2 publisher (local atomic publish, SSH/rsync push, and verification)."""

from __future__ import annotations

import json
import math
import os
import shlex
import subprocess
import tempfile
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any, Literal

import httpx
from PIL import Image

from photo_app.analyzers.dedup import dhash
from photo_app.analyzers.exif import extract_exif_and_image
from photo_app.analyzers.location import LocationResolver, default_location_resolver
from photo_app.analyzers.quality import analyze_quality
from photo_app.catalog import CatalogEntry, PhotoCache, PhotoCatalog, cache_name
from photo_app.classifiers.base import Classifier
from photo_app.curator import (
    DEFAULT_LOCATION_CLUSTER_RADIUS_KM,
    CurationConfig,
    CuratorCandidate,
    Selection,
    day_order,
    haversine_km,
    select_slides,
)
from photo_app.models import Photo, PhotoAnalysis
from photo_app.renderer import (
    DEFAULT_DISPLAY_CONFIG,
    DisplayConfig,
    render_key,
    render_slide,
    save_jpeg,
    slide_name,
)
from photo_app.sources.base import (
    PhotoSource,
    SkippedCollection,
    SyncLockError,
    acquire_sync_lock,
    check_error_rate_guard,
    check_shrinkage_guard,
    utc_timestamp,
)

SCHEMA_VERSION = 2
MANIFEST_NAME = "manifest.json"
RENDER_MANIFEST_NAME = ".render-manifest.json"
STALE_TMP_SECONDS = 3600
DEFAULT_MIN_SLIDES = 50

_BASE_REJECTED_KEYS = (
    "too_small",
    "aspect",
    "screenshot",
    "duplicate",
    "day_ceiling",
    "month_share",
    "cap",
)
_REQUIRED_SELECTION_KEYS = frozenset(
    {"photos", "admitted", "rejected", "slides", "days_covered", "days_total", "undated"}
)
_VALID_KINDS = frozenset({"single", "pair", "backdrop"})
_VALID_SEMANTIC_FILTERS = frozenset({"on", "off"})


class PublishError(RuntimeError):
    """Raised when local/remote publishing or post-publish verification fails."""


@dataclass(frozen=True, slots=True)
class CommandResult:
    """Output of a subprocess invocation used by the remote SSH/rsync publisher."""

    returncode: int
    stdout: str = ""
    stderr: str = ""


CommandRunner = Callable[[Sequence[str]], CommandResult]


def _default_command_runner(cmd: Sequence[str]) -> CommandResult:
    completed = subprocess.run(
        list(cmd),
        capture_output=True,
        text=True,
        check=False,
    )
    return CommandResult(
        returncode=completed.returncode,
        stdout=completed.stdout,
        stderr=completed.stderr,
    )


DEFAULT_REMOTE_DIR = "~/.local/share/kitchen-display/photos"


@dataclass(frozen=True, slots=True)
class RemoteTarget:
    """SSH/rsync destination for pushing rendered slides to a Raspberry Pi kiosk."""

    host: str
    remote_dir: str = DEFAULT_REMOTE_DIR
    user: str | None = None
    port: int | None = None
    identity_file: Path | None = None
    known_hosts_file: Path | None = None

    def __post_init__(self) -> None:
        if not self.host.strip():
            raise ValueError("RemoteTarget.host must be non-empty")
        if not self.remote_dir.strip():
            raise ValueError("RemoteTarget.remote_dir must be non-empty")
        if self.port is not None and not (1 <= self.port <= 65535):
            raise ValueError("RemoteTarget.port must be in [1, 65535]")

    @property
    def ssh_destination(self) -> str:
        """Return ``user@host`` when ``user`` is set, else ``host``."""
        return f"{self.user}@{self.host}" if self.user else self.host

    def ssh_base_args(self) -> list[str]:
        """Build common ``ssh`` CLI options (batch mode, optional port/identity)."""
        args = ["ssh", "-o", "BatchMode=yes"]
        if self.port is not None:
            args.extend(["-p", str(self.port)])
        if self.identity_file is not None:
            args.extend(["-i", str(self.identity_file)])
        if self.known_hosts_file is not None:
            args.extend(["-o", f"UserKnownHostsFile={self.known_hosts_file}"])
        return args

    def rsync_ssh_command(self) -> str:
        """Return the ``-e`` SSH transport string for ``rsync``."""
        return " ".join(shlex.quote(arg) for arg in self.ssh_base_args())

    @classmethod
    def parse(
        cls,
        spec: str,
        *,
        identity_file: Path | None = None,
        port: int | None = None,
    ) -> RemoteTarget:
        """Parse ``[user@]host[:remote_dir]`` into a ``RemoteTarget``."""
        cleaned = spec.strip()
        if not cleaned:
            raise ValueError("Remote target specification must be non-empty")
        host_part, sep, dir_part = cleaned.partition(":")
        remote_dir = dir_part.strip() if sep and dir_part.strip() else DEFAULT_REMOTE_DIR
        if "@" in host_part:
            user, _, host = host_part.partition("@")
            return cls(
                host=host.strip(),
                user=user.strip() or None,
                remote_dir=remote_dir,
                port=port,
                identity_file=identity_file,
            )
        return cls(
            host=host_part.strip(),
            remote_dir=remote_dir,
            port=port,
            identity_file=identity_file,
        )


@dataclass(frozen=True, slots=True)
class ManifestDiff:
    """Summary of slide additions, removals, and order changes between two manifests."""

    added: tuple[str, ...]
    removed: tuple[str, ...]
    unchanged: tuple[str, ...]
    order_changed: bool

    def format_summary(self) -> str:
        """Return a human-readable single-line diff summary."""
        return (
            f"added={len(self.added)} removed={len(self.removed)} "
            f"unchanged={len(self.unchanged)} order_changed={self.order_changed}"
        )


@dataclass(frozen=True, slots=True)
class DeckGuardDecision:
    """Outcome of the empty/shrunken deck publish guard."""

    allowed: bool
    reason: str | None
    slide_count: int
    min_slides: int
    previous_count: int | None = None
    allow_empty_deck: bool = False


def evaluate_deck_guard(
    slide_count: int,
    *,
    min_slides: int = 1,
    allow_empty_deck: bool = False,
    previous_count: int | None = None,
) -> DeckGuardDecision:
    """Evaluate whether a deck of ``slide_count`` slides is safe to publish and prune."""
    if slide_count < 0:
        raise ValueError("slide_count must be non-negative")
    if min_slides < 0:
        raise ValueError("min_slides must be non-negative")

    if allow_empty_deck:
        return DeckGuardDecision(
            allowed=True,
            reason=None,
            slide_count=slide_count,
            min_slides=min_slides,
            previous_count=previous_count,
            allow_empty_deck=True,
        )

    prev_desc = f"previous={previous_count}" if previous_count is not None else "previous=none"
    if slide_count == 0:
        return DeckGuardDecision(
            allowed=False,
            reason=(
                f"Refusing to publish empty deck (0 slides, {prev_desc}); "
                "pass --allow-empty-deck for intentional teardown."
            ),
            slide_count=slide_count,
            min_slides=min_slides,
            previous_count=previous_count,
            allow_empty_deck=False,
        )
    if slide_count < min_slides:
        return DeckGuardDecision(
            allowed=False,
            reason=(
                f"Refusing to publish shrunken deck ({slide_count} slide(s) < "
                f"min_slides={min_slides}, {prev_desc}); "
                "adjust --min-slides or pass --allow-empty-deck for intentional teardown."
            ),
            slide_count=slide_count,
            min_slides=min_slides,
            previous_count=previous_count,
            allow_empty_deck=False,
        )
    return DeckGuardDecision(
        allowed=True,
        reason=None,
        slide_count=slide_count,
        min_slides=min_slides,
        previous_count=previous_count,
        allow_empty_deck=False,
    )


def _extract_manifest_count(manifest: Mapping[str, Any] | None) -> int | None:
    if manifest is None:
        return None
    raw_count = manifest.get("count")
    if isinstance(raw_count, int) and not isinstance(raw_count, bool) and raw_count >= 0:
        return raw_count
    items = manifest.get("items")
    if isinstance(items, list):
        return len(items)
    return None


@dataclass(frozen=True, slots=True)
class PublishResult:
    """Structured summary of a local or remote publish operation."""

    manifest: Mapping[str, Any]
    rendered_count: int
    reused_count: int
    pruned: tuple[str, ...]
    errors: tuple[dict[str, Any], ...]
    dry_run: bool
    actions: tuple[str, ...] = ()
    diff: ManifestDiff | None = None
    guard: DeckGuardDecision | None = None
    skipped_collections: tuple[SkippedCollection, ...] = ()


def _shell_remote_path(remote_dir: str, *parts: str) -> str:
    """Format a remote path safely for SSH shells while preserving leading ``~/`` expansion."""
    trimmed = remote_dir.rstrip("/")
    joined = "/".join([trimmed, *(p.lstrip("/") for p in parts)]) if parts else trimmed
    if joined == "~":
        return '"$HOME"'
    if joined.startswith("~/"):
        return '"$HOME"/' + shlex.quote(joined[2:])
    return shlex.quote(joined)


def _atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as tmp_file:
            tmp_path = Path(tmp_file.name)
            tmp_file.write(json.dumps(payload, indent=2) + "\n")
        os.replace(tmp_path, path)
        tmp_path = None
    finally:
        if tmp_path is not None and tmp_path.exists():
            tmp_path.unlink(missing_ok=True)


def _load_json_dict(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return None
    return data if isinstance(data, dict) else None


def _load_render_manifest(path: Path) -> dict[str, str]:
    raw = _load_json_dict(path)
    if raw is None:
        return {}
    return {k: v for k, v in raw.items() if isinstance(k, str) and isinstance(v, str)}


def _is_non_bool_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def build_manifest_payload(
    *,
    origin: str,
    skipped_heic: int,
    errors: Sequence[Mapping[str, Any]],
    candidates: Sequence[CuratorCandidate],
    selection: Selection,
    items: Sequence[Mapping[str, Any]],
    semantic_filters: Literal["on", "off"] = "off",
    generated_at: datetime | None = None,
) -> dict[str, Any]:
    """Assemble a ``schema: 2`` ``manifest.json`` payload compatible with ``kiosk/photo.html``."""
    admission_rejects = sum(
        selection.rejected.get(reason, 0) for reason in ("too_small", "aspect", "screenshot")
    )
    undated_slides = sum(1 for slide in selection.slides if slide.captured_at is None)
    rejected_map: dict[str, int] = {
        key: int(selection.rejected.get(key, 0)) for key in _BASE_REJECTED_KEYS
    }
    for extra_key, count in selection.rejected.items():
        if extra_key not in rejected_map and count > 0:
            rejected_map[extra_key] = int(count)

    return {
        "schema": SCHEMA_VERSION,
        "count": len(items),
        "generated_at": utc_timestamp(generated_at),
        "origin": origin or "local",
        "skipped_heic": int(skipped_heic),
        "errors": [dict(err) for err in errors],
        "selection": {
            "photos": len(candidates),
            "admitted": max(0, len(candidates) - admission_rejects),
            "rejected": rejected_map,
            "slides": len(selection.slides),
            "days_covered": selection.days_covered,
            "days_total": selection.days_total,
            "undated": undated_slides,
            "semantic_filters": semantic_filters,
        },
        "items": [dict(item) for item in items],
    }


def validate_schema2_manifest(payload: Mapping[str, Any]) -> None:
    """Validate that ``payload`` satisfies the ``kitchen-display`` schema-2 manifest contract."""
    if payload.get("schema") != SCHEMA_VERSION:
        raise ValueError(f"Expected schema={SCHEMA_VERSION}, got {payload.get('schema')!r}")
    items = payload.get("items")
    if not isinstance(items, list):
        raise ValueError("manifest.items must be a list")
    if payload.get("count") != len(items):
        raise ValueError(f"manifest.count ({payload.get('count')!r}) != len(items) ({len(items)})")
    generated_at = payload.get("generated_at")
    if not isinstance(generated_at, str) or "T" not in generated_at:
        raise ValueError(f"manifest.generated_at must be an ISO timestamp, got {generated_at!r}")
    origin = payload.get("origin")
    if not isinstance(origin, str) or not origin:
        raise ValueError("manifest.origin must be a non-empty string")
    skipped_heic = payload.get("skipped_heic")
    if not isinstance(skipped_heic, int) or isinstance(skipped_heic, bool) or skipped_heic < 0:
        raise ValueError("manifest.skipped_heic must be a non-negative integer")
    if not isinstance(payload.get("errors"), list):
        raise ValueError("manifest.errors must be a list")

    selection = payload.get("selection")
    if not isinstance(selection, Mapping) or not _REQUIRED_SELECTION_KEYS.issubset(selection):
        raise ValueError(f"manifest.selection missing required keys: {_REQUIRED_SELECTION_KEYS}")
    for key in ("photos", "admitted", "slides", "days_covered", "days_total", "undated"):
        val = selection[key]
        if not _is_non_bool_int(val) or int(val) < 0:
            raise ValueError(f"manifest.selection.{key} must be a non-negative integer")
    if "semantic_filters" in selection:
        sf = selection["semantic_filters"]
        if not isinstance(sf, str) or sf not in _VALID_SEMANTIC_FILTERS:
            raise ValueError(f"manifest.selection.semantic_filters invalid: {sf!r}")
    rejected = selection["rejected"]
    if not isinstance(rejected, Mapping):
        raise ValueError("manifest.selection.rejected must be a mapping")
    for key in _BASE_REJECTED_KEYS:
        if key not in rejected or not _is_non_bool_int(rejected[key]) or int(rejected[key]) < 0:
            raise ValueError(f"manifest.selection.rejected.{key} must be a non-negative integer")

    for expected_idx, item in enumerate(items):
        if not isinstance(item, Mapping):
            raise ValueError(f"manifest.items[{expected_idx}] must be an object")
        name = item.get("name")
        if not isinstance(name, str) or not name.endswith(".jpg"):
            raise ValueError(f"manifest.items[{expected_idx}].name must end with .jpg: {name!r}")
        kind = item.get("kind")
        if kind not in _VALID_KINDS:
            raise ValueError(f"manifest.items[{expected_idx}].kind invalid: {kind!r}")
        item_date = item.get("date")
        if item_date is not None and (not isinstance(item_date, str) or not item_date):
            raise ValueError(f"manifest.items[{expected_idx}].date invalid: {item_date!r}")
        day_ord = item.get("day_order")
        if not _is_non_bool_int(day_ord) or day_ord != expected_idx:
            raise ValueError(
                f"manifest.items[{expected_idx}].day_order must equal "
                f"{expected_idx}, got {day_ord!r}"
            )
        sources = item.get("sources")
        expected_len = 2 if kind == "pair" else 1
        if (
            not isinstance(sources, list)
            or len(sources) != expected_len
            or not all(isinstance(src, str) and src for src in sources)
        ):
            raise ValueError(f"manifest.items[{expected_idx}].sources invalid: {sources!r}")


def diff_manifests(
    existing: Mapping[str, Any] | None,
    planned: Mapping[str, Any],
) -> ManifestDiff:
    """Compute added, removed, unchanged slides and order delta between two manifests."""
    old_items = (
        [
            str(item["name"])
            for item in existing.get("items", [])
            if isinstance(item, Mapping) and "name" in item
        ]
        if existing is not None
        else []
    )
    new_items = [
        str(item["name"])
        for item in planned.get("items", [])
        if isinstance(item, Mapping) and "name" in item
    ]
    old_set = set(old_items)
    new_set = set(new_items)
    return ManifestDiff(
        added=tuple(sorted(new_set - old_set)),
        removed=tuple(sorted(old_set - new_set)),
        unchanged=tuple(sorted(old_set & new_set)),
        order_changed=old_items != new_items,
    )


def _prune_local_dest(
    dest_dir: Path,
    keep_names: set[str],
    *,
    now: float | None = None,
    dry_run: bool = False,
) -> list[str]:
    """Prune stale ``.jpg`` slides and stale ``>1h`` ``.tmp`` files while preserving dotfiles."""
    if not dest_dir.is_dir():
        return []
    removed: list[str] = []
    stamp = time.time() if now is None else now
    for child in sorted(dest_dir.iterdir(), key=lambda p: p.name):
        if not child.is_file() or child.is_symlink():
            continue
        if child.name in keep_names or child.name.startswith("."):
            continue
        suffix = child.suffix.lower()
        if (
            suffix == ".jpg"
            or suffix == ".tmp"
            and (stamp - child.stat().st_mtime) > STALE_TMP_SECONDS
        ):
            if not dry_run:
                child.unlink()
            removed.append(child.name)
    return removed


def _slide_semantic_fields(
    names: Sequence[str],
    entries: Mapping[str, CatalogEntry],
) -> dict[str, list[str]]:
    categories: list[str] = []
    tags: list[str] = []
    seen_cats: set[str] = set()
    seen_tags: set[str] = set()
    for rel_path in names:
        entry = entries.get(rel_path)
        if entry is None:
            continue
        for cat in entry.categories:
            if cat not in seen_cats:
                seen_cats.add(cat)
                categories.append(cat)
        for tag in entry.tags:
            if tag not in seen_tags:
                seen_tags.add(tag)
                tags.append(tag)
    extras: dict[str, list[str]] = {}
    if categories:
        extras["categories"] = categories
    if tags:
        extras["tags"] = tags
    return extras


def _valid_entry_coords(entry: CatalogEntry) -> tuple[float, float] | None:
    lat = entry.latitude
    lon = entry.longitude
    if lat is None or lon is None:
        return None
    if not (math.isfinite(lat) and math.isfinite(lon)):
        return None
    if not (-90.0 <= lat <= 90.0 and -180.0 <= lon <= 180.0):
        return None
    return (lat, lon)


def _slide_location(
    names: Sequence[str],
    entries: Mapping[str, CatalogEntry],
    *,
    near_radius_km: float = DEFAULT_LOCATION_CLUSTER_RADIUS_KM,
) -> str | None:
    seen_labels: list[str] = []
    seen_keys: set[str] = set()
    seen_coords: list[tuple[float, float] | None] = []
    for rel_path in names:
        entry = entries.get(rel_path)
        if entry is None or not entry.location:
            continue
        cleaned = entry.location.strip()
        if not cleaned:
            continue
        folded = cleaned.casefold()
        if folded in seen_keys:
            continue
        seen_keys.add(folded)
        seen_labels.append(cleaned)
        seen_coords.append(_valid_entry_coords(entry))
    if not seen_labels:
        return None
    if len(seen_labels) == 1:
        return seen_labels[0]
    if near_radius_km > 0.0 and all(coords is not None for coords in seen_coords):
        resolved_coords = [coords for coords in seen_coords if coords is not None]
        if all(
            haversine_km(lat1, lon1, lat2, lon2) <= near_radius_km
            for idx, (lat1, lon1) in enumerate(resolved_coords)
            for lat2, lon2 in resolved_coords[idx + 1 :]
        ):
            return seen_labels[0]
    return " \u00b7 ".join(seen_labels)


def _slide_secondary_date(
    names: Sequence[str],
    entries: Mapping[str, CatalogEntry],
    primary: datetime | None,
) -> datetime | None:
    if primary is None or len(names) < 2:
        return None
    dates = [
        entry.captured_at
        for rel_path in names
        if (entry := entries.get(rel_path)) is not None and entry.captured_at is not None
    ]
    if len(dates) < 2:
        return None
    latest = max(dates)
    if latest.year != primary.year:
        return latest
    earliest = min(dates)
    if earliest.year != primary.year:
        return earliest
    return None


def publish_local(
    *,
    output_dir: Path,
    cache: PhotoCache,
    entries: Mapping[str, CatalogEntry],
    candidates: Sequence[CuratorCandidate],
    selection: Selection,
    order: Sequence[str],
    origin: str,
    skipped_heic: int = 0,
    skipped_collections: Sequence[SkippedCollection] = (),
    prior_errors: Sequence[Mapping[str, Any]] = (),
    display_config: DisplayConfig = DEFAULT_DISPLAY_CONFIG,
    include_semantic_fields: bool = True,
    semantic_filters: Literal["on", "off"] = "off",
    dry_run: bool = False,
    min_slides: int = 1,
    allow_empty_deck: bool = False,
    generated_at: datetime | None = None,
    now: float | None = None,
) -> PublishResult:
    """Render slides incrementally and atomically publish ``manifest.json`` to ``output_dir``."""
    existing_manifest = _load_json_dict(output_dir / MANIFEST_NAME)
    previous_count = _extract_manifest_count(existing_manifest)
    prev_render_manifest = _load_render_manifest(output_dir / RENDER_MANIFEST_NAME)

    pre_guard = evaluate_deck_guard(
        len(order),
        min_slides=min_slides,
        allow_empty_deck=allow_empty_deck,
        previous_count=previous_count,
    )
    if not dry_run and not pre_guard.allowed:
        raise PublishError(pre_guard.reason or "Refusing to publish empty or shrunken deck")

    if not dry_run:
        output_dir.mkdir(parents=True, exist_ok=True)

    slides_by_key = {slide.key: slide for slide in selection.slides}
    items: list[dict[str, Any]] = []
    new_render_manifest: dict[str, str] = {}
    keep_slides: set[str] = set()
    render_errors: list[dict[str, Any]] = []
    actions: list[str] = []
    rendered_count = 0
    reused_count = 0

    for slide_key in order:
        slide = slides_by_key[slide_key]
        cache_names = [entries[name].local_cache_name or cache_name(name) for name in slide.names]
        etags = [entries[name].etag or "" for name in slide.names]
        caption_date_iso = (
            slide.captured_at.date().isoformat() if slide.captured_at is not None else None
        )
        secondary_dt = _slide_secondary_date(slide.names, entries, slide.captured_at)
        secondary_date_iso = secondary_dt.date().isoformat() if secondary_dt is not None else None
        slide_loc = _slide_location(slide.names, entries)
        dest_name = slide_name(slide.kind, cache_names)
        dest_path = output_dir / dest_name
        rkey = render_key(
            slide.kind,
            slide.names,
            etags,
            caption_date_iso,
            caption_location=slide_loc,
            caption_date_secondary_iso=secondary_date_iso,
            format_version=display_config.format_version,
        )

        needs_render = prev_render_manifest.get(dest_name) != rkey or not dest_path.is_file()
        if needs_render:
            if dry_run:
                verb = "update" if dest_path.is_file() else "add"
                actions.append(f"{verb} {dest_name}")
                rendered_count += 1
            else:
                src_paths = [cache.cache_dir / cname for cname in cache_names]
                opened: list[Image.Image] = []
                try:
                    for src_path in src_paths:
                        opened.append(Image.open(src_path))
                    rendered_img = render_slide(
                        slide.kind,
                        opened,
                        slide.captured_at,
                        slide.names[0],
                        location=slide_loc,
                        captured_at_secondary=secondary_dt,
                        config=display_config,
                    )
                    try:
                        save_jpeg(rendered_img, dest_path, config=display_config)
                    finally:
                        rendered_img.close()
                    rendered_count += 1
                except Exception as exc:
                    render_errors.append({"rel_path": slide.names[0], "error": f"render: {exc}"})
                    continue
                finally:
                    for img in opened:
                        img.close()
        else:
            reused_count += 1

        new_render_manifest[dest_name] = rkey
        keep_slides.add(dest_name)
        item_entry: dict[str, Any] = {
            "name": dest_name,
            "kind": slide.kind,
            "date": caption_date_iso,
            "day_order": len(items),
            "sources": list(slide.names),
        }
        if slide_loc:
            item_entry["location"] = slide_loc
        if include_semantic_fields:
            item_entry.update(_slide_semantic_fields(slide.names, entries))
        items.append(item_entry)

    photo_errors = [dict(e) for e in prior_errors] + render_errors
    skipped_col_tuple = tuple(skipped_collections)
    collection_errors = [
        {
            "collection": sc.collection,
            "status": sc.status,
            "error": f"PROPFIND returned HTTP {sc.status}",
        }
        for sc in skipped_col_tuple
    ]
    all_errors = photo_errors + collection_errors

    final_guard = evaluate_deck_guard(
        len(items),
        min_slides=min_slides,
        allow_empty_deck=allow_empty_deck,
        previous_count=previous_count,
    )
    if not dry_run:
        check_error_rate_guard(len(photo_errors), len(candidates))
        if not final_guard.allowed:
            raise PublishError(final_guard.reason or "Refusing to publish empty or shrunken deck")

    payload = build_manifest_payload(
        origin=origin,
        skipped_heic=skipped_heic,
        errors=all_errors,
        candidates=candidates,
        selection=selection,
        items=items,
        semantic_filters=semantic_filters,
        generated_at=generated_at,
    )
    validate_schema2_manifest(payload)
    manifest_diff = diff_manifests(existing_manifest, payload) if existing_manifest else None

    if dry_run:
        pruned = _prune_local_dest(
            output_dir,
            keep_slides | {MANIFEST_NAME},
            now=now,
            dry_run=True,
        )
        for stale in pruned:
            actions.append(f"prune {stale}")
        if not final_guard.allowed and final_guard.reason:
            actions.append(f"refuse: {final_guard.reason}")
        return PublishResult(
            manifest=payload,
            rendered_count=rendered_count,
            reused_count=reused_count,
            pruned=tuple(pruned),
            errors=tuple(all_errors),
            dry_run=True,
            actions=tuple(actions),
            diff=manifest_diff,
            guard=final_guard,
            skipped_collections=skipped_col_tuple,
        )

    # Atomic manifest swap happens AFTER all slides are written and BEFORE pruning stale slides.
    _atomic_write_json(output_dir / MANIFEST_NAME, payload)
    _atomic_write_json(output_dir / RENDER_MANIFEST_NAME, new_render_manifest)
    pruned = _prune_local_dest(
        output_dir,
        keep_slides | {MANIFEST_NAME},
        now=now,
        dry_run=False,
    )
    return PublishResult(
        manifest=payload,
        rendered_count=rendered_count,
        reused_count=reused_count,
        pruned=tuple(pruned),
        errors=tuple(all_errors),
        dry_run=False,
        actions=tuple(actions),
        diff=manifest_diff,
        guard=final_guard,
        skipped_collections=skipped_col_tuple,
    )


def _run_checked(runner: CommandRunner, cmd: Sequence[str], *, step: str) -> CommandResult:
    res = runner(cmd)
    if res.returncode != 0:
        detail = res.stderr.strip() or res.stdout.strip() or f"exit code {res.returncode}"
        raise PublishError(f"Remote publish step '{step}' failed: {detail}")
    return res


def publish_remote(
    *,
    staging_dir: Path,
    target: RemoteTarget,
    cache: PhotoCache,
    entries: Mapping[str, CatalogEntry],
    candidates: Sequence[CuratorCandidate],
    selection: Selection,
    order: Sequence[str],
    origin: str,
    skipped_heic: int = 0,
    skipped_collections: Sequence[SkippedCollection] = (),
    prior_errors: Sequence[Mapping[str, Any]] = (),
    display_config: DisplayConfig = DEFAULT_DISPLAY_CONFIG,
    include_semantic_fields: bool = True,
    semantic_filters: Literal["on", "off"] = "off",
    dry_run: bool = False,
    min_slides: int = 1,
    allow_empty_deck: bool = False,
    generated_at: datetime | None = None,
    runner: CommandRunner = _default_command_runner,
) -> PublishResult:
    """Stage slides locally, push JPEGs -> atomic manifest swap -> prune stale JPEGs over SSH."""
    staged = publish_local(
        output_dir=staging_dir,
        cache=cache,
        entries=entries,
        candidates=candidates,
        selection=selection,
        order=order,
        origin=origin,
        skipped_heic=skipped_heic,
        skipped_collections=skipped_collections,
        prior_errors=prior_errors,
        display_config=display_config,
        include_semantic_fields=include_semantic_fields,
        semantic_filters=semantic_filters,
        dry_run=dry_run,
        min_slides=min_slides,
        allow_empty_deck=allow_empty_deck,
        generated_at=generated_at,
    )
    if dry_run:
        return staged

    remote_dest = target.ssh_destination
    remote_dir_clean = target.remote_dir.rstrip("/")
    remote_dir_sh = _shell_remote_path(remote_dir_clean)
    remote_tmp_manifest = _shell_remote_path(remote_dir_clean, f"{MANIFEST_NAME}.tmp")
    remote_manifest = _shell_remote_path(remote_dir_clean, MANIFEST_NAME)
    rsync_ssh = target.rsync_ssh_command()

    # 1. Ensure remote target directory exists.
    _run_checked(
        runner,
        [*target.ssh_base_args(), remote_dest, f"mkdir -p {remote_dir_sh}"],
        step="mkdir",
    )

    # 2. Upload new/changed JPEG slides first (without --delete so live slides stay intact).
    _run_checked(
        runner,
        [
            "rsync",
            "-az",
            "-e",
            rsync_ssh,
            "--include=*.jpg",
            "--exclude=*",
            f"{staging_dir}/",
            f"{remote_dest}:{remote_dir_clean}/",
        ],
        step="upload_slides",
    )

    # 3. Upload manifest.json to a temp file and atomically swap it into place.
    _run_checked(
        runner,
        [
            "rsync",
            "-az",
            "-e",
            rsync_ssh,
            str(staging_dir / MANIFEST_NAME),
            f"{remote_dest}:{remote_dir_clean}/{MANIFEST_NAME}.tmp",
        ],
        step="upload_manifest_tmp",
    )
    _run_checked(
        runner,
        [
            *target.ssh_base_args(),
            remote_dest,
            f"mv -f {remote_tmp_manifest} {remote_manifest}",
        ],
        step="swap_manifest",
    )

    # 4. Prune stale remote .jpg slides AFTER manifest.json is live (dotfiles untouched).
    _run_checked(
        runner,
        [
            "rsync",
            "-az",
            "--delete",
            "-e",
            rsync_ssh,
            "--include=*.jpg",
            "--exclude=*",
            f"{staging_dir}/",
            f"{remote_dest}:{remote_dir_clean}/",
        ],
        step="prune_remote_slides",
    )

    return staged


def verify_published_manifest(
    url: str,
    *,
    client: httpx.Client | None = None,
    timeout: float = 10.0,
) -> dict[str, Any]:
    """Verify ``http://<pi-host>:8788/photos/manifest.json`` returns HTTP 200 with valid items."""
    owns_client = client is None
    http = client if client is not None else httpx.Client(timeout=timeout)
    try:
        try:
            resp = http.get(url)
        except httpx.HTTPError as exc:
            raise PublishError(f"Failed to fetch published manifest {url}: {exc}") from exc
        if resp.status_code != 200:
            raise PublishError(f"Published manifest {url} returned HTTP {resp.status_code}")
        try:
            payload = resp.json()
        except ValueError as exc:
            raise PublishError(f"Published manifest {url} is not valid JSON: {exc}") from exc
        if not isinstance(payload, dict):
            raise PublishError(f"Published manifest {url} must be a JSON object")
        try:
            validate_schema2_manifest(payload)
        except ValueError as exc:
            raise PublishError(f"Published manifest {url} failed schema-2 check: {exc}") from exc
        if payload["count"] <= 0 or not payload["items"]:
            raise PublishError(f"Published manifest {url} must contain non-empty items")
        return payload
    finally:
        if owns_client:
            http.close()


NEXTCLOUD_FAVORITE_NOTE = "nextcloud:favorite"


def _sync_source_favorite(
    catalog: PhotoCatalog,
    entry: CatalogEntry,
    *,
    favorite: bool,
    dry_run: bool,
) -> CatalogEntry:
    """Propagate source-level star metadata without clobbering explicit CLI overrides."""
    if favorite:
        if entry.user_override is not None:
            return entry
        if dry_run:
            return replace(entry, user_override="favorite", override_note=NEXTCLOUD_FAVORITE_NOTE)
        return catalog.set_user_override(
            entry.rel_path,
            "favorite",
            note=NEXTCLOUD_FAVORITE_NOTE,
        )
    if entry.user_override == "favorite" and entry.override_note == NEXTCLOUD_FAVORITE_NOTE:
        if dry_run:
            return replace(entry, user_override=None, override_note=None)
        return catalog.set_user_override(entry.rel_path, None, note=None)
    return entry


def sync_and_publish(
    *,
    source: PhotoSource,
    catalog: PhotoCatalog,
    output_dir: Path,
    origin: str,
    classifier: Classifier | None = None,
    location_resolver: LocationResolver | None = None,
    categories: Sequence[str] = (),
    tags: Sequence[str] = (),
    exclusions: Sequence[str] = (),
    today: date | None = None,
    curation_config: CurationConfig | None = None,
    display_config: DisplayConfig = DEFAULT_DISPLAY_CONFIG,
    remote_target: RemoteTarget | None = None,
    dry_run: bool = False,
    min_slides: int = 1,
    allow_empty_deck: bool = False,
    verify_url: str | None = None,
    runner: CommandRunner = _default_command_runner,
    http_client: httpx.Client | None = None,
) -> PublishResult:
    """Run incremental source sync -> catalog -> curate -> render -> publish end-to-end."""
    effective_curation = curation_config or CurationConfig()
    effective_today = date.today() if today is None else today
    active_resolver = (
        location_resolver if location_resolver is not None else default_location_resolver()
    )
    lock_dir = catalog.db_path.parent

    with acquire_sync_lock(lock_dir) as lock:
        if lock is None:
            raise SyncLockError(f"Another sync/publish run already holds {lock_dir / '.sync.lock'}")

        prev_entries = catalog.list_entries()
        listing = source.list_photos()
        if not allow_empty_deck:
            check_shrinkage_guard(len(prev_entries), len(listing.photos))

        sync_errors: list[dict[str, Any]] = []
        active_rel_paths: set[str] = set()
        entries_by_rel: dict[str, CatalogEntry] = {}

        for src_photo in listing.photos:
            active_rel_paths.add(src_photo.rel_path)
            s1_ok = catalog.is_stage1_reusable(src_photo.rel_path, src_photo.fingerprint)
            s2_ok = (
                True
                if classifier is None
                else catalog.is_stage2_reusable(
                    src_photo.rel_path,
                    src_photo.fingerprint,
                    model_version=classifier.model_version,
                )
            )
            if s1_ok and s2_ok:
                existing = catalog.get(src_photo.rel_path)
                if existing is not None:
                    entries_by_rel[src_photo.rel_path] = _sync_source_favorite(
                        catalog,
                        existing,
                        favorite=src_photo.favorite,
                        dry_run=dry_run,
                    )
                    continue

            if dry_run:
                existing = catalog.get(src_photo.rel_path)
                if existing is not None:
                    entries_by_rel[src_photo.rel_path] = _sync_source_favorite(
                        catalog,
                        existing,
                        favorite=src_photo.favorite,
                        dry_run=True,
                    )
                continue

            try:
                raw_bytes = source.fetch_bytes(src_photo)
                local_path = (
                    src_photo.local_path
                    if src_photo.local_path is not None
                    else catalog.cache.path_for(src_photo.rel_path)
                )
                photo_obj = Photo(
                    path=local_path,
                    rel_path=src_photo.rel_path,
                    fingerprint=src_photo.fingerprint,
                )
                cached_path = catalog.ensure_cached(
                    photo_obj,
                    source_bytes=raw_bytes,
                    force=not s1_ok,
                )
                cached_photo = replace(photo_obj, path=cached_path)
                exif_meta, image, err = extract_exif_and_image(
                    src_photo.local_path if src_photo.local_path is not None else raw_bytes,
                    name_hint=src_photo.rel_path,
                )
                if image is None:
                    analysis = PhotoAnalysis(photo=cached_photo, exif=exif_meta, error=err)
                    catalog.checkpoint_analysis(analysis)
                    sync_errors.append({"rel_path": src_photo.rel_path, "error": err or "decode"})
                    continue
                try:
                    quality = analyze_quality(
                        image,
                        rel_path=src_photo.rel_path,
                        config=effective_curation.admission,
                    )
                    photo_dhash = dhash(image)
                finally:
                    image.close()

                resolved_location = (
                    active_resolver.resolve(exif_meta.latitude, exif_meta.longitude)
                    if exif_meta.latitude is not None and exif_meta.longitude is not None
                    else None
                )
                classification = (
                    classifier.classify(
                        cached_photo,
                        categories=categories,
                        tags=tags,
                        exclusions=exclusions,
                    )
                    if classifier is not None and quality.admission_reject is None
                    else None
                )
                analysis = PhotoAnalysis(
                    photo=cached_photo,
                    exif=exif_meta,
                    quality=quality,
                    dhash=photo_dhash,
                    classification=classification,
                )
                checkpointed = catalog.checkpoint_analysis(
                    analysis,
                    local_cache_name=cached_path.name,
                    location=resolved_location,
                )
                entries_by_rel[src_photo.rel_path] = _sync_source_favorite(
                    catalog,
                    checkpointed,
                    favorite=src_photo.favorite,
                    dry_run=False,
                )
            except Exception as exc:
                sync_errors.append(
                    {"rel_path": src_photo.rel_path, "error": str(exc) or type(exc).__name__}
                )

        if not dry_run:
            check_error_rate_guard(len(sync_errors), len(listing.photos))

        candidates = [
            cand
            for entry in entries_by_rel.values()
            if (cand := CuratorCandidate.from_catalog_entry(entry)) is not None
        ]
        selection = select_slides(candidates, today=effective_today, config=effective_curation)
        order = day_order(
            selection,
            seed=effective_today,
            buckets_count=effective_curation.day_order_buckets,
            location_run_max_len=effective_curation.location_run_max_len,
        )

        semantic_filters: Literal["on", "off"] = "on" if classifier is not None else "off"
        if remote_target is not None:
            result = publish_remote(
                staging_dir=output_dir,
                target=remote_target,
                cache=catalog.cache,
                entries=entries_by_rel,
                candidates=candidates,
                selection=selection,
                order=order,
                origin=origin,
                skipped_heic=listing.skipped_heic,
                skipped_collections=listing.skipped_collections,
                prior_errors=sync_errors,
                display_config=display_config,
                semantic_filters=semantic_filters,
                dry_run=dry_run,
                min_slides=min_slides,
                allow_empty_deck=allow_empty_deck,
                runner=runner,
            )
        else:
            result = publish_local(
                output_dir=output_dir,
                cache=catalog.cache,
                entries=entries_by_rel,
                candidates=candidates,
                selection=selection,
                order=order,
                origin=origin,
                skipped_heic=listing.skipped_heic,
                skipped_collections=listing.skipped_collections,
                prior_errors=sync_errors,
                display_config=display_config,
                semantic_filters=semantic_filters,
                dry_run=dry_run,
                min_slides=min_slides,
                allow_empty_deck=allow_empty_deck,
            )

        if not dry_run:
            catalog.prune_missing(active_rel_paths)
            shown_at = datetime.now(UTC)
            for item in result.manifest["items"]:
                for rel_path in item["sources"]:
                    if rel_path in entries_by_rel:
                        catalog.record_display(rel_path, shown_at=shown_at)
            if verify_url:
                verify_published_manifest(verify_url, client=http_client)

        return result
