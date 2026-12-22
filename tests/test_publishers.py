"""Unit tests for kitchen-display schema-2 publisher (local, SSH/rsync, dry-run, verification)."""

from __future__ import annotations

import ast
import json
import os
import time
from collections.abc import Sequence
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

import httpx
import pytest
from PIL import Image

from photo_app.catalog import PhotoCatalog, cache_name
from photo_app.curator import CurationConfig, CuratorCandidate, day_order, select_slides
from photo_app.models import (
    ClassificationResult,
    ExifMetadata,
    Photo,
    PhotoAnalysis,
    PhotoFingerprint,
    QualityReport,
)
from photo_app.publishers import (
    DEFAULT_MIN_SLIDES,
    MANIFEST_NAME,
    RENDER_MANIFEST_NAME,
    SCHEMA_VERSION,
    CommandResult,
    DeckGuardDecision,
    ManifestDiff,
    PublishError,
    PublishResult,
    RemoteTarget,
    build_manifest_payload,
    diff_manifests,
    evaluate_deck_guard,
    publish_local,
    publish_remote,
    sync_and_publish,
    validate_schema2_manifest,
    verify_published_manifest,
)
from photo_app.renderer import DisplayConfig
from photo_app.sources import LocalFolderSource


def _save_jpeg(
    path: Path, size: tuple[int, int] = (1920, 1200), color: tuple[int, int, int] = (60, 120, 180)
) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    img = Image.new("RGB", size, color)
    try:
        img.save(path, format="JPEG", quality=92)
    finally:
        img.close()
    return path


def _populate_catalog_and_cache(tmp_path: Path) -> tuple[PhotoCatalog, list[CuratorCandidate]]:
    db_path = tmp_path / "data" / "catalog.db"
    cache_dir = tmp_path / "data" / "cache"
    lib_dir = tmp_path / "lib"

    p1 = _save_jpeg(lib_dir / "2026" / "Cornwall" / "garden.jpg", (1920, 1200), (40, 140, 80))
    p2 = _save_jpeg(lib_dir / "2025" / "Trip" / "left.jpg", (1200, 1600), (180, 60, 40))
    p3 = _save_jpeg(lib_dir / "2025" / "Trip" / "right.jpg", (1200, 1600), (40, 60, 180))

    specs = [
        (
            p1,
            "2026/Cornwall/garden.jpg",
            '"e1"',
            1920,
            1200,
            datetime(2026, 6, 18, 12, 0),
            0x0001,
            ("travel",),
        ),
        (
            p2,
            "2025/Trip/left.jpg",
            '"e2"',
            1200,
            1600,
            datetime(2025, 5, 12, 10, 0),
            0x0F0F,
            ("family",),
        ),
        (
            p3,
            "2025/Trip/right.jpg",
            '"e3"',
            1200,
            1600,
            datetime(2025, 5, 12, 11, 0),
            0xF0F0,
            ("family",),
        ),
    ]

    catalog = PhotoCatalog(db_path, cache_dir=cache_dir)
    candidates: list[CuratorCandidate] = []
    for path, rel, etag, w, h, dt, dh, cats in specs:
        photo = Photo(
            path=path,
            rel_path=rel,
            fingerprint=PhotoFingerprint(
                size=path.stat().st_size, mtime=path.stat().st_mtime, etag=etag
            ),
        )
        catalog.ensure_cached(photo)
        entry = catalog.checkpoint_analysis(
            PhotoAnalysis(
                photo=photo,
                exif=ExifMetadata(captured_at=dt, width=w, height=h),
                quality=QualityReport(width=w, height=h, luma=128.0, sharpness=350.0),
                dhash=dh,
                classification=ClassificationResult(
                    categories=cats,
                    tags=("outdoor",),
                    scores={cats[0]: 0.9},
                    model_version="clip-v1",
                ),
            )
        )
        cand = CuratorCandidate.from_catalog_entry(entry)
        assert cand is not None
        candidates.append(cand)
    return catalog, candidates


def test_build_and_validate_schema2_manifest_matches_kitchen_display_contract(
    tmp_path: Path,
) -> None:
    catalog, candidates = _populate_catalog_and_cache(tmp_path)
    try:
        selection = select_slides(candidates, today=date(2026, 6, 20))
        order = day_order(selection, seed=date(2026, 6, 20))
        entries = {e.rel_path: e for e in catalog.list_entries()}
        slides_by_key = {s.key: s for s in selection.slides}

        items: list[dict[str, Any]] = []
        for idx, key in enumerate(order):
            slide = slides_by_key[key]
            cnames = [entries[n].local_cache_name or cache_name(n) for n in slide.names]
            name = (
                cnames[0]
                if slide.kind != "pair"
                else f"pair-{min(cnames)[:10]}-{max(cnames)[:10]}.jpg"
            )
            items.append(
                {
                    "name": name,
                    "kind": slide.kind,
                    "date": slide.captured_at.date().isoformat() if slide.captured_at else None,
                    "day_order": idx,
                    "sources": list(slide.names),
                    "categories": ["family"],
                }
            )

        payload = build_manifest_payload(
            origin="cloud.example.test",
            skipped_heic=0,
            errors=[],
            candidates=candidates,
            selection=selection,
            items=items,
            generated_at=datetime(2026, 6, 20, 10, 0, 0, tzinfo=UTC),
        )
        assert payload["schema"] == SCHEMA_VERSION == 2
        assert payload["count"] == len(items) == 2
        assert payload["generated_at"] == "2026-06-20T10:00:00Z"
        assert payload["origin"] == "cloud.example.test"
        assert set(payload["selection"].keys()) == {
            "photos",
            "admitted",
            "rejected",
            "slides",
            "days_covered",
            "days_total",
            "undated",
            "semantic_filters",
        }
        assert payload["selection"]["semantic_filters"] == "off"
        # Contract validator accepts valid payload (including optional additive item fields)
        validate_schema2_manifest(payload)

        # Mutating schema or count fails contract validation
        bad = dict(payload, count=999)
        with pytest.raises(ValueError, match="count"):
            validate_schema2_manifest(bad)
    finally:
        catalog.close()


def test_local_publish_atomic_ordering_incremental_reuse_and_safe_pruning(tmp_path: Path) -> None:
    catalog, candidates = _populate_catalog_and_cache(tmp_path)
    try:
        selection = select_slides(candidates, today=date(2026, 6, 20))
        order = day_order(selection, seed=date(2026, 6, 20))
        entries = {e.rel_path: e for e in catalog.list_entries()}

        output_dir = tmp_path / "photos"
        output_dir.mkdir(parents=True)

        # Pre-seed stale slide, stale >1h .tmp, fresh .tmp, dotfile, and non-slide note
        stale_slide = output_dir / "old_slide.jpg"
        stale_slide.write_bytes(b"\xff\xd8old\xff\xd9")
        stale_tmp = output_dir / "stale_upload.tmp"
        stale_tmp.write_bytes(b"old-tmp")
        old_time = time.time() - 7200
        os.utime(stale_tmp, (old_time, old_time))
        fresh_tmp = output_dir / "inflight.tmp"
        fresh_tmp.write_bytes(b"fresh-tmp")
        dotfile = output_dir / ".keep-me"
        dotfile.write_text("dot", encoding="utf-8")
        note = output_dir / "README.txt"
        note.write_text("keep", encoding="utf-8")

        # Existing manifest for shadow-mode dry-run diff test
        (output_dir / MANIFEST_NAME).write_text(
            json.dumps(
                {
                    "schema": 2,
                    "count": 1,
                    "generated_at": "2026-06-19T10:00:00Z",
                    "origin": "cloud.example.test",
                    "skipped_heic": 0,
                    "errors": [],
                    "selection": {
                        "photos": 1,
                        "admitted": 1,
                        "rejected": {
                            "too_small": 0,
                            "aspect": 0,
                            "screenshot": 0,
                            "duplicate": 0,
                            "day_ceiling": 0,
                            "month_share": 0,
                            "cap": 0,
                        },
                        "slides": 1,
                        "days_covered": 1,
                        "days_total": 1,
                        "undated": 0,
                    },
                    "items": [
                        {
                            "name": "old_slide.jpg",
                            "kind": "single",
                            "date": "2026-06-19",
                            "day_order": 0,
                            "sources": ["old.jpg"],
                        }
                    ],
                }
            ),
            encoding="utf-8",
        )

        cfg = DisplayConfig(caption_font_path="/nonexistent/DejaVuSans.ttf")

        # 1. Dry-run performs ZERO mutations and returns diff against existing manifest
        dry_res = publish_local(
            output_dir=output_dir,
            cache=catalog.cache,
            entries=entries,
            candidates=candidates,
            selection=selection,
            order=order,
            origin="cloud.example.test",
            display_config=cfg,
            dry_run=True,
        )
        assert isinstance(dry_res, PublishResult)
        assert dry_res.dry_run is True
        assert dry_res.rendered_count == 2
        assert stale_slide.exists()
        assert stale_tmp.exists()
        assert dry_res.diff is not None
        assert dry_res.diff.removed == ("old_slide.jpg",)
        assert len(dry_res.diff.added) == 2

        # 2. Real local publish renders slides, writes atomic manifest, prunes stale files only
        res = publish_local(
            output_dir=output_dir,
            cache=catalog.cache,
            entries=entries,
            candidates=candidates,
            selection=selection,
            order=order,
            origin="cloud.example.test",
            display_config=cfg,
            dry_run=False,
        )
        assert res.dry_run is False
        assert res.rendered_count == 2
        assert res.reused_count == 0
        assert "old_slide.jpg" in res.pruned
        assert not stale_slide.exists()
        assert not stale_tmp.exists()
        assert fresh_tmp.exists()
        assert dotfile.exists()
        assert note.exists()
        assert (output_dir / MANIFEST_NAME).is_file()
        assert (output_dir / RENDER_MANIFEST_NAME).is_file()

        manifest = json.loads((output_dir / MANIFEST_NAME).read_text(encoding="utf-8"))
        validate_schema2_manifest(manifest)
        for item in manifest["items"]:
            assert (output_dir / item["name"]).is_file()

        # 3. Second publish with unchanged slides reuses cached renders (rendered_count == 0)
        res2 = publish_local(
            output_dir=output_dir,
            cache=catalog.cache,
            entries=entries,
            candidates=candidates,
            selection=selection,
            order=order,
            origin="cloud.example.test",
            display_config=cfg,
            dry_run=False,
        )
        assert res2.rendered_count == 0
        assert res2.reused_count == 2
    finally:
        catalog.close()


def test_remote_ssh_rsync_publish_executes_slides_then_atomic_manifest_then_prune(
    tmp_path: Path,
) -> None:
    catalog, candidates = _populate_catalog_and_cache(tmp_path)
    try:
        selection = select_slides(candidates, today=date(2026, 6, 20))
        order = day_order(selection, seed=date(2026, 6, 20))
        entries = {e.rel_path: e for e in catalog.list_entries()}
        staging_dir = tmp_path / "staging"
        target = RemoteTarget(
            host="192.168.178.56",
            user="hermes",
            remote_dir="~/.local/share/kitchen-display/photos",
            identity_file=tmp_path / "id_ed25519",
        )
        cfg = DisplayConfig(caption_font_path="/nonexistent/DejaVuSans.ttf")

        commands: list[list[str]] = []

        def _fake_runner(cmd: Sequence[str]) -> CommandResult:
            commands.append(list(cmd))
            return CommandResult(returncode=0, stdout="", stderr="")

        # 1. Dry-run executes ZERO remote commands and writes ZERO staging files
        dry = publish_remote(
            staging_dir=staging_dir,
            target=target,
            cache=catalog.cache,
            entries=entries,
            candidates=candidates,
            selection=selection,
            order=order,
            origin="cloud.example.test",
            display_config=cfg,
            dry_run=True,
            runner=_fake_runner,
        )
        assert dry.dry_run is True
        assert commands == []
        assert not staging_dir.exists()

        # 2. Real remote push enforces strict ordering:
        #    [0] ssh mkdir -p
        #    [1] rsync slides (*.jpg) WITHOUT --delete
        #    [2] rsync manifest.json -> manifest.json.tmp
        #    [3] ssh atomic mv -f manifest.json.tmp manifest.json
        #    [4] rsync --delete stale *.jpg AFTER manifest swap
        res = publish_remote(
            staging_dir=staging_dir,
            target=target,
            cache=catalog.cache,
            entries=entries,
            candidates=candidates,
            selection=selection,
            order=order,
            origin="cloud.example.test",
            display_config=cfg,
            dry_run=False,
            runner=_fake_runner,
        )
        assert res.dry_run is False
        assert len(commands) == 5

        assert commands[0][0] == "ssh"
        assert "mkdir -p" in commands[0][-1]

        assert commands[1][0] == "rsync"
        assert "--delete" not in commands[1]
        assert any("*.jpg" in arg for arg in commands[1])

        assert commands[2][0] == "rsync"
        assert commands[2][-2].endswith("manifest.json")
        assert commands[2][-1].endswith("manifest.json.tmp")

        assert commands[3][0] == "ssh"
        assert "mv -f" in commands[3][-1]
        assert "manifest.json.tmp" in commands[3][-1]
        assert "manifest.json" in commands[3][-1]

        assert commands[4][0] == "rsync"
        assert "--delete" in commands[4]
        assert any("*.jpg" in arg for arg in commands[4])

        # Failing remote command raises PublishError
        def _failing_runner(cmd: Sequence[str]) -> CommandResult:
            return CommandResult(returncode=255, stdout="", stderr="Permission denied")

        with pytest.raises(PublishError, match="Permission denied"):
            publish_remote(
                staging_dir=staging_dir,
                target=target,
                cache=catalog.cache,
                entries=entries,
                candidates=candidates,
                selection=selection,
                order=order,
                origin="cloud.example.test",
                display_config=cfg,
                dry_run=False,
                runner=_failing_runner,
            )
    finally:
        catalog.close()


def test_verify_published_manifest_and_diff_manifests() -> None:
    valid_payload = {
        "schema": 2,
        "count": 1,
        "generated_at": "2026-06-20T10:00:00Z",
        "origin": "cloud.example.test",
        "skipped_heic": 0,
        "errors": [],
        "selection": {
            "photos": 1,
            "admitted": 1,
            "rejected": {
                "too_small": 0,
                "aspect": 0,
                "screenshot": 0,
                "duplicate": 0,
                "day_ceiling": 0,
                "month_share": 0,
                "cap": 0,
            },
            "slides": 1,
            "days_covered": 1,
            "days_total": 1,
            "undated": 0,
        },
        "items": [
            {
                "name": "0123456789-a.jpg",
                "kind": "single",
                "date": "2026-06-20",
                "day_order": 0,
                "sources": ["a.jpg"],
            }
        ],
    }

    def _handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/ok/manifest.json"):
            return httpx.Response(200, json=valid_payload)
        if request.url.path.endswith("/empty/manifest.json"):
            return httpx.Response(200, json={**valid_payload, "count": 0, "items": []})
        return httpx.Response(503)

    with httpx.Client(transport=httpx.MockTransport(_handler)) as client:
        verified = verify_published_manifest("http://pi.local:8788/ok/manifest.json", client=client)
        assert verified["count"] == 1

        with pytest.raises(PublishError, match="non-empty"):
            verify_published_manifest("http://pi.local:8788/empty/manifest.json", client=client)

        with pytest.raises(PublishError, match="HTTP 503"):
            verify_published_manifest("http://pi.local:8788/down/manifest.json", client=client)

    diff = diff_manifests(
        {"items": [{"name": "a.jpg"}, {"name": "b.jpg"}]},
        {"items": [{"name": "b.jpg"}, {"name": "c.jpg"}]},
    )
    assert isinstance(diff, ManifestDiff)
    assert diff.added == ("c.jpg",)
    assert diff.removed == ("a.jpg",)
    assert diff.unchanged == ("b.jpg",)


def test_sync_and_publish_end_to_end_updates_catalog_and_display_history(tmp_path: Path) -> None:
    lib_dir = tmp_path / "library"
    _save_jpeg(lib_dir / "2026" / "Trip" / "sunset.jpg", (1920, 1200), (200, 120, 40))
    db_path = tmp_path / "state" / "catalog.db"
    cache_dir = tmp_path / "state" / "cache"
    output_dir = tmp_path / "published"

    source = LocalFolderSource(lib_dir)
    with PhotoCatalog(db_path, cache_dir=cache_dir) as catalog:
        result = sync_and_publish(
            source=source,
            catalog=catalog,
            output_dir=output_dir,
            origin="local-library",
            today=date(2026, 6, 20),
            curation_config=CurationConfig(),
            display_config=DisplayConfig(caption_font_path="/nonexistent/DejaVuSans.ttf"),
        )
        assert result.manifest["count"] == 1
        assert (output_dir / MANIFEST_NAME).is_file()
        entry = catalog.get("2026/Trip/sunset.jpg")
        assert entry is not None
        assert entry.show_count == 1
        assert entry.last_shown_at is not None


def _seed_existing_deck(output_dir: Path, count: int = 1) -> tuple[Path, list[Path], str]:
    output_dir.mkdir(parents=True, exist_ok=True)
    slides: list[Path] = []
    items: list[dict[str, Any]] = []
    for idx in range(count):
        name = f"000000000{idx}-existing_{idx}.jpg"
        slide_path = output_dir / name
        slide_path.write_bytes(b"\xff\xd8existing\xff\xd9")
        slides.append(slide_path)
        items.append(
            {
                "name": name,
                "kind": "single",
                "date": "2026-06-19",
                "day_order": idx,
                "sources": [f"existing_{idx}.jpg"],
            }
        )
    manifest_text = (
        json.dumps(
            {
                "schema": 2,
                "count": count,
                "generated_at": "2026-06-19T10:00:00Z",
                "origin": "cloud.example.test",
                "skipped_heic": 0,
                "errors": [],
                "selection": {
                    "photos": count,
                    "admitted": count,
                    "rejected": {
                        "too_small": 0,
                        "aspect": 0,
                        "screenshot": 0,
                        "duplicate": 0,
                        "day_ceiling": 0,
                        "month_share": 0,
                        "cap": 0,
                    },
                    "slides": count,
                    "days_covered": 1,
                    "days_total": 1,
                    "undated": 0,
                },
                "items": items,
            },
            indent=2,
        )
        + "\n"
    )
    manifest_path = output_dir / MANIFEST_NAME
    manifest_path.write_text(manifest_text, encoding="utf-8")
    return manifest_path, slides, manifest_text


def test_empty_source_refuses_to_publish_or_prune_existing_local_and_remote_deck(
    tmp_path: Path,
) -> None:
    assert DEFAULT_MIN_SLIDES == 50
    empty_lib = tmp_path / "empty_lib"
    empty_lib.mkdir()
    output_dir = tmp_path / "published"
    manifest_path, slides, orig_manifest = _seed_existing_deck(output_dir, count=1)

    commands: list[list[str]] = []

    def _recording_runner(cmd: Sequence[str]) -> CommandResult:
        commands.append(list(cmd))
        return CommandResult(returncode=0)

    target = RemoteTarget(host="192.168.178.56", user="hermes")
    cfg = DisplayConfig(caption_font_path="/nonexistent/DejaVuSans.ttf")

    with PhotoCatalog(tmp_path / "state" / "catalog.db") as catalog:
        # 1. Local publish refuses empty deck and leaves existing slide + manifest untouched
        with pytest.raises(PublishError, match=r"0 slide"):
            sync_and_publish(
                source=LocalFolderSource(empty_lib),
                catalog=catalog,
                output_dir=output_dir,
                origin="empty-test",
                today=date(2026, 6, 20),
                display_config=cfg,
            )
        assert manifest_path.read_text(encoding="utf-8") == orig_manifest
        assert slides[0].is_file()

        # 2. Remote publish refuses BEFORE invoking any ssh/rsync command
        with pytest.raises(PublishError, match=r"0 slide"):
            sync_and_publish(
                source=LocalFolderSource(empty_lib),
                catalog=catalog,
                output_dir=output_dir,
                origin="empty-test",
                today=date(2026, 6, 20),
                display_config=cfg,
                remote_target=target,
                runner=_recording_runner,
            )
        assert commands == []
        assert manifest_path.read_text(encoding="utf-8") == orig_manifest
        assert slides[0].is_file()


def test_shrunken_deck_below_min_slides_refused_with_both_counts_named(tmp_path: Path) -> None:
    lib_dir = tmp_path / "partial_lib"
    _save_jpeg(lib_dir / "2026" / "Trip" / "only_one.jpg", (1920, 1200), (40, 120, 180))
    output_dir = tmp_path / "published"
    manifest_path, slides, orig_manifest = _seed_existing_deck(output_dir, count=2)

    commands: list[list[str]] = []

    def _recording_runner(cmd: Sequence[str]) -> CommandResult:
        commands.append(list(cmd))
        return CommandResult(returncode=0)

    cfg = DisplayConfig(caption_font_path="/nonexistent/DejaVuSans.ttf")
    with PhotoCatalog(tmp_path / "state" / "catalog.db") as catalog:
        # Deck has 1 slide, floor is 2 (min_slides - 1), previous deck had 2
        with pytest.raises(PublishError) as exc_info:
            sync_and_publish(
                source=LocalFolderSource(lib_dir),
                catalog=catalog,
                output_dir=output_dir,
                origin="partial-test",
                today=date(2026, 6, 20),
                display_config=cfg,
                remote_target=RemoteTarget(host="192.168.178.56", user="hermes"),
                min_slides=2,
                runner=_recording_runner,
            )
        msg = str(exc_info.value)
        assert "1" in msg
        assert "2" in msg
        assert "previous" in msg.lower()
        assert commands == []
        assert manifest_path.read_text(encoding="utf-8") == orig_manifest
        assert all(s.is_file() for s in slides)


def test_allow_empty_deck_and_dry_run_guard_decision(tmp_path: Path) -> None:
    empty_lib = tmp_path / "empty_lib"
    empty_lib.mkdir()
    output_dir = tmp_path / "published"
    manifest_path, slides, orig_manifest = _seed_existing_deck(output_dir, count=1)

    decision = evaluate_deck_guard(0, min_slides=50, allow_empty_deck=False, previous_count=1)
    assert isinstance(decision, DeckGuardDecision)
    assert decision.allowed is False
    assert decision.reason is not None

    cfg = DisplayConfig(caption_font_path="/nonexistent/DejaVuSans.ttf")
    with PhotoCatalog(tmp_path / "state" / "catalog.db") as catalog:
        # 1. Dry-run reports would-be refusal in PublishResult.guard without mutating files
        dry = sync_and_publish(
            source=LocalFolderSource(empty_lib),
            catalog=catalog,
            output_dir=output_dir,
            origin="empty-test",
            today=date(2026, 6, 20),
            display_config=cfg,
            min_slides=50,
            dry_run=True,
        )
        assert dry.dry_run is True
        assert dry.guard is not None
        assert dry.guard.allowed is False
        assert dry.guard.previous_count == 1
        assert manifest_path.read_text(encoding="utf-8") == orig_manifest
        assert slides[0].is_file()

        # 2. allow_empty_deck=True explicitly permits intentional teardown
        teardown = sync_and_publish(
            source=LocalFolderSource(empty_lib),
            catalog=catalog,
            output_dir=output_dir,
            origin="empty-test",
            today=date(2026, 6, 20),
            display_config=cfg,
            min_slides=50,
            allow_empty_deck=True,
        )
        assert teardown.guard is not None
        assert teardown.guard.allowed is True
        assert teardown.manifest["count"] == 0
        assert not slides[0].exists()


def test_sync_and_publish_surfaces_skipped_collections_in_manifest_errors(tmp_path: Path) -> None:
    from photo_app.sources import SkippedCollection, SourceListing, SourcePhoto

    src_img = _save_jpeg(tmp_path / "lib" / "ok.jpg", (1920, 1200), (40, 120, 180))
    raw_bytes = src_img.read_bytes()

    class _DegradedSource:
        def list_photos(self) -> SourceListing:
            return SourceListing(
                photos=(
                    SourcePhoto(
                        rel_path="Ok/ok.jpg",
                        fingerprint=PhotoFingerprint(
                            size=len(raw_bytes),
                            mtime=src_img.stat().st_mtime,
                            etag='"ok-1"',
                        ),
                        local_path=src_img,
                    ),
                ),
                skipped_heic=0,
                skipped_collections=(SkippedCollection(collection="Locked", status=403),),
                collections_visited=5,
            )

        def fetch_bytes(self, photo: SourcePhoto) -> bytes:
            return raw_bytes

    output_dir = tmp_path / "published"
    cfg = DisplayConfig(caption_font_path="/nonexistent/DejaVuSans.ttf")
    with PhotoCatalog(tmp_path / "state" / "catalog.db") as catalog:
        result = sync_and_publish(
            source=_DegradedSource(),
            catalog=catalog,
            output_dir=output_dir,
            origin="degraded-test",
            today=date(2026, 6, 20),
            display_config=cfg,
        )
    assert result.manifest["count"] == 1
    assert result.skipped_collections == (SkippedCollection(collection="Locked", status=403),)
    assert any(
        err.get("collection") == "Locked" and err.get("status") == 403
        for err in result.manifest["errors"]
    )


def test_sync_and_publish_records_semantic_filters_state_in_manifest(tmp_path: Path) -> None:
    from photo_app.models import ClassificationResult

    lib_dir = tmp_path / "library"
    _save_jpeg(lib_dir / "2026" / "Trip" / "sunset.jpg", (1920, 1200), (200, 120, 40))
    cfg = DisplayConfig(caption_font_path="/nonexistent/DejaVuSans.ttf")

    class _SimpleClassifier:
        @property
        def model_version(self) -> str:
            return "fake-pub-v1"

        def classify(
            self,
            photo: Photo,
            *,
            categories: Sequence[str] = (),
            tags: Sequence[str] = (),
            exclusions: Sequence[str] = (),
        ) -> ClassificationResult:
            return ClassificationResult(
                categories=("travel",),
                scores={"travel": 0.9},
                model_version=self.model_version,
            )

    # Without classifier -> semantic_filters == "off"
    out_off = tmp_path / "pub_off"
    with PhotoCatalog(tmp_path / "state_off" / "catalog.db") as catalog:
        res_off = sync_and_publish(
            source=LocalFolderSource(lib_dir),
            catalog=catalog,
            output_dir=out_off,
            origin="local-off",
            today=date(2026, 6, 20),
            display_config=cfg,
        )
    assert res_off.manifest["selection"]["semantic_filters"] == "off"
    validate_schema2_manifest(res_off.manifest)

    # With classifier -> semantic_filters == "on"
    out_on = tmp_path / "pub_on"
    with PhotoCatalog(tmp_path / "state_on" / "catalog.db") as catalog:
        res_on = sync_and_publish(
            source=LocalFolderSource(lib_dir),
            catalog=catalog,
            output_dir=out_on,
            origin="local-on",
            classifier=_SimpleClassifier(),
            categories=("travel",),
            today=date(2026, 6, 20),
            display_config=cfg,
        )
    assert res_on.manifest["selection"]["semantic_filters"] == "on"
    validate_schema2_manifest(res_on.manifest)

    # Validator rejects invalid semantic_filters values while allowing legacy manifests without it
    bad_payload = json.loads(json.dumps(res_on.manifest))
    bad_payload["selection"]["semantic_filters"] = "maybe"
    with pytest.raises(ValueError, match="semantic_filters"):
        validate_schema2_manifest(bad_payload)

    legacy_payload = json.loads(json.dumps(res_off.manifest))
    del legacy_payload["selection"]["semantic_filters"]
    validate_schema2_manifest(legacy_payload)


def test_sync_and_publish_resolves_remote_gps_location_and_invalidates_render_cache(
    tmp_path: Path,
) -> None:
    import io

    from photo_app.analyzers.location import (
        LocationResolver,
        NullLocationResolver,
        OfflineCityLocationResolver,
    )
    from photo_app.sources import SourceListing, SourcePhoto

    assert NullLocationResolver().resolve(50.21, -5.48) is None

    # Build a synthetic JPEG in memory with EXIF DateTimeOriginal + St Ives GPS coordinates
    exif = Image.Exif()
    exif.get_ifd(0x8769)[36867] = "2026:05:15 14:30:00"
    gps_ifd = exif.get_ifd(0x8825)
    gps_ifd[1] = "N"
    gps_ifd[2] = (50.0, 12.0, 45.0)
    gps_ifd[3] = "W"
    gps_ifd[4] = (5.0, 28.0, 48.0)

    buf = io.BytesIO()
    img = Image.new("RGB", (1920, 1200), (60, 120, 180))
    try:
        img.save(buf, format="JPEG", quality=90, exif=exif)
    finally:
        img.close()
    raw_bytes = buf.getvalue()

    class _RemoteBytesSource:
        """Simulates NextcloudWebDAVSource where local_path is None."""

        def list_photos(self) -> SourceListing:
            return SourceListing(
                photos=(
                    SourcePhoto(
                        rel_path="2026/05/IMG_0001.jpg",
                        fingerprint=PhotoFingerprint(
                            size=len(raw_bytes), mtime=1700000000.0, etag='"gps-etag-1"'
                        ),
                        local_path=None,
                    ),
                ),
            )

        def fetch_bytes(self, photo: SourcePhoto) -> bytes:
            return raw_bytes

    class _FakeResolver:
        def __init__(self, label: str) -> None:
            self.label = label
            self.calls: list[tuple[float, float]] = []

        def resolve(self, latitude: float, longitude: float) -> str | None:
            self.calls.append((latitude, longitude))
            return self.label

    resolver_v1 = _FakeResolver("St Ives, United Kingdom")
    assert isinstance(resolver_v1, LocationResolver)
    output_dir = tmp_path / "published"
    db_path = tmp_path / "state" / "catalog.db"
    cfg = DisplayConfig(caption_font_path="/nonexistent/DejaVuSans.ttf")

    with PhotoCatalog(db_path) as catalog:
        res1 = sync_and_publish(
            source=_RemoteBytesSource(),
            catalog=catalog,
            output_dir=output_dir,
            origin="nc.example.test",
            today=date(2026, 6, 20),
            display_config=cfg,
            location_resolver=resolver_v1,
        )
        assert len(resolver_v1.calls) == 1
        assert resolver_v1.calls[0][0] == pytest.approx(50.2125, abs=1e-4)
        assert resolver_v1.calls[0][1] == pytest.approx(-5.48, abs=1e-4)
        entry = catalog.get("2026/05/IMG_0001.jpg")
        assert entry is not None
        assert entry.latitude == pytest.approx(50.2125, abs=1e-4)
        assert entry.longitude == pytest.approx(-5.48, abs=1e-4)
        assert entry.location == "St Ives, United Kingdom"

        assert res1.rendered_count == 1
        assert res1.reused_count == 0
        assert res1.manifest["items"][0]["location"] == "St Ives, United Kingdom"
        validate_schema2_manifest(res1.manifest)

        # Updating location invalidates render_key and forces a re-render on publish_local
        catalog.checkpoint_analysis(
            PhotoAnalysis(
                photo=Photo(
                    path=catalog.cache.path_for("2026/05/IMG_0001.jpg"),
                    rel_path="2026/05/IMG_0001.jpg",
                    fingerprint=PhotoFingerprint(
                        size=len(raw_bytes), mtime=1700000000.0, etag='"gps-etag-1"'
                    ),
                ),
                exif=ExifMetadata(
                    captured_at=datetime(2026, 5, 15, 14, 30, 0),
                    width=1920,
                    height=1200,
                    latitude=50.2125,
                    longitude=-5.48,
                ),
                quality=QualityReport(width=1920, height=1200, luma=120.0, sharpness=300.0),
                dhash=0x1234,
            ),
            location="Cornwall, United Kingdom",
        )
        res2 = sync_and_publish(
            source=_RemoteBytesSource(),
            catalog=catalog,
            output_dir=output_dir,
            origin="nc.example.test",
            today=date(2026, 6, 20),
            display_config=cfg,
            location_resolver=resolver_v1,
        )
        assert res2.rendered_count == 1
        assert res2.reused_count == 0
        assert res2.manifest["items"][0]["location"] == "Cornwall, United Kingdom"

    # Unit check OfflineCityLocationResolver formatting & caching via stub lookup function
    lookup_calls = 0

    def _stub_lookup(coords: tuple[float, float]) -> dict[str, str]:
        nonlocal lookup_calls
        lookup_calls += 1
        return {"city": "St Ives", "state": "England", "country": "United Kingdom"}

    offline = OfflineCityLocationResolver(lookup_fn=_stub_lookup)
    assert offline.resolve(50.2125, -5.4801) == "St Ives, United Kingdom"
    assert offline.resolve(50.2119, -5.4799) == "St Ives, United Kingdom"  # ~1 km cache hit
    assert lookup_calls == 1
    assert offline.resolve(float("nan"), 0.0) is None
    assert offline.resolve(95.0, 0.0) is None


def test_publish_local_pair_location_and_missing_geo_dependency_fallback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import importlib

    from photo_app.analyzers.location import (
        NullLocationResolver,
        OfflineCityLocationResolver,
        default_location_resolver,
    )
    from photo_app.catalog import CatalogEntry
    from photo_app.curator import Selection, Slide

    # Verify graceful fallback when optional reverse_geocode package is not importable
    real_import = importlib.import_module

    def _missing_geo(name: str, package: str | None = None) -> object:
        if name == "reverse_geocode":
            raise ImportError("simulated missing reverse_geocode")
        return real_import(name, package)

    monkeypatch.setattr(importlib, "import_module", _missing_geo)
    assert isinstance(default_location_resolver(), NullLocationResolver)
    assert OfflineCityLocationResolver().resolve(50.2125, -5.48) is None

    # Verify same-location vs distinct-location diptych pair captions/manifest metadata
    db_path = tmp_path / "state" / "catalog.db"
    output_dir = tmp_path / "published"
    cfg = DisplayConfig(caption_font_path="/nonexistent/DejaVuSans.ttf")
    captured = datetime(2026, 5, 15, 14, 30, 0)

    def _make_portrait(path: Path, color: tuple[int, int, int]) -> None:
        img = Image.new("RGB", (900, 1200), color)
        try:
            img.save(path, format="JPEG", quality=90)
        finally:
            img.close()

    with PhotoCatalog(db_path) as catalog:
        entries: dict[str, CatalogEntry] = {}
        specs = [
            ("2026/05/p1.jpg", "St Ives, United Kingdom", (70, 110, 150)),
            ("2026/05/p2.jpg", "St Ives, United Kingdom", (90, 130, 170)),
            ("2026/05/p3.jpg", "Penzance, United Kingdom", (150, 90, 70)),
        ]
        for rel_path, loc, color in specs:
            src_img = tmp_path / Path(rel_path).name
            _make_portrait(src_img, color)
            photo = Photo(
                path=src_img,
                rel_path=rel_path,
                fingerprint=PhotoFingerprint(size=src_img.stat().st_size, mtime=1700000000.0),
            )
            cached = catalog.ensure_cached(photo)
            analysis = PhotoAnalysis(
                photo=Photo(path=cached, rel_path=rel_path, fingerprint=photo.fingerprint),
                exif=ExifMetadata(captured_at=captured, width=900, height=1200),
                quality=QualityReport(width=900, height=1200, luma=120.0, sharpness=300.0),
                dhash=0x1234,
            )
            entries[rel_path] = catalog.checkpoint_analysis(
                analysis,
                local_cache_name=cached.name,
                location=loc,
            )

        candidates = [
            cand
            for entry in entries.values()
            if (cand := CuratorCandidate.from_catalog_entry(entry)) is not None
        ]
        same_pair = Slide(
            key="pair::2026/05/p1.jpg+2026/05/p2.jpg",
            kind="pair",
            names=("2026/05/p1.jpg", "2026/05/p2.jpg"),
            captured_at=captured,
            score=1.0,
            cluster=0,
        )
        mixed_pair = Slide(
            key="pair::2026/05/p1.jpg+2026/05/p3.jpg",
            kind="pair",
            names=("2026/05/p1.jpg", "2026/05/p3.jpg"),
            captured_at=captured,
            score=0.9,
            cluster=1,
        )
        selection = Selection(
            slides=(same_pair, mixed_pair),
            rejected={},
            days_covered=1,
            days_total=1,
        )
        res = publish_local(
            output_dir=output_dir,
            cache=catalog.cache,
            entries=entries,
            candidates=candidates,
            selection=selection,
            order=(same_pair.key, mixed_pair.key),
            origin="local-test",
            display_config=cfg,
        )
        assert res.manifest["items"][0]["location"] == "St Ives, United Kingdom"
        assert res.manifest["items"][1]["location"] == (
            "St Ives, United Kingdom \u00b7 Penzance, United Kingdom"
        )
        validate_schema2_manifest(res.manifest)


def test_sync_and_publish_skips_cross_year_pairs_without_embeddings_and_preserves_schema2(
    tmp_path: Path,
) -> None:
    import io

    from photo_app.sources import SourceListing, SourcePhoto

    def _make_portrait_bytes(
        dt: str, lat_dms: tuple[float, float, float], color: tuple[int, int, int]
    ) -> bytes:
        exif = Image.Exif()
        exif.get_ifd(0x8769)[36867] = dt
        gps_ifd = exif.get_ifd(0x8825)
        gps_ifd[1] = "N"
        gps_ifd[2] = lat_dms
        gps_ifd[3] = "W"
        gps_ifd[4] = (5.0, 28.0, 48.0)
        buf = io.BytesIO()
        img = Image.new("RGB", (900, 1200), color)
        # Draw a distinct vertical gradient so dhash differs cleanly between photos
        for x in range(900):
            val = (color[0] + x) % 255 if color[0] > 100 else (color[2] + (900 - x)) % 255
            img.putpixel((x, 100), (val, color[1], color[2]))
        try:
            img.save(buf, format="JPEG", quality=90, exif=exif)
        finally:
            img.close()
        return buf.getvalue()

    bytes_2022 = _make_portrait_bytes("2022:05:15 14:30:00", (50.0, 12.0, 45.0), (50, 120, 180))
    bytes_2026 = _make_portrait_bytes("2026:05:18 16:00:00", (50.0, 13.0, 0.0), (180, 110, 60))
    payloads = {
        "Trips/st_ives_2026.jpg": bytes_2026,
        "Archive/st_ives_2022.jpg": bytes_2022,
    }

    class _CrossYearSource:
        def list_photos(self) -> SourceListing:
            return SourceListing(
                photos=tuple(
                    SourcePhoto(
                        rel_path=rel,
                        fingerprint=PhotoFingerprint(
                            size=len(raw), mtime=1700000000.0, etag=f'"{rel}"'
                        ),
                        local_path=None,
                    )
                    for rel, raw in payloads.items()
                )
            )

        def fetch_bytes(self, photo: SourcePhoto) -> bytes:
            return payloads[photo.rel_path]

    class _FixedResolver:
        def resolve(self, latitude: float, longitude: float) -> str | None:
            return "St Ives, United Kingdom"

    output_dir = tmp_path / "published"
    db_path = tmp_path / "state" / "catalog.db"
    cfg = DisplayConfig(caption_font_path="/nonexistent/DejaVuSans.ttf")
    with PhotoCatalog(db_path) as catalog:
        res = sync_and_publish(
            source=_CrossYearSource(),
            catalog=catalog,
            output_dir=output_dir,
            origin="nc.example.test",
            today=date(2026, 6, 20),
            display_config=cfg,
            location_resolver=_FixedResolver(),
        )
        # Without persisted visual embeddings, cross-year portraits stay separate backdrops
        assert len(res.manifest["items"]) == 2
        assert all(item["kind"] == "backdrop" for item in res.manifest["items"])
        assert {item["sources"][0] for item in res.manifest["items"]} == {
            "Archive/st_ives_2022.jpg",
            "Trips/st_ives_2026.jpg",
        }
        assert all(item["location"] == "St Ives, United Kingdom" for item in res.manifest["items"])
        validate_schema2_manifest(res.manifest)


def test_publish_local_cross_year_pair_and_near_duplicate_location_collapse(
    tmp_path: Path,
) -> None:
    from photo_app.catalog import CatalogEntry
    from photo_app.curator import Selection, Slide

    db_path = tmp_path / "state" / "catalog.db"
    output_dir = tmp_path / "published"
    cfg = DisplayConfig(caption_font_path="/nonexistent/DejaVuSans.ttf")

    def _make_portrait(path: Path, color: tuple[int, int, int]) -> None:
        img = Image.new("RGB", (900, 1200), color)
        try:
            img.save(path, format="JPEG", quality=90)
        finally:
            img.close()

    specs: list[tuple[str, datetime, float | None, float | None, str, tuple[int, int, int]]] = [
        # Nearby suburbs ~4.5 km apart: Calcot & Reading -> should collapse to primary place name
        (
            "2025/09/calcot.jpg",
            datetime(2025, 9, 30, 10, 0),
            51.4465,
            -1.0419,
            "Calcot, United Kingdom",
            (60, 120, 180),
        ),
        (
            "2026/09/reading.jpg",
            datetime(2026, 9, 28, 10, 0),
            51.4543,
            -0.9781,
            "Reading, United Kingdom",
            (180, 120, 60),
        ),
        # Distant cities ~38 km apart: Reading & Oxford -> should keep both place names
        (
            "2026/05/oxford.jpg",
            datetime(2026, 5, 10, 12, 0),
            51.7520,
            -1.2577,
            "Oxford, United Kingdom",
            (100, 160, 100),
        ),
        # Case-only difference with no GPS -> should collapse to first casing
        (
            "2026/06/lower_reading.jpg",
            datetime(2026, 6, 1, 12, 0),
            None,
            None,
            "reading, united kingdom",
            (120, 100, 160),
        ),
        (
            "2026/06/title_reading.jpg",
            datetime(2026, 6, 1, 12, 10),
            None,
            None,
            "Reading, United Kingdom",
            (140, 110, 170),
        ),
    ]

    with PhotoCatalog(db_path) as catalog:
        entries: dict[str, CatalogEntry] = {}
        for rel_path, captured_at, lat, lon, loc, color in specs:
            src_img = tmp_path / Path(rel_path).name
            _make_portrait(src_img, color)
            photo = Photo(
                path=src_img,
                rel_path=rel_path,
                fingerprint=PhotoFingerprint(size=src_img.stat().st_size, mtime=1700000000.0),
            )
            cached = catalog.ensure_cached(photo)
            analysis = PhotoAnalysis(
                photo=Photo(path=cached, rel_path=rel_path, fingerprint=photo.fingerprint),
                exif=ExifMetadata(
                    captured_at=captured_at,
                    width=900,
                    height=1200,
                    latitude=lat,
                    longitude=lon,
                ),
                quality=QualityReport(width=900, height=1200, luma=120.0, sharpness=300.0),
                dhash=0x1234,
            )
            entries[rel_path] = catalog.checkpoint_analysis(
                analysis,
                local_cache_name=cached.name,
                location=loc,
            )

        candidates = [
            cand
            for entry in entries.values()
            if (cand := CuratorCandidate.from_catalog_entry(entry)) is not None
        ]
        nearby_cross_year_pair = Slide(
            key="2025/09/calcot.jpg|2026/09/reading.jpg",
            kind="pair",
            names=("2025/09/calcot.jpg", "2026/09/reading.jpg"),
            captured_at=datetime(2025, 9, 30, 10, 0),
            score=1.0,
            cluster=-1,
        )
        distant_pair = Slide(
            key="2026/09/reading.jpg|2026/05/oxford.jpg",
            kind="pair",
            names=("2026/09/reading.jpg", "2026/05/oxford.jpg"),
            captured_at=datetime(2026, 5, 10, 12, 0),
            score=0.9,
            cluster=-1,
        )
        case_dup_pair = Slide(
            key="2026/06/title_reading.jpg|2026/06/lower_reading.jpg",
            kind="pair",
            names=("2026/06/title_reading.jpg", "2026/06/lower_reading.jpg"),
            captured_at=datetime(2026, 6, 1, 12, 0),
            score=0.8,
            cluster=-1,
        )
        selection = Selection(
            slides=(nearby_cross_year_pair, distant_pair, case_dup_pair),
            rejected={},
            days_covered=3,
            days_total=3,
        )
        res = publish_local(
            output_dir=output_dir,
            cache=catalog.cache,
            entries=entries,
            candidates=candidates,
            selection=selection,
            order=(nearby_cross_year_pair.key, distant_pair.key, case_dup_pair.key),
            origin="local-test",
            display_config=cfg,
        )
        items = res.manifest["items"]
        assert len(items) == 3

        # 1. Cross-year pair preserves schema-2 sources/date and collapses nearby place names
        assert items[0]["kind"] == "pair"
        assert items[0]["sources"] == ["2025/09/calcot.jpg", "2026/09/reading.jpg"]
        assert items[0]["date"] == "2025-09-30"
        assert items[0]["location"] == "Calcot, United Kingdom"

        # 2. Distant places (> 15 km) keep both place names joined with middot
        assert items[1]["location"] == "Reading, United Kingdom \u00b7 Oxford, United Kingdom"

        # 3. Case-only duplicates collapse to first casing
        assert items[2]["location"] == "Reading, United Kingdom"

        validate_schema2_manifest(res.manifest)


def test_sync_and_publish_syncs_nextcloud_favorites_with_override_precedence(
    tmp_path: Path,
) -> None:
    import io

    from photo_app.sources import SourceListing, SourcePhoto

    def _jpeg_bytes(seed_color: tuple[int, int, int], dt_original: str) -> bytes:
        from PIL import ImageDraw

        buf = io.BytesIO()
        img = Image.new("RGB", (1920, 1200), seed_color)
        draw = ImageDraw.Draw(img)
        for x in range(0, 1920, 32):
            draw.rectangle(
                (x, 0, x + 15, 1199), fill=((seed_color[0] + x) % 255, seed_color[1], 210)
            )
        exif = Image.Exif()
        exif.get_ifd(0x8769)[36867] = dt_original
        try:
            img.save(buf, format="JPEG", quality=90, exif=exif)
        finally:
            img.close()
        return buf.getvalue()

    payloads = {
        "fav_then_cli_exclude.jpg": _jpeg_bytes((70, 110, 150), "2026:06:01 10:00:00"),
        "cli_fav.jpg": _jpeg_bytes((150, 70, 110), "2026:06:02 10:00:00"),
        "star_then_unstar.jpg": _jpeg_bytes((110, 150, 70), "2026:06:03 10:00:00"),
        "later_starred.jpg": _jpeg_bytes((180, 120, 80), "2026:06:04 10:00:00"),
    }
    favorites_state: dict[str, bool] = {
        "fav_then_cli_exclude.jpg": True,
        "cli_fav.jpg": False,
        "star_then_unstar.jpg": True,
        "later_starred.jpg": False,
    }

    class _ToggleFavoriteSource:
        def list_photos(self) -> SourceListing:
            return SourceListing(
                photos=tuple(
                    SourcePhoto(
                        rel_path=rel,
                        fingerprint=PhotoFingerprint(
                            size=len(raw), mtime=1700000000.0, etag=f'"{rel}-v1"'
                        ),
                        favorite=favorites_state[rel],
                    )
                    for rel, raw in sorted(payloads.items())
                )
            )

        def fetch_bytes(self, photo: SourcePhoto) -> bytes:
            return payloads[photo.rel_path]

    db_path = tmp_path / "state" / "catalog.db"
    out_dir = tmp_path / "out"
    cfg = DisplayConfig(caption_font_path="/nonexistent/DejaVuSans.ttf")
    source = _ToggleFavoriteSource()

    with PhotoCatalog(db_path) as catalog:
        # Run 1: Nextcloud stars propagate into catalog.db as nextcloud:favorite
        res1 = sync_and_publish(
            source=source,
            catalog=catalog,
            output_dir=out_dir,
            origin="nc.example.test",
            today=date(2026, 6, 20),
            display_config=cfg,
        )
        assert res1.manifest["count"] == 4
        e_fav = catalog.get("fav_then_cli_exclude.jpg")
        e_star = catalog.get("star_then_unstar.jpg")
        e_cli = catalog.get("cli_fav.jpg")
        assert e_fav is not None and e_fav.user_override == "favorite"
        assert e_fav.override_note == "nextcloud:favorite"
        assert e_star is not None and e_star.user_override == "favorite"
        assert e_star.override_note == "nextcloud:favorite"
        assert e_cli is not None and e_cli.user_override is None

        # User sets explicit CLI overrides: exclude a Nextcloud-starred photo & favorite another
        catalog.set_user_override("fav_then_cli_exclude.jpg", "exclude", note="boring window")
        catalog.set_user_override("cli_fav.jpg", "favorite", note="family pick")
        # User un-stars star_then_unstar.jpg in Nextcloud (ETags unchanged -> cache-hit path)
        favorites_state["star_then_unstar.jpg"] = False

        res2 = sync_and_publish(
            source=source,
            catalog=catalog,
            output_dir=out_dir,
            origin="nc.example.test",
            today=date(2026, 6, 20),
            display_config=cfg,
        )
        published_sources = [src for item in res2.manifest["items"] for src in item["sources"]]
        assert "fav_then_cli_exclude.jpg" not in published_sources
        assert "cli_fav.jpg" in published_sources

        # Precedence checks persisted in catalog.db
        e_fav2 = catalog.get("fav_then_cli_exclude.jpg")
        assert e_fav2 is not None
        assert e_fav2.user_override == "exclude"
        assert e_fav2.override_note == "boring window"

        e_cli2 = catalog.get("cli_fav.jpg")
        assert e_cli2 is not None
        assert e_cli2.user_override == "favorite"
        assert e_cli2.override_note == "family pick"

        e_star2 = catalog.get("star_then_unstar.jpg")
        assert e_star2 is not None
        assert e_star2.user_override is None
        assert e_star2.override_note is None

        # Run 3: dry_run=True must NOT mutate catalog.db when a photo becomes starred
        favorites_state["later_starred.jpg"] = True
        _ = sync_and_publish(
            source=source,
            catalog=catalog,
            output_dir=out_dir,
            origin="nc.example.test",
            today=date(2026, 6, 20),
            display_config=cfg,
            dry_run=True,
        )
        e_later = catalog.get("later_starred.jpg")
        assert e_later is not None
        assert e_later.user_override is None


def test_publishers_modules_have_no_cli_or_ml_imports() -> None:
    pub_dir = Path(__file__).resolve().parents[1] / "src" / "photo_app" / "publishers"
    forbidden = ("photo_app.cli", "onnxruntime", "torch", "transformers")
    for py_file in sorted(pub_dir.glob("*.py")):
        tree = ast.parse(py_file.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not any(
                        alias.name == f or alias.name.startswith(f"{f}.") for f in forbidden
                    )
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert not any(
                    node.module == f or node.module.startswith(f"{f}.") for f in forbidden
                )
