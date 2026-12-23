"""Unit tests for SQLite incremental catalog and local normalized photo cache."""

from __future__ import annotations

import ast
import io
import sqlite3
import sys
from datetime import UTC, datetime
from pathlib import Path

import pytest
from PIL import Image

from photo_app.catalog import (
    CACHE_JPEG_QUALITY,
    CACHE_MAX_LONG_SIDE,
    CATALOG_SCHEMA_VERSION,
    CatalogEntry,
    PhotoCache,
    PhotoCatalog,
    cache_name,
    is_valid_cached_jpeg,
)
from photo_app.models import (
    ClassificationResult,
    ExifMetadata,
    Photo,
    PhotoAnalysis,
    PhotoFingerprint,
    QualityReport,
)


def _save_jpeg(
    path: Path,
    size: tuple[int, int] = (2400, 1600),
    color: tuple[int, int, int] = (40, 120, 200),
    *,
    orientation: int | None = None,
) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    img = Image.new("RGB", size, color)
    try:
        if orientation is not None:
            exif = Image.Exif()
            exif[274] = orientation
            img.save(path, format="JPEG", quality=92, exif=exif.tobytes())
        else:
            img.save(path, format="JPEG", quality=92)
    finally:
        img.close()
    return path


def _make_photo(
    path: Path,
    rel_path: str,
    *,
    etag: str | None = None,
    mtime: float | None = None,
    size: int | None = None,
) -> Photo:
    stat = path.stat()
    fp = PhotoFingerprint(
        size=stat.st_size if size is None else size,
        mtime=stat.st_mtime if mtime is None else mtime,
        etag=etag,
    )
    return Photo(path=path, rel_path=rel_path, fingerprint=fp)


def _make_analysis(
    photo: Photo,
    *,
    width: int = 1920,
    height: int = 1280,
    captured_at: datetime | None = datetime(2025, 7, 4, 18, 30, 0),
    luma: float = 128.5,
    sharpness: float = 340.2,
    sharpness_weight: float | None = 0.85,
    dhash: int | None = 0x123456789ABCDEF0,
    admission_reject: str | None = None,
    needs_backdrop: bool = False,
    cluster_id: int | None = 3,
    is_cluster_representative: bool = True,
    classification: ClassificationResult | None = None,
    error: str | None = None,
) -> PhotoAnalysis:
    quality = (
        None
        if error is not None
        else QualityReport(
            width=width,
            height=height,
            luma=luma,
            sharpness=sharpness,
            sharpness_weight=sharpness_weight,
            admission_reject=admission_reject,  # type: ignore[arg-type]
            needs_backdrop=needs_backdrop,
        )
    )
    return PhotoAnalysis(
        photo=photo,
        exif=ExifMetadata(captured_at=captured_at, width=width, height=height),
        quality=quality,
        dhash=dhash,
        cluster_id=cluster_id,
        is_cluster_representative=is_cluster_representative,
        classification=classification,
        error=error,
    )


def test_cache_name_is_deterministic_collision_resistant_and_sanitized() -> None:
    name_a = cache_name("2024/trip/IMG 001 (copy).HEIC")
    name_b = cache_name("2025/trip/IMG 001 (copy).HEIC")

    assert name_a == cache_name("2024/trip/IMG 001 (copy).HEIC")
    assert name_a != name_b
    assert name_a.endswith("-IMG_001_copy.jpg")
    assert len(name_a.split("-", 1)[0]) == 10

    # Purely punctuation / dot-only stems fall back to "photo" consistently across Python 3.12-3.14.
    for punctuation_path in ("album/...jpg", "album/..jpg", "album/....png", "album/!!!.jpg"):
        assert cache_name(punctuation_path).endswith("-photo.jpg")

    # Multi-dot, hidden dotfile, and extensionless names keep Python 3.12 stem semantics.
    assert cache_name("album/a.b.c.jpg").endswith("-a.b.c.jpg")
    assert cache_name("album/.hidden.jpg").endswith("-hidden.jpg")
    assert cache_name("album/.hidden").endswith("-hidden.jpg")
    assert cache_name("album/noext").endswith("-noext.jpg")


@pytest.mark.parametrize(
    "bad_rel_path",
    ["", "/abs/path.jpg", r"dir\file.jpg", "../escape.jpg", "a/../b.jpg"],
)
def test_cache_name_rejects_invalid_rel_path(bad_rel_path: str) -> None:
    with pytest.raises(ValueError, match="rel_path"):
        cache_name(bad_rel_path)


def test_is_valid_cached_jpeg_checks_soi_eoi_markers(tmp_path: Path) -> None:
    good = _save_jpeg(tmp_path / "good.jpg", size=(64, 48))
    assert is_valid_cached_jpeg(good) is True

    # Missing file and directory
    assert is_valid_cached_jpeg(tmp_path / "missing.jpg") is False
    assert is_valid_cached_jpeg(tmp_path) is False

    # Empty / too short
    empty = tmp_path / "empty.jpg"
    empty.write_bytes(b"")
    assert is_valid_cached_jpeg(empty) is False

    tiny = tmp_path / "tiny.jpg"
    tiny.write_bytes(b"\xff\xd8")
    assert is_valid_cached_jpeg(tiny) is False

    # Truncated JPEG missing EOI (\xff\xd9)
    truncated = tmp_path / "truncated.jpg"
    truncated.write_bytes(good.read_bytes()[:-4])
    assert is_valid_cached_jpeg(truncated) is False

    # Wrong header with valid tail
    bad_head = tmp_path / "bad_head.jpg"
    bad_head.write_bytes(b"PNG!\x00\x00\xff\xd9")
    assert is_valid_cached_jpeg(bad_head) is False


def test_photo_cache_normalizes_upright_rgb_and_caps_long_side(tmp_path: Path) -> None:
    cache = PhotoCache(tmp_path / "cache")

    # 1. Oversized image with EXIF Rotate 90 CW (orientation=6):
    #    raw 3000x2000 -> upright 2000x3000 -> capped 1280x1920
    src_rotated = _save_jpeg(tmp_path / "raw" / "rotated.jpg", size=(3000, 2000), orientation=6)
    local_name, width, height = cache.write_normalized(src_rotated, "2025/rotated.jpg")
    cached_path = cache.cache_dir / local_name

    assert cached_path.is_file()
    assert is_valid_cached_jpeg(cached_path) is True
    assert max(width, height) == CACHE_MAX_LONG_SIDE
    assert height == CACHE_MAX_LONG_SIDE
    assert width == 1280
    assert CACHE_JPEG_QUALITY == 90

    with Image.open(cached_path) as img:
        assert img.mode == "RGB"
        assert img.size == (1280, 1920)

    # No stray temp files left behind
    assert [p.name for p in cache.cache_dir.iterdir()] == [local_name]

    # 2. Small RGBA PNG flattens alpha onto black and is NOT upscaled
    rgba_buf = io.BytesIO()
    rgba_img = Image.new("RGBA", (400, 300), (255, 0, 0, 0))
    rgba_img.save(rgba_buf, format="PNG")
    rgba_img.close()

    rgba_name, small_w, small_h = cache.write_normalized(rgba_buf.getvalue(), "2025/small.png")
    assert (small_w, small_h) == (400, 300)
    with Image.open(cache.cache_dir / rgba_name) as flattened:
        assert flattened.mode == "RGB"
        assert flattened.size == (400, 300)
        pixel = flattened.getpixel((10, 10))
        assert isinstance(pixel, tuple)
        assert max(pixel) <= 2  # flattened onto black


def test_catalog_initializes_wal_schema_and_migrations_idempotently(tmp_path: Path) -> None:
    db_path = tmp_path / "data" / "catalog.db"
    cache_dir = tmp_path / "data" / "cache"

    with PhotoCatalog(db_path, cache_dir=cache_dir) as catalog:
        assert catalog.schema_version() == CATALOG_SCHEMA_VERSION
        assert catalog.list_entries() == []

    # Verify WAL mode and schema_migrations table directly via sqlite3
    conn = sqlite3.connect(db_path)
    try:
        journal_mode = conn.execute("PRAGMA journal_mode").fetchone()[0]
        assert str(journal_mode).lower() == "wal"
        versions = [
            row[0] for row in conn.execute("SELECT version FROM schema_migrations").fetchall()
        ]
        assert versions == list(range(1, CATALOG_SCHEMA_VERSION + 1))
    finally:
        conn.close()

    # Re-opening is idempotent
    with PhotoCatalog(db_path, cache_dir=cache_dir) as reopened:
        assert reopened.schema_version() == CATALOG_SCHEMA_VERSION


def test_catalog_checkpoint_roundtrip_and_high_bit_unsigned_dhash(tmp_path: Path) -> None:
    db_path = tmp_path / "catalog.db"
    src = _save_jpeg(tmp_path / "library" / "2025" / "beach.jpg", size=(2000, 1500))
    photo = _make_photo(src, "2025/beach.jpg", etag='"etag-1"')

    # Unsigned 64-bit dhash with MSB set (>= 2**63) must not raise SQLite OverflowError
    high_bit_dhash = (1 << 63) | 0x00F0AA55CC331199
    classification = ClassificationResult(
        categories=("travel", "landscape"),
        tags=("beach", "ocean"),
        scores={"travel": 0.92, "landscape": 0.81},
        exclusions=(),
        exclusion_scores={"receipt": 0.04},
        model_version="clip-int8-v1",
    )
    analysis = _make_analysis(photo, dhash=high_bit_dhash, classification=classification)

    with PhotoCatalog(db_path) as catalog:
        catalog.ensure_cached(photo)
        saved = catalog.checkpoint_analysis(analysis)
        assert isinstance(saved, CatalogEntry)
        assert saved.dhash == high_bit_dhash

        loaded = catalog.get("2025/beach.jpg")
        assert loaded is not None
        assert loaded.rel_path == "2025/beach.jpg"
        assert loaded.local_cache_name == cache_name("2025/beach.jpg")
        assert loaded.etag == '"etag-1"'
        assert loaded.size == photo.fingerprint.size  # type: ignore[union-attr]
        assert loaded.mtime == photo.fingerprint.mtime  # type: ignore[union-attr]
        assert loaded.schema_version == CATALOG_SCHEMA_VERSION
        assert loaded.width == 1920
        assert loaded.height == 1280
        assert loaded.captured_at == datetime(2025, 7, 4, 18, 30, 0)
        assert loaded.luma == pytest.approx(128.5)
        assert loaded.sharpness == pytest.approx(340.2)
        assert loaded.sharpness_weight == pytest.approx(0.85)
        assert loaded.dhash == high_bit_dhash
        assert loaded.admission_status == "admitted"
        assert loaded.reject_reason is None
        assert loaded.categories == ("travel", "landscape")
        assert loaded.tags == ("beach", "ocean")
        assert loaded.scores == {"travel": 0.92, "landscape": 0.81}
        assert loaded.exclusions == ()
        assert loaded.exclusion_scores == {"receipt": 0.04}
        assert loaded.excluded is False
        assert loaded.model_version == "clip-int8-v1"
        assert loaded.user_override is None
        assert loaded.override_note is None
        assert loaded.last_shown_at is None
        assert loaded.show_count == 0


def test_incremental_reuse_and_invalidation_on_fingerprint_version_or_corrupt_jpeg(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "catalog.db"
    src = _save_jpeg(tmp_path / "library" / "pic.jpg", size=(2000, 1400))
    photo = _make_photo(src, "pic.jpg", etag='"v1"')
    stage2 = ClassificationResult(
        categories=("family",),
        tags=("portrait",),
        scores={"family": 0.88},
        model_version="clip-v1",
    )

    with PhotoCatalog(db_path) as catalog:
        cached_path = catalog.ensure_cached(photo)
        catalog.checkpoint_analysis(_make_analysis(photo, classification=stage2))

        # Unchanged fingerprint + valid JPEG + matching versions -> reusable for both stages
        assert catalog.is_stage1_reusable("pic.jpg", photo.fingerprint) is True
        assert (
            catalog.is_stage2_reusable("pic.jpg", photo.fingerprint, model_version="clip-v1")
            is True
        )

        # Missing fingerprint is never assumed reusable
        assert catalog.is_stage1_reusable("pic.jpg", None) is False

        # etag change invalidates both stages
        fp_new_etag = PhotoFingerprint(
            size=photo.fingerprint.size,  # type: ignore[union-attr]
            mtime=photo.fingerprint.mtime,  # type: ignore[union-attr]
            etag='"v2"',
        )
        assert catalog.is_stage1_reusable("pic.jpg", fp_new_etag) is False
        assert catalog.is_stage2_reusable("pic.jpg", fp_new_etag, model_version="clip-v1") is False

        # size change invalidates both stages
        fp_new_size = PhotoFingerprint(
            size=(photo.fingerprint.size or 0) + 10,  # type: ignore[union-attr]
            mtime=photo.fingerprint.mtime,  # type: ignore[union-attr]
            etag='"v1"',
        )
        assert catalog.is_stage1_reusable("pic.jpg", fp_new_size) is False

        # mtime change invalidates both stages
        fp_new_mtime = PhotoFingerprint(
            size=photo.fingerprint.size,  # type: ignore[union-attr]
            mtime=(photo.fingerprint.mtime or 0.0) + 5.0,  # type: ignore[union-attr]
            etag='"v1"',
        )
        assert catalog.is_stage1_reusable("pic.jpg", fp_new_mtime) is False

        # analyzer_version bump invalidates Stage 1 & Stage 2
        assert catalog.is_stage1_reusable("pic.jpg", photo.fingerprint, analyzer_version=2) is False
        assert (
            catalog.is_stage2_reusable(
                "pic.jpg", photo.fingerprint, model_version="clip-v1", analyzer_version=2
            )
            is False
        )

        # model_version bump reuses Stage 1, invalidates Stage 2 only
        assert catalog.is_stage1_reusable("pic.jpg", photo.fingerprint) is True
        assert (
            catalog.is_stage2_reusable("pic.jpg", photo.fingerprint, model_version="clip-v2")
            is False
        )

        # Truncating/corrupting cached JPEG invalidates reuse and ensure_cached regenerates it
        cached_path.write_bytes(cached_path.read_bytes()[:-5])
        assert is_valid_cached_jpeg(cached_path) is False
        assert catalog.is_stage1_reusable("pic.jpg", photo.fingerprint) is False
        assert (
            catalog.is_stage2_reusable("pic.jpg", photo.fingerprint, model_version="clip-v1")
            is False
        )

        regenerated = catalog.ensure_cached(photo)
        assert regenerated == cached_path
        assert is_valid_cached_jpeg(regenerated) is True
        assert catalog.is_stage1_reusable("pic.jpg", photo.fingerprint) is True


def test_user_override_and_display_history_survive_reanalysis(tmp_path: Path) -> None:
    db_path = tmp_path / "catalog.db"
    src = _save_jpeg(tmp_path / "library" / "fav.jpg", size=(1600, 1200))
    photo_v1 = _make_photo(src, "fav.jpg", etag='"e1"')

    with PhotoCatalog(db_path) as catalog:
        catalog.ensure_cached(photo_v1)
        catalog.checkpoint_analysis(
            _make_analysis(
                photo_v1,
                classification=ClassificationResult(
                    categories=("family",),
                    scores={"family": 0.9},
                    model_version="clip-v1",
                ),
            )
        )

        catalog.set_user_override("fav.jpg", "favorite", note="Mom's birthday")
        shown_ts = datetime(2026, 1, 15, 9, 0, 0, tzinfo=UTC)
        catalog.record_display("fav.jpg", shown_at=shown_ts)
        catalog.record_display("fav.jpg", shown_at=datetime(2026, 1, 16, 9, 0, 0, tzinfo=UTC))

        # Invalid override values rejected
        with pytest.raises(ValueError, match="user_override"):
            catalog.set_user_override("fav.jpg", "keep")  # type: ignore[arg-type]

        # Stage 1 re-index (new etag & analyzer_version, without Stage 2 yet)
        photo_v2 = _make_photo(src, "fav.jpg", etag='"e2"')
        after_s1 = catalog.checkpoint_analysis(
            _make_analysis(photo_v2, luma=150.0, classification=None),
            analyzer_version=2,
        )
        assert after_s1.etag == '"e2"'
        assert after_s1.analyzer_version == 2
        assert after_s1.luma == pytest.approx(150.0)
        # Stale Stage 2 cleared on Stage 1 re-index without classification
        assert after_s1.model_version is None
        assert after_s1.categories == ()
        # Overrides and display history preserved!
        assert after_s1.user_override == "favorite"
        assert after_s1.override_note == "Mom's birthday"
        assert after_s1.show_count == 2
        assert after_s1.last_shown_at == datetime(2026, 1, 16, 9, 0, 0, tzinfo=UTC)

        # Stage 2 checkpoint updates semantic columns without clobbering overrides or Stage 1
        after_s2 = catalog.checkpoint_stage2(
            "fav.jpg",
            ClassificationResult(
                categories=(),
                exclusions=("receipt",),
                exclusion_scores={"receipt": 0.91},
                model_version="clip-v2",
            ),
        )
        assert after_s2.excluded is True
        assert after_s2.exclusions == ("receipt",)
        assert after_s2.model_version == "clip-v2"
        assert after_s2.luma == pytest.approx(150.0)
        assert after_s2.user_override == "favorite"
        assert after_s2.override_note == "Mom's birthday"
        assert after_s2.show_count == 2

        # Clearing override back to None works
        cleared = catalog.set_user_override("fav.jpg", None, note=None)
        assert cleared.user_override is None
        assert cleared.override_note is None


def test_list_entries_filters_and_admission_statuses(tmp_path: Path) -> None:
    db_path = tmp_path / "catalog.db"
    p_ok = _make_photo(_save_jpeg(tmp_path / "a.jpg", size=(1600, 1200)), "a.jpg")
    p_rej = _make_photo(_save_jpeg(tmp_path / "b.jpg", size=(400, 300)), "b.jpg")
    p_err = _make_photo(_save_jpeg(tmp_path / "c.jpg", size=(100, 100)), "c.jpg")

    with PhotoCatalog(db_path) as catalog:
        catalog.checkpoint_analysis(
            _make_analysis(
                p_ok,
                classification=ClassificationResult(
                    categories=("travel",),
                    model_version="clip-v1",
                ),
            )
        )
        catalog.checkpoint_analysis(_make_analysis(p_rej, admission_reject="too_small"))
        catalog.checkpoint_analysis(_make_analysis(p_err, error="cannot identify image"))
        catalog.set_user_override("a.jpg", "favorite")
        catalog.checkpoint_stage2(
            "b.jpg",
            ClassificationResult(exclusions=("screenshot",), model_version="clip-v1"),
        )

        admitted = catalog.list_entries(admission_status="admitted")
        assert [e.rel_path for e in admitted] == ["a.jpg"]

        rejected = catalog.list_entries(admission_status="rejected")
        assert [e.rel_path for e in rejected] == ["b.jpg"]
        assert rejected[0].reject_reason == "too_small"

        errored = catalog.list_entries(admission_status="error")
        assert [e.rel_path for e in errored] == ["c.jpg"]
        assert errored[0].error == "cannot identify image"

        favorites = catalog.list_entries(user_override="favorite")
        assert [e.rel_path for e in favorites] == ["a.jpg"]

        excluded = catalog.list_entries(excluded=True)
        assert [e.rel_path for e in excluded] == ["b.jpg"]


def test_cache_pruning_prevents_path_traversal_and_removes_stale_entries(tmp_path: Path) -> None:
    outside_secret = tmp_path / "outside_secret.jpg"
    outside_secret.write_bytes(b"\xff\xd8secret\xff\xd9")

    cache_dir = tmp_path / "data" / "cache"
    db_path = tmp_path / "data" / "catalog.db"

    keep_src = _save_jpeg(tmp_path / "lib" / "keep.jpg", size=(800, 600))
    drop_src = _save_jpeg(tmp_path / "lib" / "drop.jpg", size=(800, 600))
    keep_photo = _make_photo(keep_src, "keep.jpg")
    drop_photo = _make_photo(drop_src, "drop.jpg")

    with PhotoCatalog(db_path, cache_dir=cache_dir) as catalog:
        keep_cached = catalog.ensure_cached(keep_photo)
        drop_cached = catalog.ensure_cached(drop_photo)
        catalog.checkpoint_analysis(_make_analysis(keep_photo))
        catalog.checkpoint_analysis(_make_analysis(drop_photo))

        # Add an orphan cached JPEG not tracked in DB
        orphan = cache_dir / "deadbeef00-orphan.jpg"
        orphan.write_bytes(b"\xff\xd8orphan\xff\xd9")

        # Add a symlink inside cache_dir pointing outside cache_dir
        escape_link = cache_dir / "escape_link.jpg"
        escape_link.symlink_to(outside_secret)

        # Explicitly test PhotoCache.prune_names with traversal payloads
        removed_direct = catalog.cache.prune_names(
            [
                "../../outside_secret.jpg",
                str(outside_secret),
                "escape_link.jpg",
                keep_cached.name,
            ],
            keep_names={keep_cached.name},
        )
        assert removed_direct == []
        assert outside_secret.exists()
        assert escape_link.is_symlink()
        assert keep_cached.exists()

        # Simulate a tampered DB row whose local_cache_name attempts directory traversal
        conn = sqlite3.connect(db_path)
        try:
            conn.execute(
                """
                INSERT INTO photos (
                    rel_path, local_cache_name, schema_version, analyzer_version, updated_at
                ) VALUES (?, ?, ?, ?, ?)
                """,
                (
                    "tampered.jpg",
                    "../../outside_secret.jpg",
                    CATALOG_SCHEMA_VERSION,
                    1,
                    datetime.now(UTC).isoformat(),
                ),
            )
            conn.commit()
        finally:
            conn.close()

        removed = catalog.prune_missing({"keep.jpg"})
        assert drop_cached.name in removed
        assert orphan.name in removed
        assert keep_cached.exists()
        assert not drop_cached.exists()
        assert not orphan.exists()
        assert outside_secret.exists()
        assert catalog.get("keep.jpg") is not None
        assert catalog.get("drop.jpg") is None
        assert catalog.get("tampered.jpg") is None


def test_catalog_module_has_no_cli_or_ml_imports() -> None:
    catalog_path = Path(__file__).resolve().parents[1] / "src" / "photo_app" / "catalog.py"
    tree = ast.parse(catalog_path.read_text(encoding="utf-8"))

    imported_modules: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported_modules.add(alias.name)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported_modules.add(node.module)

    forbidden_prefixes = ("photo_app.cli", "onnxruntime", "torch", "transformers", "timm")
    for mod in imported_modules:
        assert not any(
            mod == prefix or mod.startswith(f"{prefix}.") for prefix in forbidden_prefixes
        ), f"Forbidden import in catalog.py: {mod}"
    # Sanity check sqlite3 stdlib is used
    assert "sqlite3" in imported_modules
    assert "sqlite3" in sys.stdlib_module_names


def test_catalog_entry_properties_and_pil_source_does_not_mutate_input(tmp_path: Path) -> None:
    cache = PhotoCache(tmp_path / "cache")
    caller_img = Image.new("RGB", (2400, 1200), (10, 20, 30))
    try:
        local_name, width, height = cache.write_normalized(caller_img, "pano.jpg")
        assert caller_img.size == (2400, 1200)  # caller's image untouched
        assert (width, height) == (1920, 960)
        assert cache.is_valid("pano.jpg") is True
        assert (cache.cache_dir / local_name).is_file()
    finally:
        caller_img.close()

    with pytest.raises(ValueError, match="max_long_side"):
        PhotoCache(tmp_path / "bad1", max_long_side=0)
    with pytest.raises(ValueError, match="jpeg_quality"):
        PhotoCache(tmp_path / "bad2", jpeg_quality=101)

    empty_entry = CatalogEntry(
        rel_path="a.jpg",
        local_cache_name="abc-a.jpg",
        etag=None,
        mtime=1.0,
        size=100,
        schema_version=1,
        analyzer_version=1,
    )
    assert empty_entry.scores == {}
    assert empty_entry.exclusion_scores == {}
    assert empty_entry.classification is None
    assert empty_entry.fingerprint == PhotoFingerprint(size=100, mtime=1.0, etag=None)

    classified_entry = CatalogEntry(
        rel_path="a.jpg",
        local_cache_name="abc-a.jpg",
        etag='"e1"',
        mtime=1.0,
        size=100,
        schema_version=1,
        analyzer_version=1,
        categories=("pets",),
        scores={"pets": 0.9},
        model_version="clip-v1",
    )
    reconstructed = classified_entry.classification
    assert reconstructed is not None
    assert reconstructed.top_category == "pets"
    assert reconstructed.model_version == "clip-v1"


def test_catalog_edge_cases_missing_rows_errored_reuse_and_db_check_constraint(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "catalog.db"
    src = _save_jpeg(tmp_path / "err.jpg", size=(400, 300))
    photo = _make_photo(src, "err.jpg", etag='"e1"')

    with PhotoCatalog(db_path) as catalog:
        assert catalog.db_path == db_path
        assert catalog.cache.cache_dir == db_path.parent / "cache"

        # Unknown rel_path raises KeyError on update operations
        with pytest.raises(KeyError, match="missing.jpg"):
            catalog.checkpoint_stage2("missing.jpg", ClassificationResult(model_version="v1"))
        with pytest.raises(KeyError, match="missing.jpg"):
            catalog.set_user_override("missing.jpg", "favorite")
        with pytest.raises(KeyError, match="missing.jpg"):
            catalog.record_display("missing.jpg")

        # Errored photo is never treated as reusable even if cached JPEG exists
        catalog.ensure_cached(photo)
        catalog.checkpoint_analysis(_make_analysis(photo, error="corrupt decode"))
        assert catalog.is_stage1_reusable("err.jpg", photo.fingerprint) is False

        # Re-check valid entry + schema_version invalidation
        catalog.checkpoint_analysis(_make_analysis(photo))
        assert catalog.is_stage1_reusable("err.jpg", photo.fingerprint) is True
        assert (
            catalog.is_stage1_reusable(
                "err.jpg", photo.fingerprint, schema_version=CATALOG_SCHEMA_VERSION + 1
            )
            is False
        )

    # SQLite CHECK constraint rejects invalid user_override directly at DB level
    conn = sqlite3.connect(db_path)
    try:
        with pytest.raises(sqlite3.IntegrityError):
            conn.execute(
                "UPDATE photos SET user_override = 'invalid_value' WHERE rel_path = 'err.jpg'"
            )
    finally:
        conn.close()


def test_catalog_persists_gps_and_location_and_migrates_v1_database(tmp_path: Path) -> None:
    assert CATALOG_SCHEMA_VERSION >= 2

    # 1. Fresh DB round-trips latitude, longitude, and resolved location
    fresh_db = tmp_path / "fresh" / "catalog.db"
    src = _save_jpeg(tmp_path / "lib" / "2026" / "05" / "st_ives.jpg", size=(1600, 1200))
    photo = _make_photo(src, "2026/05/st_ives.jpg", etag='"gps-1"')
    analysis = PhotoAnalysis(
        photo=photo,
        exif=ExifMetadata(
            captured_at=datetime(2026, 5, 15, 14, 30, 0),
            width=1600,
            height=1200,
            latitude=50.2125,
            longitude=-5.48,
        ),
        quality=QualityReport(width=1600, height=1200, luma=130.0, sharpness=320.0),
        dhash=0x1234567890ABCDEF,
    )
    with PhotoCatalog(fresh_db) as catalog:
        saved = catalog.checkpoint_analysis(analysis, location="St Ives, United Kingdom")
        assert saved.latitude == pytest.approx(50.2125)
        assert saved.longitude == pytest.approx(-5.48)
        assert saved.location == "St Ives, United Kingdom"

        loaded = catalog.get("2026/05/st_ives.jpg")
        assert loaded is not None
        assert loaded.latitude == pytest.approx(50.2125)
        assert loaded.longitude == pytest.approx(-5.48)
        assert loaded.location == "St Ives, United Kingdom"

    # 2. Pre-existing v1 catalog.db migrates cleanly to v2 without losing overrides or history
    legacy_db = tmp_path / "legacy" / "catalog.db"
    legacy_db.parent.mkdir(parents=True, exist_ok=True)
    from photo_app.catalog import _MIGRATION_V1_SQL

    conn = sqlite3.connect(legacy_db)
    try:
        conn.execute(
            "CREATE TABLE schema_migrations (version INTEGER PRIMARY KEY, applied_at TEXT NOT NULL)"
        )
        for stmt in _MIGRATION_V1_SQL.split(";"):
            if stmt.strip():
                conn.execute(stmt)
        now_iso = datetime.now(UTC).isoformat()
        conn.execute("INSERT INTO schema_migrations VALUES (1, ?)", (now_iso,))
        conn.execute(
            """
            INSERT INTO photos (
                rel_path, local_cache_name, etag, mtime, size,
                schema_version, analyzer_version, width, height,
                user_override, override_note, show_count, updated_at
            ) VALUES (?, ?, ?, ?, ?, 1, 1, 1920, 1200, 'favorite', 'keep me', 3, ?)
            """,
            ("legacy.jpg", "abc-legacy.jpg", '"e0"', 100.0, 500, now_iso),
        )
        conn.commit()
    finally:
        conn.close()

    with PhotoCatalog(legacy_db) as migrated:
        assert migrated.schema_version() == CATALOG_SCHEMA_VERSION
        row = migrated.get("legacy.jpg")
        assert row is not None
        assert row.user_override == "favorite"
        assert row.override_note == "keep me"
        assert row.show_count == 3
        assert row.latitude is None
        assert row.longitude is None
        assert row.location is None
        assert row.interest_score is None


def test_catalog_persists_interest_score_and_migrates_v2_schema(tmp_path: Path) -> None:
    from photo_app.catalog import _MIGRATION_V1_SQL, _MIGRATION_V2_SQL

    # 1. Pre-existing v2 catalog.db migrates cleanly to v3 without losing data
    v2_db = tmp_path / "v2" / "catalog.db"
    v2_db.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(v2_db)
    try:
        conn.execute(
            "CREATE TABLE schema_migrations (version INTEGER PRIMARY KEY, applied_at TEXT NOT NULL)"
        )
        for sql_block in (_MIGRATION_V1_SQL, _MIGRATION_V2_SQL):
            for stmt in sql_block.split(";"):
                if stmt.strip():
                    conn.execute(stmt)
        now_iso = datetime.now(UTC).isoformat()
        conn.execute("INSERT INTO schema_migrations VALUES (1, ?)", (now_iso,))
        conn.execute("INSERT INTO schema_migrations VALUES (2, ?)", (now_iso,))
        conn.execute(
            """
            INSERT INTO photos (
                rel_path, local_cache_name, etag, mtime, size,
                schema_version, analyzer_version, width, height,
                latitude, longitude, location, updated_at
            ) VALUES (?, ?, ?, ?, ?, 2, 1, 1920, 1200, 50.2, -5.4, 'St Ives, UK', ?)
            """,
            ("v2_photo.jpg", "abc-v2.jpg", '"e2"', 100.0, 500, now_iso),
        )
        conn.commit()
    finally:
        conn.close()

    with PhotoCatalog(v2_db) as catalog:
        assert catalog.schema_version() == CATALOG_SCHEMA_VERSION
        existing = catalog.get("v2_photo.jpg")
        assert existing is not None
        assert existing.location == "St Ives, UK"
        assert existing.interest_score is None

        # 2. checkpoint_stage2 persists interest_score cleanly
        updated = catalog.checkpoint_stage2(
            "v2_photo.jpg",
            ClassificationResult(
                categories=("landscape_nature",),
                scores={"landscape_nature": 0.42},
                interest_score=0.84,
                model_version="clip-vit-b32-int8:v1",
            ),
        )
        assert updated.interest_score == pytest.approx(0.84)
        assert updated.classification is not None
        assert updated.classification.interest_score == pytest.approx(0.84)

        # 3. checkpoint_analysis persists interest_score from PhotoAnalysis.classification
        img_path = _save_jpeg(tmp_path / "mundane.jpg", (1920, 1200))
        photo = Photo(
            path=img_path,
            rel_path="2026/mundane.jpg",
            fingerprint=PhotoFingerprint(size=img_path.stat().st_size, mtime=200.0),
        )
        analysis = PhotoAnalysis(
            photo=photo,
            exif=ExifMetadata(width=1920, height=1200),
            quality=QualityReport(width=1920, height=1200, luma=120.0, sharpness=250.0),
            dhash=0x1234,
            classification=ClassificationResult(
                categories=(),
                interest_score=0.18,
                model_version="clip-vit-b32-int8:v1",
            ),
        )
        saved = catalog.checkpoint_analysis(analysis)
        assert saved.interest_score == pytest.approx(0.18)
        reloaded = catalog.get("2026/mundane.jpg")
        assert reloaded is not None
        assert reloaded.interest_score == pytest.approx(0.18)
