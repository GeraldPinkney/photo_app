from __future__ import annotations

import ast
from datetime import date, datetime, timedelta
from pathlib import Path

import pytest
from PIL import Image, ImageDraw

from photo_app.analyzers.dedup import dhash
from photo_app.catalog import PhotoCatalog
from photo_app.curator import (
    DEFAULT_DEDUP_MAX_GAP_SECONDS as CURATOR_DEDUP_GAP,
)
from photo_app.curator import (
    DEFAULT_DEDUP_MAX_HAMMING as CURATOR_DEDUP_HAMMING,
)
from photo_app.curator import (
    CurationConfig,
    CuratorCandidate,
    select_slides,
)
from photo_app.dedup_calibration import (
    DEFAULT_SWEEP_GAP_SECONDS,
    DEFAULT_SWEEP_HAMMING,
    DedupSetting,
    find_marginal_clusters,
    format_marginal_clusters,
    format_sweep_table,
    load_candidates_from_catalog,
    load_candidates_from_directory,
    render_contact_sheets,
    sweep_dedup_settings,
)
from photo_app.models import (
    DEFAULT_DEDUP_MAX_GAP_SECONDS,
    DEFAULT_DEDUP_MAX_HAMMING,
    DeduplicationConfig,
    ExifMetadata,
    Photo,
    PhotoAnalysis,
    PhotoFingerprint,
    QualityReport,
)


def _cand(
    rel_path: str,
    *,
    captured_at: datetime | None,
    dhash_val: int,
    sharpness: float = 300.0,
    width: int = 1920,
    height: int = 1200,
    luma: float = 128.0,
) -> CuratorCandidate:
    return CuratorCandidate(
        rel_path=rel_path,
        width=width,
        height=height,
        captured_at=captured_at,
        luma=luma,
        sharpness=sharpness,
        dhash=dhash_val,
    )


def _write_textured_jpeg(
    path: Path,
    *,
    size: tuple[int, int] = (1600, 1200),
    base_color: tuple[int, int, int] = (60, 120, 180),
    captured_at: str | None = None,
    orientation: int | None = None,
    stripe_step: int = 40,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    img = Image.new("RGB", size, base_color)
    draw = ImageDraw.Draw(img)
    w, h = size
    for x in range(0, w, stripe_step):
        val = (base_color[0] + x) % 255
        draw.line([(x, 0), (x, h)], fill=(val, base_color[1], (base_color[2] + 60) % 255), width=6)
    exif = Image.Exif()
    if captured_at is not None:
        exif.get_ifd(0x8769)[36867] = captured_at
    if orientation is not None:
        exif[274] = orientation
    try:
        if captured_at is not None or orientation is not None:
            img.save(path, format="JPEG", quality=90, exif=exif)
        else:
            img.save(path, format="JPEG", quality=90)
    finally:
        img.close()


def test_default_dedup_constants_exposed_in_models_and_curator() -> None:
    cfg = DeduplicationConfig()
    assert cfg.max_hamming == DEFAULT_DEDUP_MAX_HAMMING == 12
    assert cfg.max_gap_seconds == pytest.approx(DEFAULT_DEDUP_MAX_GAP_SECONDS)
    assert CURATOR_DEDUP_HAMMING == DEFAULT_DEDUP_MAX_HAMMING
    assert CURATOR_DEDUP_GAP == DEFAULT_DEDUP_MAX_GAP_SECONDS
    assert 8 in DEFAULT_SWEEP_HAMMING
    assert 16 in DEFAULT_SWEEP_HAMMING
    assert 90.0 in DEFAULT_SWEEP_GAP_SECONDS


def test_sweep_dedup_settings_tracks_clusters_dups_day_ceiling_and_per_day_counts() -> None:
    today = date(2026, 12, 4)
    day1 = datetime(2026, 11, 28, 19, 0, 0)
    day2 = datetime(2026, 12, 2, 9, 0, 0)

    # Day 1 has:
    # - Tight burst (dH=2, dt=5s): a1, a2 -> always collapsed at H>=6, G>=60
    # - Marginal burst (dH=12, dt=120s): b1, b2 -> split at (8, 90), merged at (12, 180)
    # - Distinct shot (dH>=32): c1
    # Day 2 has:
    # - Distinct shot: d1
    # Plus 1 tiny rejected photo that should not enter admitted count.
    candidates = [
        _cand("2026/11/a1.jpg", captured_at=day1, dhash_val=0x0000000000000000, sharpness=200.0),
        _cand(
            "2026/11/a2.jpg",
            captured_at=day1 + timedelta(seconds=5),
            dhash_val=0x0000000000000003,  # Hamming 2
            sharpness=450.0,
        ),
        _cand(
            "2026/11/b1.jpg",
            captured_at=day1 + timedelta(minutes=10),
            dhash_val=0x0000FFFF00000000,
            sharpness=300.0,
        ),
        _cand(
            "2026/11/b2.jpg",
            captured_at=day1 + timedelta(minutes=12),  # dt=120s
            dhash_val=0x0000FFFF00000FFF,  # Hamming 12 from b1
            sharpness=500.0,
        ),
        _cand(
            "2026/11/c1.jpg",
            captured_at=day1 + timedelta(minutes=25),
            dhash_val=0xFFFF0000FFFF0000,
            sharpness=350.0,
        ),
        _cand("2026/12/d1.jpg", captured_at=day2, dhash_val=0x5555555555555555, sharpness=400.0),
        _cand(
            "2026/12/tiny.jpg",
            captured_at=day2,
            dhash_val=0x1111111111111111,
            width=400,
            height=300,
        ),
    ]

    base_config = CurationConfig(day_ceiling=2, recent_reserve=0, month_share_ceiling=1.0)
    settings = [
        DedupSetting(max_hamming=8, max_gap_seconds=90.0),
        DedupSetting(max_hamming=12, max_gap_seconds=180.0),
    ]
    rows = sweep_dedup_settings(candidates, settings, today=today, base_config=base_config)
    assert len(rows) == 2

    baseline_row, looser_row = rows
    assert baseline_row.admitted == 6
    assert baseline_row.dated_admitted == 6
    assert baseline_row.undated_admitted == 0
    assert baseline_row.duplicate_rejected == 1  # only a1/a2 collapsed
    assert baseline_row.clusters == 5
    assert baseline_row.multi_photo_clusters == 1
    assert baseline_row.per_day_counts == {"2026-11-28": 4, "2026-12-02": 1}
    assert baseline_row.max_photos_per_day == 4

    assert looser_row.admitted == 6
    assert looser_row.duplicate_rejected == 2  # a1/a2 AND b1/b2 collapsed
    assert looser_row.clusters == 4
    assert looser_row.multi_photo_clusters == 2
    assert looser_row.per_day_counts == {"2026-11-28": 3, "2026-12-02": 1}
    assert looser_row.max_photos_per_day == 3

    # Exact parity with select_slides() for both settings
    for row in rows:
        expected_sel = select_slides(
            candidates,
            today=today,
            config=CurationConfig(
                dedup=DeduplicationConfig(
                    max_hamming=row.setting.max_hamming,
                    max_gap_seconds=row.setting.max_gap_seconds,
                ),
                day_ceiling=2,
                recent_reserve=0,
                month_share_ceiling=1.0,
            ),
        )
        assert row.duplicate_rejected == expected_sel.rejected["duplicate"]
        assert row.day_ceiling_rejected == expected_sel.rejected["day_ceiling"]
        assert row.slides == len(expected_sel.slides)
        assert row.days_covered == expected_sel.days_covered
        assert row.days_total == expected_sel.days_total

    table = format_sweep_table(rows, baseline=settings[0], include_per_day_top=2)
    assert "*8" in table or "8*" in table or "* " in table
    assert "2026-11-28" in table


def test_sweep_dedup_preserves_dated_first_and_undated_non_bridging_invariant() -> None:
    today = date(2026, 12, 4)
    shared_hash = 0x0F0F0F0F0F0F0F0F
    candidates = [
        _cand("d1.jpg", captured_at=datetime(2025, 1, 1, 12, 0), dhash_val=shared_hash),
        _cand("d2.jpg", captured_at=datetime(2025, 1, 2, 12, 0), dhash_val=shared_hash),
        _cand("u1.jpg", captured_at=None, dhash_val=shared_hash),
    ]
    rows = sweep_dedup_settings(
        candidates,
        [DedupSetting(max_hamming=16, max_gap_seconds=300.0)],
        today=today,
    )
    row = rows[0]
    assert row.dated_admitted == 2
    assert row.undated_admitted == 1
    # Undated photo attaches to at most one dated cluster; d1 and d2 must remain separate clusters.
    assert row.clusters == 2
    assert row.duplicate_rejected == 1


def test_find_marginal_clusters_returns_only_newly_merged_clusters_with_metrics() -> None:
    day1 = datetime(2026, 11, 28, 19, 26, 56)
    candidates = [
        # Already merged in baseline (dH=1, dt=2s) -> NOT marginal
        _cand("already_1.jpg", captured_at=day1, dhash_val=0x0000000000000000, sharpness=100.0),
        _cand(
            "already_2.jpg",
            captured_at=day1 + timedelta(seconds=2),
            dhash_val=0x0000000000000001,
            sharpness=200.0,
        ),
        # Marginal burst (dH=16, dt=2s) -> split at (8, 90), merged at (16, 180)
        _cand(
            "marginal_a.jpg",
            captured_at=day1 + timedelta(minutes=5),
            dhash_val=0x00FF00FF00000000,
            sharpness=881.1,
        ),
        _cand(
            "marginal_b.jpg",
            captured_at=day1 + timedelta(minutes=5, seconds=2),
            dhash_val=0x00FF00FF0000FFFF,  # Hamming 16
            sharpness=822.7,
        ),
        # Solo distinct image -> NOT marginal
        _cand(
            "solo.jpg",
            captured_at=day1 + timedelta(minutes=20),
            dhash_val=0xAAAA5555AAAA5555,
            sharpness=500.0,
        ),
    ]

    marginal = find_marginal_clusters(
        candidates,
        baseline=DedupSetting(max_hamming=8, max_gap_seconds=90.0),
        target=DedupSetting(max_hamming=16, max_gap_seconds=180.0),
    )
    assert len(marginal) == 1
    cluster_info = marginal[0]
    assert len(cluster_info.baseline_cluster_ids) == 2
    assert cluster_info.max_pairwise_hamming == 16
    assert cluster_info.max_time_gap_seconds == pytest.approx(2.0)

    by_rel = {m.rel_path: m for m in cluster_info.members}
    assert set(by_rel) == {"marginal_a.jpg", "marginal_b.jpg"}
    assert by_rel["marginal_a.jpg"].is_representative is True
    assert by_rel["marginal_a.jpg"].hamming_to_rep == 0
    assert by_rel["marginal_b.jpg"].is_representative is False
    assert by_rel["marginal_b.jpg"].hamming_to_rep == 16
    assert by_rel["marginal_b.jpg"].gap_to_rep_seconds == pytest.approx(2.0)

    summary = format_marginal_clusters(marginal)
    assert "marginal_a.jpg" in summary
    assert "marginal_b.jpg" in summary
    assert "KEEP" in summary
    assert "DROP" in summary


def test_render_contact_sheets_handles_exif_orientation_and_missing_sources(tmp_path: Path) -> None:
    img_a = tmp_path / "src" / "a.jpg"
    img_b = tmp_path / "src" / "b.jpg"
    # Orientation=6 rotates a 1600x1200 stored raster to upright 1200x1600 portrait
    _write_textured_jpeg(img_a, size=(1600, 1200), orientation=6, base_color=(40, 100, 180))
    _write_textured_jpeg(img_b, size=(1600, 1200), orientation=6, base_color=(50, 110, 190))

    day1 = datetime(2026, 11, 28, 19, 26, 56)
    candidates = [
        _cand("a.jpg", captured_at=day1, dhash_val=0x0000000000000000, sharpness=900.0),
        _cand(
            "b.jpg",
            captured_at=day1 + timedelta(seconds=2),
            dhash_val=0x000000000000FFFF,
            sharpness=700.0,
        ),
        _cand(
            "missing.jpg",
            captured_at=day1 + timedelta(seconds=4),
            dhash_val=0x000000000000FFF0,
            sharpness=600.0,
        ),
    ]
    marginal = find_marginal_clusters(
        candidates,
        baseline=DedupSetting(max_hamming=8, max_gap_seconds=90.0),
        target=DedupSetting(max_hamming=16, max_gap_seconds=180.0),
    )
    out_dir = tmp_path / "sheets"
    written = render_contact_sheets(
        marginal,
        {"a.jpg": img_a, "b.jpg": img_b},  # missing.jpg intentionally absent
        out_dir,
    )
    assert len(written) == 1
    assert written[0].is_file()
    with Image.open(written[0]) as sheet:
        assert sheet.format == "JPEG"
        assert sheet.width > 600
        assert sheet.height > 200


def test_load_candidates_from_catalog_and_directory_are_read_only(tmp_path: Path) -> None:
    lib_dir = tmp_path / "photos"
    p1 = lib_dir / "2026" / "11" / "shot_1.jpg"
    p2 = lib_dir / "2026" / "11" / "shot_2.jpg"
    _write_textured_jpeg(
        p1,
        captured_at="2026:11:28 19:26:56",
        base_color=(60, 110, 160),
    )
    _write_textured_jpeg(
        p2,
        captured_at="2026:11:28 19:26:58",
        base_color=(65, 115, 165),
    )
    orig_mtimes = {p1: p1.stat().st_mtime_ns, p2: p2.stat().st_mtime_ns}

    dir_cands, dir_paths = load_candidates_from_directory(lib_dir)
    assert len(dir_cands) == 2
    assert set(dir_paths) == {"2026/11/shot_1.jpg", "2026/11/shot_2.jpg"}
    assert p1.stat().st_mtime_ns == orig_mtimes[p1]
    assert p2.stat().st_mtime_ns == orig_mtimes[p2]

    db_path = tmp_path / "state" / "catalog.db"
    with PhotoCatalog(db_path) as catalog:
        for cand in dir_cands:
            src_path = dir_paths[cand.rel_path]
            photo = Photo(
                path=src_path,
                rel_path=cand.rel_path,
                fingerprint=PhotoFingerprint(size=src_path.stat().st_size, mtime=1700000000.0),
            )
            cached = catalog.ensure_cached(photo)
            with Image.open(cached) as img:
                h_val = dhash(img)
            analysis = PhotoAnalysis(
                photo=Photo(path=cached, rel_path=cand.rel_path, fingerprint=photo.fingerprint),
                exif=ExifMetadata(
                    captured_at=cand.captured_at,
                    width=cand.width,
                    height=cand.height,
                ),
                quality=QualityReport(
                    width=cand.width,
                    height=cand.height,
                    luma=cand.luma,
                    sharpness=cand.sharpness,
                ),
                dhash=h_val,
            )
            catalog.checkpoint_analysis(analysis, local_cache_name=cached.name)

        cat_cands, cat_paths = load_candidates_from_catalog(catalog)
        assert len(cat_cands) == 2
        assert {c.rel_path for c in cat_cands} == {"2026/11/shot_1.jpg", "2026/11/shot_2.jpg"}
        assert all(path.is_file() for path in cat_paths.values())


def test_dedup_calibration_has_no_cli_or_ml_imports() -> None:
    src_path = Path(__file__).resolve().parents[1] / "src" / "photo_app" / "dedup_calibration.py"
    tree = ast.parse(src_path.read_text(encoding="utf-8"))
    forbidden = ("photo_app.cli", "onnxruntime", "torch", "transformers", "httpx")
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert not any(alias.name == f or alias.name.startswith(f"{f}.") for f in forbidden)
        elif isinstance(node, ast.ImportFrom) and node.module:
            assert not any(node.module == f or node.module.startswith(f"{f}.") for f in forbidden)
