"""Unit tests for daily Waveshare 10-inch photo curator."""

from __future__ import annotations

import ast
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import pytest

from photo_app.catalog import CatalogEntry
from photo_app.curator import (
    DEFAULT_PAIR_MAX_GAP_SECONDS,
    DEFAULT_PAIR_MIN_SIMILARITY,
    CurationConfig,
    CuratorCandidate,
    Selection,
    Slide,
    day_order,
    score_candidate,
    select_slides,
)


def _cand(
    rel_path: str,
    *,
    width: int = 1920,
    height: int = 1200,
    captured_at: datetime | None = datetime(2026, 6, 15, 12, 0, 0),
    luma: float = 128.0,
    sharpness: float = 300.0,
    dhash: int = 0,
    categories: tuple[str, ...] = (),
    exclusions: tuple[str, ...] = (),
    excluded: bool = False,
    interest_score: float | None = None,
    user_override: str | None = None,
    last_shown_at: datetime | None = None,
    show_count: int = 0,
    embedding: tuple[float, ...] | None = None,
    latitude: float | None = None,
    longitude: float | None = None,
    location: str | None = None,
) -> CuratorCandidate:
    return CuratorCandidate(
        rel_path=rel_path,
        width=width,
        height=height,
        captured_at=captured_at,
        luma=luma,
        sharpness=sharpness,
        dhash=dhash,
        categories=categories,
        exclusions=exclusions,
        excluded=excluded,
        interest_score=interest_score,
        user_override=user_override,  # type: ignore[arg-type]
        last_shown_at=last_shown_at,
        show_count=show_count,
        embedding=embedding,
        latitude=latitude,
        longitude=longitude,
        location=location,
    )


def test_score_candidate_combines_recency_exposure_anniversary_category_and_cooldown() -> None:
    today = date(2026, 6, 15)
    cfg = CurationConfig(
        category_weights={"family": 1.4, "travel": 1.2},
        favorite_boost=1.5,
        rotation_cooldown_days=7,
        recently_shown_penalty=0.7,
    )

    recent = _cand("a.jpg", captured_at=datetime(2026, 6, 15, 10, 0), luma=120.0)
    old = _cand("b.jpg", captured_at=datetime(2024, 12, 15, 10, 0), luma=120.0)
    assert score_candidate(recent, today=today, sharpness_weight=1.0, config=cfg) > score_candidate(
        old, today=today, sharpness_weight=1.0, config=cfg
    )

    # Exposure curve penalizes underexposed/overexposed photos vs neutral [70, 190]
    dark = _cand("dark.jpg", captured_at=datetime(2026, 6, 15, 10, 0), luma=10.0)
    bright = _cand("bright.jpg", captured_at=datetime(2026, 6, 15, 10, 0), luma=250.0)
    s_neutral = score_candidate(recent, today=today, sharpness_weight=1.0, config=cfg)
    assert score_candidate(dark, today=today, sharpness_weight=1.0, config=cfg) < s_neutral
    assert score_candidate(bright, today=today, sharpness_weight=1.0, config=cfg) < s_neutral

    # "On This Month" anniversary boost peaks for prior years on the same month/day
    anniv = _cand("anniv.jpg", captured_at=datetime(2024, 6, 15, 10, 0), luma=120.0)
    non_anniv = _cand("non_anniv.jpg", captured_at=datetime(2024, 5, 15, 10, 0), luma=120.0)
    assert score_candidate(anniv, today=today, sharpness_weight=1.0, config=cfg) > score_candidate(
        non_anniv, today=today, sharpness_weight=1.0, config=cfg
    )

    # Preferred category multiplier & favorite boost
    fam = _cand("fam.jpg", captured_at=datetime(2026, 6, 15, 10, 0), categories=("family",))
    s_fam = score_candidate(fam, today=today, sharpness_weight=1.0, config=cfg)
    assert s_fam == pytest.approx(s_neutral * 1.4)

    fav = _cand("fav.jpg", captured_at=datetime(2026, 6, 15, 10, 0), user_override="favorite")
    assert score_candidate(fav, today=today, sharpness_weight=1.0, config=cfg) == pytest.approx(
        s_neutral * 1.5
    )

    # Recently shown cooldown penalty
    shown_yesterday = _cand(
        "shown.jpg",
        captured_at=datetime(2026, 6, 15, 10, 0),
        last_shown_at=datetime(2026, 6, 14, 18, 0, tzinfo=UTC),
        show_count=1,
    )
    assert score_candidate(
        shown_yesterday, today=today, sharpness_weight=1.0, config=cfg
    ) == pytest.approx(s_neutral * 0.7)


def test_select_slides_enforces_semantic_exclusions_and_user_overrides() -> None:
    today = date(2026, 6, 15)
    cfg = CurationConfig(
        excluded_labels=frozenset({"receipt", "document"}),
        category_weights={"family": 1.5},
    )

    candidates = [
        _cand("keep.jpg", dhash=0x0001, categories=("family",)),
        _cand("receipt.jpg", dhash=0x00FF, exclusions=("receipt",), excluded=True),
        _cand("flagged.jpg", dhash=0x0F0F, excluded=True),
        _cand("user_hide.jpg", dhash=0xF00F, user_override="exclude"),
        # User favorite explicitly overrides a false-positive ML exclusion!
        _cand(
            "user_fav_saved.jpg",
            dhash=0xFFFF,
            exclusions=("receipt",),
            excluded=True,
            user_override="favorite",
        ),
    ]

    selection = select_slides(candidates, today=today, config=cfg)
    selected_names = {name for slide in selection.slides for name in slide.names}
    assert selected_names == {"keep.jpg", "user_fav_saved.jpg"}
    assert selection.rejected["semantic_excluded"] == 2
    assert selection.rejected["user_excluded"] == 1


def test_select_slides_burst_dedup_recent_reserve_and_day_ceiling() -> None:
    today = date(2026, 6, 20)
    cfg = CurationConfig(day_ceiling=2, recent_reserve=3, slide_cap=20)

    # Burst duplicate + 2 more distinct photos on an old day (3 unique -> capped at day_ceiling=2).
    old_day = datetime(2025, 1, 10, 12, 0, 0)
    candidates: list[CuratorCandidate] = [
        # Burst pair (same dhash, 10s apart): sharp_rep should win
        _cand("old/burst_blur.jpg", captured_at=old_day, sharpness=100.0, dhash=0x1111),
        _cand(
            "old/burst_sharp.jpg",
            captured_at=old_day + timedelta(seconds=10),
            sharpness=500.0,
            dhash=0x1111,
        ),
        # Two more distinct photos on old_day (spread dhashes)
        _cand(
            "old/other_1.jpg",
            captured_at=old_day + timedelta(hours=1),
            sharpness=400.0,
            dhash=0x00FF00FF00FF00FF,
        ),
        _cand(
            "old/other_2.jpg",
            captured_at=old_day + timedelta(hours=2),
            sharpness=200.0,
            dhash=0xFFFF0000FFFF0000,
        ),
    ]
    # 3 newest unique photos on the same recent day -> all 3 survive via RECENT_RESERVE=3.
    recent_day = datetime(2026, 6, 20, 9, 0, 0)
    for idx, dh in enumerate((0x0F0F0F0F0F0F0F0F, 0xF0F0F0F0F0F0F0F0, 0x0000FFFFFFFF0000)):
        candidates.append(
            _cand(
                f"recent/r{idx}.jpg",
                captured_at=recent_day + timedelta(hours=idx),
                sharpness=250.0,
                dhash=dh,
            )
        )

    selection = select_slides(candidates, today=today, config=cfg)
    selected_names = {name for slide in selection.slides for name in slide.names}

    assert selection.rejected["duplicate"] == 1
    assert selection.rejected["day_ceiling"] == 1  # old/other_2.jpg dropped by day_ceiling=2
    assert "old/burst_sharp.jpg" in selected_names
    assert "old/burst_blur.jpg" not in selected_names
    assert {"recent/r0.jpg", "recent/r1.jpg", "recent/r2.jpg"}.issubset(selected_names)


def test_select_slides_pairs_compatible_portraits_and_routes_unpaired_to_backdrop() -> None:
    today = date(2026, 6, 15)
    dt = datetime(2026, 6, 10, 14, 0, 0)
    candidates = [
        # Two compatible portraits (same folder, same aspect 0.75) -> pair
        _cand("trip/p1.jpg", width=1200, height=1600, captured_at=dt, dhash=0x0000000000000001),
        _cand(
            "trip/p2.jpg",
            width=1200,
            height=1600,
            captured_at=dt + timedelta(hours=2),
            dhash=0xFFFFFFFFFFFFFFFF,
        ),
        # Third portrait far away in another folder & 30 days earlier -> unpaired -> backdrop
        _cand(
            "other/solo_portrait.jpg",
            width=1200,
            height=1600,
            captured_at=dt - timedelta(days=30),
            dhash=0x0F0F0F0F0F0F0F0F,
        ),
        # Standard 16:10 1920x1200 landscape -> single
        _cand(
            "trip/landscape.jpg",
            width=1920,
            height=1200,
            captured_at=dt + timedelta(hours=3),
            dhash=0xF0F0F0F0F0F0F0F0,
        ),
    ]

    selection = select_slides(candidates, today=today)
    by_kind = {slide.kind: slide for slide in selection.slides}
    assert set(by_kind.keys()) == {"pair", "backdrop", "single"}
    assert by_kind["pair"].names == ("trip/p1.jpg", "trip/p2.jpg")
    assert by_kind["backdrop"].names == ("other/solo_portrait.jpg",)
    assert by_kind["single"].names == ("trip/landscape.jpg",)


def test_day_order_is_deterministic_and_separates_burst_clusters() -> None:
    # 5 slides from cluster 0 + 4 slides from distinct clusters (pigeonhole feasible: 5 <= (9+1)//2)
    slides = tuple(
        [
            Slide(
                key=f"c0_{i}.jpg",
                kind="single",
                names=(f"c0_{i}.jpg",),
                captured_at=datetime(2026, 6, 1, 10, i),
                score=1.0 - i * 0.05,
                cluster=0,
            )
            for i in range(5)
        ]
        + [
            Slide(
                key=f"other_{i}.jpg",
                kind="single",
                names=(f"other_{i}.jpg",),
                captured_at=datetime(2026, 6, 2, 10, i),
                score=0.9 - i * 0.05,
                cluster=i + 1,
            )
            for i in range(4)
        ]
    )
    selection = Selection(slides=slides, rejected={}, days_covered=2, days_total=2)

    order_a = day_order(selection, seed=date(2026, 6, 15))
    order_b = day_order(selection, seed=date(2026, 6, 15))
    assert order_a == order_b
    assert set(order_a) == {s.key for s in slides}

    cluster_by_key = {s.key: s.cluster for s in slides}
    for left_key, right_key in zip(order_a, order_a[1:], strict=False):
        assert cluster_by_key[left_key] != cluster_by_key[right_key]


def test_curator_candidate_from_catalog_entry() -> None:
    entry = CatalogEntry(
        rel_path="2026/beach.jpg",
        local_cache_name="0123456789-beach.jpg",
        etag='"e1"',
        mtime=1700000000.0,
        size=1024,
        schema_version=1,
        analyzer_version=1,
        width=1920,
        height=1200,
        captured_at=datetime(2026, 6, 1, 10, 0),
        luma=135.0,
        sharpness=420.0,
        dhash=0x12345678,
        admission_status="admitted",
        categories=("travel",),
        exclusions=(),
        excluded=False,
        user_override="favorite",
        last_shown_at=datetime(2026, 5, 1, 8, 0, tzinfo=UTC),
        show_count=2,
    )
    cand = CuratorCandidate.from_catalog_entry(entry)
    assert cand is not None
    assert cand.rel_path == "2026/beach.jpg"
    assert cand.categories == ("travel",)
    assert cand.user_override == "favorite"
    assert cand.show_count == 2

    # Errored or incomplete catalog entry returns None
    errored = CatalogEntry(
        rel_path="bad.jpg",
        local_cache_name=None,
        etag=None,
        mtime=None,
        size=None,
        schema_version=1,
        analyzer_version=1,
        error="decode failed",
    )
    assert CuratorCandidate.from_catalog_entry(errored) is None


def test_pairing_uses_capture_moment_not_folder_membership_for_yyyy_mm_folders() -> None:
    """Regression for #33: same-folder YYYY/MM portraits 3 days apart must NOT pair."""
    assert DEFAULT_PAIR_MAX_GAP_SECONDS == 7200.0
    assert DEFAULT_PAIR_MIN_SIMILARITY == 0.75

    today = date(2026, 9, 20)
    t0 = datetime(2026, 9, 12, 18, 0, 0)
    candidates = [
        # +0 min & +40 min in 2026/09 -> pair
        _cand(
            "2026/09/dinner_1.jpg",
            width=1200,
            height=1600,
            captured_at=t0,
            dhash=0x0000000000000001,
        ),
        _cand(
            "2026/09/dinner_2.jpg",
            width=1200,
            height=1600,
            captured_at=t0 + timedelta(minutes=40),
            dhash=0xFFFFFFFFFFFFFFFF,
        ),
        # +3 days in the same 2026/09 folder -> must NOT pair with another distant shot
        _cand(
            "2026/09/battery_spec.jpg",
            width=1200,
            height=1600,
            captured_at=t0 + timedelta(days=3),
            dhash=0x0F0F0F0F0F0F0F0F,
        ),
        _cand(
            "2026/09/later_week.jpg",
            width=1200,
            height=1600,
            captured_at=t0 + timedelta(days=6),
            dhash=0xF0F0F0F0F0F0F0F0,
        ),
    ]

    selection = select_slides(candidates, today=today)
    pairs = [s for s in selection.slides if s.kind == "pair"]
    backdrops = [s for s in selection.slides if s.kind == "backdrop"]

    assert len(pairs) == 1
    assert pairs[0].names == ("2026/09/dinner_1.jpg", "2026/09/dinner_2.jpg")
    assert {s.names[0] for s in backdrops} == {
        "2026/09/battery_spec.jpg",
        "2026/09/later_week.jpg",
    }

    # Deterministic across repeated invocations
    assert select_slides(candidates, today=today) == selection


def test_pairing_boundary_cross_folder_midnight_and_undated_paths() -> None:
    today = date(2026, 9, 20)
    # 1. Cross-folder same-day portraits 45 min apart -> pair
    # 2. Same-folder portraits 2h01m apart -> NOT paired
    # 3. Same-folder portraits 1h apart across midnight (23:30 + 00:30) -> pair
    # 4. Two undated portraits in the same folder -> NOT paired (safe fallback to backdrop)
    candidates = [
        _cand(
            "2026/TripA/p1.jpg",
            width=1200,
            height=1600,
            captured_at=datetime(2026, 9, 10, 10, 0, 0),
            dhash=0x0001000100010001,
        ),
        _cand(
            "2026/TripB/p2.jpg",
            width=1200,
            height=1600,
            captured_at=datetime(2026, 9, 10, 10, 45, 0),
            dhash=0x1000100010001000,
        ),
        _cand(
            "2026/Gap/early.jpg",
            width=1200,
            height=1600,
            captured_at=datetime(2026, 9, 11, 10, 0, 0),
            dhash=0x00FF00FF00FF00FF,
        ),
        _cand(
            "2026/Gap/late.jpg",
            width=1200,
            height=1600,
            captured_at=datetime(2026, 9, 11, 12, 1, 0),
            dhash=0xFF00FF00FF00FF00,
        ),
        _cand(
            "2026/Midnight/before.jpg",
            width=1200,
            height=1600,
            captured_at=datetime(2026, 9, 12, 23, 30, 0),
            dhash=0x0F000F000F000F00,
        ),
        _cand(
            "2026/Midnight/after.jpg",
            width=1200,
            height=1600,
            captured_at=datetime(2026, 9, 13, 0, 30, 0),
            dhash=0xF00FF00FF00FF00F,
        ),
        _cand(
            "2026/Undated/u1.jpg",
            width=1200,
            height=1600,
            captured_at=None,
            dhash=0x1111222233334444,
        ),
        _cand(
            "2026/Undated/u2.jpg",
            width=1200,
            height=1600,
            captured_at=None,
            dhash=0x5555666677778888,
        ),
    ]

    selection = select_slides(candidates, today=today)
    pair_sets = {s.names for s in selection.slides if s.kind == "pair"}
    backdrop_names = {s.names[0] for s in selection.slides if s.kind == "backdrop"}

    assert pair_sets == {
        ("2026/TripA/p1.jpg", "2026/TripB/p2.jpg"),
        ("2026/Midnight/after.jpg", "2026/Midnight/before.jpg"),
    }
    assert backdrop_names == {
        "2026/Gap/early.jpg",
        "2026/Gap/late.jpg",
        "2026/Undated/u1.jpg",
        "2026/Undated/u2.jpg",
    }


def test_pairing_embedding_similarity_gate_rejects_unrelated_and_keeps_cohesive() -> None:
    today = date(2026, 9, 20)
    t0 = datetime(2026, 9, 12, 19, 0, 0)

    # 1. Time-adjacent (+15 min) unrelated shots with cosine 0.0 (< 0.75) -> NOT paired
    unrelated = [
        _cand(
            "2026/09/dinner.jpg",
            width=1200,
            height=1600,
            captured_at=t0,
            dhash=0x0000000000000001,
            embedding=(1.0, 0.0, 0.0),
        ),
        _cand(
            "2026/09/document.jpg",
            width=1200,
            height=1600,
            captured_at=t0 + timedelta(minutes=15),
            dhash=0xFFFFFFFFFFFFFFFF,
            embedding=(0.0, 1.0, 0.0),
        ),
    ]
    sel_unrelated = select_slides(unrelated, today=today)
    assert all(s.kind == "backdrop" for s in sel_unrelated.slides)
    assert len(sel_unrelated.slides) == 2

    # 2. Time-adjacent (+15 min) cohesive shots with cosine ~0.96 (>= 0.75) -> paired
    cohesive = [
        _cand(
            "2026/09/dinner_a.jpg",
            width=1200,
            height=1600,
            captured_at=t0,
            dhash=0x0000000000000001,
            embedding=(0.9, 0.4359, 0.0),
        ),
        _cand(
            "2026/09/dinner_b.jpg",
            width=1200,
            height=1600,
            captured_at=t0 + timedelta(minutes=15),
            dhash=0xFFFFFFFFFFFFFFFF,
            embedding=(0.98, 0.199, 0.0),
        ),
    ]
    sel_cohesive = select_slides(cohesive, today=today)
    assert len(sel_cohesive.slides) == 1
    assert sel_cohesive.slides[0].kind == "pair"
    assert sel_cohesive.slides[0].names == ("2026/09/dinner_a.jpg", "2026/09/dinner_b.jpg")

    # 3. Missing embedding on one side degrades gracefully (gate skipped -> paired by time)
    partial = [
        _cand(
            "2026/09/p1.jpg",
            width=1200,
            height=1600,
            captured_at=t0,
            dhash=0x0000000000000001,
            embedding=(1.0, 0.0, 0.0),
        ),
        _cand(
            "2026/09/p2.jpg",
            width=1200,
            height=1600,
            captured_at=t0 + timedelta(minutes=15),
            dhash=0xFFFFFFFFFFFFFFFF,
            embedding=None,
        ),
    ]
    sel_partial = select_slides(partial, today=today)
    assert len(sel_partial.slides) == 1
    assert sel_partial.slides[0].kind == "pair"


def test_curation_config_validates_pairing_thresholds() -> None:
    with pytest.raises(ValueError, match="pair_max_gap_seconds"):
        CurationConfig(pair_max_gap_seconds=-1.0)
    with pytest.raises(ValueError, match="pair_min_similarity"):
        CurationConfig(pair_min_similarity=1.5)
    with pytest.raises(ValueError, match="pair_min_similarity"):
        CurationConfig(pair_min_similarity=-1.5)
    with pytest.raises(ValueError, match="location_cluster_radius_km"):
        CurationConfig(location_cluster_radius_km=-5.0)
    with pytest.raises(ValueError, match="location_run_max_len"):
        CurationConfig(location_run_max_len=0)


def test_from_catalog_entry_carries_gps_and_location() -> None:
    entry = CatalogEntry(
        rel_path="2026/05/st_ives.jpg",
        local_cache_name="abc-st_ives.jpg",
        etag='"e1"',
        mtime=1700000000.0,
        size=1024,
        schema_version=2,
        analyzer_version=1,
        width=1920,
        height=1200,
        captured_at=datetime(2026, 5, 15, 14, 0, 0),
        luma=120.0,
        sharpness=300.0,
        dhash=0x1234,
        latitude=50.2125,
        longitude=-5.48,
        location="St Ives, United Kingdom",
    )
    cand = CuratorCandidate.from_catalog_entry(entry)
    assert cand is not None
    assert cand.latitude == pytest.approx(50.2125)
    assert cand.longitude == pytest.approx(-5.48)
    assert cand.location == "St Ives, United Kingdom"


def test_haversine_and_location_clustering_bounds_radius_and_falls_back_to_label() -> None:
    from photo_app.curator import haversine_km

    # St Ives (50.2125, -5.4800) to Carbis Bay (50.1975, -5.4650) is ~2 km
    assert haversine_km(50.2125, -5.4800, 50.1975, -5.4650) == pytest.approx(2.0, abs=0.5)
    # St Ives to Edinburgh (55.9533, -3.1883) is ~655 km
    assert haversine_km(50.2125, -5.4800, 55.9533, -3.1883) > 600.0

    today = date(2026, 6, 20)
    candidates = [
        _cand(
            "2022/05/st_ives.jpg",
            captured_at=datetime(2022, 5, 15, 12, 0),
            dhash=0x0000000000000001,
            latitude=50.2125,
            longitude=-5.4800,
            location="St Ives, United Kingdom",
        ),
        _cand(
            "2026/05/carbis_bay.jpg",
            captured_at=datetime(2026, 5, 18, 12, 0),
            dhash=0x00000000FFFFFFFF,
            latitude=50.1975,
            longitude=-5.4650,
            location="St Ives, United Kingdom",
        ),
        _cand(
            "2026/05/edinburgh.jpg",
            captured_at=datetime(2026, 5, 19, 12, 0),
            dhash=0xFFFFFFFF00000000,
            latitude=55.9533,
            longitude=-3.1883,
            location="Edinburgh, United Kingdom",
        ),
        # No GPS, but matching resolved location label joins the St Ives cluster
        _cand(
            "2023/08/st_ives_label_only.jpg",
            captured_at=datetime(2023, 8, 10, 12, 0),
            dhash=0x0F0F0F0F0F0F0F0F,
            location="st ives, united kingdom",
        ),
        # Neither GPS nor location -> location_cluster is None
        _cand(
            "2024/01/no_loc.jpg",
            captured_at=datetime(2024, 1, 5, 12, 0),
            dhash=0xF0F0F0F0F0F0F0F0,
        ),
    ]
    sel = select_slides(
        candidates, today=today, config=CurationConfig(location_cluster_radius_km=15.0)
    )
    by_key = {slide.key: slide for slide in sel.slides}
    assert by_key["2022/05/st_ives.jpg"].location_cluster is not None
    assert (
        by_key["2022/05/st_ives.jpg"].location_cluster
        == by_key["2026/05/carbis_bay.jpg"].location_cluster
    )
    assert (
        by_key["2023/08/st_ives_label_only.jpg"].location_cluster
        == by_key["2022/05/st_ives.jpg"].location_cluster
    )
    assert (
        by_key["2026/05/edinburgh.jpg"].location_cluster
        != by_key["2022/05/st_ives.jpg"].location_cluster
    )
    assert by_key["2024/01/no_loc.jpg"].location_cluster is None

    # Disabling spatial radius (0.0) leaves GPS-only candidates unclustered
    gps_only = [
        _cand(
            "a.jpg",
            captured_at=datetime(2022, 5, 15, 12, 0),
            dhash=0x0001,
            latitude=50.2125,
            longitude=-5.4800,
        ),
        _cand(
            "b.jpg",
            captured_at=datetime(2026, 5, 18, 12, 0),
            dhash=0xFFFF,
            latitude=50.1975,
            longitude=-5.4650,
        ),
    ]
    sel_disabled = select_slides(
        gps_only, today=today, config=CurationConfig(location_cluster_radius_km=0.0)
    )
    assert all(slide.location_cluster is None for slide in sel_disabled.slides)


def test_day_order_groups_same_location_slides_into_bounded_chronological_runs() -> None:
    today = date(2026, 6, 20)
    # 2 St Ives landscapes across years (2022 & 2026) + 2 Edinburgh trip slides + 3 distant cities
    candidates = [
        _cand(
            "st_ives_2022.jpg",
            captured_at=datetime(2022, 5, 15, 12, 0),
            dhash=0x0000000000000001,
            latitude=50.2125,
            longitude=-5.4800,
        ),
        _cand(
            "st_ives_2026.jpg",
            captured_at=datetime(2026, 5, 18, 12, 0),
            dhash=0x000000000000FFFF,
            latitude=50.2000,
            longitude=-5.4700,
        ),
        _cand(
            "edinburgh_day1.jpg",
            captured_at=datetime(2025, 8, 10, 12, 0),
            dhash=0x00000000FFFF0000,
            latitude=55.9533,
            longitude=-3.1883,
        ),
        _cand(
            "edinburgh_day2.jpg",
            captured_at=datetime(2025, 8, 12, 12, 0),
            dhash=0x0000FFFF00000000,
            latitude=55.9480,
            longitude=-3.1999,
        ),
        _cand(
            "paris.jpg",
            captured_at=datetime(2024, 4, 1, 12, 0),
            dhash=0xFFFF000000000000,
            latitude=48.8566,
            longitude=2.3522,
        ),
        _cand(
            "rome.jpg",
            captured_at=datetime(2023, 9, 1, 12, 0),
            dhash=0x0F0F0F0F0F0F0F0F,
            latitude=41.9028,
            longitude=12.4964,
        ),
        _cand(
            "tokyo.jpg",
            captured_at=datetime(2023, 11, 1, 12, 0),
            dhash=0xF0F0F0F0F0F0F0F0,
            latitude=35.6762,
            longitude=139.6503,
        ),
    ]
    sel = select_slides(candidates, today=today)
    order = day_order(sel, seed=today, location_run_max_len=3)
    assert order == day_order(sel, seed=today, location_run_max_len=3)  # deterministic
    assert set(order) == {s.key for s in sel.slides}

    # St Ives 2022 & 2026 are adjacent and chronological (2022 -> 2026)
    idx_2022 = order.index("st_ives_2022.jpg")
    idx_2026 = order.index("st_ives_2026.jpg")
    assert idx_2026 == idx_2022 + 1

    # Edinburgh day1 & day2 (similar time) are adjacent and chronological
    idx_ed1 = order.index("edinburgh_day1.jpg")
    idx_ed2 = order.index("edinburgh_day2.jpg")
    assert idx_ed2 == idx_ed1 + 1

    # High-volume home location stays bounded by location_run_max_len (max 3 consecutive)
    home_slides = [
        Slide(
            key=f"home_{i}.jpg",
            kind="single",
            names=(f"home_{i}.jpg",),
            captured_at=datetime(2021 + (i % 5), 1 + (i % 12), 10, 12, 0),
            score=1.0 - i * 0.02,
            cluster=i,
            location_cluster=0,
        )
        for i in range(9)
    ]
    away_slides = [
        Slide(
            key=f"away_{i}.jpg",
            kind="single",
            names=(f"away_{i}.jpg",),
            captured_at=datetime(2025, 1 + i, 15, 12, 0),
            score=0.95 - i * 0.03,
            cluster=100 + i,
            location_cluster=i + 1,
        )
        for i in range(6)
    ]
    mixed = Selection(
        slides=tuple(home_slides + away_slides),
        rejected={},
        days_covered=15,
        days_total=15,
    )
    bounded_order = day_order(mixed, seed=today, location_run_max_len=3)
    by_key = {s.key: s for s in mixed.slides}
    max_run = 0
    cur_run = 0
    prev_loc: int | None = None
    for key in bounded_order:
        loc = by_key[key].location_cluster
        if loc is not None and loc == prev_loc:
            cur_run += 1
        else:
            cur_run = 1
            prev_loc = loc
        max_run = max(max_run, cur_run)
    assert max_run <= 3


def test_select_slides_cross_year_and_nearby_time_location_pairing_respects_ceilings() -> None:
    today = date(2026, 6, 20)
    # 1. Cross-year same-location portraits with similar embeddings pair (2022 -> 2026)
    cross_year = [
        _cand(
            "Trips/st_ives_2026.jpg",
            width=1200,
            height=1600,
            captured_at=datetime(2026, 5, 18, 15, 0),
            dhash=0x0000000000000001,
            embedding=(0.98, 0.199, 0.0),
            latitude=50.2125,
            longitude=-5.4800,
            location="St Ives, United Kingdom",
        ),
        _cand(
            "Archive/st_ives_2022.jpg",
            width=1200,
            height=1600,
            captured_at=datetime(2022, 5, 15, 14, 0),
            dhash=0xFFFFFFFFFFFFFFFF,
            embedding=(0.9, 0.4359, 0.0),
            latitude=50.1975,
            longitude=-5.4650,
            location="St Ives, United Kingdom",
        ),
        # Distant portrait in Edinburgh stays unpaired backdrop
        _cand(
            "Trips/edinburgh_2024.jpg",
            width=1200,
            height=1600,
            captured_at=datetime(2024, 5, 16, 12, 0),
            dhash=0x0F0F0F0F0F0F0F0F,
            embedding=(0.95, 0.3122, 0.0),
            latitude=55.9533,
            longitude=-3.1883,
            location="Edinburgh, United Kingdom",
        ),
    ]
    sel = select_slides(cross_year, today=today)
    pairs = [s for s in sel.slides if s.kind == "pair"]
    backdrops = [s for s in sel.slides if s.kind == "backdrop"]
    assert len(pairs) == 1
    assert pairs[0].names == ("Archive/st_ives_2022.jpg", "Trips/st_ives_2026.jpg")
    assert [b.names for b in backdrops] == [("Trips/edinburgh_2024.jpg",)]

    # Disabling cross-year location pairing keeps them as separate backdrops
    sel_no_cross = select_slides(
        cross_year,
        today=today,
        config=CurationConfig(allow_cross_year_location_pairs=False),
    )
    assert all(s.kind == "backdrop" for s in sel_no_cross.slides)

    # 2. Same-day portraits taken 600 km apart (both geotagged) do NOT pair
    distant_same_day = [
        _cand(
            "2026/05/morning_st_ives.jpg",
            width=1200,
            height=1600,
            captured_at=datetime(2026, 5, 18, 9, 0),
            dhash=0x0000000000000001,
            latitude=50.2125,
            longitude=-5.4800,
        ),
        _cand(
            "2026/05/morning_edinburgh.jpg",
            width=1200,
            height=1600,
            captured_at=datetime(2026, 5, 18, 10, 30),
            dhash=0xFFFFFFFFFFFFFFFF,
            latitude=55.9533,
            longitude=-3.1883,
        ),
    ]
    sel_distant = select_slides(distant_same_day, today=today)
    assert all(s.kind == "backdrop" for s in sel_distant.slides)

    # 3. Same-location portraits crossing midnight in different folders DO pair within 2h
    midnight_same_loc = [
        _cand(
            "FolderA/late.jpg",
            width=1200,
            height=1600,
            captured_at=datetime(2026, 5, 18, 23, 30),
            dhash=0x0000000000000001,
            latitude=50.2125,
            longitude=-5.4800,
        ),
        _cand(
            "FolderB/early.jpg",
            width=1200,
            height=1600,
            captured_at=datetime(2026, 5, 19, 0, 15),
            dhash=0xFFFFFFFFFFFFFFFF,
            latitude=50.2100,
            longitude=-5.4790,
        ),
    ]
    sel_midnight = select_slides(midnight_same_loc, today=today)
    assert len(sel_midnight.slides) == 1
    assert sel_midnight.slides[0].kind == "pair"

    # 4. Same-location similar-time photos still obey day_ceiling and month_share_ceiling
    same_day_loc = [
        _cand(
            f"2024/05/shot_{i}.jpg",
            captured_at=datetime(2024, 5, 15, 8 + i * 2, 0),
            dhash=0x0000000000000001 << (i * 10),
            latitude=50.2125,
            longitude=-5.4800,
        )
        for i in range(6)
    ]
    sel_day_capped = select_slides(
        same_day_loc,
        today=today,
        config=CurationConfig(
            day_ceiling=2,
            recent_reserve=0,
            slide_cap=10,
            month_share_ceiling=1.0,
        ),
    )
    assert len(sel_day_capped.slides) == 2
    assert sel_day_capped.rejected["day_ceiling"] == 4

    same_month_loc = [
        _cand(
            f"2024/05/day_{d}.jpg",
            captured_at=datetime(2024, 5, 1 + d, 12, 0),
            dhash=0x0000000000000001 << (d * 10),
            latitude=50.2125,
            longitude=-5.4800,
        )
        for d in range(6)
    ]
    sel_month_capped = select_slides(
        same_month_loc,
        today=today,
        config=CurationConfig(
            day_ceiling=5,
            recent_reserve=0,
            slide_cap=10,
            month_share_ceiling=0.2,
        ),
    )
    assert len(sel_month_capped.slides) == 2
    assert sel_month_capped.rejected["month_share"] == 4

    # 5. Anchor-based clustering prevents long-distance single-linkage chaining (0 -> 12 -> 24 km)
    chain = [
        _cand(
            "c0.jpg",
            captured_at=datetime(2024, 1, 1, 12, 0),
            dhash=0x0001,
            latitude=50.0,
            longitude=0.0,
        ),
        _cand(
            "c1.jpg",
            captured_at=datetime(2024, 2, 1, 12, 0),
            dhash=0x00FF,
            latitude=50.108,
            longitude=0.0,
        ),
        _cand(
            "c2.jpg",
            captured_at=datetime(2024, 3, 1, 12, 0),
            dhash=0xFF00,
            latitude=50.216,
            longitude=0.0,
        ),
    ]
    sel_chain = select_slides(
        chain, today=today, config=CurationConfig(location_cluster_radius_km=15.0)
    )
    chain_by_key = {s.key: s for s in sel_chain.slides}
    assert chain_by_key["c0.jpg"].location_cluster == chain_by_key["c1.jpg"].location_cluster
    assert chain_by_key["c2.jpg"].location_cluster != chain_by_key["c0.jpg"].location_cluster

    # 6. Non-GPS slides produce identical day_order regardless of location_run_max_len
    no_gps = [
        _cand(
            f"2024/0{i}/plain_{i}.jpg", captured_at=datetime(2024, i, 10, 12, 0), dhash=i * 0x1111
        )
        for i in range(1, 7)
    ]
    sel_plain = select_slides(no_gps, today=today)
    assert all(s.location_cluster is None for s in sel_plain.slides)
    assert day_order(sel_plain, seed=today, location_run_max_len=1) == day_order(
        sel_plain, seed=today, location_run_max_len=3
    )


def test_cross_year_pairing_requires_visual_similarity_embeddings() -> None:
    today = date(2026, 11, 30)

    def _pair_candidates(
        emb_2025: tuple[float, ...] | None,
        emb_2026: tuple[float, ...] | None,
    ) -> list[CuratorCandidate]:
        return [
            _cand(
                "2025/09/sunset.jpg",
                width=1200,
                height=1600,
                captured_at=datetime(2025, 9, 30, 6, 56, 46),
                dhash=0x0000000000000001,
                embedding=emb_2025,
                latitude=51.4337,
                longitude=-0.9228,
                location="Earley, United Kingdom",
            ),
            _cand(
                "2026/11/kitchen.jpg",
                width=1200,
                height=1600,
                captured_at=datetime(2026, 11, 21, 19, 46, 30),
                dhash=0xFFFFFFFFFFFFFFFF,
                embedding=emb_2026,
                latitude=51.4543,
                longitude=-0.9781,
                location="Reading, United Kingdom",
            ),
        ]

    # 1. Both embeddings absent -> do NOT pair cross-year (remain separate backdrops)
    sel_none = select_slides(_pair_candidates(None, None), today=today)
    assert len(sel_none.slides) == 2
    assert all(s.kind == "backdrop" for s in sel_none.slides)

    # 2. Only one side has an embedding -> do NOT pair cross-year
    sel_one_sided = select_slides(_pair_candidates((1.0, 0.0, 0.0), None), today=today)
    assert len(sel_one_sided.slides) == 2
    assert all(s.kind == "backdrop" for s in sel_one_sided.slides)

    # 3. Both have embeddings, but cosine similarity < pair_min_similarity -> do NOT pair
    sel_dissimilar = select_slides(
        _pair_candidates((1.0, 0.0, 0.0), (0.0, 1.0, 0.0)),
        today=today,
    )
    assert len(sel_dissimilar.slides) == 2
    assert all(s.kind == "backdrop" for s in sel_dissimilar.slides)

    # 4. Both have embeddings with cosine similarity >= pair_min_similarity -> pair chronologically
    sel_similar = select_slides(
        _pair_candidates((0.9, 0.4359, 0.0), (0.98, 0.199, 0.0)),
        today=today,
    )
    assert len(sel_similar.slides) == 1
    assert sel_similar.slides[0].kind == "pair"
    assert sel_similar.slides[0].names == ("2025/09/sunset.jpg", "2026/11/kitchen.jpg")


def test_curator_filters_utilitarian_exclusions_and_demotes_or_filters_mundane_snapshots() -> None:
    today = date(2026, 6, 20)
    captured = datetime(2026, 6, 10, 12, 0, 0)

    # 1. Default CurationConfig excludes expanded utilitarian labels (receipt, product_label, etc.)
    utilitarian = [
        _cand("receipt.jpg", captured_at=captured, dhash=0x0001, exclusions=("receipt",)),
        _cand(
            "battery_plate.jpg",
            captured_at=captured,
            dhash=0x00FF,
            exclusions=("product_label",),
        ),
        _cand("screen.jpg", captured_at=captured, dhash=0x0F0F, exclusions=("screenshot",)),
        _cand(
            "meter.jpg",
            captured_at=captured,
            dhash=0xF0F0,
            exclusions=("reference_snapshot",),
        ),
        _cand(
            "garden_scenic.jpg",
            captured_at=captured,
            dhash=0xFFFF,
            categories=("landscape_nature",),
            interest_score=0.88,
        ),
    ]
    sel_util = select_slides(utilitarian, today=today)
    assert [s.key for s in sel_util.slides] == ["garden_scenic.jpg"]
    assert sel_util.rejected["semantic_excluded"] == 4

    # 2. Mundane low-interest snapshot is demoted below wall-worthy photo of similar subject,
    # survives when min_interest_score is None, and is filtered when below min_interest_score
    # (unless boosted by user_override="favorite").
    scenic_plant = _cand(
        "botanical_garden.jpg",
        captured_at=captured,
        dhash=0x1111,
        interest_score=0.86,
    )
    window_plant = _cand(
        "window_plant.jpg",
        captured_at=captured,
        dhash=0xEEEE,
        interest_score=0.14,
    )
    fav_window_plant = _cand(
        "fav_window_plant.jpg",
        captured_at=captured,
        dhash=0xFFFF_0000_AAAA_5555,
        interest_score=0.14,
        user_override="favorite",
    )

    score_scenic = score_candidate(scenic_plant, today=today, sharpness_weight=1.0)
    score_mundane = score_candidate(window_plant, today=today, sharpness_weight=1.0)
    assert score_scenic > score_mundane

    sel_soft = select_slides([scenic_plant, window_plant], today=today)
    assert {s.key for s in sel_soft.slides} == {"botanical_garden.jpg", "window_plant.jpg"}
    scores_by_key = {s.key: s.score for s in sel_soft.slides}
    assert scores_by_key["botanical_garden.jpg"] > scores_by_key["window_plant.jpg"]

    sel_floor = select_slides(
        [scenic_plant, window_plant, fav_window_plant],
        today=today,
        config=CurationConfig(min_interest_score=0.40),
    )
    assert {s.key for s in sel_floor.slides} == {"botanical_garden.jpg", "fav_window_plant.jpg"}
    assert sel_floor.rejected["low_interest"] == 1

    # 3. Positive category weights boost wall-worthy categories
    family_photo = _cand(
        "family.jpg",
        captured_at=captured,
        dhash=0x2222,
        categories=("family_people",),
        interest_score=0.5,
    )
    uncat_photo = _cand(
        "uncat.jpg",
        captured_at=captured,
        dhash=0x4444,
        categories=(),
        interest_score=0.5,
    )
    assert score_candidate(family_photo, today=today, sharpness_weight=1.0) > score_candidate(
        uncat_photo, today=today, sharpness_weight=1.0
    )

    # 4. Stage 2 disabled (interest_score=None, no categories/exclusions): identical to baseline
    plain_a = _cand("plain_a.jpg", captured_at=captured, dhash=0x1234)
    assert score_candidate(plain_a, today=today, sharpness_weight=1.0) == pytest.approx(
        score_candidate(
            plain_a,
            today=today,
            sharpness_weight=1.0,
            config=CurationConfig(category_weights={}, interest_weight=0.0),
        )
    )


def test_curator_and_renderer_have_no_cli_or_ml_imports() -> None:
    src_root = Path(__file__).resolve().parents[1] / "src" / "photo_app"
    forbidden = ("photo_app.cli", "onnxruntime", "torch", "transformers", "httpx")
    for name in ("curator.py", "renderer.py"):
        tree = ast.parse((src_root / name).read_text(encoding="utf-8"))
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
