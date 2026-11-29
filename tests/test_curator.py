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
    user_override: str | None = None,
    last_shown_at: datetime | None = None,
    show_count: int = 0,
    embedding: tuple[float, ...] | None = None,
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
        user_override=user_override,  # type: ignore[arg-type]
        last_shown_at=last_shown_at,
        show_count=show_count,
        embedding=embedding,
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
