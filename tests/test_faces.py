"""Unit tests for face/smile detection protocol, v4 catalog migration, and >60% curator gate."""

from __future__ import annotations

import ast
import sqlite3
from datetime import date, datetime
from pathlib import Path

import pytest
from PIL import Image

from photo_app.analyzers.faces import (
    FaceBox,
    FaceSmileAnalyzer,
    OnnxFaceSmileAnalyzer,
    OnnxFaceSmileConfig,
)
from photo_app.catalog import CATALOG_SCHEMA_VERSION, PhotoCache, PhotoCatalog
from photo_app.cli import build_publish_parser
from photo_app.curator import CurationConfig, CuratorCandidate, select_slides
from photo_app.models import (
    DEFAULT_MIN_SMILE_RATIO,
    FaceSummary,
    Photo,
    PhotoAnalysis,
    QualityReport,
)
from photo_app.pipeline import PhotoPipeline


def _make_image(path: Path, size: tuple[int, int] = (160, 120)) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", size, (120, 140, 160)).save(path, format="JPEG")
    return path


def _candidate(
    rel_path: str,
    *,
    face_count: int | None = None,
    smiling_count: int | None = None,
    user_override: str | None = None,
    dhash: int = 0,
    day_offset: int = 0,
) -> CuratorCandidate:
    return CuratorCandidate(
        rel_path=rel_path,
        width=2000,
        height=1250,
        captured_at=datetime(2026, 6, 1 + day_offset, 12, 0, 0),
        luma=128.0,
        sharpness=50.0,
        dhash=dhash,
        user_override=user_override,  # type: ignore[arg-type]
        face_count=face_count,
        smiling_count=smiling_count,
    )


def test_face_summary_validation_and_threshold_boundaries() -> None:
    assert DEFAULT_MIN_SMILE_RATIO == 0.6

    with pytest.raises(ValueError, match="face_count"):
        FaceSummary(face_count=-1, smiling_count=0)
    with pytest.raises(ValueError, match="smiling_count"):
        FaceSummary(face_count=2, smiling_count=-1)
    with pytest.raises(ValueError, match="cannot exceed"):
        FaceSummary(face_count=2, smiling_count=3)

    assert FaceSummary(face_count=0, smiling_count=0).smile_ratio is None
    assert FaceSummary(face_count=0, smiling_count=0).passes_smile_threshold(0.6) is True
    assert FaceSummary(face_count=1, smiling_count=0).passes_smile_threshold(0.6) is False
    assert FaceSummary(face_count=1, smiling_count=1).passes_smile_threshold(0.6) is True
    assert FaceSummary(face_count=2, smiling_count=1).passes_smile_threshold(0.6) is False
    assert FaceSummary(face_count=3, smiling_count=2).passes_smile_threshold(0.6) is True
    assert FaceSummary(face_count=5, smiling_count=3).passes_smile_threshold(0.6) is False
    assert FaceSummary(face_count=5, smiling_count=4).passes_smile_threshold(0.6) is True


def test_onnx_face_smile_analyzer_filters_small_boxes_and_prefers_cache(tmp_path: Path) -> None:
    original = _make_image(tmp_path / "photos" / "group.jpg", size=(200, 200))
    cache = PhotoCache(tmp_path / "cache")
    cache.ensure_cached(original, "group.jpg")

    seen_scores = iter([0.9, 0.2, 0.85, 0.95])
    boxes: list[FaceBox] = [
        (10, 10, 70, 70),  # 60x60 -> smiling (0.9)
        (80, 10, 140, 70),  # 60x60 -> not smiling (0.2)
        (10, 80, 70, 140),  # 60x60 -> smiling (0.85)
        (150, 150, 170, 170),  # 20x20 -> ignored (< min_face_size=32)
        (100, 100, 100, 150),  # 0 width -> ignored
    ]
    analyzer = OnnxFaceSmileAnalyzer(
        detector=lambda _img: boxes,
        smile_scorer=lambda _crop: next(seen_scores),
        config=OnnxFaceSmileConfig(min_face_size=32, smile_threshold=0.5),
        cache=cache,
        backend_version="fake-face-v1",
    )
    assert isinstance(analyzer, FaceSmileAnalyzer)

    photo = Photo(path=original, rel_path="group.jpg")
    assert analyzer.resolve_image_path(photo) == cache.path_for("group.jpg")

    summary = analyzer.analyze(photo)
    assert summary == FaceSummary(face_count=3, smiling_count=2, backend_version="fake-face-v1")
    assert summary.passes_smile_threshold(0.6) is True


def test_faces_module_has_no_top_level_ml_imports() -> None:
    faces_path = (
        Path(__file__).resolve().parents[1] / "src" / "photo_app" / "analyzers" / "faces.py"
    )
    tree = ast.parse(faces_path.read_text(encoding="utf-8"))
    forbidden = {"onnxruntime", "numpy", "torch", "transformers", "cv2"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert alias.name.split(".")[0] not in forbidden
        elif isinstance(node, ast.ImportFrom) and node.module is not None:
            assert node.module.split(".")[0] not in forbidden


def test_curator_enforces_strict_gt_60_percent_smile_ratio_by_default() -> None:
    cfg = CurationConfig()
    assert cfg.min_smile_ratio == 0.6

    candidates = [
        _candidate("no_people.jpg", face_count=0, smiling_count=0, dhash=0x0001, day_offset=0),
        _candidate(
            "unanalyzed.jpg", face_count=None, smiling_count=None, dhash=0x00F1, day_offset=1
        ),
        _candidate("one_sad.jpg", face_count=1, smiling_count=0, dhash=0x0F01, day_offset=2),
        _candidate("one_smile.jpg", face_count=1, smiling_count=1, dhash=0xF001, day_offset=3),
        _candidate("half.jpg", face_count=2, smiling_count=1, dhash=0x0FF0, day_offset=4),
        _candidate("two_of_three.jpg", face_count=3, smiling_count=2, dhash=0xFF00, day_offset=5),
        _candidate("exact_60.jpg", face_count=5, smiling_count=3, dhash=0x00FF, day_offset=6),
        _candidate("four_of_five.jpg", face_count=5, smiling_count=4, dhash=0xAAAA, day_offset=7),
        _candidate(
            "fav_override.jpg",
            face_count=2,
            smiling_count=0,
            user_override="favorite",
            dhash=0x5555,
            day_offset=8,
        ),
        _candidate(
            "excl_override.jpg",
            face_count=2,
            smiling_count=2,
            user_override="exclude",
            dhash=0x3333,
            day_offset=9,
        ),
    ]

    selection = select_slides(candidates, today=date(2026, 6, 30), config=cfg)
    kept_names = {name for slide in selection.slides for name in slide.names}
    assert kept_names == {
        "no_people.jpg",
        "unanalyzed.jpg",
        "one_smile.jpg",
        "two_of_three.jpg",
        "four_of_five.jpg",
        "fav_override.jpg",
    }
    assert selection.rejected["low_smile_ratio"] == 3
    assert selection.rejected["user_excluded"] == 1

    # Disabling the smile gate admits the low-smile-ratio photos
    disabled = select_slides(
        candidates,
        today=date(2026, 6, 30),
        config=CurationConfig(min_smile_ratio=None),
    )
    assert disabled.rejected["low_smile_ratio"] == 0
    assert len(disabled.slides) == 9


def test_catalog_migrates_v3_to_v4_preserving_rows_overrides_and_history(tmp_path: Path) -> None:
    db_path = tmp_path / "catalog.db"
    # Build a synthetic v3 database without face columns
    conn = sqlite3.connect(db_path)
    conn.execute(
        "CREATE TABLE schema_migrations (version INTEGER PRIMARY KEY, applied_at TEXT NOT NULL)"
    )
    conn.executemany(
        "INSERT INTO schema_migrations (version, applied_at) VALUES (?, ?)",
        [
            (1, "2026-01-01T00:00:00+00:00"),
            (2, "2026-02-01T00:00:00+00:00"),
            (3, "2026-03-01T00:00:00+00:00"),
        ],
    )
    conn.execute(
        """
        CREATE TABLE photos (
            rel_path TEXT PRIMARY KEY,
            local_cache_name TEXT,
            etag TEXT,
            mtime REAL,
            size INTEGER,
            schema_version INTEGER NOT NULL,
            analyzer_version INTEGER NOT NULL DEFAULT 1,
            width INTEGER,
            height INTEGER,
            captured_at TEXT,
            luma REAL,
            sharpness REAL,
            sharpness_weight REAL,
            dhash TEXT,
            admission_status TEXT,
            reject_reason TEXT,
            needs_backdrop INTEGER NOT NULL DEFAULT 0,
            cluster_id INTEGER,
            is_cluster_representative INTEGER NOT NULL DEFAULT 1,
            error TEXT,
            categories TEXT NOT NULL DEFAULT '[]',
            tags TEXT NOT NULL DEFAULT '[]',
            scores TEXT NOT NULL DEFAULT '{}',
            exclusions TEXT NOT NULL DEFAULT '[]',
            exclusion_scores TEXT NOT NULL DEFAULT '{}',
            excluded INTEGER NOT NULL DEFAULT 0,
            model_version TEXT,
            user_override TEXT,
            override_note TEXT,
            last_shown_at TEXT,
            show_count INTEGER NOT NULL DEFAULT 0,
            updated_at TEXT NOT NULL,
            latitude REAL,
            longitude REAL,
            location TEXT,
            interest_score REAL
        )
        """
    )
    conn.execute(
        """
        INSERT INTO photos (
            rel_path, schema_version, width, height, luma, sharpness, dhash,
            admission_status, user_override, override_note, last_shown_at,
            show_count, updated_at, interest_score
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            "legacy.jpg",
            3,
            2000,
            1250,
            120.0,
            40.0,
            "0000000000000001",
            "admitted",
            "favorite",
            "keep this",
            "2026-06-01T03:15:00+00:00",
            7,
            "2026-06-01T03:15:00+00:00",
            0.82,
        ),
    )
    conn.commit()
    conn.close()

    with PhotoCatalog(db_path) as catalog:
        assert catalog.schema_version() == CATALOG_SCHEMA_VERSION == 4
        entry = catalog.get("legacy.jpg")
        assert entry is not None
        assert entry.user_override == "favorite"
        assert entry.override_note == "keep this"
        assert entry.show_count == 7
        assert entry.last_shown_at == datetime.fromisoformat("2026-06-01T03:15:00+00:00")
        assert entry.interest_score == 0.82
        assert entry.faces is None

        updated = catalog.checkpoint_faces(
            "legacy.jpg",
            FaceSummary(face_count=5, smiling_count=3, backend_version="onnx-face-smile-v1"),
        )
        assert updated.faces == FaceSummary(
            face_count=5, smiling_count=3, backend_version="onnx-face-smile-v1"
        )
        assert updated.user_override == "favorite"
        assert updated.show_count == 7

        # Full PhotoAnalysis round-trip with faces
        p = Photo(path=tmp_path / "new.jpg", rel_path="new.jpg")
        analysis = PhotoAnalysis(
            photo=p,
            quality=QualityReport(width=2000, height=1250, luma=130.0, sharpness=60.0),
            dhash=0x1234,
            faces=FaceSummary(face_count=2, smiling_count=2, backend_version="onnx-face-smile-v1"),
        )
        saved = catalog.checkpoint_analysis(analysis)
        assert saved.faces == FaceSummary(
            face_count=2, smiling_count=2, backend_version="onnx-face-smile-v1"
        )


def test_pipeline_invokes_optional_face_analyzer(tmp_path: Path) -> None:
    photo_path = _make_image(tmp_path / "a.jpg", size=(1200, 800))

    class _FakeFaceAnalyzer:
        @property
        def backend_version(self) -> str:
            return "fake-v1"

        def analyze(self, photo: Photo) -> FaceSummary:
            return FaceSummary(face_count=4, smiling_count=3, backend_version="fake-v1")

    pipeline = PhotoPipeline(face_analyzer=_FakeFaceAnalyzer())
    results = pipeline.analyze_directory(tmp_path)
    assert len(results) == 1
    assert results[0].photo.path == photo_path
    assert results[0].faces == FaceSummary(face_count=4, smiling_count=3, backend_version="fake-v1")


def test_publish_parser_smile_flags() -> None:
    parser = build_publish_parser()
    defaults = parser.parse_args(["--source-dir", "/tmp/p", "--output-dir", "/tmp/o"])
    assert defaults.min_smile_ratio == 0.6
    assert defaults.disable_smile_filter is False

    custom = parser.parse_args(
        ["--source-dir", "/tmp/p", "--output-dir", "/tmp/o", "--min-smile-ratio", "0.75"]
    )
    assert custom.min_smile_ratio == 0.75

    disabled = parser.parse_args(
        ["--source-dir", "/tmp/p", "--output-dir", "/tmp/o", "--disable-smile-filter"]
    )
    assert disabled.disable_smile_filter is True
