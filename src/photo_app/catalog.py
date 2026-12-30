"""SQLite WAL incremental photo catalog and normalized 1920 px JPEG cache."""

from __future__ import annotations

import hashlib
import io
import json
import os
import re
import sqlite3
import tempfile
from collections.abc import Iterable, Mapping
from collections.abc import Set as AbstractSet
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath
from types import TracebackType
from typing import cast

from PIL import Image, ImageOps

from photo_app.analyzers.exif import register_heif_opener, to_rgb
from photo_app.models import (
    AdmissionStatus,
    ClassificationResult,
    FaceSummary,
    Photo,
    PhotoAnalysis,
    PhotoFingerprint,
    RejectReason,
    UserOverride,
)

CATALOG_SCHEMA_VERSION = 4
DEFAULT_ANALYZER_VERSION = 1
CACHE_MAX_LONG_SIDE = 1920
CACHE_JPEG_QUALITY = 90

_SAFE_STEM_RE = re.compile(r"[^A-Za-z0-9._-]+")
_VALID_USER_OVERRIDES: frozenset[str] = frozenset({"favorite", "exclude"})
_VALID_ADMISSION_STATUSES: frozenset[str] = frozenset({"admitted", "rejected", "error"})
_VALID_REJECT_REASONS: frozenset[str] = frozenset({"too_small", "aspect", "screenshot"})


def _validate_rel_path(rel_path: str) -> None:
    if not rel_path:
        raise ValueError("rel_path must be non-empty")
    if rel_path.startswith("/") or "\\" in rel_path:
        raise ValueError(f"rel_path must be a POSIX relative path: {rel_path!r}")
    if ".." in PurePosixPath(rel_path).parts:
        raise ValueError(f"rel_path must not traverse parent directories: {rel_path!r}")


def cache_name(rel_path: str) -> str:
    """Return a flat, collision-resistant cached JPEG filename for ``rel_path``."""
    _validate_rel_path(rel_path)
    digest = hashlib.sha1(rel_path.encode("utf-8")).hexdigest()[:10]
    name = PurePosixPath(rel_path).name
    head, dot, _ = name.rpartition(".")
    stem = head if (dot and head) else name
    safe_stem = _SAFE_STEM_RE.sub("_", stem).strip("._") or "photo"
    return f"{digest}-{safe_stem}.jpg"


def is_valid_cached_jpeg(path: Path) -> bool:
    """Verify in O(1) that ``path`` is a regular file bracketed by JPEG SOI/EOI markers."""
    try:
        if not path.is_file():
            return False
        st = path.stat()
    except OSError:
        return False
    if st.st_size < 4:
        return False
    try:
        with path.open("rb") as handle:
            head = handle.read(2)
            handle.seek(-2, os.SEEK_END)
            tail = handle.read(2)
    except OSError:
        return False
    return head == b"\xff\xd8" and tail == b"\xff\xd9"


def _normalize_image(
    source: Path | bytes | Image.Image,
    *,
    max_long_side: int,
) -> Image.Image:
    """Decode/orient upright, flatten alpha onto black RGB, and downscale long side only."""
    if isinstance(source, Image.Image):
        rgb = to_rgb(source)
        working = source.copy() if rgb is source else rgb
        working.thumbnail((max_long_side, max_long_side), Image.Resampling.LANCZOS)
        return working

    register_heif_opener()
    opened: Image.Image = (
        Image.open(io.BytesIO(source)) if isinstance(source, bytes) else Image.open(source)
    )
    transposed: Image.Image | None = None
    rgb_img: Image.Image | None = None
    try:
        transposed = ImageOps.exif_transpose(opened)
        rgb_img = to_rgb(transposed)
        rgb_img.load()
        working = opened.copy() if rgb_img is opened else rgb_img
        working.thumbnail((max_long_side, max_long_side), Image.Resampling.LANCZOS)
        return working
    finally:
        if transposed is not None and transposed is not opened and transposed is not rgb_img:
            transposed.close()
        opened.close()


class PhotoCache:
    """Manages normalized 1920 px local JPEG render/inference sources on disk."""

    def __init__(
        self,
        cache_dir: Path,
        *,
        max_long_side: int = CACHE_MAX_LONG_SIDE,
        jpeg_quality: int = CACHE_JPEG_QUALITY,
    ) -> None:
        if max_long_side <= 0:
            raise ValueError("max_long_side must be positive")
        if not (1 <= jpeg_quality <= 100):
            raise ValueError("jpeg_quality must be between 1 and 100")
        self._cache_dir = cache_dir
        self._max_long_side = max_long_side
        self._jpeg_quality = jpeg_quality

    @property
    def cache_dir(self) -> Path:
        """Directory holding normalized cached JPEG files."""
        return self._cache_dir

    def path_for(self, rel_path: str) -> Path:
        """Return the cache file path corresponding to ``rel_path``."""
        return self._cache_dir / cache_name(rel_path)

    def is_valid(self, rel_path: str) -> bool:
        """Return True when the cached JPEG for ``rel_path`` passes O(1) SOI/EOI checks."""
        return is_valid_cached_jpeg(self.path_for(rel_path))

    def write_normalized(
        self,
        source: Path | bytes | Image.Image,
        rel_path: str,
    ) -> tuple[str, int, int]:
        """Normalize ``source`` and atomically write its cached JPEG.

        Returns ``(local_cache_name, width, height)`` of the written cached JPEG.
        """
        local_name = cache_name(rel_path)
        self._cache_dir.mkdir(parents=True, exist_ok=True)
        dest_path = self._cache_dir / local_name

        image = _normalize_image(source, max_long_side=self._max_long_side)
        tmp_path: Path | None = None
        try:
            width, height = image.size
            with tempfile.NamedTemporaryFile(
                dir=self._cache_dir,
                prefix=f".{local_name}.",
                suffix=".tmp",
                delete=False,
            ) as tmp_file:
                tmp_path = Path(tmp_file.name)
            image.save(
                tmp_path,
                format="JPEG",
                quality=self._jpeg_quality,
                optimize=True,
            )
            os.replace(tmp_path, dest_path)
            tmp_path = None
        finally:
            image.close()
            if tmp_path is not None and tmp_path.exists():
                tmp_path.unlink(missing_ok=True)

        return local_name, width, height

    def ensure_cached(
        self,
        source: Path | bytes | Image.Image,
        rel_path: str,
        *,
        force: bool = False,
    ) -> Path:
        """Return a valid cached JPEG path, regenerating atomically if missing or corrupt."""
        dest_path = self.path_for(rel_path)
        if not force and is_valid_cached_jpeg(dest_path):
            return dest_path
        self.write_normalized(source, rel_path)
        return dest_path

    def prune_names(
        self,
        candidate_names: Iterable[str],
        *,
        keep_names: AbstractSet[str] = frozenset(),
    ) -> list[str]:
        """Safely delete stale cache filenames, blocking symlinks and path traversal."""
        if not self._cache_dir.is_dir():
            return []

        resolved_cache_dir = self._cache_dir.resolve()
        removed: list[str] = []
        for name in sorted(set(candidate_names)):
            if not name or name in keep_names:
                continue
            if os.path.isabs(name) or "/" in name or "\\" in name:
                continue
            candidate = self._cache_dir / name
            if candidate.is_symlink():
                continue
            try:
                victim = candidate.resolve()
            except OSError:
                continue
            if victim.parent != resolved_cache_dir or not victim.is_file():
                continue
            victim.unlink()
            removed.append(name)
        return removed

    def prune(self, active_names: AbstractSet[str]) -> list[str]:
        """Remove unreferenced non-hidden cached ``.jpg`` files inside ``cache_dir``."""
        if not self._cache_dir.is_dir():
            return []
        candidates = [
            entry.name
            for entry in self._cache_dir.iterdir()
            if not entry.name.startswith(".") and entry.suffix.lower() == ".jpg"
        ]
        return self.prune_names(candidates, keep_names=active_names)


@dataclass(frozen=True, slots=True)
class CatalogEntry:
    """Persisted metadata, analysis metrics, overrides, and display history for one photo."""

    rel_path: str
    local_cache_name: str | None
    etag: str | None
    mtime: float | None
    size: int | None
    schema_version: int
    analyzer_version: int
    width: int | None = None
    height: int | None = None
    captured_at: datetime | None = None
    luma: float | None = None
    sharpness: float | None = None
    sharpness_weight: float | None = None
    dhash: int | None = None
    admission_status: AdmissionStatus | None = None
    reject_reason: RejectReason | None = None
    needs_backdrop: bool = False
    cluster_id: int | None = None
    is_cluster_representative: bool = True
    error: str | None = None
    categories: tuple[str, ...] = ()
    tags: tuple[str, ...] = ()
    scores: Mapping[str, float] = field(default_factory=dict)
    exclusions: tuple[str, ...] = ()
    exclusion_scores: Mapping[str, float] = field(default_factory=dict)
    excluded: bool = False
    model_version: str | None = None
    user_override: UserOverride | None = None
    override_note: str | None = None
    last_shown_at: datetime | None = None
    show_count: int = 0
    updated_at: datetime | None = None
    latitude: float | None = None
    longitude: float | None = None
    location: str | None = None
    interest_score: float | None = None
    face_count: int | None = None
    smiling_count: int | None = None
    face_backend_version: str | None = None

    @property
    def faces(self) -> FaceSummary | None:
        """Reconstruct a ``FaceSummary`` when face/smile analysis counts are stored."""
        if self.face_count is None or self.smiling_count is None:
            return None
        return FaceSummary(
            face_count=self.face_count,
            smiling_count=self.smiling_count,
            backend_version=self.face_backend_version,
        )

    @property
    def fingerprint(self) -> PhotoFingerprint:
        """Return the stored source fingerprint for this entry."""
        return PhotoFingerprint(size=self.size, mtime=self.mtime, etag=self.etag)

    @property
    def classification(self) -> ClassificationResult | None:
        """Reconstruct a ``ClassificationResult`` if Stage 2 results are present."""
        if (
            self.model_version is None
            and not self.categories
            and not self.tags
            and not self.scores
            and not self.exclusions
            and not self.exclusion_scores
            and not self.excluded
            and self.interest_score is None
        ):
            return None
        return ClassificationResult(
            categories=self.categories,
            tags=self.tags,
            scores=dict(self.scores),
            exclusions=self.exclusions,
            exclusion_scores=dict(self.exclusion_scores),
            model_version=self.model_version,
            interest_score=self.interest_score,
        )


def _encode_dhash(value: int | None) -> str | None:
    if value is None:
        return None
    if value < 0:
        raise ValueError(f"dhash must be non-negative: {value}")
    return f"{value:016x}"


def _decode_dhash(raw: object) -> int | None:
    if raw is None:
        return None
    if isinstance(raw, int):
        return raw
    if isinstance(raw, str):
        return int(raw, 16)
    raise TypeError(f"Unexpected dhash storage type: {type(raw)!r}")


def _encode_dt(value: datetime | None) -> str | None:
    return value.isoformat() if value is not None else None


def _decode_dt(raw: object) -> datetime | None:
    if raw is None:
        return None
    if isinstance(raw, str):
        return datetime.fromisoformat(raw)
    raise TypeError(f"Unexpected datetime storage type: {type(raw)!r}")


def _decode_str_tuple(raw: object) -> tuple[str, ...]:
    if not isinstance(raw, str) or not raw:
        return ()
    parsed = json.loads(raw)
    if not isinstance(parsed, list):
        return ()
    return tuple(str(item) for item in parsed)


def _decode_score_map(raw: object) -> dict[str, float]:
    if not isinstance(raw, str) or not raw:
        return {}
    parsed = json.loads(raw)
    if not isinstance(parsed, dict):
        return {}
    return {str(k): float(v) for k, v in parsed.items()}


def _row_to_entry(row: sqlite3.Row) -> CatalogEntry:
    raw_status = row["admission_status"]
    admission_status: AdmissionStatus | None = (
        cast(AdmissionStatus, raw_status) if raw_status in _VALID_ADMISSION_STATUSES else None
    )
    raw_reject = row["reject_reason"]
    reject_reason: RejectReason | None = (
        cast(RejectReason, raw_reject) if raw_reject in _VALID_REJECT_REASONS else None
    )
    raw_override = row["user_override"]
    user_override: UserOverride | None = (
        cast(UserOverride, raw_override) if raw_override in _VALID_USER_OVERRIDES else None
    )
    keys = set(row.keys())
    raw_lat = row["latitude"] if "latitude" in keys else None
    raw_lon = row["longitude"] if "longitude" in keys else None
    raw_loc = row["location"] if "location" in keys else None
    raw_interest = row["interest_score"] if "interest_score" in keys else None
    raw_face_count = row["face_count"] if "face_count" in keys else None
    raw_smiling_count = row["smiling_count"] if "smiling_count" in keys else None
    raw_face_backend = row["face_backend_version"] if "face_backend_version" in keys else None
    return CatalogEntry(
        rel_path=str(row["rel_path"]),
        local_cache_name=row["local_cache_name"],
        etag=row["etag"],
        mtime=float(row["mtime"]) if row["mtime"] is not None else None,
        size=int(row["size"]) if row["size"] is not None else None,
        schema_version=int(row["schema_version"]),
        analyzer_version=int(row["analyzer_version"]),
        width=int(row["width"]) if row["width"] is not None else None,
        height=int(row["height"]) if row["height"] is not None else None,
        captured_at=_decode_dt(row["captured_at"]),
        luma=float(row["luma"]) if row["luma"] is not None else None,
        sharpness=float(row["sharpness"]) if row["sharpness"] is not None else None,
        sharpness_weight=(
            float(row["sharpness_weight"]) if row["sharpness_weight"] is not None else None
        ),
        dhash=_decode_dhash(row["dhash"]),
        admission_status=admission_status,
        reject_reason=reject_reason,
        needs_backdrop=bool(row["needs_backdrop"]),
        cluster_id=int(row["cluster_id"]) if row["cluster_id"] is not None else None,
        is_cluster_representative=bool(row["is_cluster_representative"]),
        error=row["error"],
        categories=_decode_str_tuple(row["categories"]),
        tags=_decode_str_tuple(row["tags"]),
        scores=_decode_score_map(row["scores"]),
        exclusions=_decode_str_tuple(row["exclusions"]),
        exclusion_scores=_decode_score_map(row["exclusion_scores"]),
        excluded=bool(row["excluded"]),
        model_version=row["model_version"],
        user_override=user_override,
        override_note=row["override_note"],
        last_shown_at=_decode_dt(row["last_shown_at"]),
        show_count=int(row["show_count"]),
        updated_at=_decode_dt(row["updated_at"]),
        latitude=float(raw_lat) if raw_lat is not None else None,
        longitude=float(raw_lon) if raw_lon is not None else None,
        location=str(raw_loc) if raw_loc else None,
        interest_score=float(raw_interest) if raw_interest is not None else None,
        face_count=int(raw_face_count) if raw_face_count is not None else None,
        smiling_count=int(raw_smiling_count) if raw_smiling_count is not None else None,
        face_backend_version=str(raw_face_backend) if raw_face_backend else None,
    )


_MIGRATION_V1_SQL = """
CREATE TABLE IF NOT EXISTS photos (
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
    admission_status TEXT CHECK (
        admission_status IS NULL OR admission_status IN ('admitted', 'rejected', 'error')
    ),
    reject_reason TEXT CHECK (
        reject_reason IS NULL OR reject_reason IN ('too_small', 'aspect', 'screenshot')
    ),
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
    user_override TEXT CHECK (
        user_override IS NULL OR user_override IN ('favorite', 'exclude')
    ),
    override_note TEXT,
    last_shown_at TEXT,
    show_count INTEGER NOT NULL DEFAULT 0,
    updated_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_photos_admission ON photos (admission_status, excluded);
CREATE INDEX IF NOT EXISTS idx_photos_override ON photos (user_override);
CREATE INDEX IF NOT EXISTS idx_photos_captured_at ON photos (captured_at);
"""

_MIGRATION_V2_SQL = """
ALTER TABLE photos ADD COLUMN latitude REAL;
ALTER TABLE photos ADD COLUMN longitude REAL;
ALTER TABLE photos ADD COLUMN location TEXT;
CREATE INDEX IF NOT EXISTS idx_photos_location ON photos (location);
"""

_MIGRATION_V3_SQL = """
ALTER TABLE photos ADD COLUMN interest_score REAL;
"""

_MIGRATION_V4_SQL = """
ALTER TABLE photos ADD COLUMN face_count INTEGER;
ALTER TABLE photos ADD COLUMN smiling_count INTEGER;
ALTER TABLE photos ADD COLUMN face_backend_version TEXT;
"""

_MIGRATIONS: tuple[tuple[int, str], ...] = (
    (1, _MIGRATION_V1_SQL),
    (2, _MIGRATION_V2_SQL),
    (3, _MIGRATION_V3_SQL),
    (4, _MIGRATION_V4_SQL),
)


class PhotoCatalog:
    """SQLite WAL catalog paired with a local normalized 1920 px JPEG cache."""

    def __init__(
        self,
        db_path: Path,
        cache_dir: Path | None = None,
        *,
        max_long_side: int = CACHE_MAX_LONG_SIDE,
        jpeg_quality: int = CACHE_JPEG_QUALITY,
    ) -> None:
        self._db_path = db_path
        resolved_cache_dir = cache_dir if cache_dir is not None else db_path.parent / "cache"
        self._cache = PhotoCache(
            resolved_cache_dir,
            max_long_side=max_long_side,
            jpeg_quality=jpeg_quality,
        )

        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(self._db_path)
        self._conn.row_factory = sqlite3.Row
        self._configure_pragmas()
        self._apply_migrations()

    def _configure_pragmas(self) -> None:
        self._conn.execute("PRAGMA journal_mode = WAL")
        self._conn.execute("PRAGMA synchronous = NORMAL")
        self._conn.execute("PRAGMA foreign_keys = ON")
        self._conn.execute("PRAGMA busy_timeout = 5000")

    def _apply_migrations(self) -> None:
        with self._conn:
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS schema_migrations (
                    version INTEGER PRIMARY KEY,
                    applied_at TEXT NOT NULL
                )
                """
            )
            applied = {
                int(row[0])
                for row in self._conn.execute("SELECT version FROM schema_migrations").fetchall()
            }
            now_iso = datetime.now(UTC).isoformat()
            for version, sql in _MIGRATIONS:
                if version in applied:
                    continue
                for statement in sql.split(";"):
                    stmt = statement.strip()
                    if stmt:
                        self._conn.execute(stmt)
                self._conn.execute(
                    "INSERT INTO schema_migrations (version, applied_at) VALUES (?, ?)",
                    (version, now_iso),
                )

    @property
    def db_path(self) -> Path:
        """Path to the SQLite catalog database file."""
        return self._db_path

    @property
    def cache(self) -> PhotoCache:
        """Local normalized JPEG cache manager associated with this catalog."""
        return self._cache

    def close(self) -> None:
        """Close the underlying SQLite connection."""
        self._conn.close()

    def __enter__(self) -> PhotoCatalog:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        self.close()

    def schema_version(self) -> int:
        """Return the highest applied SQLite schema migration version."""
        row = self._conn.execute("SELECT MAX(version) FROM schema_migrations").fetchone()
        return int(row[0]) if row is not None and row[0] is not None else 0

    def get(self, rel_path: str) -> CatalogEntry | None:
        """Fetch a single catalog entry by ``rel_path``, or ``None`` if absent."""
        row = self._conn.execute(
            "SELECT * FROM photos WHERE rel_path = ?",
            (rel_path,),
        ).fetchone()
        return _row_to_entry(row) if row is not None else None

    def list_entries(
        self,
        *,
        admission_status: AdmissionStatus | None = None,
        excluded: bool | None = None,
        user_override: UserOverride | None = None,
    ) -> list[CatalogEntry]:
        """Return catalog entries in deterministic ``rel_path`` order, with optional filters."""
        clauses: list[str] = []
        params: list[object] = []
        if admission_status is not None:
            clauses.append("admission_status = ?")
            params.append(admission_status)
        if excluded is not None:
            clauses.append("excluded = ?")
            params.append(1 if excluded else 0)
        if user_override is not None:
            clauses.append("user_override = ?")
            params.append(user_override)

        sql = "SELECT * FROM photos"
        if clauses:
            sql += " WHERE " + " AND ".join(clauses)
        sql += " ORDER BY rel_path ASC"

        rows = self._conn.execute(sql, params).fetchall()
        return [_row_to_entry(row) for row in rows]

    def ensure_cached(
        self,
        photo: Photo,
        *,
        source_bytes: bytes | None = None,
        force: bool = False,
    ) -> Path:
        """Ensure ``photo`` has a valid normalized 1920 px JPEG in the local cache."""
        source: Path | bytes = source_bytes if source_bytes is not None else photo.path
        return self._cache.ensure_cached(source, photo.rel_path, force=force)

    def is_stage1_reusable(
        self,
        rel_path: str,
        fingerprint: PhotoFingerprint | None,
        *,
        analyzer_version: int = DEFAULT_ANALYZER_VERSION,
        schema_version: int = CATALOG_SCHEMA_VERSION,
        require_valid_cache: bool = True,
    ) -> bool:
        """Return True when Stage 1 metrics and cached JPEG for ``rel_path`` can be reused."""
        if fingerprint is None:
            return False
        entry = self.get(rel_path)
        if entry is None or entry.error is not None:
            return False
        expected_cache_name = cache_name(rel_path)
        if (
            entry.local_cache_name != expected_cache_name
            or entry.etag != fingerprint.etag
            or entry.mtime != fingerprint.mtime
            or entry.size != fingerprint.size
            or entry.schema_version != schema_version
            or entry.analyzer_version != analyzer_version
        ):
            return False
        return (not require_valid_cache) or self._cache.is_valid(rel_path)

    def is_stage2_reusable(
        self,
        rel_path: str,
        fingerprint: PhotoFingerprint | None,
        *,
        model_version: str,
        analyzer_version: int = DEFAULT_ANALYZER_VERSION,
        schema_version: int = CATALOG_SCHEMA_VERSION,
        require_valid_cache: bool = True,
    ) -> bool:
        """Return True when both Stage 1 and Stage 2 results match versions and valid cache."""
        if not self.is_stage1_reusable(
            rel_path,
            fingerprint,
            analyzer_version=analyzer_version,
            schema_version=schema_version,
            require_valid_cache=require_valid_cache,
        ):
            return False
        entry = self.get(rel_path)
        return entry is not None and entry.model_version == model_version

    def checkpoint_analysis(
        self,
        analysis: PhotoAnalysis,
        *,
        local_cache_name: str | None = None,
        location: str | None = None,
        analyzer_version: int = DEFAULT_ANALYZER_VERSION,
        schema_version: int = CATALOG_SCHEMA_VERSION,
    ) -> CatalogEntry:
        """Transactionally upsert a photo's Stage 1 (and optional Stage 2) analysis.

        Explicit human overrides (``user_override``, ``override_note``) and display
        history (``last_shown_at``, ``show_count``) are preserved across re-indexing.
        """
        rel_path = analysis.photo.rel_path
        _validate_rel_path(rel_path)
        fp = analysis.photo.fingerprint
        resolved_cache_name = local_cache_name or cache_name(rel_path)

        width: int | None = None
        height: int | None = None
        if analysis.quality is not None:
            width = analysis.quality.width
            height = analysis.quality.height
        elif analysis.exif is not None:
            width = analysis.exif.width
            height = analysis.exif.height

        captured_at = analysis.exif.captured_at if analysis.exif is not None else None
        latitude = analysis.exif.latitude if analysis.exif is not None else None
        longitude = analysis.exif.longitude if analysis.exif is not None else None
        cleaned_location = location.strip() if location else None
        luma = analysis.quality.luma if analysis.quality is not None else None
        sharpness = analysis.quality.sharpness if analysis.quality is not None else None
        sharpness_weight = (
            analysis.quality.sharpness_weight if analysis.quality is not None else None
        )
        reject_reason = analysis.quality.admission_reject if analysis.quality is not None else None
        needs_backdrop = analysis.quality.needs_backdrop if analysis.quality is not None else False

        admission_status: AdmissionStatus | None
        if analysis.error is not None:
            admission_status = "error"
        elif reject_reason is not None:
            admission_status = "rejected"
        elif analysis.quality is not None:
            admission_status = "admitted"
        else:
            admission_status = None

        cls = analysis.classification
        categories_json = json.dumps(list(cls.categories)) if cls is not None else "[]"
        tags_json = json.dumps(list(cls.tags)) if cls is not None else "[]"
        scores_json = json.dumps(dict(cls.scores), sort_keys=True) if cls is not None else "{}"
        exclusions_json = json.dumps(list(cls.exclusions)) if cls is not None else "[]"
        exclusion_scores_json = (
            json.dumps(dict(cls.exclusion_scores), sort_keys=True) if cls is not None else "{}"
        )
        excluded_int = 1 if (cls is not None and cls.is_excluded) else 0
        model_version = cls.model_version if cls is not None else None
        interest_score = cls.interest_score if cls is not None else None
        faces = analysis.faces
        face_count = faces.face_count if faces is not None else None
        smiling_count = faces.smiling_count if faces is not None else None
        face_backend_version = faces.backend_version if faces is not None else None
        now_iso = datetime.now(UTC).isoformat()

        with self._conn:
            self._conn.execute(
                """
                INSERT INTO photos (
                    rel_path,
                    local_cache_name,
                    etag,
                    mtime,
                    size,
                    schema_version,
                    analyzer_version,
                    width,
                    height,
                    captured_at,
                    luma,
                    sharpness,
                    sharpness_weight,
                    dhash,
                    admission_status,
                    reject_reason,
                    needs_backdrop,
                    cluster_id,
                    is_cluster_representative,
                    error,
                    categories,
                    tags,
                    scores,
                    exclusions,
                    exclusion_scores,
                    excluded,
                    model_version,
                    interest_score,
                    face_count,
                    smiling_count,
                    face_backend_version,
                    latitude,
                    longitude,
                    location,
                    updated_at
                ) VALUES (
                    ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?,
                    ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?
                )
                ON CONFLICT(rel_path) DO UPDATE SET
                    local_cache_name = excluded.local_cache_name,
                    etag = excluded.etag,
                    mtime = excluded.mtime,
                    size = excluded.size,
                    schema_version = excluded.schema_version,
                    analyzer_version = excluded.analyzer_version,
                    width = excluded.width,
                    height = excluded.height,
                    captured_at = excluded.captured_at,
                    luma = excluded.luma,
                    sharpness = excluded.sharpness,
                    sharpness_weight = excluded.sharpness_weight,
                    dhash = excluded.dhash,
                    admission_status = excluded.admission_status,
                    reject_reason = excluded.reject_reason,
                    needs_backdrop = excluded.needs_backdrop,
                    cluster_id = excluded.cluster_id,
                    is_cluster_representative = excluded.is_cluster_representative,
                    error = excluded.error,
                    categories = excluded.categories,
                    tags = excluded.tags,
                    scores = excluded.scores,
                    exclusions = excluded.exclusions,
                    exclusion_scores = excluded.exclusion_scores,
                    excluded = excluded.excluded,
                    model_version = excluded.model_version,
                    interest_score = excluded.interest_score,
                    face_count = excluded.face_count,
                    smiling_count = excluded.smiling_count,
                    face_backend_version = excluded.face_backend_version,
                    latitude = excluded.latitude,
                    longitude = excluded.longitude,
                    location = excluded.location,
                    updated_at = excluded.updated_at
                """,
                (
                    rel_path,
                    resolved_cache_name,
                    fp.etag if fp is not None else None,
                    fp.mtime if fp is not None else None,
                    fp.size if fp is not None else None,
                    schema_version,
                    analyzer_version,
                    width,
                    height,
                    _encode_dt(captured_at),
                    luma,
                    sharpness,
                    sharpness_weight,
                    _encode_dhash(analysis.dhash),
                    admission_status,
                    reject_reason,
                    1 if needs_backdrop else 0,
                    analysis.cluster_id,
                    1 if analysis.is_cluster_representative else 0,
                    analysis.error,
                    categories_json,
                    tags_json,
                    scores_json,
                    exclusions_json,
                    exclusion_scores_json,
                    excluded_int,
                    model_version,
                    interest_score,
                    face_count,
                    smiling_count,
                    face_backend_version,
                    latitude,
                    longitude,
                    cleaned_location,
                    now_iso,
                ),
            )

        entry = self.get(rel_path)
        assert entry is not None
        return entry

    def checkpoint_faces(
        self,
        rel_path: str,
        faces: FaceSummary,
    ) -> CatalogEntry:
        """Persist face/smile counts without altering Stage 1, Stage 2, overrides, or history."""
        now_iso = datetime.now(UTC).isoformat()
        with self._conn:
            cursor = self._conn.execute(
                """
                UPDATE photos SET
                    face_count = ?,
                    smiling_count = ?,
                    face_backend_version = ?,
                    updated_at = ?
                WHERE rel_path = ?
                """,
                (
                    faces.face_count,
                    faces.smiling_count,
                    faces.backend_version,
                    now_iso,
                    rel_path,
                ),
            )
        if cursor.rowcount == 0:
            raise KeyError(f"Photo not found in catalog: {rel_path}")
        entry = self.get(rel_path)
        assert entry is not None
        return entry

    def checkpoint_stage2(
        self,
        rel_path: str,
        classification: ClassificationResult,
    ) -> CatalogEntry:
        """Persist Stage 2 semantic results without altering Stage 1, overrides, or history."""
        now_iso = datetime.now(UTC).isoformat()
        with self._conn:
            cursor = self._conn.execute(
                """
                UPDATE photos SET
                    categories = ?,
                    tags = ?,
                    scores = ?,
                    exclusions = ?,
                    exclusion_scores = ?,
                    excluded = ?,
                    model_version = ?,
                    interest_score = ?,
                    updated_at = ?
                WHERE rel_path = ?
                """,
                (
                    json.dumps(list(classification.categories)),
                    json.dumps(list(classification.tags)),
                    json.dumps(dict(classification.scores), sort_keys=True),
                    json.dumps(list(classification.exclusions)),
                    json.dumps(dict(classification.exclusion_scores), sort_keys=True),
                    1 if classification.is_excluded else 0,
                    classification.model_version,
                    classification.interest_score,
                    now_iso,
                    rel_path,
                ),
            )
            if cursor.rowcount == 0:
                raise KeyError(f"Photo not found in catalog: {rel_path}")
        entry = self.get(rel_path)
        assert entry is not None
        return entry

    def set_user_override(
        self,
        rel_path: str,
        override: UserOverride | None,
        *,
        note: str | None = None,
    ) -> CatalogEntry:
        """Set or clear an explicit human override (``'favorite'``, ``'exclude'``, or ``None``)."""
        if override is not None and override not in _VALID_USER_OVERRIDES:
            raise ValueError(
                f"user_override must be None, 'favorite', or 'exclude'; got {override!r}"
            )
        now_iso = datetime.now(UTC).isoformat()
        with self._conn:
            cursor = self._conn.execute(
                """
                UPDATE photos
                SET user_override = ?, override_note = ?, updated_at = ?
                WHERE rel_path = ?
                """,
                (override, note, now_iso, rel_path),
            )
            if cursor.rowcount == 0:
                raise KeyError(f"Photo not found in catalog: {rel_path}")
        entry = self.get(rel_path)
        assert entry is not None
        return entry

    def record_display(
        self,
        rel_path: str,
        *,
        shown_at: datetime | None = None,
    ) -> CatalogEntry:
        """Increment ``show_count`` and update ``last_shown_at`` for a published photo.

        Note: called at publish time as a proxy for display; this records deck
        publication rather than verified on-screen viewing on the kiosk.
        """
        display_ts = shown_at if shown_at is not None else datetime.now(UTC)
        now_iso = datetime.now(UTC).isoformat()
        with self._conn:
            cursor = self._conn.execute(
                """
                UPDATE photos
                SET last_shown_at = ?, show_count = show_count + 1, updated_at = ?
                WHERE rel_path = ?
                """,
                (display_ts.isoformat(), now_iso, rel_path),
            )
            if cursor.rowcount == 0:
                raise KeyError(f"Photo not found in catalog: {rel_path}")
        entry = self.get(rel_path)
        assert entry is not None
        return entry

    def prune_missing(self, active_rel_paths: AbstractSet[str]) -> list[str]:
        """Remove rows absent from ``active_rel_paths`` and safely prune orphaned cache JPEGs."""
        rows = self._conn.execute("SELECT rel_path, local_cache_name FROM photos").fetchall()
        stale_rel_paths: list[str] = []
        stale_cache_names: list[str] = []
        active_cache_names: set[str] = set()

        for row in rows:
            rel_path = str(row["rel_path"])
            local_name = row["local_cache_name"]
            if rel_path in active_rel_paths:
                if isinstance(local_name, str) and local_name:
                    active_cache_names.add(local_name)
            else:
                stale_rel_paths.append(rel_path)
                if isinstance(local_name, str) and local_name:
                    stale_cache_names.append(local_name)

        if stale_rel_paths:
            with self._conn:
                self._conn.executemany(
                    "DELETE FROM photos WHERE rel_path = ?",
                    [(rel_path,) for rel_path in stale_rel_paths],
                )

        removed_from_rows = self._cache.prune_names(
            stale_cache_names,
            keep_names=active_cache_names,
        )
        removed_orphans = self._cache.prune(active_cache_names)
        return sorted(set(removed_from_rows) | set(removed_orphans))
