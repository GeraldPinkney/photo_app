"""Daily Waveshare 10-inch photo-frame curation, scoring, pairing, and ordering."""

from __future__ import annotations

import calendar
import math
import random
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import date, datetime
from pathlib import PurePosixPath
from typing import Literal

from photo_app.analyzers.dedup import BurstCandidate, cluster
from photo_app.analyzers.quality import admission_reject, needs_backdrop, sharpness_weights
from photo_app.catalog import CatalogEntry
from photo_app.models import (
    DEFAULT_DEDUP_MAX_GAP_SECONDS,
    DEFAULT_DEDUP_MAX_HAMMING,
    DEFAULT_MIN_SMILE_RATIO,
    AdmissionConfig,
    DeduplicationConfig,
    UserOverride,
)

SlideKind = Literal["single", "pair", "backdrop"]

# Burst deduplication defaults are defined in photo_app.models (leaf-only) and re-exported here
# alongside the other curation constants so threshold decisions live in one place.
__all_dedup_defaults__ = (DEFAULT_DEDUP_MAX_HAMMING, DEFAULT_DEDUP_MAX_GAP_SECONDS)

DEFAULT_PAIR_ASPECT_TOLERANCE = 0.15
DEFAULT_PAIR_MAX_GAP_SECONDS = 7200.0
DEFAULT_PAIR_MIN_SIMILARITY = 0.75
DEFAULT_LOCATION_CLUSTER_RADIUS_KM = 15.0
DEFAULT_LOCATION_RUN_MAX_LEN = 3
DEFAULT_SIMILAR_TIME_DAYS = 7
DEFAULT_DAY_CEILING = 12
DEFAULT_MONTH_SHARE_CEILING = 0.25
DEFAULT_SLIDE_CAP = 300
DEFAULT_RECENT_RESERVE = 25
DEFAULT_RECENCY_HALF_LIFE_DAYS = 548
DEFAULT_ON_THIS_MONTH_PEAK = 1.6
DEFAULT_ON_THIS_MONTH_SIGMA_DAYS = 10.0
DEFAULT_DAY_ORDER_BUCKETS = 5
DEFAULT_EXCLUDED_LABELS: frozenset[str] = frozenset(
    {"receipt", "document", "screenshot", "whiteboard", "product_label", "reference_snapshot"}
)
DEFAULT_CATEGORY_WEIGHTS: Mapping[str, float] = {
    "family_people": 1.25,
    "celebration": 1.20,
    "pets": 1.15,
    "landscape_nature": 1.10,
    "travel_architecture": 1.10,
}
_EARTH_RADIUS_KM = 6371.0088


@dataclass(frozen=True, slots=True)
class CurationConfig:
    """Configurable curation thresholds, ceilings, semantic boosts, and exclusions."""

    admission: AdmissionConfig = field(default_factory=AdmissionConfig)
    dedup: DeduplicationConfig = field(default_factory=DeduplicationConfig)
    pair_aspect_tolerance: float = DEFAULT_PAIR_ASPECT_TOLERANCE
    pair_max_gap_seconds: float = DEFAULT_PAIR_MAX_GAP_SECONDS
    pair_min_similarity: float = DEFAULT_PAIR_MIN_SIMILARITY
    location_cluster_radius_km: float = DEFAULT_LOCATION_CLUSTER_RADIUS_KM
    location_run_max_len: int = DEFAULT_LOCATION_RUN_MAX_LEN
    allow_cross_year_location_pairs: bool = True
    day_ceiling: int = DEFAULT_DAY_CEILING
    month_share_ceiling: float = DEFAULT_MONTH_SHARE_CEILING
    slide_cap: int = DEFAULT_SLIDE_CAP
    recent_reserve: int = DEFAULT_RECENT_RESERVE
    recency_half_life_days: float = DEFAULT_RECENCY_HALF_LIFE_DAYS
    on_this_month_peak: float = DEFAULT_ON_THIS_MONTH_PEAK
    on_this_month_sigma_days: float = DEFAULT_ON_THIS_MONTH_SIGMA_DAYS
    day_order_buckets: int = DEFAULT_DAY_ORDER_BUCKETS
    excluded_labels: frozenset[str] = field(default_factory=lambda: DEFAULT_EXCLUDED_LABELS)
    category_weights: Mapping[str, float] = field(
        default_factory=lambda: dict(DEFAULT_CATEGORY_WEIGHTS)
    )
    interest_weight: float = 1.0
    min_interest_score: float | None = None
    min_smile_ratio: float | None = DEFAULT_MIN_SMILE_RATIO
    favorite_boost: float = 1.5
    rotation_cooldown_days: int = 7
    recently_shown_penalty: float = 0.7

    def __post_init__(self) -> None:
        if self.pair_max_gap_seconds < 0.0:
            raise ValueError("pair_max_gap_seconds must be non-negative")
        if not (-1.0 <= self.pair_min_similarity <= 1.0):
            raise ValueError("pair_min_similarity must be in [-1.0, 1.0]")
        if (
            not math.isfinite(self.location_cluster_radius_km)
            or self.location_cluster_radius_km < 0.0
        ):
            raise ValueError("location_cluster_radius_km must be non-negative and finite")
        if self.location_run_max_len <= 0:
            raise ValueError("location_run_max_len must be positive")
        if self.day_ceiling <= 0:
            raise ValueError("day_ceiling must be positive")
        if not (0.0 < self.month_share_ceiling <= 1.0):
            raise ValueError("month_share_ceiling must be in (0.0, 1.0]")
        if self.slide_cap <= 0:
            raise ValueError("slide_cap must be positive")
        if self.recent_reserve < 0:
            raise ValueError("recent_reserve must be non-negative")
        if self.recency_half_life_days <= 0.0:
            raise ValueError("recency_half_life_days must be positive")
        if self.day_order_buckets <= 0:
            raise ValueError("day_order_buckets must be positive")
        if self.interest_weight < 0.0:
            raise ValueError("interest_weight must be non-negative")
        if self.min_interest_score is not None and not (0.0 <= self.min_interest_score <= 1.0):
            raise ValueError("min_interest_score must be in [0.0, 1.0]")
        if self.min_smile_ratio is not None and not (0.0 <= self.min_smile_ratio < 1.0):
            raise ValueError("min_smile_ratio must be in [0.0, 1.0)")
        if self.favorite_boost <= 0.0:
            raise ValueError("favorite_boost must be positive")
        if self.recently_shown_penalty <= 0.0:
            raise ValueError("recently_shown_penalty must be positive")


@dataclass(frozen=True, slots=True)
class CuratorCandidate:
    """Photo candidate combining Stage 1 metrics, Stage 2 semantics, overrides, and history."""

    rel_path: str
    width: int
    height: int
    captured_at: datetime | None
    luma: float
    sharpness: float
    dhash: int
    categories: tuple[str, ...] = ()
    exclusions: tuple[str, ...] = ()
    excluded: bool = False
    interest_score: float | None = None
    user_override: UserOverride | None = None
    last_shown_at: datetime | None = None
    show_count: int = 0
    embedding: tuple[float, ...] | None = None
    latitude: float | None = None
    longitude: float | None = None
    location: str | None = None
    face_count: int | None = None
    smiling_count: int | None = None

    @property
    def aspect(self) -> float:
        """Return width / height aspect ratio."""
        return self.width / self.height

    @classmethod
    def from_catalog_entry(cls, entry: CatalogEntry) -> CuratorCandidate | None:
        """Build a ``CuratorCandidate`` from a complete, non-errored ``CatalogEntry``."""
        if entry.error is not None:
            return None
        if (
            entry.width is None
            or entry.height is None
            or entry.luma is None
            or entry.sharpness is None
            or entry.dhash is None
        ):
            return None
        return cls(
            rel_path=entry.rel_path,
            width=entry.width,
            height=entry.height,
            captured_at=entry.captured_at,
            luma=entry.luma,
            sharpness=entry.sharpness,
            dhash=entry.dhash,
            categories=entry.categories,
            exclusions=entry.exclusions,
            excluded=entry.excluded,
            interest_score=entry.interest_score,
            user_override=entry.user_override,
            last_shown_at=entry.last_shown_at,
            show_count=entry.show_count,
            latitude=entry.latitude,
            longitude=entry.longitude,
            location=entry.location,
            face_count=entry.face_count,
            smiling_count=entry.smiling_count,
        )


@dataclass(frozen=True, slots=True)
class Slide:
    """A curated display slide consisting of 1 photo (single/backdrop) or 2 portraits (pair)."""

    key: str
    kind: SlideKind
    names: tuple[str, ...]
    captured_at: datetime | None
    score: float
    cluster: int
    location_cluster: int | None = None


@dataclass(frozen=True, slots=True)
class Selection:
    """Output of daily curation with slides, rejection counters, and day coverage."""

    slides: tuple[Slide, ...]
    rejected: Mapping[str, int]
    days_covered: int
    days_total: int


def _exposure_term(luma: float) -> float:
    if 70.0 <= luma <= 190.0:
        return 1.0
    if luma < 70.0:
        clamped = max(0.0, luma)
        return 0.55 + 0.45 * (clamped / 70.0)
    clamped = min(255.0, luma)
    return 0.55 + 0.45 * ((255.0 - clamped) / 65.0)


def _on_this_month_term(
    captured_at: datetime | None,
    today: date,
    *,
    peak: float,
    sigma_days: float,
) -> float:
    if captured_at is None or captured_at.year >= today.year or captured_at.month != today.month:
        return 1.0
    days_in_month = calendar.monthrange(captured_at.year, captured_at.month)[1]
    raw_delta = abs(captured_at.day - today.day)
    delta = min(raw_delta, days_in_month - raw_delta)
    exponent = -(delta * delta) / (2.0 * sigma_days * sigma_days)
    return 1.0 + (peak - 1.0) * math.exp(exponent)


def _category_multiplier(
    categories: Sequence[str],
    category_weights: Mapping[str, float],
) -> float:
    if not categories or not category_weights:
        return 1.0
    lower_weights = {k.lower(): float(v) for k, v in category_weights.items()}
    matched = [lower_weights[cat.lower()] for cat in categories if cat.lower() in lower_weights]
    return max(matched) if matched else 1.0


def _interest_multiplier(interest_score: float | None, weight: float) -> float:
    if interest_score is None or weight <= 0.0:
        return 1.0
    return max(0.1, 1.0 + weight * (interest_score - 0.5))


def _rotation_term(
    last_shown_at: datetime | None,
    today: date,
    *,
    cooldown_days: int,
    penalty: float,
) -> float:
    if last_shown_at is None or cooldown_days <= 0:
        return 1.0
    days_since = (today - last_shown_at.date()).days
    if 0 <= days_since < cooldown_days:
        return penalty
    return 1.0


def score_candidate(
    candidate: CuratorCandidate,
    *,
    today: date,
    sharpness_weight: float,
    config: CurationConfig = CurationConfig(),
) -> float:
    """Rank candidates by recency, sharpness, exposure, anniversary, semantics, and rotation."""
    if candidate.captured_at is None:
        recency = 0.6
    else:
        age_days = max(0, (today - candidate.captured_at.date()).days)
        recency = 0.5 ** (age_days / config.recency_half_life_days)
    exposure = _exposure_term(candidate.luma)
    anniversary = _on_this_month_term(
        candidate.captured_at,
        today,
        peak=config.on_this_month_peak,
        sigma_days=config.on_this_month_sigma_days,
    )
    cat_boost = _category_multiplier(candidate.categories, config.category_weights)
    interest_boost = _interest_multiplier(candidate.interest_score, config.interest_weight)
    fav_boost = config.favorite_boost if candidate.user_override == "favorite" else 1.0
    rotation = _rotation_term(
        candidate.last_shown_at,
        today,
        cooldown_days=config.rotation_cooldown_days,
        penalty=config.recently_shown_penalty,
    )
    return (
        recency
        * sharpness_weight
        * exposure
        * anniversary
        * cat_boost
        * interest_boost
        * fav_boost
        * rotation
    )


def _is_semantically_excluded(candidate: CuratorCandidate, config: CurationConfig) -> bool:
    if candidate.user_override == "favorite":
        return False
    if candidate.excluded:
        return True
    if not candidate.exclusions or not config.excluded_labels:
        return False
    lower_excluded = {label.lower() for label in config.excluded_labels}
    return any(label.lower() in lower_excluded for label in candidate.exclusions)


def _cosine_similarity(left: Sequence[float], right: Sequence[float]) -> float | None:
    """Return cosine similarity between equal-length non-zero vectors, or ``None`` if invalid."""
    if not left or len(left) != len(right):
        return None
    dot = 0.0
    norm_l = 0.0
    norm_r = 0.0
    for a, b in zip(left, right, strict=True):
        dot += a * b
        norm_l += a * a
        norm_r += b * b
    if norm_l <= 0.0 or norm_r <= 0.0:
        return None
    sim = dot / math.sqrt(norm_l * norm_r)
    if not math.isfinite(sim):
        return None
    return sim


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Return great-circle distance in kilometers between two WGS84 coordinates."""
    phi1 = math.radians(lat1)
    phi2 = math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlambda = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2.0) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(dlambda / 2.0) ** 2
    return 2.0 * _EARTH_RADIUS_KM * math.asin(min(1.0, math.sqrt(a)))


def _valid_coords(latitude: float | None, longitude: float | None) -> tuple[float, float] | None:
    if latitude is None or longitude is None:
        return None
    if not (math.isfinite(latitude) and math.isfinite(longitude)):
        return None
    if not (-90.0 <= latitude <= 90.0 and -180.0 <= longitude <= 180.0):
        return None
    return (latitude, longitude)


def _norm_location(location: str | None) -> str | None:
    if not location:
        return None
    cleaned = location.strip().casefold()
    return cleaned or None


def _day_of_year_distance(left: datetime, right: datetime) -> int:
    d1 = left.timetuple().tm_yday
    d2 = right.timetuple().tm_yday
    raw = abs(d1 - d2)
    return min(raw, 366 - raw)


def _same_broad_location(
    left: CuratorCandidate,
    right: CuratorCandidate,
    *,
    radius_km: float,
) -> bool | None:
    """Return True if candidates share a broad area, False if GPS is distant, else None."""
    c_left = _valid_coords(left.latitude, left.longitude)
    c_right = _valid_coords(right.latitude, right.longitude)
    if c_left is not None and c_right is not None:
        if radius_km <= 0.0:
            return None
        return haversine_km(c_left[0], c_left[1], c_right[0], c_right[1]) <= radius_km
    loc_left = _norm_location(left.location)
    loc_right = _norm_location(right.location)
    if loc_left is not None and loc_right is not None and loc_left == loc_right:
        return True
    return None


def _passes_similarity_gate(
    left: CuratorCandidate,
    right: CuratorCandidate,
    *,
    min_similarity: float,
    require_embeddings: bool = False,
) -> bool:
    if left.embedding is None or right.embedding is None:
        return not require_embeddings
    sim = _cosine_similarity(left.embedding, right.embedding)
    return sim is not None and sim >= min_similarity


def _can_pair(
    left: CuratorCandidate,
    right: CuratorCandidate,
    *,
    config: CurationConfig,
) -> bool:
    """Return True when two portraits share a capture moment and pass optional similarity gate.

    Undated portraits (``captured_at is None`` on either side) never pair and fall back to
    single ``backdrop`` slides rather than risking unrelated pairings. When both portraits have
    GPS coordinates and ``location_cluster_radius_km > 0``, distant portraits do not pair even
    on the same day, while nearby portraits may pair across folder/midnight boundaries.
    """
    if right.aspect >= 1.0:
        return False
    if abs(left.aspect - right.aspect) > config.pair_aspect_tolerance:
        return False
    if left.captured_at is None or right.captured_at is None:
        return False
    gap_seconds = abs((right.captured_at - left.captured_at).total_seconds())
    if gap_seconds > config.pair_max_gap_seconds:
        return False
    loc_match = _same_broad_location(left, right, radius_km=config.location_cluster_radius_km)
    if loc_match is False:
        return False
    same_folder = PurePosixPath(left.rel_path).parent == PurePosixPath(right.rel_path).parent
    same_day = left.captured_at.date() == right.captured_at.date()
    if not (same_folder or same_day or loc_match is True):
        return False
    return _passes_similarity_gate(left, right, min_similarity=config.pair_min_similarity)


def _can_pair_cross_year(
    left: CuratorCandidate,
    right: CuratorCandidate,
    *,
    config: CurationConfig,
) -> bool:
    """Return True when two portraits from different years share a location and visual similarity.

    Unlike same-moment pairs, cross-year candidates have no shared capture window, so both
    portraits must carry embeddings meeting ``config.pair_min_similarity``.
    """
    if right.aspect >= 1.0:
        return False
    if abs(left.aspect - right.aspect) > config.pair_aspect_tolerance:
        return False
    if left.captured_at is None or right.captured_at is None:
        return False
    if left.captured_at.year == right.captured_at.year:
        return False
    if _same_broad_location(left, right, radius_km=config.location_cluster_radius_km) is not True:
        return False
    return _passes_similarity_gate(
        left,
        right,
        min_similarity=config.pair_min_similarity,
        require_embeddings=True,
    )


def _build_slides(
    survivors: Sequence[CuratorCandidate],
    scores: Mapping[str, float],
    cluster_ids: Mapping[str, int],
    *,
    config: CurationConfig,
) -> list[Slide]:
    ordered = sorted(survivors, key=lambda cand: (cand.captured_at or datetime.min, cand.rel_path))
    used: set[int] = set()
    slides: list[Slide] = []
    unpaired_portraits: list[int] = []

    # Pass 1: landscapes and capture-moment portrait pairs.
    for idx, cand in enumerate(ordered):
        if idx in used:
            continue
        if cand.aspect >= 1.0:
            kind: Literal["single", "backdrop"] = (
                "backdrop"
                if needs_backdrop(cand.width, cand.height, config=config.admission)
                else "single"
            )
            slides.append(
                Slide(
                    key=cand.rel_path,
                    kind=kind,
                    names=(cand.rel_path,),
                    captured_at=cand.captured_at,
                    score=scores[cand.rel_path],
                    cluster=cluster_ids[cand.rel_path],
                )
            )
            used.add(idx)
            continue

        partner_idx: int | None = None
        if cand.captured_at is not None:
            for probe_idx in range(idx + 1, len(ordered)):
                if probe_idx in used:
                    continue
                probe = ordered[probe_idx]
                if probe.captured_at is not None:
                    gap = (probe.captured_at - cand.captured_at).total_seconds()
                    if gap > config.pair_max_gap_seconds:
                        break
                if _can_pair(cand, probe, config=config):
                    partner_idx = probe_idx
                    break

        if partner_idx is None:
            unpaired_portraits.append(idx)
            continue

        partner = ordered[partner_idx]
        used.add(idx)
        used.add(partner_idx)
        pair_names = tuple(sorted((cand.rel_path, partner.rel_path)))
        pair_key = f"{pair_names[0]}|{pair_names[1]}"
        dates = [dt for dt in (cand.captured_at, partner.captured_at) if dt is not None]
        pair_captured_at = min(dates) if dates else None
        pair_score = (scores[cand.rel_path] + scores[partner.rel_path]) / 2.0
        slides.append(
            Slide(
                key=pair_key,
                kind="pair",
                names=pair_names,
                captured_at=pair_captured_at,
                score=pair_score,
                cluster=-1,
            )
        )

    # Pass 2: optional cross-year same-location diptychs ("then & now") for remaining portraits.
    if config.allow_cross_year_location_pairs and len(unpaired_portraits) >= 2:
        for pos, idx in enumerate(unpaired_portraits):
            if idx in used:
                continue
            cand = ordered[idx]
            if cand.captured_at is None or cand.embedding is None:
                continue
            best_partner: int | None = None
            best_rank: tuple[int, float, str] | None = None
            for probe_idx in unpaired_portraits[pos + 1 :]:
                if probe_idx in used:
                    continue
                probe = ordered[probe_idx]
                if not _can_pair_cross_year(cand, probe, config=config):
                    continue
                assert probe.captured_at is not None
                rank = (
                    _day_of_year_distance(cand.captured_at, probe.captured_at),
                    -scores[probe.rel_path],
                    probe.rel_path,
                )
                if best_rank is None or rank < best_rank:
                    best_rank = rank
                    best_partner = probe_idx
            if best_partner is None:
                continue
            partner = ordered[best_partner]
            used.add(idx)
            used.add(best_partner)
            # Chronological left-to-right ("then -> now") order.
            pair_names = (cand.rel_path, partner.rel_path)
            pair_key = f"{pair_names[0]}|{pair_names[1]}"
            dates = [dt for dt in (cand.captured_at, partner.captured_at) if dt is not None]
            pair_captured_at = min(dates) if dates else None
            pair_score = (scores[cand.rel_path] + scores[partner.rel_path]) / 2.0
            slides.append(
                Slide(
                    key=pair_key,
                    kind="pair",
                    names=pair_names,
                    captured_at=pair_captured_at,
                    score=pair_score,
                    cluster=-1,
                )
            )

    # Remaining unpaired portraits fall back to single backdrop slides.
    for idx in unpaired_portraits:
        if idx in used:
            continue
        cand = ordered[idx]
        slides.append(
            Slide(
                key=cand.rel_path,
                kind="backdrop",
                names=(cand.rel_path,),
                captured_at=cand.captured_at,
                score=scores[cand.rel_path],
                cluster=cluster_ids[cand.rel_path],
            )
        )
        used.add(idx)

    return slides


def _assign_location_clusters(
    slides: Sequence[Slide],
    cand_by_name: Mapping[str, CuratorCandidate],
    *,
    radius_km: float,
) -> tuple[Slide, ...]:
    """Deterministically cluster slides by coarse GPS anchor radius with label fallback."""
    anchors: list[tuple[int, float, float]] = []
    label_to_cluster: dict[str, int] = {}
    next_cluster_id = 0
    clustered: list[Slide] = []

    for slide in slides:
        coords_list = [
            coords
            for name in slide.names
            if (cand := cand_by_name.get(name)) is not None
            and (coords := _valid_coords(cand.latitude, cand.longitude)) is not None
        ]
        norm_loc = next(
            (
                loc
                for name in slide.names
                if (cand := cand_by_name.get(name)) is not None
                and (loc := _norm_location(cand.location)) is not None
            ),
            None,
        )

        assigned: int | None = None
        if coords_list and radius_km > 0.0:
            avg_lat = sum(lat for lat, _ in coords_list) / len(coords_list)
            avg_lon = sum(lon for _, lon in coords_list) / len(coords_list)
            best_cid: int | None = None
            best_dist = radius_km
            for cid, a_lat, a_lon in anchors:
                dist = haversine_km(avg_lat, avg_lon, a_lat, a_lon)
                if dist <= best_dist:
                    best_dist = dist
                    best_cid = cid
            if best_cid is not None:
                assigned = best_cid
            else:
                assigned = next_cluster_id
                next_cluster_id += 1
                anchors.append((assigned, avg_lat, avg_lon))
            if norm_loc is not None and norm_loc not in label_to_cluster:
                label_to_cluster[norm_loc] = assigned
        elif norm_loc is not None:
            if norm_loc in label_to_cluster:
                assigned = label_to_cluster[norm_loc]
            else:
                assigned = next_cluster_id
                next_cluster_id += 1
                label_to_cluster[norm_loc] = assigned

        clustered.append(
            Slide(
                key=slide.key,
                kind=slide.kind,
                names=slide.names,
                captured_at=slide.captured_at,
                score=slide.score,
                cluster=slide.cluster,
                location_cluster=assigned,
            )
        )

    return tuple(clustered)


def _trim_with_reserve[T](
    items: Sequence[T],
    *,
    limit: int,
    is_reserved: Callable[[T], bool],
    sort_key: Callable[[T], tuple[float, str]],
) -> tuple[list[T], int]:
    reserved = [item for item in items if is_reserved(item)]
    non_reserved = [item for item in items if not is_reserved(item)]
    non_reserved.sort(key=sort_key)
    allowed_non_reserved = max(0, limit - len(reserved))
    kept = reserved + non_reserved[:allowed_non_reserved]
    return kept, len(items) - len(kept)


def select_slides(
    candidates: Sequence[CuratorCandidate],
    *,
    today: date,
    config: CurationConfig = CurationConfig(),
) -> Selection:
    """Run admission, overrides/semantic exclusions, burst dedup, pairing, ceilings, and cap."""
    rejected: dict[str, int] = {
        "too_small": 0,
        "aspect": 0,
        "screenshot": 0,
        "user_excluded": 0,
        "semantic_excluded": 0,
        "low_interest": 0,
        "low_smile_ratio": 0,
        "duplicate": 0,
        "day_ceiling": 0,
        "month_share": 0,
        "cap": 0,
    }

    admitted: list[CuratorCandidate] = []
    for cand in candidates:
        if cand.user_override == "exclude":
            rejected["user_excluded"] += 1
            continue
        reason = admission_reject(
            cand.rel_path,
            cand.width,
            cand.height,
            cand.luma,
            config=config.admission,
        )
        if reason is not None:
            rejected[reason] += 1
            continue
        if _is_semantically_excluded(cand, config):
            rejected["semantic_excluded"] += 1
            continue
        if (
            config.min_interest_score is not None
            and cand.interest_score is not None
            and cand.user_override != "favorite"
            and cand.interest_score < config.min_interest_score
        ):
            rejected["low_interest"] += 1
            continue
        if (
            config.min_smile_ratio is not None
            and cand.user_override != "favorite"
            and cand.face_count is not None
            and cand.face_count > 0
            and cand.smiling_count is not None
            and (cand.smiling_count / cand.face_count) <= config.min_smile_ratio
        ):
            rejected["low_smile_ratio"] += 1
            continue
        admitted.append(cand)

    if not admitted:
        return Selection(slides=(), rejected=rejected, days_covered=0, days_total=0)

    admitted_dates = {cand.captured_at.date() for cand in admitted if cand.captured_at is not None}
    days_total = len(admitted_dates)
    cand_by_name = {cand.rel_path: cand for cand in admitted}

    # Step 1: burst deduplication — keep sharpest representative per cluster.
    burst_inputs = [
        BurstCandidate(
            rel_path=cand.rel_path,
            dhash=cand.dhash,
            captured_at=cand.captured_at,
            sharpness=cand.sharpness,
        )
        for cand in admitted
    ]
    cluster_ids = cluster(burst_inputs, config=config.dedup)
    clusters_grouped: dict[int, list[CuratorCandidate]] = {}
    for cand in admitted:
        clusters_grouped.setdefault(cluster_ids[cand.rel_path], []).append(cand)

    unique_survivors: list[CuratorCandidate] = []
    for group in clusters_grouped.values():
        best = min(group, key=lambda cand: (-cand.sharpness, cand.rel_path))
        unique_survivors.append(best)
        rejected["duplicate"] += len(group) - 1

    # Reserve newest unique moments before ceilings so fresh photos always appear.
    dated_survivors = [cand for cand in unique_survivors if cand.captured_at is not None]
    dated_survivors.sort(key=lambda cand: cand.rel_path)
    dated_survivors.sort(
        key=lambda cand: cand.captured_at or datetime.min,
        reverse=True,
    )
    reserved_names = {cand.rel_path for cand in dated_survivors[: config.recent_reserve]}

    # Step 2: score survivors and apply day ceiling (reserved photos exempt).
    weights = sharpness_weights({cand.rel_path: cand.sharpness for cand in unique_survivors})
    scores = {
        cand.rel_path: score_candidate(
            cand,
            today=today,
            sharpness_weight=weights[cand.rel_path],
            config=config,
        )
        for cand in unique_survivors
    }

    by_day: dict[date | None, list[CuratorCandidate]] = {}
    for cand in unique_survivors:
        day_key = cand.captured_at.date() if cand.captured_at is not None else None
        by_day.setdefault(day_key, []).append(cand)

    day_survivors: list[CuratorCandidate] = []
    for group in by_day.values():
        kept, dropped = _trim_with_reserve(
            group,
            limit=config.day_ceiling,
            is_reserved=lambda cand: cand.rel_path in reserved_names,
            sort_key=lambda cand: (-scores[cand.rel_path], cand.rel_path),
        )
        day_survivors.extend(kept)
        rejected["day_ceiling"] += dropped

    # Step 3: greedy portrait diptych pairing and single/backdrop routing.
    slides = _build_slides(day_survivors, scores, cluster_ids, config=config)

    # Step 4: month share ceiling (undated and reserved slides exempt).
    month_quota = max(1, int(config.slide_cap * config.month_share_ceiling))
    by_month: dict[tuple[int, int] | None, list[Slide]] = {}
    for slide in slides:
        month_key = (
            (slide.captured_at.year, slide.captured_at.month)
            if slide.captured_at is not None
            else None
        )
        by_month.setdefault(month_key, []).append(slide)

    def _slide_is_reserved(slide: Slide) -> bool:
        return any(name in reserved_names for name in slide.names)

    def _slide_sort_key(slide: Slide) -> tuple[float, str]:
        return (-slide.score, slide.key)

    month_survivors: list[Slide] = []
    for month_key, month_group in by_month.items():
        if month_key is None:
            month_survivors.extend(month_group)
            continue
        kept_slides, dropped = _trim_with_reserve(
            month_group,
            limit=month_quota,
            is_reserved=_slide_is_reserved,
            sort_key=_slide_sort_key,
        )
        month_survivors.extend(kept_slides)
        rejected["month_share"] += dropped

    # Step 5: overall deck cap (reserved slides stay guaranteed).
    if len(month_survivors) > config.slide_cap:
        capped_slides, dropped = _trim_with_reserve(
            month_survivors,
            limit=config.slide_cap,
            is_reserved=_slide_is_reserved,
            sort_key=_slide_sort_key,
        )
        rejected["cap"] += dropped
    else:
        capped_slides = month_survivors

    # Step 6: deterministic return order, spatial location clustering, and day coverage.
    ordered_slides = sorted(
        capped_slides, key=lambda slide: (slide.captured_at or datetime.min, slide.key)
    )
    final_slides = _assign_location_clusters(
        ordered_slides,
        cand_by_name,
        radius_km=config.location_cluster_radius_km,
    )
    covered_dates = {
        cand_by_name[name].captured_at.date()  # type: ignore[union-attr]
        for slide in final_slides
        for name in slide.names
        if cand_by_name[name].captured_at is not None
    }
    return Selection(
        slides=final_slides,
        rejected=rejected,
        days_covered=len(covered_dates),
        days_total=days_total,
    )


def _burst_queue_feasible(
    counts: Counter[int],
    *,
    remaining: int,
    last_cluster: int,
) -> bool:
    for cid, cnt in counts.items():
        if cnt <= 0:
            continue
        limit = (
            remaining // 2 if (last_cluster >= 0 and cid == last_cluster) else (remaining + 1) // 2
        )
        if cnt > limit:
            return False
    return True


def _companion_rank(lead: Slide, other: Slide) -> tuple[int, float, float, str]:
    if lead.captured_at is not None and other.captured_at is not None:
        if other.captured_at.year != lead.captured_at.year:
            return (
                0,
                float(_day_of_year_distance(lead.captured_at, other.captured_at)),
                -other.score,
                other.key,
            )
        gap_seconds = abs((other.captured_at - lead.captured_at).total_seconds())
        if gap_seconds <= DEFAULT_SIMILAR_TIME_DAYS * 86400.0:
            return (1, gap_seconds, -other.score, other.key)
    return (2, 0.0, -other.score, other.key)


def _order_run_burst_safe(run: Sequence[Slide], prev_cluster: int) -> list[Slide]:
    chronological = sorted(run, key=lambda s: (s.captured_at or datetime.min, s.key))
    ok = True
    prev = prev_cluster
    for slide in chronological:
        if prev >= 0 and slide.cluster == prev:
            ok = False
            break
        prev = slide.cluster
    if ok:
        return chronological
    return list(run)


def _decrement_burst_count(counts: Counter[int], cluster_id: int) -> None:
    if cluster_id >= 0:
        counts[cluster_id] -= 1
        if counts[cluster_id] <= 0:
            del counts[cluster_id]


def day_order(
    selection: Selection,
    *,
    seed: date,
    buckets_count: int = DEFAULT_DAY_ORDER_BUCKETS,
    location_run_max_len: int = DEFAULT_LOCATION_RUN_MAX_LEN,
) -> list[str]:
    """Order slides into a deterministic daily playlist separating consecutive burst clusters.

    When slides carry ``location_cluster`` labels and ``location_run_max_len > 1``, slides from
    broadly the same location are grouped into bounded chronological mini-runs (preferring
    cross-year revisits and similar-time trips) while preventing any single location from
    dominating consecutive slots.
    """
    if not selection.slides:
        return []
    if buckets_count <= 0:
        raise ValueError("buckets_count must be positive")
    if location_run_max_len <= 0:
        raise ValueError("location_run_max_len must be positive")

    ordered = sorted(selection.slides, key=lambda slide: (-slide.score, slide.key))
    total = len(ordered)
    base_size, remainder = divmod(total, buckets_count)

    buckets: list[list[Slide]] = []
    cursor = 0
    for bucket_idx in range(buckets_count):
        bucket_size = base_size + (1 if bucket_idx < remainder else 0)
        bucket = ordered[cursor : cursor + bucket_size]
        cursor += bucket_size
        random.Random(f"{seed.isoformat()}:{bucket_idx}").shuffle(bucket)
        buckets.append(bucket)

    max_len = max(len(bucket) for bucket in buckets)
    interleaved: list[Slide] = []
    for round_idx in range(max_len):
        for bucket in buckets:
            if round_idx < len(bucket):
                interleaved.append(bucket[round_idx])

    has_locations = location_run_max_len > 1 and any(
        slide.location_cluster is not None for slide in interleaved
    )

    result: list[Slide] = []
    queue = list(interleaved)
    counts = Counter(slide.cluster for slide in queue if slide.cluster >= 0)

    if not has_locations:
        while queue:
            prev_cluster = result[-1].cluster if result else -1
            remaining = len(queue)
            # Pigeonhole guard: emit any cluster exceeding half the remaining slots.
            forced_cluster = next(
                (
                    cluster_id
                    for cluster_id, count in counts.items()
                    if count > remaining // 2 and (prev_cluster < 0 or cluster_id != prev_cluster)
                ),
                None,
            )
            nxt = queue.pop(0)
            if forced_cluster is not None:
                if nxt.cluster != forced_cluster:
                    swap_idx = next(
                        pos for pos, other in enumerate(queue) if other.cluster == forced_cluster
                    )
                    queue[swap_idx], nxt = nxt, queue[swap_idx]
            elif prev_cluster >= 0 and nxt.cluster == prev_cluster:
                alt_idx = next(
                    (
                        pos
                        for pos, other in enumerate(queue)
                        if other.cluster < 0 or other.cluster != prev_cluster
                    ),
                    None,
                )
                if alt_idx is not None:
                    queue[alt_idx], nxt = nxt, queue[alt_idx]

            _decrement_burst_count(counts, nxt.cluster)
            result.append(nxt)
        return [slide.key for slide in result]

    last_run_loc: int | None = None
    while queue:
        prev_cluster = result[-1].cluster if result else -1
        remaining = len(queue)
        forced_cluster = next(
            (
                cluster_id
                for cluster_id, count in counts.items()
                if count > remaining // 2 and (prev_cluster < 0 or cluster_id != prev_cluster)
            ),
            None,
        )

        lead_idx: int | None = None
        if forced_cluster is not None:
            lead_idx = next(
                (
                    pos
                    for pos, other in enumerate(queue)
                    if other.cluster == forced_cluster
                    and (last_run_loc is None or other.location_cluster != last_run_loc)
                ),
                None,
            )
            if lead_idx is None:
                lead_idx = next(
                    pos for pos, other in enumerate(queue) if other.cluster == forced_cluster
                )
        else:
            if last_run_loc is not None:
                lead_idx = next(
                    (
                        pos
                        for pos, other in enumerate(queue)
                        if other.location_cluster != last_run_loc
                        and (prev_cluster < 0 or other.cluster < 0 or other.cluster != prev_cluster)
                    ),
                    None,
                )
            if lead_idx is None:
                lead_idx = next(
                    (
                        pos
                        for pos, other in enumerate(queue)
                        if prev_cluster < 0 or other.cluster < 0 or other.cluster != prev_cluster
                    ),
                    0,
                )

        lead = queue.pop(lead_idx)
        _decrement_burst_count(counts, lead.cluster)

        loc = lead.location_cluster
        if loc is None:
            result.append(lead)
            last_run_loc = None
            continue

        run: list[Slide] = [lead]
        # Pull up to location_run_max_len - 1 companions from the same location cluster.
        while len(run) < location_run_max_len:
            ranked_candidates = sorted(
                (
                    (_companion_rank(lead, other), pos)
                    for pos, other in enumerate(queue)
                    if other.location_cluster == loc
                ),
                key=lambda item: item[0],
            )
            picked_pos: int | None = None
            for _, pos in ranked_candidates:
                cand_slide = queue[pos]
                if run[-1].cluster >= 0 and cand_slide.cluster == run[-1].cluster:
                    continue
                trial_run = _order_run_burst_safe([*run, cand_slide], prev_cluster)
                trial_counts = counts.copy()
                _decrement_burst_count(trial_counts, cand_slide.cluster)
                if _burst_queue_feasible(
                    trial_counts,
                    remaining=len(queue) - 1,
                    last_cluster=trial_run[-1].cluster,
                ):
                    picked_pos = pos
                    break
            if picked_pos is None:
                break
            companion = queue.pop(picked_pos)
            _decrement_burst_count(counts, companion.cluster)
            run.append(companion)

        ordered_run = _order_run_burst_safe(run, prev_cluster)
        result.extend(ordered_run)
        last_run_loc = loc

    return [slide.key for slide in result]
