"""Stage 1 pure-Pillow 64-bit dHash and Union-Find burst deduplication."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime

from PIL import Image

from photo_app.models import DeduplicationConfig

DEFAULT_DEDUPLICATION_CONFIG = DeduplicationConfig()


@dataclass(frozen=True, slots=True)
class BurstCandidate:
    """Minimal Stage 1 representation of a photo for burst clustering."""

    rel_path: str
    dhash: int
    captured_at: datetime | None = None
    sharpness: float = 0.0


def dhash(image: Image.Image) -> int:
    """Compute a 64-bit difference hash to catch near-duplicate burst frames."""
    grey = image.convert("L").resize((9, 8), Image.Resampling.LANCZOS)
    pixels = grey.tobytes()
    bits = 0
    for row in range(8):
        row_offset = row * 9
        for col in range(8):
            bits = (bits << 1) | int(pixels[row_offset + col] > pixels[row_offset + col + 1])
    return bits


def hamming_distance(left: int, right: int) -> int:
    """Return the bit-level Hamming distance between two 64-bit perceptual hashes."""
    return (left ^ right).bit_count()


def cluster(
    candidates: Sequence[BurstCandidate],
    config: DeduplicationConfig = DEFAULT_DEDUPLICATION_CONFIG,
) -> dict[str, int]:
    """Group burst frames by perceptual hash and capture gap.

    Preserves the dated-first / undated-non-bridging invariant:
    dated bursts are settled first, and undated photos may attach to at most
    one dated cluster without ever merging two separate dated clusters.
    """
    if not candidates:
        return {}

    ordered = sorted(candidates, key=lambda cand: (cand.captured_at or datetime.min, cand.rel_path))
    count = len(ordered)
    parent = list(range(count))
    has_dated = [cand.captured_at is not None for cand in ordered]

    def find(node: int) -> int:
        while parent[node] != node:
            parent[node] = parent[parent[node]]
            node = parent[node]
        return node

    def union(left: int, right: int) -> None:
        root_left = find(left)
        root_right = find(right)
        if root_left == root_right:
            return
        if root_left > root_right:
            root_left, root_right = root_right, root_left
        parent[root_right] = root_left
        has_dated[root_left] = has_dated[root_left] or has_dated[root_right]

    dated_indices = [idx for idx, cand in enumerate(ordered) if cand.captured_at is not None]
    undated_indices = [idx for idx, cand in enumerate(ordered) if cand.captured_at is None]

    # Dated-to-dated unions first so dated burst structure settles before undated attachment.
    for pos, left_idx in enumerate(dated_indices):
        left_cand = ordered[left_idx]
        assert left_cand.captured_at is not None
        for right_idx in dated_indices[pos + 1 :]:
            right_cand = ordered[right_idx]
            assert right_cand.captured_at is not None
            if (right_cand.captured_at - left_cand.captured_at).total_seconds() > (
                config.max_gap_seconds
            ):
                break
            if hamming_distance(left_cand.dhash, right_cand.dhash) <= config.max_hamming:
                union(left_idx, right_idx)

    # Undated candidates may attach to at most one dated cluster and never bridge two dated ones.
    for undated_idx in undated_indices:
        undated_cand = ordered[undated_idx]
        for dated_idx in dated_indices:
            if hamming_distance(undated_cand.dhash, ordered[dated_idx].dhash) <= config.max_hamming:
                root_u = find(undated_idx)
                root_d = find(dated_idx)
                if root_u != root_d and not (has_dated[root_u] and has_dated[root_d]):
                    union(root_u, root_d)
                    break

    for pos, left_idx in enumerate(undated_indices):
        left_cand = ordered[left_idx]
        for right_idx in undated_indices[pos + 1 :]:
            if hamming_distance(left_cand.dhash, ordered[right_idx].dhash) <= config.max_hamming:
                root_left = find(left_idx)
                root_right = find(right_idx)
                if root_left != root_right and not (has_dated[root_left] and has_dated[root_right]):
                    union(root_left, root_right)

    root_to_id: dict[int, int] = {}
    result: dict[str, int] = {}
    for idx, cand in enumerate(ordered):
        root = find(idx)
        if root not in root_to_id:
            root_to_id[root] = len(root_to_id)
        result[cand.rel_path] = root_to_id[root]
    return result


def select_representatives(
    candidates: Sequence[BurstCandidate],
    clusters: Mapping[str, int],
) -> dict[int, str]:
    """Select the sharpest representative ``rel_path`` per cluster (deterministic tie-break)."""
    best: dict[int, BurstCandidate] = {}
    for cand in candidates:
        cluster_id = clusters.get(cand.rel_path)
        if cluster_id is None:
            continue
        current = best.get(cluster_id)
        if current is None or (-cand.sharpness, cand.rel_path) < (
            -current.sharpness,
            current.rel_path,
        ):
            best[cluster_id] = cand
    return {cluster_id: cand.rel_path for cluster_id, cand in sorted(best.items())}
