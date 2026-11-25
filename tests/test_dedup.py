from __future__ import annotations

import io
from datetime import datetime, timedelta

from PIL import Image, ImageDraw

from photo_app.analyzers.dedup import (
    BurstCandidate,
    cluster,
    dhash,
    hamming_distance,
    select_representatives,
)
from photo_app.models import DeduplicationConfig


def _gradient_image(size: tuple[int, int] = (256, 192), *, flip: bool = False) -> Image.Image:
    img = Image.new("RGB", size)
    draw = ImageDraw.Draw(img)
    width, height = size
    for x in range(width):
        val = int(255 * x / max(1, width - 1))
        if flip:
            val = 255 - val
        draw.line([(x, 0), (x, height)], fill=(val, val, val))
    return img


def test_dhash_is_64bit_robust_to_jpeg_reencode_and_distinguishes_images() -> None:
    orig = _gradient_image((320, 240))
    buf = io.BytesIO()
    orig.save(buf, format="JPEG", quality=60)
    buf.seek(0)
    reencoded = Image.open(buf)

    h_orig = dhash(orig)
    h_jpeg = dhash(reencoded)
    h_flipped = dhash(_gradient_image((320, 240), flip=True))

    assert 0 <= h_orig < (1 << 64)
    assert hamming_distance(h_orig, h_jpeg) <= 8
    assert hamming_distance(h_orig, h_flipped) > 32


def test_cluster_empty_and_dated_burst_thresholds() -> None:
    assert cluster([]) == {}

    base = datetime(2025, 8, 1, 10, 0, 0)
    candidates = [
        BurstCandidate("a.jpg", dhash=0b11110000, captured_at=base, sharpness=10.0),
        BurstCandidate(
            "b.jpg",
            dhash=0b11110001,  # Hamming 1
            captured_at=base + timedelta(seconds=30),
            sharpness=25.0,
        ),
        BurstCandidate(
            "c.jpg",
            dhash=0b11110000,  # Same hash but > 90s gap
            captured_at=base + timedelta(seconds=180),
            sharpness=30.0,
        ),
        BurstCandidate(
            "d.jpg",
            dhash=0xFFFFFFFFFFFFFFFF,  # Within time gap, large Hamming
            captured_at=base + timedelta(seconds=10),
            sharpness=15.0,
        ),
    ]

    clusters = cluster(candidates)
    assert clusters["a.jpg"] == clusters["b.jpg"]
    assert clusters["c.jpg"] != clusters["a.jpg"]
    assert clusters["d.jpg"] != clusters["a.jpg"]

    tight = DeduplicationConfig(max_hamming=0, max_gap_seconds=10.0)
    tight_clusters = cluster(candidates, config=tight)
    assert tight_clusters["a.jpg"] != tight_clusters["b.jpg"]


def test_cluster_undated_never_bridges_two_dated_clusters() -> None:
    day1 = datetime(2025, 1, 1, 12, 0, 0)
    day2 = datetime(2025, 1, 2, 12, 0, 0)
    shared_hash = 0x0F0F0F0F0F0F0F0F

    candidates = [
        BurstCandidate("dated_1.jpg", dhash=shared_hash, captured_at=day1, sharpness=10.0),
        BurstCandidate("dated_2.jpg", dhash=shared_hash, captured_at=day2, sharpness=20.0),
        BurstCandidate("undated_a.jpg", dhash=shared_hash, captured_at=None, sharpness=30.0),
        BurstCandidate("undated_b.jpg", dhash=shared_hash, captured_at=None, sharpness=5.0),
    ]

    clusters = cluster(candidates)
    assert clusters["dated_1.jpg"] != clusters["dated_2.jpg"]
    # Undated photos may attach to at most one dated cluster, never bridging both.
    assert clusters["undated_a.jpg"] in {clusters["dated_1.jpg"], clusters["dated_2.jpg"]}
    assert clusters["dated_1.jpg"] != clusters["dated_2.jpg"]


def test_select_representatives_picks_sharpest_with_deterministic_tiebreak() -> None:
    candidates = [
        BurstCandidate("burst/02.jpg", dhash=1, sharpness=50.0),
        BurstCandidate("burst/01.jpg", dhash=1, sharpness=50.0),
        BurstCandidate("burst/03.jpg", dhash=1, sharpness=12.0),
        BurstCandidate("solo.jpg", dhash=999, sharpness=5.0),
    ]
    clusters = {"burst/02.jpg": 0, "burst/01.jpg": 0, "burst/03.jpg": 0, "solo.jpg": 1}

    reps = select_representatives(candidates, clusters)
    assert reps == {0: "burst/01.jpg", 1: "solo.jpg"}
