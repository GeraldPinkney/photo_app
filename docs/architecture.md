# Architecture — `photo_app`

This document records the foundational architecture decisions from Issue [#1](https://github.com/GeraldPinkney/photo_app/issues/1) and defines the module boundaries that keep `photo_app` lightweight, testable, compatible with [`GeraldPinkney/kitchen-display`](https://github.com/GeraldPinkney/kitchen-display), and viable on a 4 GB Raspberry Pi.

## Target Environment & Constraints

- **Primary deployment topology (off-Pi Docker → display Pi 5, [#22](https://github.com/GeraldPinkney/photo_app/issues/22)):** `photo_app` runs as a scheduled, non-root `python:3.12-slim` Docker container (multi-arch `linux/amd64,linux/arm64`) on a separate home server (e.g., an ARM64 Raspberry Pi server with local SSD/HDD storage for `/data/catalog.db` SQLite WAL — never NFS/SMB), pulling photos from Nextcloud over WebDAV ([#8](https://github.com/GeraldPinkney/photo_app/issues/8)) and pushing rendered 1920×1200 slides + atomic `schema: 2` `manifest.json` over SSH/rsync ([#9](https://github.com/GeraldPinkney/photo_app/issues/9)) to the wall-mounted display Pi (`hermes@192.168.178.56`). This keeps the display Pi a quiet appliance with zero SD card cache churn or ML CPU spikes. See [deployment.md](deployment.md) and [cutover.md](cutover.md).
- **Display host hardware:** Wall-mounted **Raspberry Pi 5 (4 GB RAM, Debian Trixie)** driving a **Waveshare 10.1" (1920×1200) display**, with a nightly reboot window at **`02:30` (`02:28–02:38`)**—scheduled publish runs execute outside this window (e.g., `03:15` daily).
- **Direct on-Pi execution & memory budget (still supported):** When run directly on a 4 GB Raspberry Pi alongside `kitchen-display`'s Chromium kiosk (~400–900 MB RAM), realistic safe application headroom is **~1.5 GB**. `photo_app` targets **< 1 GB peak RSS** during batch runs (Stage 1 < 100 MB, Stage 2 < 700 MB via image-only INT8 ONNX encoder + precomputed text embeddings, bounded `onnxruntime.SessionOptions` with `intra_op_num_threads=2` and `enable_cpu_mem_arena=False`, reading from the 1920 px normalized cache rather than raw 12–48 MP originals).
- **Photo source:** Personal **Nextcloud** library (permanent system of record), accessed over read-only Nextcloud WebDAV ([#8](https://github.com/GeraldPinkney/photo_app/issues/8)) or a locally mounted/synced folder.
- **Display consumer:** `kitchen-display` serving `~/.local/share/kitchen-display/` on `:8788`, where `kiosk/photo.html` consumes `photos/manifest.json` (`schema: 2`) and 1920×1200 progressive JPEGs.
- **Privacy & connectivity:** **100% local/offline** classification—personal photos are not uploaded to cloud vision APIs.
- **Safety:** Strictly read-only with respect to original Nextcloud photos. Culling produces metadata flags and reports rather than deleting source files; WebDAV sync and publishing enforce shrinkage, error-rate, atomic-write, and path-traversal guards.

---

## Key Architectural Decisions

### 1. Layered Local-First Classification Pipeline
To support all four classification goals (EXIF metadata, quality/culling triage, custom categories, and scene tagging) within 4 GB RAM, processing is split into two stages:

1. **Stage 1 — Fast Local Analyzers (< 100 MB RAM, pure Pillow + stdlib) ([#10](https://github.com/GeraldPinkney/photo_app/issues/10)):**
   - **EXIF & capture metadata (`analyzers/exif.py`):** True capture timestamp with recorded `ExifMetadata.date_source` (`"exif" | "filename" | "folder" | None`) in strict precedence order: (1) EXIF Sub-IFD `0x8769` `DateTimeOriginal` → IFD0 `DateTime` (`"exif"`), (2) phone/cache filename timestamp (`"filename"`), (3) date-shaped parent folder inheritance (`"folder"` — full `YYYY-MM-DD`/`YYYY/MM/DD` wins over month-level `YYYY-MM`/`YYYY/MM` → day 1, while bare `YYYY/` folders stay undated; file/WebDAV `mtime` is never used). Also extracts upright dimensions after `ImageOps.exif_transpose()`, alpha-to-black RGB normalization, camera/GPS fields, and optional `pillow-heif` support for `.heic`.
   - **Quality & admission (`analyzers/quality.py`):** Pure-Pillow `mean_luma`, 256 px 4-neighbour Laplacian sharpness + rank percentiles, 1920×1200 display admission checks (`too_small`, `aspect`, `screenshot`), and `needs_backdrop` routing.
   - **Burst & near-duplicate grouping (`analyzers/dedup.py`):** Pure-Pillow 64-bit `dHash` and Union-Find burst clustering (time gap + Hamming threshold, preserving the dated-first / undated-non-bridging invariant) to pick the sharpest representative per burst.
   - Stage 1 runs first so unusable shots, screenshots, and burst duplicates can be flagged before invoking visual ML.
2. **Stage 2 — Pluggable Visual Classifier (< 700 MB RAM) ([#6](https://github.com/GeraldPinkney/photo_app/issues/6)):**
   - **Primary ML backend (`classifiers/onnx_clip.py`):** Quantized INT8 **CLIP / MobileCLIP** executed via **`onnxruntime`** (no PyTorch runtime required on the Raspberry Pi).
   - **Image-only runtime & pinned provenance:** Pre-computes and caches prompt text embeddings (JSON/`.npy`) so daily Pi runs only load the quantized INT8 image encoder (roughly halving RAM and avoiding runtime tokenizer bloat). Model artifacts live in gitignored `models/` with pinned URLs + SHA-256 checksums.
   - **Calibrated scoring (no naive flat softmax):** Separates positive category/scene scoring (`family`, `travel`, `pets`, `landscape`) from exclusion detection (`receipt`, `document`, `screenshot`, `clutter`) using multi-prompt ensembles and cosine-similarity / positive-vs-negative margin thresholds, plus optional visual embeddings for diversity scoring.
   - Encapsulated behind a typed `Classifier` protocol (`classifiers/base.py`) so unit tests run with in-memory fakes (zero weight downloads) and alternative backends remain swappable without changing core modules or CLI.

### 2. User Interface
- **v1:** Reusable Python library (`photo_app`) paired with a thin CLI entrypoint (`photo-app` / `python -m photo_app`) ([#3](https://github.com/GeraldPinkney/photo_app/issues/3)).
- **Deferred:** Any future local web UI would be a lightweight companion for reviewing tags, overrides, or curation—built strictly on top of the library API, never coupled into core modules and never replacing Nextcloud.

### 3. Output Format, Incremental Catalog & `kitchen-display` Delivery
- **v1 CLI output ([#3](https://github.com/GeraldPinkney/photo_app/issues/3)):** Structured **console summary table** showing scanned photos, predicted categories/tags, scores, and summary counts.
- **Incremental catalog & normalized cache ([#7](https://github.com/GeraldPinkney/photo_app/issues/7)):** Local **SQLite (WAL mode)** catalog (`catalog.py`) paired with a 1920 px normalized JPEG cache (collision-resistant `sha1[:10]-stem.jpg` naming, O(1) SOI/EOI integrity checks, atomic writes, path-traversal-safe pruning). Persists fingerprints (`etag`, `mtime`, `size`, schema/model versions), Stage 1 & Stage 2 results, explicit human overrides (`user_override`: `NULL | 'favorite' | 'exclude'`, surviving re-analysis), and publication-based display history (`last_shown_at`, `show_count`) so large libraries backfill resumably and feed CLIP from 1920 px cached JPEGs.
- **Display history records publication, not viewing ([#37](https://github.com/GeraldPinkney/photo_app/issues/37)):** `publishers/kitchen_display.py` stamps `last_shown_at` and increments `show_count` via `PhotoCatalog.record_display()` for every slide when a deck is published — superseding `kitchen-display` #29's `seen.json` (see [cutover.md](cutover.md#5-rotation-state-note)) as a publication proxy rather than verified on-screen viewing. While this roughly holds when a ~200-slide deck cycles completely during the day, the approximation breaks when: (1) **daily playback is incomplete** — the deck outgrows a day's viewing (e.g., `slide_cap` at 300 slides ≈ 150 min at 30 s/slide), or the frame is off/screensavered or left on a dashboard page, causing the 7-day cooldown (`recently_shown_penalty=0.7`) to penalise unviewed photos while leaving genuinely over-shown ones unprotected; or (2) **publish runs more than once** (manual catch-up, retry, or re-index), which re-stamps `last_shown_at` and reshuffles the next pass even though nothing was viewed in between. Replacing this proxy with kiosk-reported dwell/playback telemetry (e.g., a per-slide beacon or reading `kiosk/photo.html`'s client-side `kd-photo-index`) is explicitly **deferred**.
- **Daily curation & 1920×1200 rendering ([#11](https://github.com/GeraldPinkney/photo_app/issues/11)):** Combines multi-factor scoring (recency half-life, exposure curve, "On This Month" anniversary boost, `RECENT_RESERVE`, day/month ceilings), Stage 2 semantic exclusions & category boosts, portrait diptych pairing (`956+8+956`), deterministic date-seeded `day_order()` with burst separation, head-safe `cover()`, blurred `backdrop()`, gradient-scrim captions, content-addressed `render_key()`, and atomic progressive 4:2:0 JPEGs under 1.2 MB.
- **`kitchen-display` publisher ([#9](https://github.com/GeraldPinkney/photo_app/issues/9)):** Emits a drop-in `schema: 2` `manifest.json` consumed by `kitchen-display/kiosk/photo.html` with zero kiosk changes, supporting **local Pi publish** and **remote SSH/rsync push** (slides uploaded first → atomic `manifest.json` swap → safe stale pruning), `--output-dir` staging, `--dry-run` diff against an existing manifest, and explicit cutover disabling `kitchen-display`'s legacy `tools/sync_photos.py` timer so two writers never race on `~/.local/share/kitchen-display/photos/`.

### 4. Separation of Classification, Eligibility & User Overrides
- **Library classification != frame eligibility:** Every photo is classified and cataloged; curation rules and semantic exclusions determine whether it is eligible for the daily display.
- **Overrides beat ML (extensible design hook):** Data models and curation rules leave clean space for explicit user overrides (e.g., Nextcloud Favorites/exclude albums, CLI `favorite`/`exclude`, guest-safe path allowlists/denylists) to override ML predictions.

### 5. Nextcloud Source Abstraction ([#8](https://github.com/GeraldPinkney/photo_app/issues/8))
- Core scanning operates on local `pathlib.Path` trees (working immediately on mounted/synced Nextcloud folders).
- Direct read-only Nextcloud WebDAV crawling (`Depth: 1` BFS `PROPFIND`, reverse-proxy `href` prefix handling, streaming downloads, >50% shrinkage abort, >20% error-rate abort, non-blocking sync lock, bare-cron env loader) lives behind `sources/` so transport never leaks into analyzers, classifiers, or curation.

---

## Data Flow

```mermaid
flowchart LR
    Source["Nextcloud / Local Folder\n(sources/ [#8])"] --> Scanner["scanner.py [#2]\n(pathlib discovery)"]
    Scanner --> Stage1["analyzers/ [#10]\n(EXIF, quality/cull, dHash dedup)"]
    Stage1 --> Stage2["classifiers/ [#2, #6]\n(Classifier protocol -> ONNX CLIP / Fake)"]
    Stage2 --> Pipeline["pipeline.py [#2]\n(PhotoAnalysis results)"]
    Pipeline --> CLI["cli.py [#3]\n(v1 console summary table)"]
    Pipeline --> Catalog["catalog.py [#7]\n(SQLite WAL + 1920px cache)"]
    Catalog --> Curator["curator.py + renderer.py [#11]\n(Daily deck & 1920x1200 JPEGs)"]
    Curator --> Publisher["publishers/kitchen_display.py [#9]\n(schema-2 manifest, local & SSH push)"]
```

---

## Target Module Layout & Dependency Rules

All application code lives under `src/photo_app/`:

| Module / Package | Responsibility | Phase / Issue |
| :--- | :--- | :--- |
| `models.py` | Typed domain models (`Photo`, `ClassificationResult`, `PhotoAnalysis`, and Stage 1 `ExifMetadata`, `QualityReport`, config dataclasses). | Phase 1 ([#2](https://github.com/GeraldPinkney/photo_app/issues/2)), Phase 2 ([#10](https://github.com/GeraldPinkney/photo_app/issues/10)) |
| `scanner.py` | Deterministic `pathlib`-based image discovery for common extensions. | Phase 1 ([#2](https://github.com/GeraldPinkney/photo_app/issues/2)) |
| `classifiers/base.py` | `Classifier` protocol and backend-agnostic label/score interfaces. | Phase 1 ([#2](https://github.com/GeraldPinkney/photo_app/issues/2)) |
| `pipeline.py` | Orchestrates photo scanning, Stage 1 analyzers, and Stage 2 classification. | Phase 1 ([#2](https://github.com/GeraldPinkney/photo_app/issues/2)) |
| `cli.py`, `__main__.py` | Thin CLI argument parsing, dependency wiring, console table output, and publish commands. | Phase 1 ([#3](https://github.com/GeraldPinkney/photo_app/issues/3)) |
| `analyzers/` | Stage 1 fast local analyzers (`exif.py`, `quality.py`, `dedup.py`). | Phase 2 ([#10](https://github.com/GeraldPinkney/photo_app/issues/10)) |
| `classifiers/onnx_clip.py` | Local `onnxruntime` INT8 CLIP/MobileCLIP implementation of `Classifier`. | Phase 3 ([#6](https://github.com/GeraldPinkney/photo_app/issues/6)) |
| `catalog.py` | SQLite WAL persistence, display history, and normalized 1920 px JPEG cache. | Phase 4a ([#7](https://github.com/GeraldPinkney/photo_app/issues/7)) |
| `sources/` | Photo source protocol (`base.py`) and read-only Nextcloud WebDAV adapter (`nextcloud.py`). | Phase 4b ([#8](https://github.com/GeraldPinkney/photo_app/issues/8)) |
| `curator.py` | Daily photo-frame selection rules (semantic boosts/exclusions, ceilings, anniversary boost, diptych pairing, `day_order`). | Phase 4c ([#11](https://github.com/GeraldPinkney/photo_app/issues/11)) |
| `renderer.py` | 1920×1200 Waveshare slide renderer (`cover`, `backdrop`, `diptych`, captions, content-addressed `render_key`, progressive JPEG). | Phase 4c ([#11](https://github.com/GeraldPinkney/photo_app/issues/11)) |
| `publishers/` | `kitchen_display.py` publisher (`schema: 2` `manifest.json`, local Pi & SSH/rsync push, `--dry-run`). | Phase 4d ([#9](https://github.com/GeraldPinkney/photo_app/issues/9)) |

### Strict Boundary Rules
1. **`models.py` is leaf-only:** No imports from `cli`, `classifiers`, `analyzers`, `sources`, `catalog`, `curator`, `renderer`, `publishers`, or third-party ML libraries.
2. **Core never imports CLI:** Nothing outside `cli.py` / `__main__.py` may import `cli`.
3. **Lazy-load heavy/optional dependencies:** Runtime backends (`onnxruntime`, optional `pillow-heif`) must be imported inside their concrete module or loader so `import photo_app` and fake-based unit tests stay fast with zero weight downloads.
4. **Pure `pathlib.Path` interfaces:** Filesystem paths use `pathlib.Path` across all internal APIs.
5. **Cross-platform dev & CI:** Production targets ARM64 Linux (Raspberry Pi), while development and CI also run on Windows/Ubuntu—Unix-specific primitives (like `fcntl.flock` or DejaVuSans font paths) must have clean fallbacks.

---

## Recommended Implementation Order

To get useful output early and avoid rework or unresumable backfills, implement the phases in this order:

`#2` (models/scanner/protocols with `rel_path` & optional fingerprints) → `#10` (Stage 1 real Pillow analyzers) → `#3` (CLI console table wired to real Stage 1 + injectable Stage 2) → `#7` (SQLite WAL catalog, `user_override`, 1920 px cache) → `#6` (Stage 2 ONNX CLIP reading from 1920 px cache + golden-set calibration) → `#8` (Nextcloud WebDAV source) → `#11` (daily curator & 1920×1200 renderer) → `#9` (`kitchen-display` publisher & cutover).

---

## Testing Strategy

- **Default test suite (`uv run pytest`):** Runs 100% offline in seconds using synthetic images generated programmatically in memory or `tmp_path`, fake `Classifier` / mocked ONNX sessions, mocked HTTP/WebDAV fixtures, and injected command runners for SSH/rsync tests.
- **Model-backed / live tests (Phase 3+):** Any test requiring real ONNX weights or live Nextcloud/SSH access must be explicitly marked/opt-in (e.g., `@pytest.mark.slow` / `@pytest.mark.onnx`) so default TDD runs and GitHub Actions CI remain fast and deterministic.
- **Local prompt & threshold calibration (Phase 3+):** Maintain a local, gitignored golden set (~50–100 personal photos with expected keep/exclude/category labels) and run the calibration helper (`photo-app calibrate`, [#6](https://github.com/GeraldPinkney/photo_app/issues/6)) to measure precision/recall before publishing semantic exclusions to the live frame.
- **Burst-dedup threshold calibration ([#34](https://github.com/GeraldPinkney/photo_app/issues/34)):** Run `photo-app calibrate-dedup --catalog-db <db>` (or `--photos-dir <dir>`) to sweep `(max_hamming, max_gap_seconds)` settings headlessly, inspect per-day composition, and render marginal-cluster contact sheets (`--contact-sheets <dir>`) before changing `DEFAULT_DEDUP_MAX_HAMMING` (`12`) or `DEFAULT_DEDUP_MAX_GAP_SECONDS` (`90.0`).
  - **Measured calibration (`dockerpi`, 2026-12-30, `admitted=399: dated=398, undated=1, days_total=104`):** `8:90` produced `DupRej=58`, `DayCeil=47`, `Slides=242`, `Days=104/104`; `12:90` collapsed 8 additional tight bursts (`DupRej=66`, `DayCeil=42`, `Slides=239`, `Days=104/104`) while staying below the `dH=14` undated/dated collision seen in marginal cluster `[12]` (`penguin-waddle.jpg` vs. `25-05-25 07-25-47 0028.jpg`). `16:90` dropped day coverage (`103/104`, `DupRej=75`, `DayCeil=38`, `Slides=238`), and gap (`60–300s`) was insensitive at `max_hamming <= 12`. Selected default: **`12:90`**.
- **Human-in-the-loop overrides ([#52](https://github.com/GeraldPinkney/photo_app/issues/52)):** `PhotoCatalog.set_user_override` is exposed via `photo-app override {exclude,favorite,clear,list} --catalog-db <db>`. During `sync_and_publish`, Nextcloud WebDAV `<oc:favorite>` stars propagate as `user_override='favorite'` (`override_note='nextcloud:favorite'`) without clobbering explicit CLI overrides, and collections matching `NextcloudConfig.exclude_folders` (default `no-frame`, plus dot-prefixed folders like `.no-frame`) are skipped read-only during discovery.
