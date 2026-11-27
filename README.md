# photo_app

A local-first Python library and CLI tool for classifying a personal Nextcloud photo library and curating a daily 1920×1200 photo-frame rotation for a Raspberry Pi running [`kitchen-display`](https://github.com/GeraldPinkney/kitchen-display) on a Waveshare 10.1" display.

## Project Intent

`photo_app` is built around a real-world home setup: photos live in **Nextcloud** (which remains the permanent source of truth), and a **Raspberry Pi (4 GB RAM)** driving a **Waveshare 10.1" (1920×1200) display** runs `kitchen-display` as a photo frame that refreshes with a curated set of photos each day.

The project solves two connected problems:

1. **Batch & incremental photo processing** of existing and newly added Nextcloud photos across four dimensions:
   - **EXIF & capture metadata** — true capture timestamp (`DateTimeOriginal` Sub-IFD → IFD0 → filename fallback, never file/WebDAV `mtime`), upright dimensions, camera/lens, GPS, and orientation.
   - **Quality & culling triage** — pure-Pillow luma/exposure, 256 px Laplacian sharpness, 1920×1200 display admission & screenshot heuristics, and 64-bit `dHash` Union-Find burst/near-duplicate grouping.
   - **Custom user-defined categories & exclusions** — e.g., boosting `family`, `travel`, `pets`, `landscape` while excluding `receipt`, `document`, `screenshot`, and clutter from frame rotation.
   - **Scene & visual tagging** — open-vocabulary visual tags and optional embeddings describing what is in each photo.
2. **Daily photo-frame curation, rendering & publishing** — selecting a diverse, high-quality daily deck (with recency decay, "On This Month" anniversary boost, ceilings/cooldowns, portrait diptych pairing, and burst separation), rendering 1920×1200 progressive JPEGs, and publishing a drop-in `schema: 2` `manifest.json` directly to `kitchen-display` (locally on the Pi or remotely over SSH/rsync).

## Design Principles & Hardware Guardrails

- **Runs locally on a 4 GB Raspberry Pi alongside Chromium:** `kitchen-display`'s live Chromium kiosk uses ~400–900 MB RAM, so `photo_app` targets **< 1 GB peak RSS**—pure Pillow for Stage 1 (< 100 MB), image-only INT8 ONNX CLIP/MobileCLIP + precomputed text embeddings for Stage 2 (< 700 MB) with bounded `onnxruntime` threads/arena reading from the 1920 px normalized cache, and zero PyTorch runtime on the Pi.
- **100% private and offline:** Personal Nextcloud photos never leave the home network for classification.
- **Non-destructive & read-only on Nextcloud:** Culling produces triage flags, quality scores, and reports—`photo_app` never deletes or mutates original photos in Nextcloud.
- **Separate classification from frame eligibility:** A receipt or blurry nostalgic photo remains cataloged; calibrated margin-based exclusions and curation rules keep it off the living-room frame without naive flat-softmax false positives.
- **User overrides beat ML:** Manual/Nextcloud signals (`user_override` in SQLite, favorites, exclusion lists, path allowlists/denylists) persist across re-runs and take precedence over automated predictions.
- **Resumable & incremental by default:** Per-photo fingerprinting, normalized 1920 px local cache, and SQLite WAL persistence ensure multi-hour backfills survive reboots and only new/changed photos are re-processed (with thermally polite bounded batching on the Pi).
- **Clean library + CLI separation:** Core models, analyzers, classifiers, catalog, curator, renderer, and publishers live in reusable Python modules behind typed protocols; the CLI is a thin wrapper.

## Non-Goals (Keeping Scope Focused)

- Replacing Nextcloud or building a standalone photo-storage service / DAM — Nextcloud remains the permanent source of truth for your photo library.
- Building a web UI in v1 (deferred; any future local UI would only be a lightweight companion for reviewing tags, overrides, or frame curation).
- Modifying `kitchen-display/kiosk/photo.html` or kiosk display units — `photo_app` integrates via the existing `schema: 2` `manifest.json` contract.
- Running multi-GB local VLMs (e.g., LLaVA, Qwen2-VL) or full FP32 PyTorch stacks on the 4 GB Pi.
- Standalone named face/person recognition in v1–Phase 4 (deferred; may later read Nextcloud Recognize tags if desired).
- Automatically deleting or mutating original files in Nextcloud.

## Architecture at a Glance

```text
Nextcloud Photos (local mount/sync or WebDAV w/ safety guards) [#8]
  -> Scanner (pathlib image discovery) [#2]
  -> Stage 1: Fast Local Analyzers (<100 MB RAM: EXIF, quality/cull, dHash burst dedup) [#10]
  -> Stage 2: Pluggable Visual Classifier (ONNX Runtime INT8 CLIP/MobileCLIP, <700 MB RAM) [#6]
  -> SQLite WAL Incremental Catalog & 1920px Normalized Cache [#7]
  -> Output:
       - v1 CLI Console Summary Table [#3]
       - Daily Curator & 1920x1200 Slide Renderer (single / diptych / backdrop + captions) [#11]
       - kitchen-display Publisher (schema: 2 manifest.json, local Pi & SSH/rsync push) [#9]
```

See [docs/architecture.md](docs/architecture.md) for full architectural decisions, RAM budgets, module boundaries, and testing rules.
See [docs/boundary.md](docs/boundary.md) for the producer/consumer split with `kitchen-display`: who owns discovery, curation, rendering, the manifest, serving and screen-off, and how a contract change is sequenced.

## Roadmap (Recommended Execution Order)

- **Phase 0 — Foundation & Architecture *(Done)*:**
  - [#4](https://github.com/GeraldPinkney/photo_app/issues/4) — Repo scaffold, `uv`, `ruff`, `mypy`, GitHub Actions CI, and PR/issue templates
  - [#1](https://github.com/GeraldPinkney/photo_app/issues/1) — Project vision, architecture decisions, and roadmap
- **Phase 1 & 2 — Core Abstractions, Stage 1 Analyzers & v1 CLI:**
  - [#2](https://github.com/GeraldPinkney/photo_app/issues/2) — Typed domain models (`rel_path` + optional fingerprints, separated categories/exclusions), `Classifier` protocol, `pathlib` scanner, pipeline, and fake-classifier unit tests
  - [#10](https://github.com/GeraldPinkney/photo_app/issues/10) — Stage 1 fast local analyzers: EXIF capture metadata, pure-Pillow luma/sharpness/admission/screenshot heuristics, and 64-bit `dHash` Union-Find burst deduplication (plus optional `pillow-heif` for `.heic`)
  - [#3](https://github.com/GeraldPinkney/photo_app/issues/3) — Thin CLI entrypoint (`photo-app` / `python -m photo_app`) outputting a real Stage 1 console summary table + injectable Stage 2 classifier slot
- **Phase 3 & 4a — Incremental SQLite Catalog & Stage 2 Visual Classifier:**
  - [#7](https://github.com/GeraldPinkney/photo_app/issues/7) — SQLite WAL incremental catalog (with `user_override` and display history) and normalized 1920 px JPEG cache so backfills are resumable and feed CLIP from cached JPEGs
  - [#6](https://github.com/GeraldPinkney/photo_app/issues/6) — Lazy-loaded `onnxruntime` INT8 quantized CLIP/MobileCLIP (image-only runtime + cached text embeddings, bounded Pi threads/arena, calibrated margin exclusions, pinned model provenance, and local golden-set prompt calibration)
- **Phase 4b–4d — Nextcloud Sync, Daily Curation/Rendering & `kitchen-display` Cutover:**
  - [#8](https://github.com/GeraldPinkney/photo_app/issues/8) — Read-only Nextcloud WebDAV photo source adapter with shrinkage/error-rate/lock safety guards
  - [#11](https://github.com/GeraldPinkney/photo_app/issues/11) — Daily Waveshare 10.1" curator (semantic boosts/exclusions, "On This Month", diptychs, deterministic `day_order`) and 1920×1200 slide renderer
  - [#9](https://github.com/GeraldPinkney/photo_app/issues/9) — `kitchen-display` publisher (`schema: 2` `manifest.json`, local Pi & remote SSH/rsync push, shadow-mode `--dry-run` diff, and cutover disabling legacy `sync_photos.py` timer)
- **Future Considerations (Post-Phase 4):**
  - Human-in-the-loop overrides (Nextcloud Favorites/exclude albums and CLI `favorite`/`exclude` commands) and guest-safe path allowlists/denylists.
  - Actionable culling/cleanup reports (duplicate groups, blurry shots, screenshots) for manual Nextcloud hygiene.
  - Offline reverse-geocoding (GPS → city/region) for richer slide captions and location filtering.
  - Optional Nextcloud tag/Recognize sync (read existing Nextcloud tags/favorites or write `photo_app` tags back via WebDAV/OCS).

## Development Setup

Requires Python 3.12+ and [`uv`](https://docs.astral.sh/uv/) (on Raspberry Pi OS Bookworm, which ships Python 3.11 by default, `uv python install 3.12` provisions Python 3.12 automatically).

```powershell
# Install / sync dependencies
uv sync

# Run checks
uv run ruff check .
uv run ruff format --check .
uv run mypy src tests
uv run pytest
```

For coding conventions, TDD workflow, issue tracking, and agentic development guidelines, see [AGENTS.md](AGENTS.md).
