# photo_app — Agent Guide

## Overview
`photo_app` is a Python photo classification project managed with `uv`.

## Project Layout
- `src/photo_app/` — Application source code (keep CLI/UI separate from classification logic).
- `tests/` — `pytest` unit and integration tests.
- `docs/architecture.md` — Recorded architecture decisions, 4 GB Raspberry Pi constraints, and target module boundaries.
- `.agents/skills/` — On-demand project workflows (e.g., `github-tracking`).

## Architecture Boundaries
- `photo_app` is a local-first Python library + CLI designed for a 4 GB Raspberry Pi (Nextcloud library -> Stage 1 pure-Pillow EXIF/quality/dHash analyzers + Stage 2 quantized ONNX CLIP classifier -> SQLite WAL catalog -> daily Waveshare 10.1" 1920x1200 curator/renderer -> `kitchen-display` schema-2 publisher).
- Keep `models.py` free of ML/UI/storage imports, keep core modules (`models`, `scanner`, `analyzers`, `classifiers`, `pipeline`, `catalog`, `sources`, `curator`, `renderer`, `publishers`) completely independent of `cli.py`, and lazy-load heavy/optional runtime dependencies (such as `onnxruntime` and `pillow-heif`) behind protocols. See `docs/architecture.md` for details.

## Commands
- Install / sync dependencies: `uv sync`
- Run tests: `uv run pytest`
- Type check: `uv run mypy src tests`
- Lint: `uv run ruff check .`
- Format check: `uv run ruff format --check .`

## Coding Conventions
- Use type hints on all public functions, methods, and data structures (enforced by `mypy`).
- Prefer `pathlib.Path` over `os.path` for filesystem paths.
- Keep model loading and inference behind a clean interface so classifiers can be tested with fakes/mocks without downloading model weights.
- Do not commit large sample images, model weights, or `.env` files. In `tests/`, generate tiny synthetic images programmatically (in memory or `tmp_path`) rather than committing binary image fixtures. When a local gitignored `data/sample_photos/` directory exists, it may be used for read-only manual smoke checks or local threshold calibration only.

## Task Tracking
- Work is tracked in GitHub Issues and a GitHub Project board.
- Activate the `github-tracking` skill whenever picking up, creating, updating, or finishing a task.

## Delegation, Scope & TDD
- **One issue per branch:** Scope every code change to a single GitHub Issue on a dedicated branch (`issue-<N>-<slug>`).
- **Strict scope boundaries:** Only implement what is listed in the issue's *In Scope* and *Acceptance Criteria*. Do not refactor unrelated code or fix adjacent bugs inline — open a follow-up GitHub Issue instead.
- **Clarify before coding:** If requirements or acceptance criteria are ambiguous, stop and ask rather than guessing. For non-trivial issues, present a short plan (files to change and test cases to add) before editing code.
- **TDD workflow (Red → Green → Refactor):** For behavior and code changes:
  1. Write failing `pytest` test(s) covering the acceptance criteria and key edge cases, and run them to confirm they fail for the expected reason.
  2. Implement the minimal code needed to make the tests pass.
  3. Refactor while keeping tests green.
  4. Never skip, weaken, or delete existing tests to force a passing suite without explicit user approval.
  *(For docs-, config-, or CI-only tasks with no runtime behavior changes, mark TDD N/A while still running all verification checks.)*
- **Local commits:** Commit verified changes locally on the issue branch using Conventional Commits (`feat:`, `fix:`, `docs:`, `chore:`, `test:`, `refactor:`) before handoff so the git working tree is clean and reviewable.
- **PR & merge convention:** Once approved, open a PR linked via `Closes #<N>`, wait for GitHub Actions CI (`check`) to pass, and merge with `--rebase --delete-branch`.
- **Approval gates:** Ask before adding new dependencies, changing public APIs/architecture, deleting files or data, pushing branches, opening/merging PRs, or closing issues.

## Definition of Done
Before considering a code change complete:
1. Run `uv run ruff check .`, `uv run ruff format --check .`, and `uv run mypy src tests` with zero errors.
2. Run `uv run pytest` and confirm all tests pass.
3. Keep changes scoped to the active issue and commit them locally on the issue branch so the git working tree is clean and reviewable.
4. Provide a brief handoff **inline in the response** (not buried solely inside a separate walkthrough/artifact) containing:
   - Changes mapped to each acceptance criterion and automated verification results.
   - **Isolated Testability Proof:** concrete command(s) proving the change is isolatable and testable locally (targeted `pytest` tests with synthetic/fake fixtures, module-boundary checks) without deploying the entire app (or `N/A` for docs/CI-only tasks).
   - **Human-Reviewable Check (Example Outputs):** a concrete command and actual user-visible output (e.g., CLI table, log, manifest, rendered image/contact sheet, or diff) demonstrating the new behavior directly, not just test pass counts.
   - **Deploy & End-to-End Verification Steps:** exact commands to deploy/update the full app (e.g., on `dockerpi` via `git pull` + `docker compose pull`/`build` + `run --rm`) and observe the change end-to-end (or explicit `N/A` when no runtime/deploy behavior changes).
   - A **Plan vs. Execution Delta** explicitly highlighting any deviation, unexpected catch, or scope adjustment relative to the approved plan (or stating `None — implemented as planned`).
   - Any follow-up issues logged.
