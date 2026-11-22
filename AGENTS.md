# photo_app — Agent Guide

## Overview
`photo_app` is a Python photo classification project managed with `uv`.

## Project Layout
- `src/photo_app/` — Application source code (keep CLI/UI separate from classification logic).
- `tests/` — `pytest` unit and integration tests.
- `.agents/skills/` — On-demand project workflows (e.g., `github-tracking`).

## Commands
- Install / sync dependencies: `uv sync`
- Run tests: `uv run pytest`
- Lint: `uv run ruff check .`
- Format check: `uv run ruff format --check .`

## Coding Conventions
- Use type hints on all public functions, methods, and data structures.
- Prefer `pathlib.Path` over `os.path` for filesystem paths.
- Keep model loading and inference behind a clean interface so classifiers can be tested with fakes/mocks without downloading model weights.
- Do not commit large sample images, model weights, or `.env` files.

## Task Tracking
- Work is tracked in GitHub Issues and a GitHub Project board.
- Activate the `github-tracking` skill whenever picking up, creating, updating, or finishing a task.

## Definition of Done
Before considering a code change complete:
1. Run `uv run ruff check .` and `uv run ruff format --check .` with zero errors.
2. Run `uv run pytest` and confirm all tests pass.
3. Keep changes scoped to the active issue and leave the git working tree clean/reviewable.
