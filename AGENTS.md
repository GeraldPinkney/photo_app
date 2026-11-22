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

## Delegation, Scope & TDD
- **One issue per branch:** Scope every code change to a single GitHub Issue on a dedicated branch (`issue-<N>-<slug>`).
- **Strict scope boundaries:** Only implement what is listed in the issue's *In Scope* and *Acceptance Criteria*. Do not refactor unrelated code or fix adjacent bugs inline — open a follow-up GitHub Issue instead.
- **Clarify before coding:** If requirements or acceptance criteria are ambiguous, stop and ask rather than guessing. For non-trivial issues, present a short plan (files to change and test cases to add) before editing code.
- **TDD workflow (Red → Green → Refactor):**
  1. Write failing `pytest` test(s) covering the acceptance criteria and key edge cases, and run them to confirm they fail for the expected reason.
  2. Implement the minimal code needed to make the tests pass.
  3. Refactor while keeping tests green.
  4. Never skip, weaken, or delete existing tests to force a passing suite without explicit user approval.
- **Approval gates:** Ask before adding new dependencies, changing public APIs/architecture, deleting files or data, pushing branches, opening/merging PRs, or closing issues.

## Definition of Done
Before considering a code change complete:
1. Run `uv run ruff check .` and `uv run ruff format --check .` with zero errors.
2. Run `uv run pytest` and confirm all tests pass.
3. Keep changes scoped to the active issue and leave the git working tree clean/reviewable.
4. Provide a brief handoff listing changes mapped to acceptance criteria, verification results, and any follow-up issues logged.
