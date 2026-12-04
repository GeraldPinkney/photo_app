---
name: issue-tdd-workflow
description: >-
  Use this skill when planning or implementing a GitHub Issue for photo_app
  using the project's Plan -> Branch -> TDD (Red/Green/Refactor) -> Verify ->
  Local Commit handoff workflow.
---

# Issue Planning & TDD Delivery Workflow

Follow this end-to-end procedure when picking up a `photo_app` GitHub Issue.

## 1. Context & Planning (Before Editing Code)
1. Read the full issue (`gh issue view <N>`), relevant sections of `docs/architecture.md`, and any referenced code links (e.g. `GeraldPinkney/kitchen-display`).
2. Check if new dependencies or public API changes are needed (both require explicit user approval per `AGENTS.md`).
3. Present a concise plan covering:
   - Target files and public API signatures / data models
   - Concrete TDD test cases and edge cases
   - Any small design ambiguities to confirm
4. Wait for user agreement before creating a branch or editing code.

## 2. Branch & Board Setup
1. Activate `github-tracking` to move issue `#<N>` to **In Progress** on Project 5.
2. Cut a dedicated branch from clean `main`:
   ```powershell
   git checkout -b issue-<N>-<short-slug>
   ```

## 3. TDD Execution (Red -> Green -> Refactor)
*(For docs-, config-, or CI-only tasks with no runtime behavior changes, mark TDD N/A and proceed directly to edits and Step 4.)*

1. **Red:** Write failing `pytest` tests in `tests/` covering acceptance criteria, edge cases, and module boundary invariants (synthetic data in `tmp_path` or in-memory only). Run `uv run pytest` and confirm tests fail for the expected reason.
2. **Green:** Implement the minimal, strictly typed code under `src/photo_app/` to make all tests pass.
3. **Refactor & Format:** Clean up code and run formatting immediately so lint/format checks pass on the first verification pass:
   ```powershell
   uv run ruff format .
   ```

## 4. Verification & Human-Reviewable Check
1. Run the full quality gate:
   ```powershell
   uv run ruff check .
   uv run ruff format --check .
   uv run mypy src tests
   uv run pytest
   ```
2. **Isolated Testability Proof:** Verify the change can be exercised locally in isolation (targeted `pytest` run on the changed module(s) with synthetic/fake fixtures and boundary checks) without deploying the entire app (mark `N/A` for docs/CI-only tasks).
3. **Human-Reviewable Check (Example Outputs):** Run a concrete command producing actual user-visible output demonstrating the change (for example, invoking the updated `photo-app` CLI command on synthetic data, capturing rendered manifest/log/contact-sheet output, or showing the resulting diff for docs/config tasks).
4. When relevant to the issue (e.g. scanner, analyzers, CLI, renderer) and a local gitignored `data/sample_photos/` folder exists, run a **read-only** smoke check against it to catch real-world filename, EXIF, or format quirks (never modify or commit files in `data/`).
5. **Deploy & End-to-End Verification Steps:** Prepare exact commands to deploy/update the full app (e.g., `dockerpi` `git pull` + `docker compose pull`/`build` + `run --rm`) and verify the change live (or mark `N/A` for docs/CI-only tasks).

## 5. Local Commit & Handoff
1. Confirm `git status` contains only files scoped to `#<N>`.
2. Commit locally on `issue-<N>-<short-slug>` using Conventional Commits with `Closes #<N>` in the commit body:
   ```powershell
   git commit -m "<type>: <concise summary>" -m "Closes #<N>"
   ```
3. Provide a concise handoff **inline in the response** (even if a separate walkthrough artifact is also written) including:
   - Changes mapped to each Acceptance Criterion and automated verification outputs.
   - **Isolated Testability Proof:** exact isolated test command(s) proving the change is testable without deploying the full app (or `N/A` for docs/CI-only tasks).
   - **Human-Reviewable Check (Example Outputs):** the exact command run and its actual user-visible output so the user can inspect behavior directly.
   - **Deploy & End-to-End Verification Steps:** exact steps to deploy and observe the change end-to-end (or `N/A` for docs/CI-only tasks).
   - **Plan vs. Execution Delta:** any difference between the approved plan and what was actually implemented/discovered (or explicitly `None — implemented as planned`).
   - Any follow-up issues logged.
4. **Stop before pushing, opening a PR, merging, or closing the issue** until the user approves (then use `github-tracking` Step 4).
