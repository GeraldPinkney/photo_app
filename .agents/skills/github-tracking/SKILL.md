---
name: github-tracking
description: >-
  Use this skill when checking backlog priorities, creating issues, starting work
  on an issue, moving items on the GitHub Project board, or closing completed work
  for photo_app via the gh CLI.
---

# GitHub Issues & Projects Workflow

Use the `gh` CLI to keep GitHub Issues and the project board synchronized with work in this repo.

## Project Configuration
- **Owner:** `GeraldPinkney`
- **Repository:** `GeraldPinkney/photo_app`
- **Project Number:** `5`
- **Project URL:** `https://github.com/users/GeraldPinkney/projects/5`
- **Status Field Name:** `Status`
- **Status Options:** `Todo`, `In Progress`, `Done`

## Prerequisites Check
Verify authentication and required scopes (`repo`, `project`) before running board commands:
```bash
gh auth status
```
If the `project` scope is missing, ask the user to run `gh auth refresh -s project` in their terminal.

## Common Operations

### 1. Inspect Backlog / Board
List open issues:
```bash
gh issue list --state open
```
List items on the project board:
```bash
gh project item-list 5 --owner GeraldPinkney
```

### 2. Create an Issue and Add It to the Board
Structure the issue body using the sections in `.github/ISSUE_TEMPLATE/task.md` (`Context`, `In Scope`, `Out of Scope`, `Acceptance Criteria`, `Test / Verification Notes`).

> **PowerShell quoting rule:** Always pipe multiline issue/PR/comment bodies via stdin using `--body-file -` instead of `--body $var`, because literal double quotes (e.g. `10.1"`) break PowerShell native argument parsing.

```powershell
$body = @'
<body following .github/ISSUE_TEMPLATE/task.md>
'@
$issueUrl = $body | gh issue create --title "<concise title>" --body-file -
gh project item-add 5 --owner GeraldPinkney --url $issueUrl
gh project item-edit 5 --owner GeraldPinkney --url $issueUrl --field "Status" --value "Todo"
```

### 3. Start Work on an Issue
1. Read the full issue details and comments:
   ```powershell
   gh issue view <ISSUE_NUMBER>
   ```
2. Move the board item to **In Progress**:
   ```powershell
   gh project item-edit 5 --owner GeraldPinkney --url <ISSUE_URL> --field "Status" --value "In Progress"
   ```
3. Create a dedicated git branch (e.g., `git checkout -b issue-<ISSUE_NUMBER>-short-slug`).

### 4. Finish & Ship Work on an Issue (After User Approval)
1. Verify lint, format, type checks, and tests pass locally:
   ```powershell
   uv run ruff check .
   uv run ruff format --check .
   uv run mypy src tests
   uv run pytest
   ```
2. Push the branch and open a PR following `.github/PULL_REQUEST_TEMPLATE.md` (`Closes #<ISSUE_NUMBER>`):
   ```powershell
   git push -u origin <BRANCH_NAME>
   $prBody = @'
   ## Linked Issue
   Closes #<ISSUE_NUMBER>
   ...
   '@
   $prBody | gh pr create --base main --head <BRANCH_NAME> --title "<conventional commit title>" --body-file -
   ```
3. Wait for GitHub Actions CI to pass:
   ```powershell
   gh pr checks <PR_NUMBER> --watch --fail-fast
   ```
4. Rebase-merge the PR, delete the branch, post a concise summary comment, and move the board item to **Done**:
   ```powershell
   gh pr merge <PR_NUMBER> --rebase --delete-branch
   "Merged via #<PR_NUMBER> (CI passed). <concise summary>" | gh issue comment <ISSUE_NUMBER> --body-file -
   gh project item-edit 5 --owner GeraldPinkney --url <ISSUE_URL> --field "Status" --value "Done"
   ```
5. Verify the issue is `CLOSED` and local `main` is clean:
   ```powershell
   gh issue view <ISSUE_NUMBER> --json number,state,title
   git status --short
   git branch
   ```

## Guardrails
- Never push commits, open PRs, or close issues without the user's confirmation unless explicitly asked.
- Verify status changes by checking `gh project item-list 5 --owner GeraldPinkney` if a board update is uncertain.
