# Producer / Consumer Boundary — `photo_app` ⇄ `kitchen-display`

**`photo_app` is the sole photo producer. `kitchen-display` is the consumer.** The flip happened on
2026-11-27; this page is the source of truth for one recurring question: *where does this change belong?*
It supersedes the duplicated ownership claims that used to live in both repos.

Both repos still work together, but only through one surface: the `schema: 2` `manifest.json` and the
JPEGs beside it in `photos/`. Nothing else crosses the line.

---

## 1. Why the boundary was needed

Before the cutover both projects shipped a complete producer writing the same directory
(`~/.local/share/kitchen-display/photos/` and its `manifest.json`):

- `kitchen-display` carried `tools/{sync_photos,photo_select,photo_cache,photo_format}.py` (1,955 lines)
  plus 2,396 lines of tests, armed every 30 minutes by `provision/install.sh` steps 9–10.
- `photo_app` carried the same responsibilities again (discovery, catalog, curation, rendering, publishing).
- Rotation state existed twice: `photo_app`'s SQLite display history (`last_shown_at`, `show_count`) and
  `kitchen-display` #29's `seen.json`.

Whichever producer ran last won, and every behaviour question had two possible answers. The resolution was
not to merge the code but to name an owner per concern, which is what this page does.

## 2. Ownership

| Concern | Owner | Lives in |
| --- | --- | --- |
| Nextcloud WebDAV connection, discovery, download, HEIC handling | `photo_app` | `src/photo_app/sources/` |
| SQLite catalog (WAL), normalized 1920 px cache, fingerprints | `photo_app` | `src/photo_app/catalog.py` |
| EXIF, quality/admission, burst + dHash dedup | `photo_app` | `src/photo_app/analyzers/` |
| Semantic classification (CLIP/ONNX), exclusions, boosts | `photo_app` | `src/photo_app/classifiers/` |
| Curation, rotation scoring, display history (`last_shown_at`, `show_count`) | `photo_app` | `src/photo_app/curator.py` |
| Slide rendering (1920×1200 cover / diptych / backdrop / caption) and slide filenames | `photo_app` | `src/photo_app/renderer.py` |
| `manifest.json` content: `schema`, `count`, `generated_at`, `items[]`, `selection`, `errors` | `photo_app` | `src/photo_app/publishers/kitchen_display.py` |
| Publishing — the only writer of `photos/`: local staging, SSH/rsync push, atomic manifest swap, pruning | `photo_app` | `src/photo_app/publishers/` + `deploy/run-photo-app.sh` |
| Publish schedule and its alerting | `photo_app` | `deploy/systemd/photo-app-publish.{service,timer}`, `PHOTO_APP_HEARTBEAT_URL` |
| `kiosk/photo.html`, 30 s double-buffered cycling, `?v=` cache-buster | `kitchen-display` | `kiosk/photo.html` |
| `photo_switch.py`, launcher, CDP navigation | `kitchen-display` | `tools/photo_switch.py`, `kiosk/` |
| `kitchen-display-http.service` (`:8788`) serving `~/.local/share/kitchen-display/` | `kitchen-display` | `provision/system/` |
| Screen-off policy, dashboard pages, installer, Pi provisioning, nightly reboot | `kitchen-display` | `provision/`, `tools/swayidle_policy.py` |

Rule of thumb: **which photos, how they look, and when they are published** → `photo_app`.
**How a frame is displayed, served, or switched off** → `kitchen-display`. There is no third category;
if a change does not fit either column, it is a new issue in the repo that owns the adjacent concern.

Retired, never to grow again: `kitchen-display/tools/{sync_photos,photo_select,photo_format,photo_cache}.py`
and their tests. `provision/install.sh` still ships them **only** when `INSTALL_LEGACY_PHOTO_SYNC=1` is set,
as a rebuild-time escape hatch for rolling back to the old producer.

## 3. Contract surface

Directory layout `photos/` + `photos/manifest.json`, slide names `*.jpg` and `pair-*.jpg`
(diptychs are `pair-<sha1[:10]>-<sha1[:10]>.jpg`, singles reuse the catalog cache name).

`kiosk/photo.html` reads **only** these fields (`kiosk/photo.html`, manifest handler at L140–L169):

| Field | Use |
| --- | --- |
| `photos/manifest.json` (fixed path) | `MANIFEST_PATH` — never parameterised |
| `count` | zero-check only: `Number(data.count) === 0` → dashboard |
| `items` | must be a non-empty array |
| `items[].name` | filename, must be a non-empty string; image fetched as `photos/<name>` |
| `generated_at` | ISO string → `?v=` cache-buster, also the "fresh deck" signal |

Everything else the producer emits — `schema`, `origin`, `skipped_heic`, `errors`, `selection{…}`, and the
per-item `kind` / `date` / `day_order` / `sources` — is **diagnostic payload**. The kiosk must not start
depending on it: those fields are not part of the consumer contract and may be renamed by `photo_app`
without notice.

Additive vs breaking:

- **Safe (additive):** new top-level or per-item fields; new slide kinds that still produce `*.jpg`;
  additional `errors[]` entries.
- **Breaking (needs the procedure in §4):** changing or removing `count`, `items`, `items[].name`,
  `generated_at`; renaming `manifest.json`; moving or renaming the `photos/` directory; changing the
  `*.jpg` / `pair-*.jpg` name scheme; bumping `schema` from `2`; making the manifest non-atomic
  (the kiosk may read it at any moment, so the swap must stay write-temp-then-rename).

## 4. Change procedure

1. **Additive field in `photo_app`** — no consumer work. Land it in `photo_app`; the kiosk ignores unknown
   fields (`kiosk/photo.html` filters on `item.name` only).
2. **Breaking manifest or naming change** — always `photo_app` issue first, consumer second:
   1. open the issue in `photo_app` describing the new contract;
   2. update `kitchen-display/tests/fixtures/photo_manifest.json` and `kiosk/photo.html` in that repo;
   3. bump `KD_CONTRACT_REF` in `.github/workflows/kitchen-display-contract.yml` to the new `kitchen-display` commit SHA, run the *kitchen-display Schema-2 Contract* workflow (`contract-check`), and verify it passes against the pinned fixture and `photo.html`;
   4. only then land the producer change.
3. **Schedule, alerting, rendering, curation, rotation** — `photo_app` only, no consumer involvement. The
   timer is `03:15 Europe/London` with up to 15 min jitter and `Persistent=true` (it catches up after the
   Pi's 02:28–02:38 reboot window).
4. **Serving, screen-off, session, installer** — `kitchen-display` only.

> **Pinning & drift detection:** `contract-check` validates PRs and pushes against the pinned
> `KD_CONTRACT_REF` commit SHA in `.github/workflows/kitchen-display-contract.yml` so upstream changes on
> `kitchen-display@main` cannot unexpectedly break `photo_app` PRs. A weekly scheduled `contract-drift`
> job (also runnable via `workflow_dispatch`) compares the two pinned contract files against
> `kitchen-display@main`, fails loudly if they diverge, and opens or refreshes a reminder issue to bump
> `KD_CONTRACT_REF`.

## 5. Cutover record (2026-11-27)

Ordered as executed, with the repo and command each step used. Gating issues: `kitchen-display` #29
(empty deck on first rotation), #30 (WebDAV crawl aborts), #31 (publish schedule + alerting) — all three
closed before the flip; #33 remains open to track step 6.

1. **Back up and disable the Pi's legacy producer** — `kitchen-display` / the Pi:
   `crontab -l > crontab-20261127T131915Z.txt`, `manifest.json` captured to
   `manifest-20261127T131915Z.json`, then the `sync-photos.py` entry removed. The kiosk kept running
   throughout on the old deck.
2. **Gate the installer** — `kitchen-display` PR #35: `provision/install.sh` steps 9–10 now install and arm
   the legacy producer only with `INSTALL_LEGACY_PHOTO_SYNC=1`; the default path also strips a leftover
   `sync-photos.py` cron line, so a rebuild cannot silently resurrect the second writer.
3. **Seat the new producer** — `dockerpi`, `photo_app`: data volume moved onto local NVMe (362 MB), image
   pinned by digest, `.env` (0600) with the Nextcloud app password.
4. **Supervised publish** — `dockerpi`, `deploy/run-photo-app.sh`:
   `Published 216 slide(s) to hermes@192.168.178.56:~/.local/share/kitchen-display/photos (rendered=41, reused=175, pruned=46, semantic_filters=off)`
   at `2026-11-27T13:19:37Z`; `errors: []`, no missing slides. The unmodified kiosk picked the deck up on
   its own 30 s refresh — no `kitchen-display` code change.
5. **Enable the schedule and alerting** — `dockerpi`, `systemctl --user enable --now photo-app-publish.timer`
   (`03:15 Europe/London`, `RandomizedDelaySec=15m`, `Persistent=true`) plus a push monitor in Uptime Kuma
   (`PHOTO_APP_HEARTBEAT_URL`); the wrapper pings `up` on success, `down` with the log tail on failure.
   First supervised run: `Published 215 slide(s) (rendered=2, reused=213, pruned=2)` at `14:12:10Z`,
   heartbeat `ping=4000`.
6. **Delete the legacy tools** — *not done yet*: one follow-up PR in `kitchen-display` removing
   `tools/{sync_photos,photo_select,photo_format,photo_cache}.py`, their tests, and the
   `INSTALL_LEGACY_PHOTO_SYNC` branch, after the schedule has held for a full unattended cycle. Tracked by
   `kitchen-display` #33 (phase 3).

**Rollback** (kept working until step 6 lands): restore the crontab backup on the Pi and run
`~/.local/bin/sync-photos.py` once; on a rebuilt Pi use `INSTALL_LEGACY_PHOTO_SYNC=1`.

## 6. Guard rails

- **One writer.** Nothing in `kitchen-display` may write `photos/` or `manifest.json` — not a script, not an
  installer step, not a test helper. Two writers is how the ambiguity started.
- **One copy of rotation state.** `photo_app`'s catalog owns `last_shown_at` / `show_count`; `seen.json`
  retired with #29.
- **Consumer stays dumb.** The kiosk reads five things (§3). Diagnosing "why is the deck empty" means
  `cat photos/manifest.json` on the Pi plus `~/photo-app/logs/last-run.log` on `dockerpi` (that host keeps
  no journal, so the wrapper log is the only history) — not new consumer logic.
- **No new dependencies across the line.** No Nextcloud credentials, WebDAV client, SQLite catalog or
  renderer may reappear in `kitchen-display`; no kiosk, launcher or screen-off logic may appear in
  `photo_app`.
