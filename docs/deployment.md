# Deployment Guide — Off-Pi ARM64 Docker Server (`dockerpi`) → Display Raspberry Pi 5

Running `photo_app` as a one-shot Docker container on a separate home server (`dockerpi`, aarch64 Raspberry Pi 5 class host, 8 GB RAM, NVMe) and pushing rendered daily slides over SSH/rsync keeps the wall-mounted display Pi 5 (`kitchen-display`, Debian Trixie) quiet, avoids SD card wear, and isolates Chromium kiosk memory from batch runs.

> **Sole Producer Architecture:** `photo_app` is the **sole** photo producer and publisher to `hermes@192.168.178.56:~/.local/share/kitchen-display/photos`. The legacy `kitchen-display/tools/sync_photos.py` cron job and installer steps 9–10 are retired separately in the `kitchen-display` repo so only the kiosk, viewer, and launcher remain there (see [cutover.md](cutover.md)).

---

## 1. Prerequisites on `dockerpi`
- Docker Engine + Docker Compose plugin (`docker compose version`; tested with rootless Docker 29.x / Compose v5.x).
- **No host `rsync` or `/usr/bin/time` required:** the `photo_app` container image bundles `rsync` and `openssh-client`, so all remote sync work happens inside the container.
- **Local NVMe/SSD storage under `$HOME/photo-app`:** SQLite WAL mode (`catalog.db`) relies on POSIX file locking and shared memory (`-shm`/`-wal`). **Never mount `/data` over NFS or SMB/CIFS.**
- **Rootless Docker path constraint:** under a rootless daemon (e.g., `/home/gerald/.local/share/docker`), bind-mounting root-owned paths such as `/opt/data` fails with `error while creating mount source path: ... permission denied`. Installing under `~/photo-app` requires **zero `sudo`** for directories and keeps all bind mounts inside user-owned NVMe storage.
- **Separate host logs vs. container `/data`:** keep host wrapper logs in `~/photo-app/logs` (owned by your host user) and container state in `~/photo-app/data` (aligned to container UID `1000` via `docker unshare chown`), so rootless UID remapping on `./data` never blocks the host wrapper from writing `last-run.log`.
- Network reachability to:
  1. Your Nextcloud WebDAV endpoint (HTTPS).
  2. The display Raspberry Pi 5 over SSH (`hermes@192.168.178.56`) and HTTP (`:8788`).
  3. Uptime Kuma on `dockerpi` (via `curl` to `PHOTO_APP_HEARTBEAT_URL`).

---

## 2. One-Time Setup on `dockerpi`

### A. Clone Repository Under `$HOME/photo-app` & Authenticate to Private GHCR
`ghcr.io/geraldpinkney/photo_app:latest` is a **private** multi-arch (`linux/amd64,linux/arm64`) package. Never commit credentials or place tokens in Compose files:

1. Create a GitHub PAT with **`read:packages`** scope only.
2. Log in once as your normal user on `dockerpi`:
   ```bash
   echo "<READ_PACKAGES_TOKEN>" | docker login ghcr.io -u GeraldPinkney --password-stdin
   ```
3. Clone into `~/photo-app` and pull the image:
   ```bash
   git clone https://github.com/GeraldPinkney/photo_app.git ~/photo-app
   cd ~/photo-app
   docker compose -f docker-compose.yml -f deploy/docker-compose.override.yml pull
   ```
*(Local fallback without GHCR: run `docker compose build` on the host.)*

### B. Provision Rootless-Safe Directories & Ownership
The container runs as non-root user `photoapp` (default UID/GID `1000:1000`).

1. Create the directories under `~/photo-app`:
   ```bash
   mkdir -p ~/photo-app/data/cache ~/photo-app/data/models ~/photo-app/data/staging ~/photo-app/secrets ~/photo-app/logs
   ```
2. Align ownership for container UID `1000` on `./data` and `./secrets` ONLY (leave `~/photo-app/logs` owned by your host user!):
   - **Rootless Docker (on `dockerpi`):** container UID `1000` maps to a subordinate UID, so align bind-mount ownership via `docker unshare` (no `sudo` required):
     ```bash
     docker unshare chown -R 1000:1000 ~/photo-app/data ~/photo-app/secrets
     ```
     *(To inspect files written inside `./data` from the host later, use `docker unshare cat ~/photo-app/data/staging/manifest.json`.)*
   - **Rootful Docker:** `chown -R 1000:1000 ~/photo-app/data ~/photo-app/secrets`.

### C. Configure `.env` Secrets, Dedicated SSH Key & Uptime Kuma Push Monitor
1. Copy `.env.example` to `~/photo-app/.env` (`chmod 600 ~/photo-app/.env`) and set:
   - `NEXTCLOUD_PHOTO_URL`, `NEXTCLOUD_PHOTO_USER`, `NEXTCLOUD_PHOTO_APP_PASSWORD`
   - `PI_REMOTE_TARGET=hermes@192.168.178.56:~/.local/share/kitchen-display/photos`
   - `PI_VERIFY_URL=http://192.168.178.56:8788/photos/manifest.json`
   - `PHOTO_APP_HEARTBEAT_URL=<your Uptime Kuma Push Monitor URL>` (e.g. `http://127.0.0.1:3001/api/push/<token>`)
2. In **Uptime Kuma**, create a **Push** monitor:
   - Set **Heartbeat Interval** to `93600` seconds (26 hours) so if a nightly `03:15` run never fires (host down, timer stopped), Uptime Kuma automatically alerts; if a run fires and fails, `deploy/run-photo-app.sh` pushes `status=down&msg=...` immediately.
3. Validate the merged Compose config before running anything:
   ```bash
   cd ~/photo-app
   docker compose -f docker-compose.yml -f deploy/docker-compose.override.yml config
   ```
4. Generate a dedicated passwordless SSH key for automated publishing and pin the Pi's host key:
   ```bash
   ssh-keygen -t ed25519 -N "" -f ~/photo-app/secrets/id_ed25519 -C "photo-app-publisher"
   ssh-copy-id -i ~/photo-app/secrets/id_ed25519.pub hermes@192.168.178.56
   ssh-keyscan -H 192.168.178.56 > ~/photo-app/secrets/known_hosts
   chmod 600 ~/photo-app/secrets/id_ed25519
   chmod 644 ~/photo-app/secrets/known_hosts
   docker unshare chown 1000:1000 ~/photo-app/secrets/id_ed25519 ~/photo-app/secrets/known_hosts
   ```

### D. Optional: Enable Stage 2 ONNX CLIP Filtering & Wall-Worthiness Scoring
1. **Fetch the pinned INT8 vision model weights** (never committed to git):
   ```bash
   docker compose -f docker-compose.yml -f deploy/docker-compose.override.yml run --rm photo-app \
     models fetch clip-vit-b32-int8 --models-dir /data/models
   ```
2. **Generate the curated prompt-embedding JSON bank offline** (on your workstation or build host; uses `transformers` + `torch` only at build time, never inside the runtime container):
   ```bash
   uv run --with transformers --with torch photo-app models build-embeddings \
     --output data/models/prompt_bank.json
   ```
   Copy `prompt_bank.json` to `~/photo-app/data/models/prompt_bank.json` on `dockerpi` (and align ownership with `docker unshare chown 1000:1000 ~/photo-app/data/models/prompt_bank.json`).
3. **Calibrate against a small local gitignored golden set** (include real receipts/spec plates with `expected_exclude=true` and mundane snaps like a window plant with `expected_low_interest=true`):
   ```csv
   rel_path,expected_exclude,expected_category,expected_low_interest
   2026/beach.jpg,false,landscape_nature,false
   2026/window_plant.jpg,false,,true
   2026/receipt.jpg,true,,false
   ```
   ```bash
   uv run photo-app calibrate data/golden.csv --photos-dir data/sample_photos \
     --onnx-model data/models/clip-vit-b32-vision-int8.onnx \
     --embeddings data/models/prompt_bank.json \
     --model-preset clip-vit-b32-int8 \
     --labels family_people,pets,landscape_nature,travel_architecture,celebration \
     --exclusions receipt,document,screenshot,whiteboard,product_label,reference_snapshot \
     --min-interest-score 0.40
   ```
4. **Verify with `--dry-run`**, then uncomment the Stage 2 flags (`--onnx-model`, `--embeddings`, `--model-preset`, `--labels`, `--exclusions`, and optional `--min-interest-score`) in `deploy/docker-compose.override.yml`. When Stage 2 flags are omitted (`classifier=None`), curation runs Stage 1 only with zero regressions.

---

## 3. Supervised Rollout (Dry Run → Staging → First Live Push)
Always keep the first real publish manual and supervised before enabling the schedule (see [cutover.md](cutover.md) for the full step-by-step migration runbook):

1. **Dry run against the live Nextcloud library (no files mutated):**
   ```bash
   cd ~/photo-app
   docker compose -f docker-compose.yml -f deploy/docker-compose.override.yml run --rm photo-app \
     publish --nextcloud --catalog-db /data/catalog.db --cache-dir /data/cache --output-dir /data/staging --dry-run
   ```
2. **Local staging publish (no `--remote-target`) and manifest comparison against the live Pi deck:**
   ```bash
   docker compose -f docker-compose.yml -f deploy/docker-compose.override.yml run --rm photo-app \
     publish --nextcloud --catalog-db /data/catalog.db --cache-dir /data/cache --output-dir /data/staging --min-slides 50
   ```
   Inspect `manifest.json` (`docker unshare cat ~/photo-app/data/staging/manifest.json`) and compare slide count, `selection.semantic_filters`, and `errors` against `http://192.168.178.56:8788/photos/manifest.json`.
3. **First supervised remote push (after disabling legacy `sync_photos.py` on the Pi):**
   ```bash
   docker compose -f docker-compose.yml -f deploy/docker-compose.override.yml run --rm photo-app
   ```

---

## 4. Scheduled Nightly Publish, Logging & Uptime Kuma Alerting
The wall-mounted display Pi 5 runs its nightly reboot at **`02:30` (`02:28–02:38` window, `kitchen-display #28`)**. Schedule `photo_app` at **`03:15 Europe/London` daily** with a `15m` randomized delay.

### Wrapper Behavior (`deploy/run-photo-app.sh`)
- **Reviewable log directory:** `~/photo-app/logs/` (host-owned, outside `./data`; configurable via `PHOTO_APP_LOG_DIR` to any host-owned/mounted directory so logs can be reviewed directly without `sudo` or `docker unshare`):
  - `publish-YYYY-MM-DDTHHMMSSZ.log` — full stdout/stderr of each run (`0644`).
  - `last-run.log` — relative symlink always pointing to the latest `publish-*.log`.
  - `runs.jsonl` — one structured JSON record per run (`timestamp`, `exit_code`, `duration_ms`, `log_file`, `slides`, `rendered`, `reused`, `pruned`, `skipped_collections`, `semantic_filters`, `error`), self-trimmed to the newest 365 runs.
- **Automatic retention:** keeps the newest `PHOTO_APP_LOG_KEEP_COUNT` per-run `publish-*.log` files (default **`30`**, set `0` to disable pruning) and deletes older ones after every run without touching `last-run.log`, `runs.jsonl`, or unrelated files.
- **Rootless Docker auto-detection:** defaults `XDG_RUNTIME_DIR="/run/user/$(id -u)"`, sets `DOCKER_HOST="unix://${XDG_RUNTIME_DIR}/docker.sock"` when unset and that socket exists, and adds `~/bin` and `~/.local/bin` to `PATH`.
- **On success (`exit 0`):** completely silent on stdout/stderr; pings `PHOTO_APP_HEARTBEAT_URL` with `?status=up&msg=OK&ping=<ms>`.
- **On failure (any non-zero exit, including `#29` empty/shrunken deck refusals, `#30` >20% collection-error aborts, or `#32` invalid filter flags):**
  - Emits a UTC-timestamped `[ERROR]` summary line plus the last 20 lines of the run log to `stderr`.
  - Pings `PHOTO_APP_HEARTBEAT_URL` with `status=down&msg=...&ping=<ms>` (Uptime Kuma alerts immediately).
  - Optionally sends a plain-text `POST` to `PHOTO_APP_ALERT_WEBHOOK_URL` if configured.
  - Exits with the original non-zero status code so `systemd` / `cron` records the failure.

### Option A (Preferred for Rootless Docker): `systemd --user` Timer
Because rootless Docker runs inside your user session, a user timer runs directly as your user:

```bash
mkdir -p ~/.config/systemd/user
cp ~/photo-app/deploy/systemd/photo-app-publish.service ~/.config/systemd/user/
cp ~/photo-app/deploy/systemd/photo-app-publish.timer ~/.config/systemd/user/

# Allow user timers to run when logged out (one-time)
sudo loginctl enable-linger "$USER"

systemctl --user daemon-reload
systemctl --user enable --now photo-app-publish.timer
systemctl --user list-timers photo-app-publish.timer
```

Review recent runs, structured summaries, and full logs directly (no `sudo` or `docker unshare` needed):
```bash
# Quick summary of the last 10 nightly runs:
tail -n 10 ~/photo-app/logs/runs.jsonl

# List retained per-run logs and inspect the latest full run:
ls -lt ~/photo-app/logs
cat ~/photo-app/logs/last-run.log

# Systemd unit journal (shows errors on failed runs):
journalctl --user -u photo-app-publish.service -n 50 --no-pager
```

The installed timer (`deploy/systemd/photo-app-publish.timer`) fires on:
```ini
OnCalendar=*-*-* 03:15:00 Europe/London
RandomizedDelaySec=15m
Persistent=true
```

### Option B: User `crontab` Fallback
If you prefer cron instead of systemd timers, add these lines via `crontab -e`:
```cron
CRON_TZ=Europe/London
15 3 * * * $HOME/photo-app/deploy/run-photo-app.sh
```
*(Cron emits mail/syslog on failure only, because `deploy/run-photo-app.sh` produces no output on success. Full output always lands in `~/photo-app/logs/last-run.log`.)*

### Upgrading to Newer GHCR Releases
```bash
cd ~/photo-app && docker compose -f docker-compose.yml -f deploy/docker-compose.override.yml pull
```

---

## 5. Manual User Overrides (Favorites & Exclusions)

You can deterministically boost or hide individual photos without waiting for ML tuning — either directly from Nextcloud (zero SSH) or via the `photo-app override` CLI on `dockerpi`. Source photos in Nextcloud are never modified or deleted.

### A. From Nextcloud Mobile / Web App (Read-Only Sync)
- **Favorite (star) a photo in Nextcloud:** During WebDAV discovery (`PROPFIND <oc:favorite>`), starred photos automatically receive `user_override='favorite'` (`override_note='nextcloud:favorite'`), boosting their curation score and bypassing semantic exclusions. Un-starring in Nextcloud clears that synced favorite on the next run.
- **Hide photos via an excluded folder:** Move unwanted photos into a folder named `no-frame` (case-insensitive, anywhere in the tree) or any dot-prefixed folder such as `.no-frame`. `NextcloudWebDAVSource` skips those folders during discovery. Override the folder list with `NEXTCLOUD_PHOTO_EXCLUDE_FOLDERS` (comma-separated names; set empty to disable non-dot folder skips).

### B. From the CLI on `dockerpi`
Explicit CLI overrides survive re-analysis and take precedence over Nextcloud stars (a CLI `exclude` is never clobbered by a Nextcloud star, and un-starring in Nextcloud will not clear a CLI-set `favorite`):

```bash
cd ~/photo-app

# Permanently hide a specific photo from future curated decks
docker compose -f docker-compose.yml -f deploy/docker-compose.override.yml run --rm photo-app \
  override exclude "2026/05/IMG_1234.jpg" --note "window plant" --catalog-db /data/catalog.db

# Force-boost a photo and bypass semantic exclusions
docker compose -f docker-compose.yml -f deploy/docker-compose.override.yml run --rm photo-app \
  override favorite "2026/05/IMG_5678.jpg" --note "family favorite" --catalog-db /data/catalog.db

# Inspect active overrides or remove one
docker compose -f docker-compose.yml -f deploy/docker-compose.override.yml run --rm photo-app \
  override list --catalog-db /data/catalog.db
docker compose -f docker-compose.yml -f deploy/docker-compose.override.yml run --rm photo-app \
  override clear "2026/05/IMG_1234.jpg" --catalog-db /data/catalog.db
```
