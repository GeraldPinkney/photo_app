# Deployment Guide — Off-Pi ARM64 Docker Server → Display Raspberry Pi 5

Running `photo_app` as a one-shot Docker container on a separate home server (such as an ARM64 Raspberry Pi server) and pushing rendered daily slides over SSH/rsync keeps the wall-mounted display Pi 5 (`kitchen-display`, Debian Trixie) quiet, avoids SD card wear, and isolates Chromium kiosk memory from ONNX CLIP batch runs.

---

## 1. Prerequisites on the Docker Server
- Docker Engine + Docker Compose plugin (`docker compose version`).
- **Local SSD/HDD storage for `/data`:** SQLite WAL mode (`catalog.db`) relies on POSIX file locking and shared memory (`-shm`/`-wal`). **Never mount `/data` over NFS or SMB/CIFS**—always use a local filesystem directory on the Docker host (e.g., `/srv/photo-app/data`).
- Network reachability to:
  1. Your Nextcloud WebDAV endpoint (HTTPS).
  2. The display Raspberry Pi 5 over SSH (`hermes@192.168.178.56`) and HTTP (`:8788`).

---

## 2. One-Time Setup

### A. Authenticate to Private GHCR (or Build Locally)
If pulling prebuilt multi-arch (`linux/amd64,linux/arm64`) images from GitHub Container Registry:
1. Create a fine-grained or classic GitHub PAT with **`read:packages`** scope only.
2. Log in once on the Docker server:
   ```bash
   echo "<READ_PACKAGES_TOKEN>" | docker login ghcr.io -u GeraldPinkney --password-stdin
   ```
3. Pull the latest image:
   ```bash
   docker compose pull
   ```
*(Local fallback without GHCR: clone this repo on the server and run `docker compose build`.)*

### B. Provision Local Data Directory & UID/GID Alignment
The container runs as non-root user `photoapp` (default UID/GID `1000:1000`). Align ownership of the host data directory with `PHOTO_APP_UID` / `PHOTO_APP_GID` in `.env`:

```bash
mkdir -p /srv/photo-app/data/cache /srv/photo-app/data/models /srv/photo-app/data/staging /srv/photo-app/secrets
chown -R 1000:1000 /srv/photo-app/data
```

### C. Configure Secrets & SSH Key
1. Copy `.env.example` to `.env` (`chmod 600 .env`) and fill in your Nextcloud App Password and Pi target (`PI_REMOTE_TARGET`, `PI_VERIFY_URL`, `PHOTO_APP_DATA_DIR=/srv/photo-app/data`).
2. Generate a dedicated passwordless SSH key for automated publishing and authorize it on the display Pi:
   ```bash
   ssh-keygen -t ed25519 -N "" -f /srv/photo-app/secrets/id_ed25519 -C "photo-app-publisher"
   ssh-copy-id -i /srv/photo-app/secrets/id_ed25519.pub hermes@192.168.178.56
   ssh-keyscan -H 192.168.178.56 > /srv/photo-app/secrets/known_hosts
   chown 1000:1000 /srv/photo-app/secrets/id_ed25519 /srv/photo-app/secrets/known_hosts
   chmod 600 /srv/photo-app/secrets/id_ed25519
   chmod 644 /srv/photo-app/secrets/known_hosts
   ```

### D. Optional: Fetch Pinned Stage 2 ONNX Vision Weights
```bash
docker compose run --rm photo-app models fetch clip-vit-b32-int8 --models-dir /data/models
```
Place your precomputed prompt embeddings bank (e.g., `/srv/photo-app/data/models/embeddings.json`) alongside the model and pass `--onnx-model /data/models/clip-vit-b32-vision-int8.onnx --embeddings /data/models/embeddings.json` in `docker-compose.yml` once calibrated via `photo-app calibrate`.

---

## 3. Shadow-Mode Dry Run & Cutover
Before enabling live pushes to the display Pi, run a shadow-mode dry run (see [cutover.md](cutover.md) for the full legacy `sync_photos.py` cutover checklist):

```bash
docker compose run --rm photo-app \
  publish \
  --nextcloud \
  --catalog-db /data/catalog.db \
  --cache-dir /data/cache \
  --output-dir /data/staging \
  --dry-run
```

---

## 4. Nightly Scheduling & Silent-on-Success Alerting
The wall-mounted display Pi 5 runs its nightly reboot at **`02:30` (`02:28–02:38` window, `kitchen-display #28`)**. Schedule `photo_app` **outside** that window—for example, **`03:15` daily**.

Use a thin wrapper script that stays **silent on success** and emits a single UTC-timestamped error line on failure (matching `kitchen_panel_watch.py` K9 alerting conventions):

```bash
#!/usr/bin/env bash
# /usr/local/bin/run-photo-app.sh
set -uo pipefail

COMPOSE_DIR="/srv/photo-app"
LOG_FILE="/srv/photo-app/data/last-run.log"

if docker compose -f "${COMPOSE_DIR}/docker-compose.yml" run --rm photo-app >"${LOG_FILE}" 2>&1; then
  exit 0
fi

rc=$?
last_err="$(tail -n 1 "${LOG_FILE}" | tr '\r\n' ' ')"
printf '%s [ERROR] photo-app publish failed (exit=%d): %s\n' \
  "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$rc" "$last_err" >&2
exit "$rc"
```

Example host `crontab` entry (runs at `03:15` daily, safely after the `02:28–02:38` Pi reboot window):
```cron
15 3 * * * /usr/local/bin/run-photo-app.sh
```

To upgrade to newer GHCR releases:
```bash
cd /srv/photo-app && docker compose pull
```
