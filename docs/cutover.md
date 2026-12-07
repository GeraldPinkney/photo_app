# Cutover Guide: `kitchen-display` Legacy Sync → `photo_app publish`

`photo_app` runs in rootless Docker on `dockerpi` (`~/photo-app`) and emits a drop-in `schema: 2` `manifest.json` and 1920×1200 progressive JPEGs consumed directly by `kitchen-display/kiosk/photo.html` on `:8788` with zero changes to the kiosk viewer.

> See [deployment.md](deployment.md) for one-time `dockerpi` setup (GHCR `read:packages` login, `docker unshare chown` on `./data` & `./secrets`, SSH key, and Uptime Kuma Push Monitor).

---

## 0. Verify the Correct `.env` File Before Running Anything
Ensure `~/photo-app/.env` exists (`chmod 600 ~/photo-app/.env`, copied from `.env.example` and never committed) and points at the intended **production** Nextcloud account, display Pi target, host paths, and Uptime Kuma push URL:

```bash
cd ~/photo-app
ls -la ~/photo-app/.env

# Inspect resolved config (without printing secrets) and confirm every target path/URL is right:
docker compose --env-file ~/photo-app/.env \
  -f docker-compose.yml -f deploy/docker-compose.override.yml config
```

Check that the rendered config shows:
- `volumes`: `~/photo-app/data` → `/data`, `~/photo-app/secrets/id_ed25519` → `/home/photoapp/.ssh/id_ed25519` (ro), `~/photo-app/secrets/known_hosts` → `/home/photoapp/.ssh/known_hosts` (ro)
- `--remote-target`: `hermes@192.168.178.56:~/.local/share/kitchen-display/photos`
- `--verify-url`: `http://192.168.178.56:8788/photos/manifest.json`
- `--min-slides`: `50`
- And confirm `~/photo-app/.env` sets real values (no `replace-with-...` placeholders) for `NEXTCLOUD_PHOTO_URL`, `NEXTCLOUD_PHOTO_USER`, `NEXTCLOUD_PHOTO_APP_PASSWORD`, `PHOTO_APP_LOG_FILE=./logs/last-run.log`, and `PHOTO_APP_HEARTBEAT_URL`.

*(If you keep a non-default env file path, export `PHOTO_APP_ENV_FILE=/path/to/.env` and pass `--env-file "$PHOTO_APP_ENV_FILE"` consistently across both manual `docker compose` commands and `deploy/run-photo-app.sh`.)*

---

## 1. Shadow-Mode Validation (Dry Run → Local Staging Only)
Before touching the live Raspberry Pi directory (`~/.local/share/kitchen-display/photos/`):

1. **Dry run against the live Nextcloud library (no files mutated):**
   ```bash
   cd ~/photo-app
   docker compose --env-file ~/photo-app/.env \
     -f docker-compose.yml -f deploy/docker-compose.override.yml run --rm photo-app \
     publish \
     --nextcloud \
     --catalog-db /data/catalog.db \
     --cache-dir /data/cache \
     --output-dir /data/staging \
     --min-slides 50 \
     --dry-run
   ```
   Verify the summary line:
   - Crawl completes cleanly (dot-directories like `.idea/` are skipped client-side; any soft-skipped unreadable child folders appear as `skipped_collections=<N>`, `#30`).
   - `semantic_filters=off` is expected until Stage 2 ONNX `--onnx-model` + `--embeddings` are configured (`#32`).
   - Confirm **`DRY-RUN WOULD REFUSE:` does NOT appear** (`#29` empty/shrunken deck floor).

2. **Stage a full local build (no `--remote-target`) and compare with the live Pi deck:**
   ```bash
   docker compose --env-file ~/photo-app/.env \
     -f docker-compose.yml -f deploy/docker-compose.override.yml run --rm photo-app \
     publish \
     --nextcloud \
     --catalog-db /data/catalog.db \
     --cache-dir /data/cache \
     --output-dir /data/staging \
     --min-slides 50
   ```
   Inspect the staged manifest (using `docker unshare` because `./data` is aligned to container UID `1000` under rootless Docker) and compare counts/items against the Pi's current deck:
   ```bash
   docker unshare cat ~/photo-app/data/staging/manifest.json | head -n 40
   curl -fsS http://192.168.178.56:8788/photos/manifest.json | head -n 40
   ```
   *(If you want to pass `--labels`/`--exclusions` in a shadow-mode test before Stage 2 ONNX weights exist, add `--allow-unclassified-filters` explicitly — otherwise `#32` will fail fast with exit `2`.)*

---

## 2. Disable Legacy `kitchen-display` Sync (Prevent Dual Writers)
Never run `kitchen-display/tools/sync_photos.py` and `photo-app publish` concurrently against `~/.local/share/kitchen-display/photos/`—they would clobber each other's `manifest.json` and prune each other's slides.

1. Remove or comment out `sync_photos.py` from `hermes`'s crontab on the Raspberry Pi (`crontab -e`).
2. Gate or disable steps 9–10 in `kitchen-display/provision/install.sh` (the `sync_photos.py` cron installation and initial sync) in the `kitchen-display` repo so future Pi rebuilds never re-enable the legacy writer.

---

## 3. Supervised First Remote Push & Live Verification
Run the first live push manually and watch it complete before enabling the nightly schedule:

```bash
cd ~/photo-app
docker compose --env-file ~/photo-app/.env \
  -f docker-compose.yml -f deploy/docker-compose.override.yml run --rm photo-app
```

This runs inside the container (using its bundled `rsync` and `openssh-client` with `/home/photoapp/.ssh/id_ed25519` and `/home/photoapp/.ssh/known_hosts`) and executes in crash-safe order:
1. Refuses to publish or prune if the deck is below `--min-slides 50` (`#29`).
2. Uploads new/changed `.jpg` slides first (never breaking currently displayed slides).
3. Uploads `manifest.json.tmp` and atomically `mv -f` onto `manifest.json` (busting browser cache via `generated_at`).
4. Prunes stale remote `.jpg` files only after `manifest.json` is live.
5. Verifies HTTP `200` + valid non-empty schema-2 JSON at `http://192.168.178.56:8788/photos/manifest.json`.

Confirm the kiosk display refreshes cleanly and shows expected slides.

---

## 4. Enable Nightly Schedule & Uptime Kuma Alerting
Once the supervised push succeeds:
1. Run the wrapper once manually and confirm exit `0`, silent stdout/stderr, a clean `~/photo-app/logs/last-run.log`, and an `UP` heartbeat in Uptime Kuma:
   ```bash
   ~/photo-app/deploy/run-photo-app.sh
   echo "exit=$?"
   cat ~/photo-app/logs/last-run.log
   ```
2. Install and enable the `systemd --user` timer (`03:15 Europe/London` + `15m` randomized delay, safely after the `02:28–02:38` Pi reboot window) per [deployment.md](deployment.md#4-scheduled-nightly-publish-logging--uptime-kuma-alerting).

---

## 5. Rotation State Note
- `photo_app`'s SQLite display history (`last_shown_at`, `show_count` in `/data/catalog.db`, used by `curator.py`) supersedes `kitchen-display #29`'s server-side `seen.json` state. Note that it records **publication** (stamped when a deck is published), not verified on-screen viewing — see [architecture.md](architecture.md#3-output-format-incremental-catalog--kitchen-display-delivery).
- `kitchen-display/kiosk/photo.html` continues to persist its client-side playback index in `localStorage` (`kd-photo-index`).
