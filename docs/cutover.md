# Cutover Guide: `kitchen-display` Legacy Sync → `photo_app publish`

`photo_app` emits a drop-in `schema: 2` `manifest.json` and 1920×1200 progressive JPEGs consumed directly by `kitchen-display/kiosk/photo.html` on `:8788` with zero changes to the kiosk viewer.

## 1. Shadow-Mode Validation (Safe Dry Run)
Before touching the live Raspberry Pi directory (`~/.local/share/kitchen-display/photos/`):

1. Stage a full build locally into an isolated staging directory (include `--allow-unclassified-filters` until `--onnx-model` and `--embeddings` are configured, or omit `--labels`/`--exclusions`):
   ```bash
   photo-app publish \
     --nextcloud \
     --catalog-db /data/catalog.db \
     --cache-dir /data/cache \
     --output-dir /data/staging-photos \
     --labels family,travel,pets,landscape \
     --exclusions receipt,document,screenshot \
     --allow-unclassified-filters
   ```
2. Run a `--dry-run` against an existing copy of `manifest.json` to inspect added, removed, and reordered slides without mutating any files:
   ```bash
   photo-app publish \
     --nextcloud \
     --catalog-db /data/catalog.db \
     --output-dir /data/staging-photos \
     --dry-run
   ```
3. Inspect `/data/staging-photos/manifest.json` and spot-check rendered JPEGs.

## 2. Disable Legacy `kitchen-display` Sync (Prevent Dual Writers)
Never run `kitchen-display/tools/sync_photos.py` and `photo-app publish` concurrently against `~/.local/share/kitchen-display/photos/`—they would clobber each other's `manifest.json` and prune each other's slides.

1. Remove or comment out `sync_photos.py` from `hermes`'s crontab on the Raspberry Pi (`crontab -e`).
2. Gate or disable steps 9–10 in `kitchen-display/provision/install.sh` (the `sync_photos.py` cron installation and initial sync) so future K7 Pi rebuilds (`kitchen-display #8`) never re-enable the legacy writer.

## 3. Enable `photo_app` Remote SSH Push & Verification
Push from the server/Docker container to the Pi and verify HTTP 200 on `:8788`:

```bash
photo-app publish \
  --nextcloud \
  --catalog-db /data/catalog.db \
  --cache-dir /data/cache \
  --output-dir /data/staging-photos \
  --remote-target hermes@192.168.178.56:~/.local/share/kitchen-display/photos \
  --ssh-identity /run/secrets/pi_id_ed25519 \
  --verify-url http://192.168.178.56:8788/photos/manifest.json
```

Remote push executes in crash-safe order:
1. Upload new/changed `.jpg` slides first (never breaking currently displayed slides).
2. Upload `manifest.json.tmp` and atomically `mv -f` onto `manifest.json` (busting browser cache via `generated_at`).
3. Prune stale remote `.jpg` files only after `manifest.json` is live.

## 4. Rotation State Note
- `photo_app`'s SQLite display history (`last_shown_at`, `show_count` in `catalog.db`, used by `curator.py`) supersedes `kitchen-display #29`'s server-side `seen.json` state.
- `kitchen-display/kiosk/photo.html` continues to persist its client-side playback index in `localStorage` (`kd-photo-index`).
