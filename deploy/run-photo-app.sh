#!/usr/bin/env bash
# Silent-on-success wrapper for scheduled photo-app Docker publish runs on dockerpi.
#
# - Writes host-side run output to PHOTO_APP_LOG_FILE (default: ~/photo-app/logs/last-run.log),
#   kept OUTSIDE ~/photo-app/data so rootless Docker UID remapping on ./data never blocks writes.
# - Auto-detects the rootless Docker socket ($XDG_RUNTIME_DIR/docker.sock) when DOCKER_HOST is
#   unset, so non-interactive systemd --user and cron runs reach rootless Docker reliably.
# - On success (exit 0): prints nothing to stdout/stderr and pings PHOTO_APP_HEARTBEAT_URL
#   (Uptime Kuma Push Monitor) with status=up, msg=OK, and ping=<ms>.
# - On failure (non-zero exit, including deck-guard refusals): emits a UTC-timestamped [ERROR]
#   summary plus the log tail to stderr, pings PHOTO_APP_HEARTBEAT_URL with status=down (and
#   optional PHOTO_APP_ALERT_WEBHOOK_URL), and exits with the original non-zero status code.
#
# Host requirements: bash, standard coreutils, docker compose, and optional curl.
# Does NOT require host rsync or /usr/bin/time (rsync + ssh live inside the container).

set -uo pipefail

# Ensure user-local binaries (e.g. rootless docker shims) are on PATH in cron/systemd.
for _bin_dir in "${HOME}/bin" "${HOME}/.local/bin"; do
  if [[ -d "$_bin_dir" && ":${PATH}:" != *":${_bin_dir}:"* ]]; then
    PATH="${_bin_dir}:${PATH}"
  fi
done
export PATH

# Auto-detect rootless Docker socket when running from non-interactive cron/systemd sessions.
if [[ -z "${XDG_RUNTIME_DIR:-}" ]]; then
  XDG_RUNTIME_DIR="/run/user/$(id -u)"
  export XDG_RUNTIME_DIR
fi
if [[ -z "${DOCKER_HOST:-}" && -S "${XDG_RUNTIME_DIR}/docker.sock" ]]; then
  DOCKER_HOST="unix://${XDG_RUNTIME_DIR}/docker.sock"
  export DOCKER_HOST
fi

COMPOSE_DIR="${PHOTO_APP_COMPOSE_DIR:-${HOME}/photo-app}"
COMPOSE_FILE="${PHOTO_APP_COMPOSE_FILE:-${COMPOSE_DIR}/docker-compose.yml}"
OVERRIDE_FILE="${PHOTO_APP_COMPOSE_OVERRIDE:-${COMPOSE_DIR}/deploy/docker-compose.override.yml}"
ENV_FILE="${PHOTO_APP_ENV_FILE:-${COMPOSE_DIR}/.env}"
DOCKER_BIN="${PHOTO_APP_DOCKER_BIN:-docker}"
LOG_TAIL_LINES="${PHOTO_APP_LOG_TAIL_LINES:-20}"

# Safely read a KEY=VALUE default from ENV_FILE without executing shell syntax.
_read_env_value() {
  local key="$1"
  local file="$2"
  local line value
  [[ -r "$file" ]] || return 1
  while IFS= read -r line || [[ -n "$line" ]]; do
    case "$line" in
      '' | \#*) continue ;;
      "${key}="*)
        value="${line#*=}"
        if [[ "$value" == \"*\" && "$value" == *\" ]]; then
          value="${value#\"}"
          value="${value%\"}"
        elif [[ "$value" == \'*\' && "$value" == *\' ]]; then
          value="${value#\'}"
          value="${value%\'}"
        fi
        printf '%s' "$value"
        return 0
        ;;
    esac
  done <"$file"
  return 1
}

LOG_FILE="${PHOTO_APP_LOG_FILE:-$(_read_env_value PHOTO_APP_LOG_FILE "$ENV_FILE" || printf '%s/logs/last-run.log' "$COMPOSE_DIR")}"
if [[ "$LOG_FILE" != /* ]]; then
  LOG_FILE="${COMPOSE_DIR}/${LOG_FILE#./}"
fi
HEARTBEAT_URL="${PHOTO_APP_HEARTBEAT_URL:-$(_read_env_value PHOTO_APP_HEARTBEAT_URL "$ENV_FILE" || true)}"
ALERT_WEBHOOK_URL="${PHOTO_APP_ALERT_WEBHOOK_URL:-$(_read_env_value PHOTO_APP_ALERT_WEBHOOK_URL "$ENV_FILE" || true)}"

mkdir -p "$(dirname "$LOG_FILE")"

compose_args=(compose -f "$COMPOSE_FILE")
if [[ -f "$OVERRIDE_FILE" ]]; then
  compose_args+=(-f "$OVERRIDE_FILE")
fi
if [[ -f "$ENV_FILE" ]]; then
  compose_args+=(--env-file "$ENV_FILE")
fi

_ping_heartbeat() {
  local status="$1"
  local msg="$2"
  local ping_ms="$3"
  [[ -n "$HEARTBEAT_URL" ]] || return 0
  command -v curl >/dev/null 2>&1 || return 0
  curl -fsS --max-time 10 --get \
    --data-urlencode "status=${status}" \
    --data-urlencode "msg=${msg}" \
    --data-urlencode "ping=${ping_ms}" \
    "$HEARTBEAT_URL" >/dev/null 2>&1 || true
}

_send_webhook_alert() {
  local payload="$1"
  [[ -n "$ALERT_WEBHOOK_URL" ]] || return 0
  command -v curl >/dev/null 2>&1 || return 0
  curl -fsS --max-time 10 -X POST \
    -H "Content-Type: text/plain; charset=utf-8" \
    --data-binary "$payload" \
    "$ALERT_WEBHOOK_URL" >/dev/null 2>&1 || true
}

SECONDS=0
if "$DOCKER_BIN" "${compose_args[@]}" run --rm photo-app "$@" >"$LOG_FILE" 2>&1; then
  elapsed_ms=$((SECONDS * 1000))
  _ping_heartbeat "up" "OK" "$elapsed_ms"
  exit 0
else
  rc=$?
fi
elapsed_ms=$((SECONDS * 1000))

ts="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
last_err="$(awk 'NF { line = $0 } END { gsub(/\r/, "", line); printf "%s", line }' "$LOG_FILE")"
if [[ -z "$last_err" ]]; then
  last_err="(no output captured in ${LOG_FILE})"
fi

summary="${ts} [ERROR] photo-app publish failed (exit=${rc}): ${last_err}"
log_tail="$(tail -n "$LOG_TAIL_LINES" "$LOG_FILE" 2>/dev/null || true)"

_ping_heartbeat "down" "photo-app publish failed (exit=${rc}): ${last_err}" "$elapsed_ms"
_send_webhook_alert "${summary}

--- tail -n ${LOG_TAIL_LINES} ${LOG_FILE} ---
${log_tail}"

printf '%s\n' "$summary" >&2
if [[ -n "$log_tail" ]]; then
  printf '%s\n' "--- tail -n ${LOG_TAIL_LINES} ${LOG_FILE} ---" >&2
  printf '%s\n' "$log_tail" >&2
fi

exit "$rc"
