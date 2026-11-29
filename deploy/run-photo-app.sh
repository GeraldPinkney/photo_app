#!/usr/bin/env bash
# Silent-on-success wrapper for scheduled photo-app Docker publish runs on dockerpi.
#
# - Writes per-run timestamped logs (publish-YYYY-MM-DDTHHMMSSZ.log), updates a relative
#   last-run.log symlink, appends a structured JSONL summary to runs.jsonl, and prunes
#   old publish-*.log files beyond PHOTO_APP_LOG_KEEP_COUNT (default: 30).
# - Keeps host-owned logs under PHOTO_APP_LOG_DIR (default: ~/photo-app/logs), OUTSIDE
#   ~/photo-app/data so rootless Docker UID remapping on ./data never blocks writes or review.
# - Auto-detects the rootless Docker socket ($XDG_RUNTIME_DIR/docker.sock) when DOCKER_HOST is
#   unset, so non-interactive systemd --user and cron runs reach rootless Docker reliably.
# - On success (exit 0): prints nothing to stdout/stderr and pings PHOTO_APP_HEARTBEAT_URL
#   (Uptime Kuma Push Monitor) with status=up, msg=OK, and ping=<ms>.
# - On failure (non-zero exit, including deck-guard refusals): emits a UTC-timestamped [ERROR]
#   summary plus the log tail to stderr, pings PHOTO_APP_HEARTBEAT_URL with status=down (and
#   optional PHOTO_APP_ALERT_WEBHOOK_URL), and exits with the original non-zero status code.
#
# Host requirements: bash, standard coreutils, awk, docker compose, and optional curl.
# Does NOT require host rsync, jq, python3, or /usr/bin/time.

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

_resolve_path() {
  local p="$1"
  if [[ "$p" == /* ]]; then
    printf '%s' "$p"
  else
    printf '%s/%s' "$COMPOSE_DIR" "${p#./}"
  fi
}

if [[ -n "${PHOTO_APP_LOG_DIR:-}" ]]; then
  LOG_DIR="$(_resolve_path "$PHOTO_APP_LOG_DIR")"
  LAST_LOG_LINK="${LOG_DIR}/last-run.log"
elif [[ -n "${PHOTO_APP_LOG_FILE:-}" ]]; then
  LAST_LOG_LINK="$(_resolve_path "$PHOTO_APP_LOG_FILE")"
  LOG_DIR="$(dirname "$LAST_LOG_LINK")"
else
  _env_log_dir="$(_read_env_value PHOTO_APP_LOG_DIR "$ENV_FILE" || true)"
  _env_log_file="$(_read_env_value PHOTO_APP_LOG_FILE "$ENV_FILE" || true)"
  if [[ -n "$_env_log_dir" ]]; then
    LOG_DIR="$(_resolve_path "$_env_log_dir")"
    LAST_LOG_LINK="${LOG_DIR}/last-run.log"
  elif [[ -n "$_env_log_file" ]]; then
    LAST_LOG_LINK="$(_resolve_path "$_env_log_file")"
    LOG_DIR="$(dirname "$LAST_LOG_LINK")"
  else
    LOG_DIR="${COMPOSE_DIR}/logs"
    LAST_LOG_LINK="${LOG_DIR}/last-run.log"
  fi
fi

LOG_KEEP_COUNT="${PHOTO_APP_LOG_KEEP_COUNT:-$(_read_env_value PHOTO_APP_LOG_KEEP_COUNT "$ENV_FILE" || printf '30')}"
if [[ ! "$LOG_KEEP_COUNT" =~ ^[0-9]+$ ]]; then
  LOG_KEEP_COUNT=30
fi

HEARTBEAT_URL="${PHOTO_APP_HEARTBEAT_URL:-$(_read_env_value PHOTO_APP_HEARTBEAT_URL "$ENV_FILE" || true)}"
ALERT_WEBHOOK_URL="${PHOTO_APP_ALERT_WEBHOOK_URL:-$(_read_env_value PHOTO_APP_ALERT_WEBHOOK_URL "$ENV_FILE" || true)}"

mkdir -p "$LOG_DIR" "$(dirname "$LAST_LOG_LINK")"

run_ts_iso="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
run_ts_file="$(date -u +%Y-%m-%dT%H%M%SZ)"
RUN_LOG="${LOG_DIR}/publish-${run_ts_file}.log"
_seq=1
while [[ -e "$RUN_LOG" ]]; do
  RUN_LOG="$(printf '%s/publish-%s_%02d.log' "$LOG_DIR" "$run_ts_file" "$_seq")"
  _seq=$((_seq + 1))
done
RUN_LOG_BASE="$(basename "$RUN_LOG")"
RUNS_INDEX="${LOG_DIR}/runs.jsonl"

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

_update_last_log_link() {
  chmod 0644 "$RUN_LOG" 2>/dev/null || true
  if [[ "$(dirname "$LAST_LOG_LINK")" == "$LOG_DIR" ]]; then
    ln -sfn "$RUN_LOG_BASE" "$LAST_LOG_LINK"
  else
    ln -sfn "$RUN_LOG" "$LAST_LOG_LINK"
  fi
}

_append_run_index() {
  local rc_val="$1"
  local dur_ms="$2"
  local err_msg="$3"
  local json_line max_lines tmp_index

  json_line="$(
    awk \
      -v ts="$run_ts_iso" \
      -v rc="$rc_val" \
      -v dur="$dur_ms" \
      -v logfile="$RUN_LOG_BASE" \
      -v errmsg="$err_msg" '
      function jstr(s) {
        gsub(/\\/, "\\\\", s)
        gsub(/"/, "\\\"", s)
        gsub(/\t/, "\\t", s)
        gsub(/\r/, "", s)
        gsub(/\n/, " ", s)
        return "\"" s "\""
      }
      function extract_int(line, pat,    s) {
        if (match(line, pat)) {
          s = substr(line, RSTART, RLENGTH)
          sub(/^[^0-9]*/, "", s)
          sub(/[^0-9].*$/, "", s)
          if (s != "") return s
        }
        return "null"
      }
      /^(Published |DRY-RUN: )[0-9]+ slide\(s\)/ {
        summary_line = $0
      }
      END {
        slides = "null"
        rendered = "null"
        reused = "null"
        pruned = "null"
        skipped = "null"
        sem = "null"
        if (summary_line != "") {
          slides = extract_int(summary_line, "(Published |DRY-RUN: )[0-9]+")
          rendered = extract_int(summary_line, "render(ed)?=[0-9]+")
          reused = extract_int(summary_line, "reuse(d)?=[0-9]+")
          pruned = extract_int(summary_line, "prune(d)?=[0-9]+")
          skipped = extract_int(summary_line, "skipped_collections=[0-9]+")
          if (skipped == "null") skipped = "0"
          if (match(summary_line, /semantic_filters=(on|off)/)) {
            s = substr(summary_line, RSTART, RLENGTH)
            sub(/^semantic_filters=/, "", s)
            sem = jstr(s)
          }
        }
        err_json = (errmsg == "" ? "null" : jstr(errmsg))
        printf "{\"timestamp\":%s,\"exit_code\":%d,\"duration_ms\":%d,\"log_file\":%s,\"slides\":%s,\"rendered\":%s,\"reused\":%s,\"pruned\":%s,\"skipped_collections\":%s,\"semantic_filters\":%s,\"error\":%s}\n",
          jstr(ts), rc + 0, dur + 0, jstr(logfile), slides, rendered, reused, pruned, skipped, sem, err_json
      }
    ' "$RUN_LOG"
  )"

  printf '%s\n' "$json_line" >>"$RUNS_INDEX"
  chmod 0644 "$RUNS_INDEX" 2>/dev/null || true

  max_lines=365
  if (( LOG_KEEP_COUNT > max_lines )); then
    max_lines="$LOG_KEEP_COUNT"
  fi
  tmp_index="${RUNS_INDEX}.tmp.$$"
  if tail -n "$max_lines" "$RUNS_INDEX" >"$tmp_index" 2>/dev/null; then
    mv -f "$tmp_index" "$RUNS_INDEX"
    chmod 0644 "$RUNS_INDEX" 2>/dev/null || true
  else
    rm -f "$tmp_index"
  fi
}

_prune_old_logs() {
  local count=0
  local candidate
  (( LOG_KEEP_COUNT > 0 )) || return 0
  while IFS= read -r candidate; do
    [[ -n "$candidate" ]] || continue
    count=$((count + 1))
    if (( count > LOG_KEEP_COUNT )); then
      rm -f "${LOG_DIR}/${candidate}"
    fi
  done < <(
    find "$LOG_DIR" -maxdepth 1 -type f -name 'publish-*.log' -printf '%f\n' 2>/dev/null \
      | LC_ALL=C sort -r
  )
}

SECONDS=0
if "$DOCKER_BIN" "${compose_args[@]}" run --rm photo-app "$@" >"$RUN_LOG" 2>&1; then
  elapsed_ms=$((SECONDS * 1000))
  _update_last_log_link
  _append_run_index 0 "$elapsed_ms" ""
  _prune_old_logs
  _ping_heartbeat "up" "OK" "$elapsed_ms"
  exit 0
else
  rc=$?
fi
elapsed_ms=$((SECONDS * 1000))

_update_last_log_link

ts="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
last_err="$(awk 'NF { line = $0 } END { gsub(/\r/, "", line); printf "%s", line }' "$RUN_LOG")"
if [[ -z "$last_err" ]]; then
  last_err="(no output captured in ${RUN_LOG})"
fi

_append_run_index "$rc" "$elapsed_ms" "$last_err"
_prune_old_logs

summary="${ts} [ERROR] photo-app publish failed (exit=${rc}): ${last_err}"
log_tail="$(tail -n "$LOG_TAIL_LINES" "$RUN_LOG" 2>/dev/null || true)"

_ping_heartbeat "down" "photo-app publish failed (exit=${rc}): ${last_err}" "$elapsed_ms"
_send_webhook_alert "${summary}

--- tail -n ${LOG_TAIL_LINES} ${RUN_LOG} ---
${log_tail}"

printf '%s\n' "$summary" >&2
if [[ -n "$log_tail" ]]; then
  printf '%s\n' "--- tail -n ${LOG_TAIL_LINES} ${RUN_LOG} ---" >&2
  printf '%s\n' "$log_tail" >&2
fi

exit "$rc"
