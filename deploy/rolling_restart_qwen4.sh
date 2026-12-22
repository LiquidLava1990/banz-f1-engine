#!/usr/bin/env bash
# Restart the Qwen4 copies one at a time behind the router: drain, let open requests end, restart, wait for ready, resume.
# Usage: rolling_restart_qwen4.sh [m6:18286 m7:18287 ...]   (first copy is the canary)
# Stops at the first copy that does not come back, so the others keep serving.
set -euo pipefail

ROUTER="${BANZ_ROUTER_URL:-http://127.0.0.1:18274}"
DRAIN_SECS="${BANZ_DRAIN_SECS:-900}"
BOOT_SECS="${BANZ_BOOT_SECS:-240}"
LOCK="${BANZ_ROLL_LOCK:-/mnt/fastmodels/banz-f1/deploy/logs/.rolling_restart_qwen4.lock}"
COPIES=("$@")
if [ "${#COPIES[@]}" -eq 0 ]; then COPIES=(m6:18286 m7:18287 m5:18285 m4:18284); fi

exec 9>"${LOCK}"
if ! flock -n 9; then
  echo "FATAL: another rolling restart is running" >&2
  exit 2
fi

# The key goes through a config stream, never through the process list.
drain_post() {
  curl -sf -m 10 -X POST -K <(if [ -n "${BANZ_API_KEY:-}" ]; then printf 'header = "x-api-key: %s"\n' "${BANZ_API_KEY}"; fi) \
    "${ROUTER}/admin/drain?port=$1&secs=$2"
}

# Each poll renews the lease and returns the copy's open request count.
wait_drained() {
  local port="$1" deadline=$((SECONDS + DRAIN_SECS)) open=""
  while [ "${SECONDS}" -lt "${deadline}" ]; do
    open="$(drain_post "${port}" 60 | grep -oE '"inflight": [0-9]+' | grep -oE '[0-9]+$')" || return 1
    if [ "${open}" = "0" ]; then return 0; fi
    sleep 3
  done
  echo "  still ${open} open request(s) after ${DRAIN_SECS}s"
  return 1
}

wait_ready() {
  local port="$1" deadline=$((SECONDS + BOOT_SECS))
  while [ "${SECONDS}" -lt "${deadline}" ]; do
    if curl -sf -m 3 "http://127.0.0.1:${port}/ready" >/dev/null 2>&1; then return 0; fi
    sleep 2
  done
  return 1
}

for pair in "${COPIES[@]}"; do
  name="banz-f1-qwen4-${pair%%:*}"
  port="${pair##*:}"
  echo "=== ${name} (:${port}) ==="
  if ! wait_drained "${port}"; then
    drain_post "${port}" 0 >/dev/null || true
    echo "FATAL: ${name} was not drained; nothing was restarted, it is back in rotation" >&2
    exit 1
  fi
  drain_post "${port}" "$((BOOT_SECS + 60))" >/dev/null
  docker restart -t 20 "${name}" >/dev/null
  if ! wait_ready "${port}"; then
    echo "FATAL: ${name} is not ready after ${BOOT_SECS}s; stopping here, the other copies keep serving" >&2
    exit 1
  fi
  drain_post "${port}" 0 >/dev/null
  echo "  ready and back in rotation"
done
echo "=== all ${#COPIES[@]} copies restarted ==="
