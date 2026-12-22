#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Start/restart the promoted Pass-7 Banz F1 champions across BOTH Gaudi 2 sockets:
#   - Node B (modules 0,1,2,3, NUMA 0, 0.0.0.0:18275): GLM-5.3-Flash TP4 Champion
#   - Node A (modules 4,5,7, NUMA 1, 0.0.0.0:18274): Qwen4-35B-A3B 1-Card Champions (:18284,18285,18287)
#     Module 6 is lent to quant training: skipped by default (never resolved or opened).
#     When training ends, set BANZ_QWEN4_ENABLE_MODULE_6=1 to bring banz-f1-qwen4-m6 back.
#                                                       fronted by unified prefix-aware DP4 router (:18274)
# Dynamically resolves /dev/accel/* and /dev/infiniband/uverbs* from sysfs module_id.
# Runs fast CPU-only preflight checks (binary provenance + wrapper --lever --list-levers +
# server --strict-levers self-check) BEFORE stopping any existing container (Sweep #3 P1 #1).
# Passes host BANZ_API_KEY through without echoing when set (Sweep #3 P1 #4).
# NEVER touches preserved legacy r0/r1 containers.
set -euo pipefail

IMG="vault.habana.ai/gaudi-docker/1.24.2/ubuntu24.04/habanalabs/pytorch-installer-2.13.0:latest"
BANZ_ROOT="/mnt/fastmodels/banz-f1"
LOG_DIR="${BANZ_ROOT}/deploy/logs"
SERVER_BIN="${BANZ_ROOT}/build/bin/banz-f1-server"
# v1.10 (ledger R195): GLM runs its own server build (it adds --runner-slot-wait-timeout-secs); Qwen keeps SERVER_BIN.
GLM_SERVER_BIN="${BANZ_GLM_SERVER_BIN:-${BANZ_ROOT}/build/bin/banz-f1-server-glm}"
ROUTER_SCRIPT="${BANZ_ROOT}/tools/banz_dp4_router.py"
LOOKUP_JSON="${BANZ_ROOT}/bench_results/auto_profile_lookup.json"
GLM_WRAP="${BANZ_ROOT}/deploy/glm53_nodeb_runner_wrap.sh"
GLM_SPEC="${BANZ_ROOT}/models/glm53_flash.json"
QWEN_WRAP="${BANZ_ROOT}/deploy/qwen4_nodea_runner_wrap.sh"
QWEN_SPEC="${BANZ_ROOT}/models/qwen4_35b_a3b.json"

LAST_RUNNER_BIN=""
GLM_PREFLIGHT_DONE=0
GLM_RUNNER_BIN=""
QWEN_PREFLIGHT_DONE=0
QWEN_RUNNER_BIN=""
ROUTER_PREFLIGHT_DONE=0

# Runner-side levers are owned exclusively by deploy/*_runner_wrap.sh because banz-f1-server
# does not forward --lever overrides to --runner-bin (Sweep #3 P2 #14). Only pass strict
# server-side flags here: --enable-prefix-prefill-skip arms radix lookup under --strict-levers,
# and drafter_mode keeps /v1/engine/status aligned with the wrapper DRAFTER env override.
GLM_SERVER_FLAGS=(
  --strict-levers
  --enable-prefix-prefill-skip
  --lever "drafter_mode=${BANZ_GLM_DRAFTER:-dflash2}"
  # v1.10 (ledger R195): a chat waiting for a free slot keeps its place for 30 min instead of failing at 300 s.
  # Slots 10 with 10 guess seats (container env below): 16 with 8 lost the 12 chat floor (window 2, 253 vs 270 t/s);
  # the 1,800 s slot wait keeps 11 to 16 queued chats from failing after 300 s.
  --runner-slot-wait-timeout-secs "${BANZ_GLM_SLOT_WAIT_SECS:-1800}"
)
QWEN_SERVER_FLAGS=(
  --strict-levers
  --enable-prefix-prefill-skip
  --lever "drafter_mode=${BANZ_QWEN4_DRAFTER:-dflash2}"
)

check_file_provenance() {
  local label="$1"
  local path="$2"
  local require_exec="$3"
  local expected_sha="${4:-}"
  if [ ! -f "${path}" ]; then
    echo "FATAL: missing ${label}: ${path}" >&2
    exit 2
  fi
  if [ "${require_exec}" = "1" ] && [ ! -x "${path}" ]; then
    echo "FATAL: ${label} is not executable: ${path}" >&2
    exit 2
  fi
  local sha sz
  sha="$(sha256sum "${path}" | cut -d' ' -f1)"
  sz="$(stat -c%s "${path}")"
  echo "  [provenance] ${label}: ${path} sha256=${sha} bytes=${sz}"
  if [ -n "${expected_sha}" ]; then
    local want got
    want="$(printf '%s' "${expected_sha}" | tr '[:upper:]' '[:lower:]' | tr -d '[:space:]')"
    got="$(printf '%s' "${sha}" | tr '[:upper:]' '[:lower:]')"
    if [ "${want}" != "${got}" ]; then
      echo "FATAL: ${label} sha256 mismatch: expected=${want} actual=${got}" >&2
      exit 2
    fi
  fi
}

extract_wrapper_probe() {
  local wrapper_path="$1"
  python3 -B -c '
import os, re, shlex, sys
path = sys.argv[1]
text = open(path, "r", encoding="utf-8").read()
local_vars = {}
def resolve_expr(expr: str) -> str:
    m_def = re.fullmatch(r"([A-Za-z_][A-Za-z0-9_]*):-(.*)", expr)
    if m_def:
        name, dflt = m_def.group(1), m_def.group(2)
        val = os.environ.get(name)
        if val:
            return val
        val = local_vars.get(name)
        return val if val else dflt
    m_req = re.fullmatch(r"([A-Za-z_][A-Za-z0-9_]*):\?.*", expr)
    if m_req:
        name = m_req.group(1)
        return os.environ.get(name) or local_vars.get(name) or f"<req:{name}>"
    m_var = re.fullmatch(r"([A-Za-z_][A-Za-z0-9_]*)", expr)
    if m_var:
        name = m_var.group(1)
        if name in local_vars:
            return local_vars[name]
        if name in os.environ:
            return os.environ[name]
    return "${" + expr + "}"
def expand(s: str) -> str:
    return re.sub(r"\$\{([^}]+)\}", lambda m: resolve_expr(m.group(1)), s)
lines = text.splitlines()
exec_buf = []
in_exec = False
for raw in lines:
    stripped = raw.strip()
    if not in_exec:
        if not stripped or stripped.startswith("#"):
            continue
        m_asgn = re.match(r"^(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)=(.*)$", stripped)
        if m_asgn:
            k, v = m_asgn.group(1), m_asgn.group(2).strip()
            if len(v) >= 2 and v[0] == v[-1] and v[0] in ("\"", "\x27"):
                v = v[1:-1] if v[0] == "\x27" else expand(v[1:-1])
            else:
                v = expand(v)
            local_vars[k] = v
            continue
        if stripped.startswith("exec "):
            in_exec = True
            part = stripped[5:].strip()
            if part.endswith("\\"):
                exec_buf.append(part[:-1].strip())
            else:
                exec_buf.append(part)
                break
    else:
        if stripped.endswith("\\"):
            exec_buf.append(stripped[:-1].strip())
        else:
            exec_buf.append(stripped)
            break
if not exec_buf:
    sys.stderr.write(f"no exec command found in wrapper: {path}\n")
    sys.exit(2)
tokens = [expand(t) for t in shlex.split(" ".join(exec_buf))]
if not tokens:
    sys.stderr.write(f"empty exec command in wrapper: {path}\n")
    sys.exit(2)
out = [tokens[0]]
i = 1
while i < len(tokens):
    t = tokens[i]
    if t == "--allow-experimental":
        out.append(t)
        i += 1
    elif t in ("--lever", "--moe-scale-mode", "--prefill-chunk"):
        if i + 1 >= len(tokens):
            sys.stderr.write(f"missing value after {t} in wrapper: {path}\n")
            sys.exit(2)
        v = tokens[i + 1]
        if "${" in v or "<req:" in v:
            sys.stderr.write(f"unresolved expression in {t} {v!r} ({path})\n")
            sys.exit(2)
        out.extend([t, v])
        i += 2
    elif t.startswith("--lever="):
        v = t.split("=", 1)[1]
        if "${" in v or "<req:" in v:
            sys.stderr.write(f"unresolved expression in {t!r} ({path})\n")
            sys.exit(2)
        out.extend(["--lever", v])
        i += 1
    else:
        i += 1
for item in out:
    if "\n" in item:
        sys.stderr.write(f"unexpected newline in wrapper token: {item!r}\n")
        sys.exit(2)
    print(item)
' "${wrapper_path}" </dev/null
}

preflight_runner_wrapper() {
  local model_key="$1"
  local wrapper_path="$2"
  local spec_path="$3"
  local expected_runner_sha="${4:-}"

  check_file_provenance "${model_key}_wrapper" "${wrapper_path}" 1 ""
  if [ ! -r "${spec_path}" ]; then
    echo "FATAL: unreadable model spec for ${model_key}: ${spec_path}" >&2
    exit 2
  fi

  local probe_raw
  probe_raw="$(extract_wrapper_probe "${wrapper_path}")"
  local parsed_lines=()
  while IFS= read -r line; do
    [ -n "${line}" ] && parsed_lines+=("${line}")
  done <<< "${probe_raw}"

  if [ "${#parsed_lines[@]}" -lt 1 ]; then
    echo "FATAL: failed to extract runner binary from ${wrapper_path}" >&2
    exit 2
  fi

  local runner_bin="${parsed_lines[0]}"
  local probe_args=("${parsed_lines[@]:1}")
  LAST_RUNNER_BIN="${runner_bin}"

  check_file_provenance "${model_key}_runner" "${runner_bin}" 1 "${expected_runner_sha}"

  local lever_count=0
  local tok
  for tok in "${probe_args[@]}"; do
    if [ "${tok}" = "--lever" ]; then
      lever_count=$((lever_count + 1))
    fi
  done
  if [ "${lever_count}" -eq 0 ]; then
    echo "FATAL: expected at least one --lever flag in ${wrapper_path}" >&2
    exit 2
  fi

  if [ "${BANZ_SKIP_PREFLIGHT:-0}" = "1" ]; then
    echo "  [preflight] WARNING: BANZ_SKIP_PREFLIGHT=1; skipping --list-levers check for ${model_key}"
    return 0
  fi

  local err_out
  if ! err_out="$(env -u BANZ_ALLOW_NODE_B HABANA_VISIBLE_MODULES="" BANZ_ALLOWED_MODULES="" \
    LD_LIBRARY_PATH="${BANZ_ROOT}/build/cmake:/usr/lib/habanalabs:${LD_LIBRARY_PATH:-}" \
    timeout 20 "${runner_bin}" --model-spec "${spec_path}" "${probe_args[@]}" --list-levers </dev/null 2>&1 >/dev/null)"; then
    echo "FATAL: preflight --list-levers failed for ${model_key} (wrapper=${wrapper_path}, binary=${runner_bin}):" >&2
    if [ -n "${err_out}" ]; then
      printf '%s\n' "${err_out}" | tail -n 20 >&2
    else
      echo "  (no stderr output; run with --list-levers manually to inspect stdout)" >&2
    fi
    echo "FATAL: wrapper may be ahead of binary; aborting BEFORE modifying containers." >&2
    exit 2
  fi

  echo "  [preflight] PASS ${model_key}: ${lever_count} wrapper --lever flags verified via CPU-only --list-levers"
}

preflight_server() {
  local label="$1"
  local srv_bin="$2"
  local model_id="$3"
  local spec_path="$4"
  local lookup_path="$5"
  shift 5
  local srv_flags=("$@")

  check_file_provenance "${label}_server" "${srv_bin}" 1 "${BANZ_EXPECT_SERVER_SHA256:-}"
  if [ ! -r "${spec_path}" ]; then
    echo "FATAL: unreadable spec for ${label}: ${spec_path}" >&2
    exit 2
  fi

  if [ -f "${lookup_path}" ]; then
    local lk_summary
    if ! lk_summary="$(python3 -B -c '
import json, sys
d = json.load(open(sys.argv[1], "r", encoding="utf-8"))
sv = d.get("schema_version")
fmt = d.get("format")
if sv != 1 or fmt != "banz_auto_profile_lookup":
    sys.stderr.write(f"invalid auto_profile_lookup header: schema_version={sv!r} format={fmt!r}\n")
    sys.exit(2)
dec = d.get("decode", {})
pre = d.get("prefill", {})
nl_dec = sum(1 for v in dec.values() if isinstance(v, dict) and v.get("live_config") is False)
nl_pre = sum(1 for v in pre.values() if isinstance(v, dict) and v.get("live_config") is False)
print(f"decode={len(dec)-nl_dec}/{len(dec)} live, prefill={len(pre)-nl_pre}/{len(pre)} live, non_live_excluded={nl_dec+nl_pre}")
' "${lookup_path}" </dev/null 2>&1)"; then
      echo "FATAL: auto_profile_lookup validation failed (${lookup_path}): ${lk_summary}" >&2
      exit 2
    fi
    echo "  [preflight] PASS ${label}_lookup: ${lk_summary}"
  fi

  if [ "${BANZ_SKIP_PREFLIGHT:-0}" = "1" ]; then
    echo "  [preflight] WARNING: BANZ_SKIP_PREFLIGHT=1; skipping server self-check for ${label}"
    return 0
  fi

  local err_out
  if ! err_out="$(env -u BANZ_ALLOW_NODE_B HABANA_VISIBLE_MODULES="" BANZ_ALLOWED_MODULES="" \
    timeout 15 "${srv_bin}" --model "${model_id}" --spec "${spec_path}" "${srv_flags[@]}" </dev/null 2>&1 >/dev/null)"; then
    echo "FATAL: server preflight self-check failed for ${label} (${srv_bin}):" >&2
    printf '%s\n' "${err_out}" | tail -n 20 >&2
    echo "FATAL: if --enable-prefix-prefill-skip is unknown, promote the staged Wave-5 banz-f1-server binary first." >&2
    echo "FATAL: aborting BEFORE modifying containers." >&2
    exit 2
  fi

  echo "  [preflight] PASS ${label}_server: --strict-levers self-check OK"
}

preflight_router() {
  check_file_provenance "qwen4_dp4_router" "${ROUTER_SCRIPT}" 0 "${BANZ_EXPECT_ROUTER_SHA256:-}"
  if [ "${BANZ_SKIP_PREFLIGHT:-0}" = "1" ]; then
    echo "  [preflight] WARNING: BANZ_SKIP_PREFLIGHT=1; skipping router AST check"
    return 0
  fi
  python3 -B -c '
import ast, sys
p = sys.argv[1]
ast.parse(open(p, "rb").read(), filename=p)
' "${ROUTER_SCRIPT}" </dev/null
  echo "  [preflight] PASS qwen4_dp4_router: AST syntax OK"
}

log_auth_status() {
  local target_name="$1"
  if [ -n "${BANZ_API_KEY:-}" ]; then
    echo "  [auth] ${target_name}: BANZ_API_KEY enabled (value redacted; passed via env)"
  else
    echo "  [auth] ${target_name}: WARNING BANZ_API_KEY unset (public port open; export BANZ_API_KEY to enable auth)"
  fi
}

resolve_mod_devices() {
  local want_mod="$1"
  local found=0
  for sys_a in /sys/class/accel/accel[0-9]*; do
    [ -r "${sys_a}/device/module_id" ] || continue
    local mid
    mid="$(tr -d '[:space:]' < "${sys_a}/device/module_id")"
    if [ "${mid}" = "${want_mod}" ]; then
      local aname="${sys_a##*/}"
      local idx="${aname#accel}"
      echo "--device=/dev/accel/${aname}"
      if [ -e "/dev/accel/accel_controlD${idx}" ]; then
        echo "--device=/dev/accel/accel_controlD${idx}"
      fi
      local pci_dir
      pci_dir="$(readlink -f "${sys_a}/device")"
      if [ -d "${pci_dir}/infiniband_verbs" ]; then
        for uv in "${pci_dir}/infiniband_verbs"/uverbs*; do
          [ -e "${uv}" ] || continue
          local ubn="${uv##*/}"
          [ -e "/dev/infiniband/${ubn}" ] && echo "--device=/dev/infiniband/${ubn}"
        done
      fi
      found=1
      break
    fi
  done
  if [ "${found}" -ne 1 ]; then
    echo "FATAL: could not resolve module_id=${want_mod} in /sys/class/accel" >&2
    exit 2
  fi
}

ensure_preflight_glm() {
  local srv_bin="${1:-${SERVER_BIN}}"
  if [ "${GLM_PREFLIGHT_DONE}" = "1" ]; then
    return 0
  fi
  preflight_server "glm53_nodeb" "${srv_bin}" "glm53_flash" "${GLM_SPEC}" "${LOOKUP_JSON}" "${GLM_SERVER_FLAGS[@]}"
  preflight_runner_wrapper "glm53_flash" "${GLM_WRAP}" "${GLM_SPEC}" "${BANZ_EXPECT_GLM_RUNNER_SHA256:-}"
  GLM_RUNNER_BIN="${LAST_RUNNER_BIN}"
  GLM_PREFLIGHT_DONE=1
}

ensure_preflight_qwen() {
  local srv_bin="${1:-${SERVER_BIN}}"
  if [ "${QWEN_PREFLIGHT_DONE}" = "1" ]; then
    return 0
  fi
  preflight_server "qwen4_nodea" "${srv_bin}" "qwen4_35b_a3b" "${QWEN_SPEC}" "${LOOKUP_JSON}" "${QWEN_SERVER_FLAGS[@]}"
  preflight_runner_wrapper "qwen4_35b_a3b" "${QWEN_WRAP}" "${QWEN_SPEC}" "${BANZ_EXPECT_QWEN4_RUNNER_SHA256:-}"
  QWEN_RUNNER_BIN="${LAST_RUNNER_BIN}"
  QWEN_PREFLIGHT_DONE=1
}

ensure_preflight_router() {
  if [ "${ROUTER_PREFLIGHT_DONE}" = "1" ]; then
    return 0
  fi
  preflight_router
  ROUTER_PREFLIGHT_DONE=1
}

remove_container_cleanly() {
  local cname="$1"
  local stop_timeout="${2:-15}"
  local wait_timeout="${3:-45}"

  # Exact container-name lookup (matches running, exited, restarting, dead, created, or removing).
  local cid=""
  cid="$(docker inspect --type container --format '{{.Id}}' "${cname}" 2>/dev/null || true)"
  if [ -z "${cid}" ]; then
    return 0
  fi

  echo "  [cleanup] Stopping and removing existing container ${cname} (${cid:0:12})..."
  # Disarm `--restart unless-stopped` first so the daemon cannot race-restart during removal.
  docker update --restart=no "${cname}" >/dev/null 2>&1 || true
  # Graceful SIGTERM lets Gaudi /dev/accel* and RoCE uverbs descriptors close cleanly.
  docker stop -t "${stop_timeout}" "${cname}" >/dev/null 2>&1 || true

  local rm_err=""
  if ! rm_err="$(docker rm -f "${cname}" 2>&1)"; then
    docker rm -f "${cid}" >/dev/null 2>&1 || true
    if [ -n "${rm_err}" ]; then
      echo "  [cleanup] note: docker rm -f ${cname}: ${rm_err}" >&2
    fi
  fi

  # Wait until the container name is fully deregistered before calling `docker run --name`.
  local waited=0
  while docker inspect --type container --format '{{.Id}}' "${cname}" >/dev/null 2>&1; do
    if [ "${waited}" -ge "${wait_timeout}" ]; then
      local state
      state="$(docker inspect --type container --format '{{.State.Status}} pid={{.State.Pid}} id={{.Id}}' "${cname}" 2>/dev/null || echo 'unknown')"
      echo "FATAL: timed out after ${wait_timeout}s waiting for container ${cname} removal (${state}; last_err=${rm_err:-none})" >&2
      exit 2
    fi
    sleep 1
    waited=$((waited + 1))
    if [ $((waited % 5)) -eq 0 ]; then
      rm_err="$(docker rm -f "${cname}" 2>&1 || true)"
    fi
  done

  if [ "${waited}" -gt 0 ]; then
    echo "  [cleanup] Container ${cname} removed after ${waited}s."
  fi
}

MODE="${1:-all}"

# One deploy at a time: two runs would remove each other's containers.
lock_single_run() {
  mkdir -p "${LOG_DIR}"
  exec 9>"${LOG_DIR}/.start_champions.lock"
  if ! flock -n 9; then
    echo "FATAL: another start_champions.sh is running" >&2
    exit 2
  fi
}

# This file knows one fixed layout. Refuse to replace a newer live one (DeepSeek on 18275, another Qwen4 wrapper).
refuse_live_layout_change() {
  if [ "${BANZ_ALLOW_LAYOUT_CHANGE:-0}" = "1" ]; then return 0; fi
  local running cname live
  running="$(docker ps --format '{{.Names}}')"
  if [[ "${MODE}" =~ ^(glm|all)$ ]] && grep -q '^banz-f1-dsv41-' <<< "${running}"; then
    echo "FATAL: DeepSeek holds modules 0 to 3 and port 18275; set BANZ_ALLOW_LAYOUT_CHANGE=1 to replace it" >&2
    exit 2
  fi
  [[ "${MODE}" =~ ^(qwen|all)$ ]] || return 0
  for cname in $(grep -E '^banz-f1-qwen4-m[0-9]$' <<< "${running}" || true); do
    live="$(docker inspect --format '{{json .Args}}' "${cname}")"
    if [[ "${live}" != *"${QWEN_WRAP}"* ]]; then
      echo "FATAL: ${cname} runs another wrapper than ${QWEN_WRAP}; use deploy/rolling_restart_qwen4.sh, or set BANZ_ALLOW_LAYOUT_CHANGE=1" >&2
      exit 2
    fi
  done
}

if [ "${MODE}" != "preflight" ]; then
  lock_single_run
  refuse_live_layout_change
fi

start_glm_nodeb() {
  echo "=== Starting Node B GLM-5.3-Flash TP4 Champion on 0.0.0.0:18275 (modules 0,1,2,3, NUMA 0) ==="
  ensure_preflight_glm "${GLM_SERVER_BIN}"
  local glm_runner_bin="${GLM_RUNNER_BIN}"

  local dev_args=()
  for m in 0 1 2 3; do
    local mod_devs
    mod_devs="$(resolve_mod_devices "$m")"
    while IFS= read -r line; do
      [ -n "${line}" ] && dev_args+=("$line")
    done <<< "${mod_devs}"
  done

  local auth_env_args=()
  if [ -n "${BANZ_API_KEY:-}" ]; then
    auth_env_args+=(-e BANZ_API_KEY)
  fi
  log_auth_status "banz-f1-glm53-nodeb"

  mkdir -p "${LOG_DIR}"
  remove_container_cleanly "banz-f1-glm53-nodeb" 20 60
  docker run -d \
    --init \
    --name banz-f1-glm53-nodeb \
    --restart unless-stopped \
    --network host \
    --memory=80g --memory-swap=80g \
    --shm-size=256m \
    --ulimit memlock=-1:-1 \
    --cpuset-mems=0 \
    --cpuset-cpus=0-31,72-103 \
    "${dev_args[@]}" \
    ${auth_env_args[@]+"${auth_env_args[@]}"} \
    -e BANZ_ALLOW_NODE_B=1 \
    -e BANZ_ALLOWED_MODULES=0,1,2,3 \
    -e HABANA_VISIBLE_MODULES=0,1,2,3 \
    -e SCAL_DISABLE_HOST_WAIT_LOG=1 \
    -e LD_LIBRARY_PATH="/mnt/fastmodels/banz-f1/build/cmake:/usr/lib/habanalabs" \
    -e BANZ_GLM_DRAFTER="${BANZ_GLM_DRAFTER:-dflash2}" \
    -e BANZ_GLM_KV_TOKENS="${BANZ_GLM_KV_TOKENS:-2097152}" \
    -e BANZ_DAEMON_DSA_CTX="${BANZ_DAEMON_DSA_CTX:-524288}" \
    -e BANZ_GLM_MAX_SEQS="${BANZ_GLM_MAX_SEQS:-10}" \
    -e BANZ_GLM_MAX_SPEC_SEQS="${BANZ_GLM_MAX_SPEC_SEQS:-10}" \
    -e BANZ_PREFIX_CACHE_MIB="${BANZ_PREFIX_CACHE_MIB:-16384}" \
    -e BANZ_GLM_PREFILL_INTERLEAVE_SLICE="${BANZ_GLM_PREFILL_INTERLEAVE_SLICE:-1024}" \
    -e BANZ_HUGEPAGE_PREFIX_CACHE="${BANZ_HUGEPAGE_PREFIX_CACHE:-on}" \
    -v /mnt/fastmodels:/mnt/fastmodels:ro \
    -v /mnt/data2/banz-packs:/mnt/data2/banz-packs:ro \
    -v "${LOG_DIR}:/var/log/banz-f1" \
    "${IMG}" \
    bash -c 'set -euo pipefail; srv="$1"; rbin="$2"; shift 2; s_sha="$(sha256sum "$srv" | cut -d" " -f1)"; r_sha="$(sha256sum "$rbin" | cut -d" " -f1)"; printf "[provenance] container_start server=%s sha256=%s runner=%s sha256=%s\n" "$srv" "$s_sha" "$rbin" "$r_sha"; exec "$srv" "$@"' \
      banz-f1-launch \
      "${GLM_SERVER_BIN}" \
      "${glm_runner_bin}" \
      --serve --live --backend runner \
      --bind 0.0.0.0:18275 \
      --model glm53_flash \
      --spec "${GLM_SPEC}" \
      --auto-profile-lookup "${LOOKUP_JSON}" \
      --tokenizer /mnt/fastmodels/GLM-5.3-Flash-FP8/tokenizer.json \
      --weights /mnt/data2/banz-packs/glm53_flash_tp4_c2 \
      --tp 4 --rank 0 \
      --radix-prefix-max-entries 512 --radix-prefix-max-mib 32768 \
      --runner-bin "${GLM_WRAP}" \
      --runner-startup-timeout-secs 300 \
      --runner-watchdog-timeout-secs 180 \
      --runner-prefill-timeout-secs 900 \
      --client-send-timeout-secs 120 \
      --reasoning-effort high \
      --force-thinking reject \
      --no-clear-thinking \
      --max-context-tokens "${BANZ_GLM_MAX_CONTEXT:-524288}" \
      --max-repeat-window 64 \
      "${GLM_SERVER_FLAGS[@]}"
}

start_qwen4_nodea() {
  echo "=== Starting 4x Node A Qwen4-35B-A3B 1-Card Champions on 127.0.0.1:18284..18287 (modules 4,5,6,7, NUMA 1) ==="
  ensure_preflight_qwen "${SERVER_BIN}"
  local qwen_runner_bin="${QWEN_RUNNER_BIN}"
  echo "  [auth] banz-f1-qwen4-m{4..7}: loopback-only 127.0.0.1:18284..18287 behind banz-f1-qwen4-dp4-router"

  local mods=(4 5 6 7)
  local ports=(18284 18285 18286 18287)
  local cpus=("50-55,122-127" "56-61,128-133" "48-49,120-121" "62-67,134-139")

  # Pre-resolve all 4 Node A sysfs accelerator devices BEFORE removing any running container (m4..m7).
  local mod_devs_list=()
  for i in 0 1 2 3; do
    if [ "${mods[$i]}" = "6" ] && [ "${BANZ_QWEN4_ENABLE_MODULE_6:-0}" != "1" ]; then
      mod_devs_list+=("")
      continue
    fi
    local resolved_devs
    resolved_devs="$(resolve_mod_devices "${mods[$i]}")"
    mod_devs_list+=("${resolved_devs}")
  done

  mkdir -p "${LOG_DIR}"
  local skip_mods=",${BANZ_QWEN4_SKIP_MODULES:-},"
  if [ "${BANZ_QWEN4_ENABLE_MODULE_6:-0}" != "1" ]; then
    skip_mods=",6${skip_mods}"
  fi
  for i in 0 1 2 3; do
    local m="${mods[$i]}"
    if [[ "${skip_mods}" == *",${m},"* ]]; then
      echo "  [skip] banz-f1-qwen4-m${m} skipped (skip_mods=${skip_mods})"
      continue
    fi
    local p="${ports[$i]}"
    local cs="${cpus[$i]}"
    local cname="banz-f1-qwen4-m${m}"
    local dev_args=()
    while IFS= read -r line; do
      [ -n "${line}" ] && dev_args+=("$line")
    done <<< "${mod_devs_list[$i]}"
    remove_container_cleanly "${cname}" 10 45
    docker run -d \
      --init \
      --name "${cname}" \
      --restart unless-stopped \
      --network host \
      --memory=64g --memory-swap=64g \
      --shm-size=256m \
      --ulimit memlock=-1:-1 \
      --cpuset-mems=1 \
      --cpuset-cpus="${cs}" \
      "${dev_args[@]}" \
      -e BANZ_QWEN4_MODULE="${m}" \
      -e BANZ_ALLOWED_MODULES="${m}" \
      -e HABANA_VISIBLE_MODULES="${m}" \
      -e SCAL_DISABLE_HOST_WAIT_LOG=1 \
      -e LD_LIBRARY_PATH="/mnt/fastmodels/banz-f1/build/cmake:/usr/lib/habanalabs" \
      -e BANZ_QWEN4_MAX_SEQ="${BANZ_QWEN4_MAX_SEQ:-524288}" \
      -e BANZ_QWEN4_MAX_BATCH="${BANZ_QWEN4_MAX_BATCH:-8}" \
      -e BANZ_QWEN4_DRAFTER="${BANZ_QWEN4_DRAFTER:-dflash2}" \
      -e BANZ_HUGEPAGE_PREFIX_CACHE="${BANZ_HUGEPAGE_PREFIX_CACHE:-on}" \
      -e BANZ_QWEN4_HUGEPAGE_PREFIX_CACHE="${BANZ_QWEN4_HUGEPAGE_PREFIX_CACHE:-${BANZ_HUGEPAGE_PREFIX_CACHE:-on}}" \
      -v /mnt/fastmodels:/mnt/fastmodels:ro \
      -v "${LOG_DIR}:/var/log/banz-f1" \
      "${IMG}" \
      bash -c 'set -euo pipefail; srv="$1"; rbin="$2"; shift 2; s_sha="$(sha256sum "$srv" | cut -d" " -f1)"; r_sha="$(sha256sum "$rbin" | cut -d" " -f1)"; printf "[provenance] container_start server=%s sha256=%s runner=%s sha256=%s\n" "$srv" "$s_sha" "$rbin" "$r_sha"; exec "$srv" "$@"' \
        banz-f1-launch \
        "${SERVER_BIN}" \
        "${qwen_runner_bin}" \
        --serve --live --backend runner \
        --bind "127.0.0.1:${p}" \
        --model qwen4_35b_a3b \
        --spec "${QWEN_SPEC}" \
        --auto-profile-lookup "${LOOKUP_JSON}" \
        --tokenizer /mnt/fastmodels/Qwen4-35B-A3B-FP8-Abliterated/tokenizer-compat/tokenizer.json \
        --weights /mnt/fastmodels/banz-packs/qwen4_tp1_g2fp8_nfast_c2 \
        --tp 1 --rank 0 \
        --radix-prefix-max-entries 256 --radix-prefix-max-mib 32768 \
        --runner-bin "${QWEN_WRAP}" \
        --runner-startup-timeout-secs 180 \
        --runner-watchdog-timeout-secs 120 \
        --runner-prefill-timeout-secs 900 \
        --client-send-timeout-secs 120 \
        --reasoning-effort xhigh \
        --preserve-thinking \
        --force-thinking reject \
        --max-context-tokens "${BANZ_QWEN4_MAX_SEQ:-524288}" \
        --max-repeat-window 64 \
        "${QWEN_SERVER_FLAGS[@]}"
  done
}

start_qwen4_router() {
  echo "=== Starting Unified Prefix-Aware + Least-Busy DP4 Router on 0.0.0.0:18274 ==="
  ensure_preflight_router

  local auth_env_args=()
  if [ -n "${BANZ_API_KEY:-}" ]; then
    auth_env_args+=(-e BANZ_API_KEY)
  fi
  log_auth_status "banz-f1-qwen4-dp4-router"

  remove_container_cleanly "banz-f1-qwen4-dp4-router" 5 30
  docker run -d \
    --init \
    --name banz-f1-qwen4-dp4-router \
    --restart unless-stopped \
    --network host \
    --memory=4g --memory-swap=4g \
    --cpuset-mems=1 \
    --cpuset-cpus=68-71,140-143 \
    ${auth_env_args[@]+"${auth_env_args[@]}"} \
    -e PYTHONUNBUFFERED=1 \
    -v /mnt/fastmodels:/mnt/fastmodels:ro \
    "${IMG}" \
    bash -c 'set -euo pipefail; rpy="$1"; shift; r_sha="$(sha256sum "$rpy" | cut -d" " -f1)"; printf "[provenance] container_start router=%s sha256=%s\n" "$rpy" "$r_sha"; exec python3 "$rpy" "$@"' \
      banz-f1-router-launch \
      "${ROUTER_SCRIPT}" \
      --host 0.0.0.0 \
      --port 18274 \
      --backends http://127.0.0.1:18284,http://127.0.0.1:18285,http://127.0.0.1:18286,http://127.0.0.1:18287 \
      --read-timeout 600 \
      --health-interval 2.0 \
      --sticky-allow-colocate-over-idle-for-full-hit \
      --sticky-large-slack 3 \
      --read-bucket-kib 16 \
      --prefix-max-entries 8192
}

run_preflight_only() {
  local pf_srv="${BANZ_PREFLIGHT_SERVER_BIN:-${SERVER_BIN}}"
  echo "=== Running CPU-Only Preflight Checks (no containers modified, no accelerators touched) ==="
  ensure_preflight_glm "${BANZ_PREFLIGHT_SERVER_BIN:-${GLM_SERVER_BIN}}"
  log_auth_status "banz-f1-glm53-nodeb"
  ensure_preflight_qwen "${pf_srv}"
  ensure_preflight_router
  log_auth_status "banz-f1-qwen4-dp4-router"
  echo "=== Preflight PASSED ==="
}

case "${MODE}" in
  preflight)
    run_preflight_only
    exit 0
    ;;
  glm)
    ensure_preflight_glm "${GLM_SERVER_BIN}"
    start_glm_nodeb
    ;;
  qwen)
    # Run both Qwen4 and router preflight BEFORE replacing any Qwen4 backend container.
    ensure_preflight_qwen "${SERVER_BIN}"
    ensure_preflight_router
    start_qwen4_nodea
    start_qwen4_router
    ;;
  router)
    ensure_preflight_router
    start_qwen4_router
    ;;
  all)
    # Run ALL preflight checks (GLM + Qwen4 + router) once BEFORE touching any container.
    ensure_preflight_glm "${GLM_SERVER_BIN}"
    ensure_preflight_qwen "${SERVER_BIN}"
    ensure_preflight_router
    start_glm_nodeb
    start_qwen4_nodea
    start_qwen4_router
    ;;
  *)
    echo "Usage: $0 [all|glm|qwen|router|preflight]" >&2
    exit 1
    ;;
esac

echo "=== Deployed Banz F1 Champions ==="
docker ps --filter "name=banz-f1-" --format "table {{.Names}}\t{{.Status}}"

