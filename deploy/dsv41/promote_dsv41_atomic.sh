#!/usr/bin/env bash
# Atomically promote DeepSeek V4.1 Flash 1214 artifacts into the isolated paths
# defined in deploy/dsv41/common.conf. Defaults to --dry-run; pass --apply to
# write. Never touches Qwen4 or GLM binaries, and refuses module 6 or any target
# shared with a Card-6 container.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=/dev/null
source "${SCRIPT_DIR}/dsv41_lib.sh"

CARD6_CONTAINER="${CARD6_CONTAINER:-}"
ROLLBACK_ROOT="${ROLLBACK_ROOT:-/home/beau}"

MODE="dry-run"
REPO_OVERRIDE=""
LAYOUT_CHECK=""
BUILD_DIR=""
SRC_RUNNER="${SRC_RUNNER:-}"
SRC_LIB="${SRC_LIB:-}"
SRC_SERVER="${SRC_SERVER:-}"
SRC_TPC_DIR="${SRC_TPC_DIR:-}"

declare -a TMP_FILES=()

cleanup_temps() {
    local f
    for f in "${TMP_FILES[@]-}"; do
        if [[ -n "$f" && -e "$f" ]]; then
            rm -f "$f"
        fi
    done
}
trap cleanup_temps EXIT INT TERM

usage() {
    cat <<'EOF'
Usage: promote_dsv41_atomic.sh [OPTIONS]

Options:
  --dry-run               Validate and print planned changes (default).
  --apply                 Save rollback tarball and atomically swap artifacts.
  --build-dir <dir>       Directory holding staged artifacts (overridden by flags below).
  --runner <path>         Path to staged banz_dsv41_runner.
  --lib <path>            Path to staged libbanz_f1.so.
  --server <path>         Path to staged banz-f1-server-dsv41.
  --tpc-dir <path>        Path to staged tpc_elfs/ directory.
  --repo <path>           Target repo root (default: /mnt/fastmodels/banz-f1).
  --rollback-root <path>  Parent dir for dsv41_rollback_<ts>/ (default: /home/beau).
  --layout <name>         Optional layout to validate against module-6 refusal.
  --card6-container <name> Override Card-6 container to guard (default: auto-discover).
  -h, --help              Show this help and exit.

Environment overrides:
  SRC_RUNNER, SRC_LIB, SRC_SERVER, SRC_TPC_DIR, REPO, ROLLBACK_ROOT, CARD6_CONTAINER.
  Destination paths are loaded from deploy/dsv41/common.conf.
EOF
}

reject_module6_token() {
    local label="$1" val="$2" low
    [[ -n "$val" ]] || return 0
    low="${val,,}"
    # On this host module_id=6 maps to /dev/accel/accel1 (module_id=1 maps to accel6).
    if [[ ",${low}," =~ [,[:space:]]6[,[:space:]] ]] || \
       [[ "$low" =~ (module[[:space:]_=:-]*6|card[[:space:]_=:-]*6|accel1) ]] || \
       [[ "$low" == *ai-trading-*-hpu* ]] || \
       [[ -n "$CARD6_CONTAINER" && "$val" == *"$CARD6_CONTAINER"* ]]; then
        dsv41_refuse "${label} references forbidden module 6 or Card-6 container (${val})."
    fi
}

check_env_and_args_no_card6() {
    local arg var skip_next=0
    for arg in "$@"; do
        if [[ "$skip_next" -eq 1 ]]; then
            skip_next=0
            continue
        fi
        case "$arg" in
            --card6-container) skip_next=1; continue ;;
            --card6-container=*) continue ;;
        esac
        reject_module6_token "argument" "$arg"
    done
    for var in HABANA_VISIBLE_MODULES BANZ_ALLOWED_MODULES MODULES a_MODULES b_MODULES DSV41_MODULES; do
        reject_module6_token "env ${var}" "${!var-}"
    done
}

canon_path() {
    readlink -m "$1"
}

check_elf_file() {
    local label="$1" path="$2" magic=""
    [[ -f "$path" && -s "$path" ]] || dsv41_refuse "missing or empty ${label}: ${path}"
    magic="$(od -An -tx1 -N4 "$path" | tr -d ' \n')"
    [[ "$magic" == "7f454c46" ]] || dsv41_refuse "${label} is not a valid ELF binary: ${path}"
}

check_tpc_dir() {
    local dir="$1" count=0
    [[ -d "$dir" ]] || dsv41_refuse "missing staged tpc_elfs dir: ${dir}"
    count="$(find "$dir" -maxdepth 1 -type f -name '*.o' | wc -l | tr -d ' ')"
    [[ "$count" -gt 0 ]] || dsv41_refuse "staged tpc_elfs dir has no .o files: ${dir}"
}

check_isolated_targets() {
    local repo_real dst_runner dst_lib dst_server dst_tpc
    repo_real="$(canon_path "$REPO")"
    dst_runner="$(canon_path "$RUNNER_BIN")"
    dst_lib="$(canon_path "${RUNNER_LIB_DIR}/libbanz_f1.so")"
    dst_server="$(canon_path "$SERVER_BIN")"
    dst_tpc="$(canon_path "$TPC_DIR")"

    local -a forbidden=(
        "${repo_real}/build/bin/banz-f1-server"
        "${repo_real}/build/bin/banz-f1-server-glm"
        "${repo_real}/build/bin/banz_qwen4_runner"
        "${repo_real}/build/bin/banz_qwen4_tp_runner"
        "${repo_real}/build/bin/banz_glm53_runner"
        "${repo_real}/build/cmake/libbanz_f1.so"
        "${repo_real}/build/tpc_elfs"
    )
    local target bad
    for target in "$dst_runner" "$dst_lib" "$dst_server" "$dst_tpc"; do
        [[ "$target" == "${repo_real}/"* ]] || \
            dsv41_refuse "target path ${target} must stay inside REPO (${repo_real})."
        for bad in "${forbidden[@]}"; do
            if [[ "$target" == "$bad" ]]; then
                dsv41_refuse "target path ${target} collides with shared or live non-dsv41 artifact ${bad}."
            fi
        done
    done
    [[ "$(basename "$dst_server")" == "banz-f1-server-dsv41" ]] || \
        dsv41_refuse "SERVER_BIN basename must be banz-f1-server-dsv41 (got ${dst_server})."
    [[ "$(basename "$dst_runner")" == "banz_dsv41_runner" ]] || \
        dsv41_refuse "RUNNER_BIN basename must be banz_dsv41_runner (got ${dst_runner})."
    [[ "$dst_lib" == */dsv41/* ]] || \
        dsv41_refuse "RUNNER_LIB_DIR must stay under an isolated dsv41 path (got ${dst_lib})."
    [[ "$dst_tpc" == */dsv41/* ]] || \
        dsv41_refuse "TPC_DIR must stay under an isolated dsv41 path (got ${dst_tpc})."
}

is_trading_card6_name() {
    [[ "$1" == ai-trading-*-hpu ]]
}

record_matches_card6() {
    local name="$1" devs="$2" envs="$3"
    is_trading_card6_name "$name" && return 0
    tr $'\x1f' '\n' <<<"$devs" | grep -qxF '/dev/accel/accel1' && return 0
    tr $'\x1f' '\n' <<<"$envs" | grep -qE '^HABANA_VISIBLE_MODULES=([^,]*,)*[[:space:]]*6[[:space:]]*(,|$)'
}

parse_kv_csv() {
    local csv="$1" pair k v
    local -n dest="$2"
    [[ "$csv" != "NONE" && -n "$csv" ]] || return 0
    local IFS=',' _parts=()
    read -ra _parts <<<"$csv"
    for pair in "${_parts[@]}"; do
        k="${pair%%=*}"; v="${pair#*=}"
        [[ -n "$k" ]] && dest["$k"]="$v"
    done
}

check_card6_containers() {
    local dst_runner="$1" dst_lib="$2" dst_server="$3" dst_tpc="$4"
    command -v docker >/dev/null 2>&1 || return 0

    local -a protected=()
    local cname devs env_str
    while IFS= read -r cname; do
        [[ -n "$cname" ]] || continue
        if [[ -n "$CARD6_CONTAINER" && "$cname" == "$CARD6_CONTAINER" ]] || is_trading_card6_name "$cname"; then
            protected+=("$cname")
            continue
        fi
        devs="$(docker inspect --format '{{range .HostConfig.Devices}}{{.PathOnHost}}{{"\n"}}{{end}}' "$cname" 2>/dev/null || true)"
        env_str="$(docker inspect --format '{{range .Config.Env}}{{.}}{{"\n"}}{{end}}' "$cname" 2>/dev/null || true)"
        if grep -qxF '/dev/accel/accel1' <<<"$devs" || \
           grep -qE '^(HABANA_VISIBLE_MODULES|BANZ_ALLOWED_MODULES)=([^,]*,)*[[:space:]]*6[[:space:]]*(,|$)' <<<"$env_str"; then
            protected+=("$cname")
        fi
    done < <(docker ps -q --no-trunc 2>/dev/null | xargs -r docker inspect --format '{{.Name}}' 2>/dev/null | sed 's|^/||')

    local mnt mnt_real target target_real
    for cname in "${protected[@]-}"; do
        [[ -n "$cname" ]] || continue
        while IFS= read -r mnt; do
            [[ -n "$mnt" ]] || continue
            mnt_real="$(canon_path "$mnt")"
            for target in "$dst_runner" "$dst_lib" "$dst_server" "$dst_tpc"; do
                target_real="$(canon_path "$target")"
                if [[ "$target_real" == "$mnt_real" || "$target_real" == "${mnt_real}/"* || "$mnt_real" == "${target_real}/"* ]]; then
                    dsv41_refuse "target ${target_real} overlaps mount ${mnt_real} of Card-6 container ${cname}."
                fi
            done
        done < <(docker inspect --format '{{range .Mounts}}{{.Source}}{{"\n"}}{{end}}' "$cname" 2>/dev/null || true)
    done
}

card6_started_at() {
    local out raw_ids raw_insp name started devs envs
    local -a ids=() entries=()
    command -v docker >/dev/null 2>&1 || { printf 'NO_DOCKER'; return 0; }
    if [[ -n "$CARD6_CONTAINER" ]]; then
        if out="$(docker inspect --format '{{.State.StartedAt}}' "$CARD6_CONTAINER" 2>/dev/null)" && [[ -n "$out" ]]; then
            printf '%s=%s' "$CARD6_CONTAINER" "$out"
        else
            printf 'ABSENT'
        fi
        return 0
    fi
    raw_ids="$(docker ps -q --no-trunc 2>/dev/null)" || { printf 'DOCKER_ERROR'; return 0; }
    [[ -n "$raw_ids" ]] || { printf 'NONE'; return 0; }
    mapfile -t ids <<<"$raw_ids"
    local fmt='{{.Name}}{{"\x1e"}}{{.State.StartedAt}}{{"\x1e"}}{{range .HostConfig.Devices}}{{.PathOnHost}}{{"\x1f"}}{{end}}{{"\x1e"}}{{range .Config.Env}}{{.}}{{"\x1f"}}{{end}}'
    raw_insp="$(docker inspect --format "$fmt" "${ids[@]}" 2>/dev/null)" || { printf 'DOCKER_ERROR'; return 0; }
    while IFS=$'\x1e' read -r name started devs envs; do
        name="${name#/}"
        [[ -n "$name" ]] || continue
        record_matches_card6 "$name" "$devs" "$envs" && entries+=("${name}=${started}")
    done <<<"$raw_insp"
    [[ "${#entries[@]}" -gt 0 ]] || { printf 'NONE'; return 0; }
    printf '%s\n' "${entries[@]}" | LC_ALL=C sort | paste -sd, -
}

verify_card6_snapshot() {
    local before="$1" after="$2" k rc=0
    local -A bmap=() amap=()
    local -a removed=() added_trading=()
    if [[ "$before" == "DOCKER_ERROR" || "$after" == "DOCKER_ERROR" ]]; then
        printf 'Card-6 docker inspect error (%s -> %s).\n' "$before" "$after" >&2
        return 1
    fi
    if [[ "$before" == "NO_DOCKER" || "$after" == "NO_DOCKER" || "$before" == "ABSENT" || "$after" == "ABSENT" ]]; then
        [[ "$before" == "$after" ]] && return 0
        printf 'Card-6 guard state changed (%s -> %s).\n' "$before" "$after" >&2
        return 1
    fi
    parse_kv_csv "$before" bmap
    parse_kv_csv "$after" amap
    for k in $(printf '%s\n' "${!bmap[@]}" | LC_ALL=C sort); do
        [[ -n "$k" ]] || continue
        if [[ -n "${amap[$k]+x}" ]]; then
            if [[ "${bmap[$k]}" != "${amap[$k]}" ]]; then
                printf 'Card-6 container %s StartedAt changed (%s -> %s).\n' "$k" "${bmap[$k]}" "${amap[$k]}" >&2
                rc=1
            fi
        elif [[ -n "$CARD6_CONTAINER" ]]; then
            printf 'Card-6 container %s disappeared during promotion.\n' "$k" >&2
            rc=1
        else
            removed+=("$k")
        fi
    done
    for k in $(printf '%s\n' "${!amap[@]}" | LC_ALL=C sort); do
        [[ -n "$k" && -z "${bmap[$k]+x}" ]] || continue
        if [[ -z "$CARD6_CONTAINER" ]] && is_trading_card6_name "$k"; then
            added_trading+=("$k")
        else
            printf 'Non-trading container grabbed Card 6: %s.\n' "$k" >&2
            rc=1
        fi
    done
    if [[ "${#removed[@]}" -gt 0 || "${#added_trading[@]}" -gt 0 ]]; then
        printf '[WARN] Card 6 container rotated: removed=%s added=%s\n' \
            "${removed[*]:-none}" "${added_trading[*]:-none}" >&2
    fi
    return "$rc"
}

atomic_copy_file() {
    local src="$1" dst="$2" mode="$3"
    local tmp="${dst}.tmp.$$"
    mkdir -p "$(dirname "$dst")"
    TMP_FILES+=("$tmp")
    cp -p "$src" "$tmp"
    chmod "$mode" "$tmp"
    mv -f "$tmp" "$dst"
}

save_rollback() {
    local ts="$1" dst_runner="$2" dst_lib="$3" dst_server="$4" dst_tpc="$5"
    local rb_dir="${ROLLBACK_ROOT}/dsv41_rollback_${ts}"
    local rb_tar="${rb_dir}/dsv41_prev_${ts}.tar.gz"
    local rb_sums="${rb_dir}/sha256sums.txt"
    local repo_real
    repo_real="$(canon_path "$REPO")"

    mkdir -p "$rb_dir"
    local -a rel_items=()
    local item item_real rel
    for item in "$dst_runner" "$dst_lib" "$dst_server" "$dst_tpc"; do
        [[ -e "$item" ]] || continue
        item_real="$(canon_path "$item")"
        if [[ "$item_real" == "${repo_real}/"* ]]; then
            rel="${item_real#"${repo_real}/"}"
            rel_items+=("$rel")
        fi
    done

    if [[ "${#rel_items[@]}" -eq 0 ]]; then
        printf 'note: no previous dsv41 artifacts present under %s\n' "$repo_real" > "$rb_sums"
        tar -czf "$rb_tar" -C "$rb_dir" sha256sums.txt
    else
        (
            cd "$repo_real"
            find "${rel_items[@]}" -type f | sort | xargs -r sha256sum
        ) > "$rb_sums"
        tar -czf "$rb_tar" -C "$repo_real" "${rel_items[@]}"
    fi
    printf 'ROLLBACK_DIR=%s\nROLLBACK_TAR=%s\n' "$rb_dir" "$rb_tar"
}

parse_args() {
    while [[ $# -gt 0 ]]; do
        case "$1" in
            --dry-run) MODE="dry-run"; shift ;;
            --apply) MODE="apply"; shift ;;
            --build-dir) [[ $# -ge 2 ]] || dsv41_refuse "--build-dir requires a value"; BUILD_DIR="$2"; shift 2 ;;
            --runner) [[ $# -ge 2 ]] || dsv41_refuse "--runner requires a value"; SRC_RUNNER="$2"; shift 2 ;;
            --lib) [[ $# -ge 2 ]] || dsv41_refuse "--lib requires a value"; SRC_LIB="$2"; shift 2 ;;
            --server) [[ $# -ge 2 ]] || dsv41_refuse "--server requires a value"; SRC_SERVER="$2"; shift 2 ;;
            --tpc-dir) [[ $# -ge 2 ]] || dsv41_refuse "--tpc-dir requires a value"; SRC_TPC_DIR="$2"; shift 2 ;;
            --repo) [[ $# -ge 2 ]] || dsv41_refuse "--repo requires a value"; REPO_OVERRIDE="$2"; shift 2 ;;
            --rollback-root) [[ $# -ge 2 ]] || dsv41_refuse "--rollback-root requires a value"; ROLLBACK_ROOT="$2"; shift 2 ;;
            --layout) [[ $# -ge 2 ]] || dsv41_refuse "--layout requires a value"; LAYOUT_CHECK="$2"; shift 2 ;;
            --card6-container) [[ $# -ge 2 ]] || dsv41_refuse "--card6-container requires a value"; CARD6_CONTAINER="$2"; shift 2 ;;
            --card6-container=*) CARD6_CONTAINER="${1#--card6-container=}"; shift ;;
            -h|--help) usage; exit 0 ;;
            *) dsv41_refuse "unknown option: $1" ;;
        esac
    done
}

apply_promotion() {
    local ts="$1" dst_runner="$2" dst_lib="$3" dst_server="$4" dst_tpc="$5" elf_count="$6"
    local c6_before="$7" c6_after src_elf base_elf
    save_rollback "$ts" "$dst_runner" "$dst_lib" "$dst_server" "$dst_tpc"
    atomic_copy_file "$SRC_RUNNER" "$dst_runner" 0755
    atomic_copy_file "$SRC_LIB" "$dst_lib" 0755
    atomic_copy_file "$SRC_SERVER" "$dst_server" 0755
    mkdir -p "$dst_tpc"
    while IFS= read -r src_elf; do
        base_elf="$(basename "$src_elf")"
        atomic_copy_file "$src_elf" "${dst_tpc}/${base_elf}" 0644
    done < <(find "$SRC_TPC_DIR" -maxdepth 1 -type f -name '*.o' | sort)
    c6_after="$(card6_started_at)"
    verify_card6_snapshot "$c6_before" "$c6_after" || \
        dsv41_refuse "Card-6 guard check failed (${c6_before} -> ${c6_after})."
    printf 'APPLIED: atomic promotion complete (%s .o files). Card-6=%s.\n' "$elf_count" "$c6_after"
}

main() {
    check_env_and_args_no_card6 "$@"
    parse_args "$@"
    [[ -z "$REPO_OVERRIDE" ]] || export REPO="$REPO_OVERRIDE"
    if [[ -n "$LAYOUT_CHECK" ]]; then
        dsv41_load_layout "$LAYOUT_CHECK"
        dsv41_check_layout_modules
    else
        # shellcheck source=/dev/null
        source "${SCRIPT_DIR}/common.conf"
    fi
    if [[ -n "$BUILD_DIR" ]]; then
        SRC_RUNNER="${SRC_RUNNER:-${BUILD_DIR}/banz_dsv41_runner}"
        SRC_LIB="${SRC_LIB:-${BUILD_DIR}/libbanz_f1.so}"
        SRC_SERVER="${SRC_SERVER:-${BUILD_DIR}/banz-f1-server-dsv41}"
        SRC_TPC_DIR="${SRC_TPC_DIR:-${BUILD_DIR}/tpc_elfs}"
    fi
    local dst_runner="$RUNNER_BIN" dst_lib="${RUNNER_LIB_DIR}/libbanz_f1.so"
    local dst_server="$SERVER_BIN" dst_tpc="$TPC_DIR"
    check_isolated_targets
    check_card6_containers "$dst_runner" "$dst_lib" "$dst_server" "$dst_tpc"
    local c6_before ts elf_count
    c6_before="$(card6_started_at)"
    if [[ "$MODE" == "dry-run" && -z "$SRC_RUNNER" && -z "$SRC_LIB" && -z "$SRC_SERVER" && -z "$SRC_TPC_DIR" ]]; then
        printf 'MODE=%s\nREPO=%s\nCARD6_BEFORE=%s\n' "$MODE" "$REPO" "$c6_before"
        printf 'DRY-RUN: preflight only (no staged sources passed). No files modified.\n'
        return 0
    fi
    [[ -n "$SRC_RUNNER" && -n "$SRC_LIB" && -n "$SRC_SERVER" && -n "$SRC_TPC_DIR" ]] || \
        dsv41_refuse "all four sources are required: --runner, --lib, --server, --tpc-dir (or --build-dir)."
    check_elf_file "banz_dsv41_runner" "$SRC_RUNNER"
    check_elf_file "libbanz_f1.so" "$SRC_LIB"
    check_elf_file "banz-f1-server-dsv41" "$SRC_SERVER"
    check_tpc_dir "$SRC_TPC_DIR"
    ts="$(date -u +%Y%m%dT%H%M%SZ)"
    elf_count="$(find "$SRC_TPC_DIR" -maxdepth 1 -type f -name '*.o' | wc -l | tr -d ' ')"
    printf 'MODE=%s\nREPO=%s\nCARD6_BEFORE=%s\n' "$MODE" "$REPO" "$c6_before"
    printf 'RUNNER: %s -> %s (sha256=%s)\n' "$SRC_RUNNER" "$dst_runner" "$(sha256sum "$SRC_RUNNER" | awk '{print $1}')"
    printf 'LIB:    %s -> %s (sha256=%s)\n' "$SRC_LIB" "$dst_lib" "$(sha256sum "$SRC_LIB" | awk '{print $1}')"
    printf 'SERVER: %s -> %s (sha256=%s)\n' "$SRC_SERVER" "$dst_server" "$(sha256sum "$SRC_SERVER" | awk '{print $1}')"
    printf 'TPC:    %s -> %s (%s .o files)\n' "$SRC_TPC_DIR" "$dst_tpc" "$elf_count"
    if [[ "$MODE" == "dry-run" ]]; then
        printf 'DRY-RUN: would archive previous dsv41 artifacts under %s/dsv41_rollback_%s/\n' "$ROLLBACK_ROOT" "$ts"
        printf 'DRY-RUN: no files modified. Pass --apply to execute.\n'
        return 0
    fi
    apply_promotion "$ts" "$dst_runner" "$dst_lib" "$dst_server" "$dst_tpc" "$elf_count" "$c6_before"
}

main "$@"
