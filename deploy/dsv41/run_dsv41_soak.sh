#!/usr/bin/env bash
# Wrapper for running the DeepSeek-V4.1-Flash-1214 real-load soak harness.
# Enforces BANZ_ALLOWED_MODULES=0,1,2,3 (refusing module 6 without exception),
# records Card 6 container StartedAt and hl-smi ECC counts before and after,
# runs bench_dsv41_real_load.py, and runs the P14 effort-name check if present.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
BENCH_SCRIPT="${BENCH_SCRIPT:-${REPO_ROOT}/tools/bench_dsv41_real_load.py}"
EFFORT_SCRIPT="${EFFORT_SCRIPT:-/mnt/data2/Deletable Test/p14_dsv41_effort_names/check_effort_names.sh}"
CARD6_CONTAINER="${CARD6_CONTAINER:-}"
REQUIRE_HOST_GUARDS="${REQUIRE_HOST_GUARDS:-1}"
SKIP_EFFORT_CHECK="${SKIP_EFFORT_CHECK:-0}"

refuse() {
    printf 'REFUSED: %s\n' "$*" >&2
    exit 2
}

enforce_allowed_modules() {
    local mods="${BANZ_ALLOWED_MODULES:-0,1,2,3}"
    local vis="${HABANA_VISIBLE_MODULES:-}"
    if [[ ",${mods}," == *",6,"* ]]; then
        refuse "module 6 is forbidden in BANZ_ALLOWED_MODULES (${mods})"
    fi
    if [[ -n "${vis}" && ",${vis}," == *",6,"* ]]; then
        refuse "module 6 is forbidden in HABANA_VISIBLE_MODULES (${vis})"
    fi
    if [[ "${mods}" != "0,1,2,3" ]]; then
        refuse "BANZ_ALLOWED_MODULES must be 0,1,2,3 (got ${mods})"
    fi
    export BANZ_ALLOWED_MODULES="${mods}"
}

is_trading_card6_name() {
    [[ "$1" == ai-trading-*-hpu ]]
}

record_matches_card6() {
    local name="$1" devs="$2" envs="$3"
    if is_trading_card6_name "$name"; then
        return 0
    fi
    if tr $'\x1f' '\n' <<<"$devs" | grep -qxE '/dev/accel/accel1|/dev/infiniband/uverbs4'; then
        return 0
    fi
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

capture_card6_started_at() {
    local out raw_ids line name started devs envs
    local -a ids=() entries=()
    command -v docker >/dev/null 2>&1 || { printf 'MISSING_DOCKER'; return 0; }
    if [[ -n "${CARD6_CONTAINER}" ]]; then
        if out="$(docker inspect --format '{{.State.StartedAt}}' "${CARD6_CONTAINER}" 2>/dev/null)" && [[ -n "${out}" ]]; then
            printf '%s=%s' "${CARD6_CONTAINER}" "${out}"
        else
            printf 'MISSING_CONTAINER'
        fi
        return 0
    fi
    raw_ids="$(docker ps -q --no-trunc 2>/dev/null)" || { printf 'MISSING_DOCKER'; return 0; }
    [[ -n "$raw_ids" ]] || { printf 'NONE'; return 0; }
    mapfile -t ids <<<"$raw_ids"
    local raw_insp fmt='{{.Name}}{{"\x1e"}}{{.State.StartedAt}}{{"\x1e"}}{{range .HostConfig.Devices}}{{.PathOnHost}}{{"\x1f"}}{{.PathInContainer}}{{"\x1f"}}{{end}}{{"\x1e"}}{{range .Config.Env}}{{.}}{{"\x1f"}}{{end}}'
    raw_insp="$(docker inspect --format "$fmt" "${ids[@]}" 2>/dev/null)" || { printf 'MISSING_DOCKER'; return 0; }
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
    if [[ "$before" == MISSING_* || "$after" == MISSING_* ]]; then
        [[ "$before" == "$after" ]] && return 0
        printf 'FAIL: Card 6 guard state changed: %s -> %s\n' "$before" "$after" >&2
        return 1
    fi
    parse_kv_csv "$before" bmap
    parse_kv_csv "$after" amap
    for k in $(printf '%s\n' "${!bmap[@]}" | LC_ALL=C sort); do
        [[ -n "$k" ]] || continue
        if [[ -z "${CARD6_CONTAINER}" ]] && ! is_trading_card6_name "$k"; then
            printf 'FAIL: non-trading container holds Card 6 (accel1/uverbs4/module 6): %s\n' "$k" >&2
            rc=1
        fi
        if [[ -n "${amap[$k]+x}" ]]; then
            if [[ "${bmap[$k]}" != "${amap[$k]}" ]]; then
                printf 'FAIL: Card 6 container (%s) StartedAt changed: %s -> %s\n' "$k" "${bmap[$k]}" "${amap[$k]}" >&2
                rc=1
            fi
        elif [[ -n "${CARD6_CONTAINER}" ]]; then
            printf 'FAIL: Card 6 container (%s) disappeared during run\n' "$k" >&2
            rc=1
        else
            removed+=("$k")
        fi
    done
    for k in $(printf '%s\n' "${!amap[@]}" | LC_ALL=C sort); do
        [[ -n "$k" && -z "${bmap[$k]+x}" ]] || continue
        if [[ -z "${CARD6_CONTAINER}" ]] && is_trading_card6_name "$k"; then
            added_trading+=("$k")
        else
            printf 'FAIL: non-trading container grabbed Card 6: %s\n' "$k" >&2
            rc=1
        fi
    done
    if [[ "${#removed[@]}" -gt 0 || "${#added_trading[@]}" -gt 0 ]]; then
        printf '[WARN] Card 6 container rotated: removed=%s added=%s\n' \
            "${removed[*]:-none}" "${added_trading[*]:-none}" >&2
    fi
    return "$rc"
}

verify_card6_no_non_trading() {
    local snap="$1" k rc=0
    local -A cmap=()
    [[ -z "${CARD6_CONTAINER}" && "$snap" != MISSING_* && "$snap" != "NONE" && -n "$snap" ]] || return 0
    parse_kv_csv "$snap" cmap
    for k in $(printf '%s\n' "${!cmap[@]}" | LC_ALL=C sort); do
        [[ -n "$k" ]] || continue
        if ! is_trading_card6_name "$k"; then
            printf 'FAIL: non-trading container holds Card 6 (accel1/uverbs4/module 6): %s\n' "$k" >&2
            rc=1
        fi
    done
    return "$rc"
}

verify_ecc_zero() {
    local label="$1" raw="$2" mod val rc=0
    [[ "$raw" != "MISSING_HL_SMI" && "$raw" != "HL_SMI_ERROR" && -n "$raw" ]] || return 0
    while IFS=',' read -r mod val _; do
        [[ -n "$mod" ]] || continue
        if [[ "$val" =~ ^[0-9]+$ && "$val" -gt 0 ]]; then
            printf 'FAIL: non-zero uncorrected ECC (%s) on module %s: %s\n' "$label" "$mod" "$val" >&2
            rc=1
        fi
    done <<<"$raw"
    return "$rc"
}

capture_ecc_counts() {
    local out
    if ! command -v hl-smi >/dev/null 2>&1; then
        printf 'MISSING_HL_SMI'
        return 0
    fi
    if out="$(env -u HABANA_VISIBLE_MODULES hl-smi \
        --query-aip=module_id,ecc.errors.uncorrected.volatile.total \
        --format=csv,noheader,nounits 2>/dev/null | tr -d ' ' | sort -t, -k1,1n)"; then
        printf '%s' "${out}"
    else
        printf 'HL_SMI_ERROR'
    fi
}

extract_port() {
    local url="http://127.0.0.1:18275"
    local prev=""
    local arg
    for arg in "$@"; do
        if [[ "${prev}" == "--base-url" ]]; then
            url="${arg}"
            break
        fi
        if [[ "${arg}" == --base-url=* ]]; then
            url="${arg#--base-url=}"
            break
        fi
        prev="${arg}"
    done
    local no_scheme="${url#*://}"
    local hostport="${no_scheme%%/*}"
    if [[ "${hostport}" == *:* ]]; then
        printf '%s' "${hostport##*:}"
    elif [[ "${url}" == https://* ]]; then
        printf '443'
    else
        printf '80'
    fi
}

normalize_args() {
    local has_mode=0 has_url=0 prev="" arg
    BENCH_ARGS=("$@")
    for arg in "${BENCH_ARGS[@]}"; do
        if [[ "${prev}" == "--card6-container" ]]; then
            CARD6_CONTAINER="${arg}"
            prev=""
            continue
        fi
        case "${arg}" in
            --mode | --mode=*) has_mode=1 ;;
            --base-url | --base-url=*) has_url=1 ;;
            --card6-container) prev="--card6-container" ;;
            --card6-container=*) CARD6_CONTAINER="${arg#--card6-container=}" ;;
        esac
    done
    [[ "${has_mode}" -eq 1 ]] || BENCH_ARGS=(--mode b23-soak "${BENCH_ARGS[@]}")
    [[ "${has_url}" -eq 1 ]] || BENCH_ARGS=(--base-url "http://127.0.0.1:18275" "${BENCH_ARGS[@]}")
}

check_post_guards() {
    local c6_before="$1" ecc_before="$2" c6_after ecc_after rc=0
    c6_after="$(capture_card6_started_at)"
    ecc_after="$(capture_ecc_counts)"
    printf '[soak-wrap] post card6_started=%s\n' "${c6_after}"
    verify_card6_snapshot "${c6_before}" "${c6_after}" || rc=1
    verify_ecc_zero "pre" "${ecc_before}" || rc=1
    verify_ecc_zero "post" "${ecc_after}" || rc=1
    if [[ "${ecc_before}" != "${ecc_after}" ]]; then
        printf 'FAIL: hl-smi ECC counts changed!\nBEFORE:\n%s\nAFTER:\n%s\n' \
            "${ecc_before}" "${ecc_after}" >&2
        rc=1
    fi
    return "${rc}"
}

main() {
    enforce_allowed_modules
    [[ -f "${BENCH_SCRIPT}" ]] || refuse "missing harness script: ${BENCH_SCRIPT}"
    normalize_args "$@"

    local c6_before ecc_before
    c6_before="$(capture_card6_started_at)"
    ecc_before="$(capture_ecc_counts)"
    printf '[soak-wrap] pre  BANZ_ALLOWED_MODULES=%s card6_started=%s\n' "${BANZ_ALLOWED_MODULES}" "${c6_before}"

    if [[ "${REQUIRE_HOST_GUARDS}" == "1" ]]; then
        [[ "${c6_before}" != MISSING_* ]] || refuse "Card 6 guard unavailable: ${c6_before}"
        verify_card6_no_non_trading "${c6_before}" ||
            refuse "non-trading container holds Card 6 (accel1/uverbs4/module 6)"
        [[ "${ecc_before}" != "MISSING_HL_SMI" && "${ecc_before}" != "HL_SMI_ERROR" ]] ||
            refuse "hl-smi ECC guard unavailable: ${ecc_before}"
        verify_ecc_zero "pre" "${ecc_before}" ||
            refuse "pre-run uncorrected ECC is non-zero (require absolute 0/8)"
    fi

    local bench_rc=0 effort_rc=0 guard_rc=0
    set +e
    python3 -B "${BENCH_SCRIPT}" "${BENCH_ARGS[@]}"
    bench_rc=$?
    set -e

    if [[ "${SKIP_EFFORT_CHECK}" != "1" && -f "${EFFORT_SCRIPT}" ]]; then
        local port
        port="$(extract_port "${BENCH_ARGS[@]}")"
        printf '[soak-wrap] running effort-name check on port %s\n' "${port}"
        set +e
        bash "${EFFORT_SCRIPT}" "${port}"
        effort_rc=$?
        set -e
    fi

    check_post_guards "${c6_before}" "${ecc_before}" || guard_rc=1

    if [[ "${bench_rc}" -ne 0 || "${effort_rc}" -ne 0 || "${guard_rc}" -ne 0 ]]; then
        printf '[soak-wrap] FAIL bench_rc=%s effort_rc=%s guard_rc=%s\n' \
            "${bench_rc}" "${effort_rc}" "${guard_rc}" >&2
        exit 1
    fi
    printf '[soak-wrap] PASS\n'
}

main "$@"
