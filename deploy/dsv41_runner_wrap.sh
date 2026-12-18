#!/usr/bin/env bash
# Runner wrapper for DeepSeek V4.1 Flash 1214, started by banz-f1-server (--runner-bin).
# The layout comes from DSV41_LAYOUT (tp4, dual_tp4, tp8) and DSV41_COPY (a or b), set on the
# container by deploy_dsv41.sh. Module 6 is refused here too, whatever the environment says.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/dsv41/dsv41_lib.sh"

_SCAL_CFG_EXPLICIT="${BANZ_DSV41_SCAL_CFG+1}"
_REPO_EXPLICIT="${REPO+1}"
dsv41_load_layout "${DSV41_LAYOUT:?DSV41_LAYOUT must name a layout (tp4, dual_tp4, tp8)}"
_SCAL_CFG_DEFAULT="$BANZ_DSV41_SCAL_CFG"
COPY="${DSV41_COPY:-a}"
MODULES="$(dsv41_copy_var "$COPY" MODULES)"
[[ -n "$MODULES" ]] || dsv41_refuse "layout $LAYOUT has no copy '$COPY' (copies: $COPIES)"
# The whole layout is checked, so copy a of a layout that includes module 6 refuses too.
dsv41_check_layout_modules
[[ -x "$RUNNER_BIN" ]] || dsv41_refuse "DeepSeek runner $RUNNER_BIN is not built yet (the lead builder owns it)"

# Optional auto-tuner output; sourced before pinning module env vars so it cannot add module 6.
if [[ "${BANZ_DSV41_USE_BEST_CFG:-0}" == "1" ]]; then
    BEST_CFG="${BANZ_DSV41_BEST_CFG:-$REPO/deploy/dsv41/best_config.env}"
    if [[ -r "$BEST_CFG" ]]; then
        # shellcheck source=/dev/null
        source "$BEST_CFG"
    fi
fi

export LD_LIBRARY_PATH="$RUNNER_LIB_DIR:/usr/lib/habanalabs:${LD_LIBRARY_PATH:-}"
export BANZ_ALLOWED_MODULES="$MODULES"
export HABANA_VISIBLE_MODULES="$MODULES"
export SCAL_DISABLE_HOST_WAIT_LOG=1
export BANZ_DSV41_VISION
export BANZ_DSV41_LONG_SLOT

# BANZ_DSV41_SCAL_CFG=off keeps the built-in pool.
SCAL_CFG="${BANZ_DSV41_SCAL_CFG:-$REPO/deploy/dsv41/scal-ep4-direct.json}"
if [[ "$SCAL_CFG" != "$_SCAL_CFG_DEFAULT" ]]; then
    _SCAL_CFG_EXPLICIT=1
fi
if [[ "$SCAL_CFG" != "off" ]]; then
    if [[ ! -r "$SCAL_CFG" && -z "$_SCAL_CFG_EXPLICIT" && -z "$_REPO_EXPLICIT" && -r "$DSV41_HERE/scal-ep4-direct.json" ]]; then
        SCAL_CFG="$DSV41_HERE/scal-ep4-direct.json"
    fi
    if [[ "${DSV41_WRAP_DRY_RUN:-0}" != "1" ]]; then
        [[ -r "$SCAL_CFG" ]] || { echo "[dsv41-wrap] SCAL config ${SCAL_CFG} not readable; set BANZ_DSV41_SCAL_CFG=off to run the built-in pool" >&2; exit 2; }
    fi
    export SCAL_CFG_OVERRIDE_PATH="$SCAL_CFG"
fi

ARGS=(--tp "$TP" --modules "$MODULES" --pack-dir "$PACK" --model-spec "$SPEC"
      --tpc-dir "$TPC_DIR" --kv-tokens "$KV_TOKENS" --max-seqs "$MAX_SEQS")
if [[ "$BANZ_DSV41_VISION" == "1" ]]; then
    ARGS+=(--vision-dir "$PACK/vision")
fi

# Pins the engram table in RAM (stage the RAM copy first in shm mode). The holder runs as long as the runner (it
# exits with it), sends its progress to stderr (the server log, which also keeps the startup watchdog fed) and one
# "resident" line to the pipe read here.
engram_make_resident() {
    local dir="$1" line fd floor=()
    if [[ "$BANZ_DSV41_ENGRAM_MODE" == "shm" ]]; then
        python3 -I "$ENGRAM_TOOL" stage "$ENGRAM_DIR" "$dir" --threads "$ENGRAM_THREADS" \
            --floor-gib "$ENGRAM_FLOOR_GIB" >&2 || dsv41_refuse "engram stage into $dir failed (reason above)"
    else
        floor=(--floor-gib "$ENGRAM_FLOOR_GIB")
    fi
    exec {fd}< <(exec python3 -I "$ENGRAM_TOOL" hold "$dir/engram_host_table.bin" --threads "$ENGRAM_THREADS" "${floor[@]}")
    read -r -t "$ENGRAM_TIMEOUT" -u "$fd" line || line=""
    exec {fd}<&-
    [[ "$line" == resident* ]] ||
        dsv41_refuse "the engram table in $dir did not become resident within $ENGRAM_TIMEOUT s (reason above)"
    printf 'engram %s mode: %s\n' "$BANZ_DSV41_ENGRAM_MODE" "$line" >&2
}

dsv41_check_engram_mode
if [[ "$BANZ_DSV41_ENGRAM_MODE" != "off" ]]; then
    ENGRAM_TABLE_DIR="$(dsv41_engram_table_dir)"
    ARGS+=(--engram-tables "$ENGRAM_TABLE_DIR/engram_hash_tables.bin"
           --engram-table "$ENGRAM_TABLE_DIR/engram_host_table.bin")
    if [[ "${DSV41_WRAP_DRY_RUN:-0}" == "1" ]]; then
        printf 'DRY RUN engram: mode %s, holder pins %s\n' "$BANZ_DSV41_ENGRAM_MODE" "$ENGRAM_TABLE_DIR" >&2
    else
        engram_make_resident "$ENGRAM_TABLE_DIR"
    fi
fi
# shellcheck disable=SC2206
EXTRA=($RUNNER_EXTRA_ARGS)
if [[ "${DSV41_WRAP_DRY_RUN:-0}" == "1" ]]; then
    printf 'DRY RUN runner: %s' "$RUNNER_BIN"
    printf ' %q' "${ARGS[@]}" "${EXTRA[@]}" "$@"
    printf '\n'
    exit 0
fi
exec "$RUNNER_BIN" "${ARGS[@]}" "${EXTRA[@]}" "$@"
