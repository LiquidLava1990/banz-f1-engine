#!/usr/bin/env bash
# Shared checks for the DeepSeek V4.1 1214 deploy and runner wrapper. Source it; functions only.

DSV41_HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

dsv41_refuse() {
    printf 'REFUSED: %s\n' "$*" >&2
    exit 2
}

# Loads common.conf then layouts/<name>.conf into the caller's shell.
dsv41_load_layout() {
    local name="$1"
    local conf="$DSV41_HERE/layouts/$name.conf"
    [[ "$name" =~ ^[a-z0-9_]+$ && -f "$conf" ]] ||
        dsv41_refuse "unknown layout '$name' (have: $(cd "$DSV41_HERE/layouts" && ls ./*.conf | sed 's|./||; s|\.conf||' | tr '\n' ' '))"
    # shellcheck source=/dev/null
    source "$DSV41_HERE/common.conf"
    # shellcheck source=/dev/null
    source "$conf"
}

# Module 6 is refused without exception: no flag, variable or layout can lift it.
dsv41_check_modules() {
    local modules="$1" tp="$2" m count=0 seen=","
    local IFS=','
    for m in $modules; do
        [[ "$m" =~ ^[0-7]$ ]] || dsv41_refuse "module '$m' in '$modules' is not one of 0 to 7"
        if [[ "$m" == "6" ]]; then
            dsv41_refuse "layout uses module 6 ($modules). Card 6 is not ours: the owner must free card 6 first. There is no override."
        fi
        [[ "$seen" != *",$m,"* ]] || dsv41_refuse "module $m appears twice in '$modules'"
        seen="$seen$m,"
        count=$((count + 1))
    done
    [[ "$count" -eq "$tp" ]] || dsv41_refuse "modules '$modules' give $count cards but the layout is TP$tp"
}

dsv41_copy_var() {
    local copy="$1" key="$2" var="${1}_${2}"
    printf '%s' "${!var-}"
}

# Every copy of the loaded layout passes the module rules.
dsv41_check_layout_modules() {
    local copy
    for copy in $COPIES; do
        dsv41_check_modules "$(dsv41_copy_var "$copy" MODULES)" "$TP"
    done
}

# The engram residency mode is one of lock, shm or off (common.conf explains each).
dsv41_check_engram_mode() {
    case "$BANZ_DSV41_ENGRAM_MODE" in
        lock | shm | off) ;;
        *) dsv41_refuse "BANZ_DSV41_ENGRAM_MODE '$BANZ_DSV41_ENGRAM_MODE' is not lock, shm or off" ;;
    esac
}

# Where the runner reads the engram table: the pack's engram folder (lock), or the RAM copy (shm).
dsv41_engram_table_dir() {
    if [[ "$BANZ_DSV41_ENGRAM_MODE" == "shm" ]]; then
        printf '%s' "$ENGRAM_SHM_DIR"
    else
        printf '%s' "$ENGRAM_DIR"
    fi
}
