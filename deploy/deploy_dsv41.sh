#!/usr/bin/env bash
# Deploy DeepSeek V4.1 Flash 1214: deploy_dsv41.sh LAYOUT [--go]
#   LAYOUT  tp4 (modules 0 to 3, port 18275), dual_tp4 (0 to 3 and 4 to 7 behind a router on 18275),
#           tp8 (all 8 modules). Settings: dsv41/common.conf and dsv41/layouts/LAYOUT.conf.
#   Without --go it checks every prerequisite and prints the exact docker commands (dry run).
#   With --go it runs them. Any failed check refuses with the reason; module 6 always refuses.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/dsv41/dsv41_lib.sh"
HOOK_MARK="DeepSeek V4.1 1214 chat template render failed"

container_name() { printf 'banz-f1-dsv41-%s-%s' "$LAYOUT" "$1"; }

check_files() {
    [[ -x "$RUNNER_BIN" ]] || dsv41_refuse "the lead's DeepSeek runner $RUNNER_BIN does not exist yet; build it first"
    [[ -f "$RUNNER_LIB_DIR/libbanz_f1.so" ]] || dsv41_refuse "the runner's library $RUNNER_LIB_DIR/libbanz_f1.so is missing"
    [[ -d "$TPC_DIR" ]] || dsv41_refuse "the 1214 TPC ELF folder $TPC_DIR is missing"
    [[ -x "$SERVER_BIN" ]] || dsv41_refuse "server binary $SERVER_BIN is missing"
    grep -qF "$HOOK_MARK" "$SERVER_BIN" ||
        dsv41_refuse "server binary $SERVER_BIN lacks the P3 1214 serve patch; land P3_DSV41_SERVE.patch and rebuild"
    [[ -x "$RUNNER_WRAP" ]] || dsv41_refuse "runner wrapper $RUNNER_WRAP is missing or not executable"
    [[ -f "$SPEC" ]] || dsv41_refuse "model spec $SPEC is missing"
    [[ -f "$TOKENIZER" ]] || dsv41_refuse "tokenizer $TOKENIZER is missing"
    if [[ -n "$ROUTER_PORT" ]]; then
        [[ -f "$ROUTER_PY" ]] || dsv41_refuse "router $ROUTER_PY is missing"
    fi
}

check_pack() {
    local r world
    [[ -f "$PACK/manifest.json" ]] || dsv41_refuse "pack $PACK has no manifest.json (TP$TP pack not built?)"
    world="$(grep -o '"world_size": *[0-9]*' "$PACK/manifest.json" | head -1 | grep -o '[0-9]*$')"
    [[ "$world" == "$TP" ]] || dsv41_refuse "pack $PACK is world_size ${world:-unknown}, layout $LAYOUT needs TP$TP"
    for ((r = 0; r < TP; r++)); do
        [[ -f "$PACK/rank$r.bnzw" ]] || dsv41_refuse "pack $PACK lacks rank$r.bnzw"
    done
    if [[ "$BANZ_DSV41_VISION" == "1" ]]; then
        [[ -f "$PACK/vision/weights.bf16" ]] || dsv41_refuse "BANZ_DSV41_VISION=1 but $PACK/vision/weights.bf16 is missing"
    fi
}

port_busy() { ss -ltnH "( sport = :$1 )" 2>/dev/null | grep -q .; }

# The engram table and its hash tables are in place, and pinning the table keeps the host above the memory floor.
# A verified shm copy (its stamp present) already holds its RAM, so the floor was checked when it was made; the
# container's stage checks it again for real. Never stage from this shell: an ssh session caps at 160 GiB.
check_engram() {
    local table="$ENGRAM_DIR/engram_host_table.bin" size avail_kb
    dsv41_check_engram_mode
    [[ "$BANZ_DSV41_ENGRAM_MODE" == "off" ]] && return 0
    [[ -f "$table" && -f "$ENGRAM_DIR/engram_hash_tables.bin" ]] ||
        dsv41_refuse "engram host table or hash tables missing in $ENGRAM_DIR (copy engram_hash_tables.bin next to the table, P10 INTERFACE.md)"
    [[ "$BANZ_DSV41_ENGRAM_MODE" == "shm" && -f "$ENGRAM_SHM_DIR/engram_stage.json" ]] && return 0
    size="$(stat -Lc %s "$table")"
    avail_kb="$(awk '/^MemAvailable:/ {print $2}' "${MEMINFO:-/proc/meminfo}")"
    (( avail_kb * 1024 - size >= ENGRAM_FLOOR_GIB * 1073741824 )) ||
        dsv41_refuse "pinning the engram table ($((size >> 30)) GiB) would leave $(((avail_kb * 1024 - size) >> 30)) GiB of MemAvailable, under the floor of $ENGRAM_FLOOR_GIB GiB; free host memory first"
}

# Container flags for the engram residency: unlimited memlock for the holder, the mode and dirs for the wrapper, and
# the RAM copy's folder in shm mode. No --memory limit is ever set: the container's cgroup holds the 189 GiB.
engram_flags() {
    CMD+=(--ulimit memlock=-1:-1 -e "BANZ_DSV41_ENGRAM_MODE=$BANZ_DSV41_ENGRAM_MODE" -e "ENGRAM_DIR=$ENGRAM_DIR"
          -e "ENGRAM_SHM_DIR=$ENGRAM_SHM_DIR" -e "ENGRAM_FLOOR_GIB=$ENGRAM_FLOOR_GIB")
    [[ "$BANZ_DSV41_ENGRAM_MODE" == "off" ]] && return 0
    CMD+=(-v "$ENGRAM_DIR:$ENGRAM_DIR:ro")
    [[ "$BANZ_DSV41_ENGRAM_MODE" == "shm" ]] && CMD+=(-v "$ENGRAM_SHM_DIR:$ENGRAM_SHM_DIR")
    return 0
}

# Modules held by running containers, one per line.
held_modules() {
    local name
    for name in $(docker ps --format '{{.Names}}'); do
        docker inspect "$name" --format '{{range .Config.Env}}{{println .}}{{end}}' |
            sed -n 's/^HABANA_VISIBLE_MODULES=//p' | tr ',' '\n'
    done
}

check_host() {
    local copy port m held
    held="$(held_modules | sort -u | tr '\n' ' ')"
    for copy in $COPIES; do
        port="$(dsv41_copy_var "$copy" PORT)"
        port_busy "$port" && dsv41_refuse "port $port (copy $copy) is already in use"
        docker ps -a --format '{{.Names}}' | grep -qx "$(container_name "$copy")" &&
            dsv41_refuse "container $(container_name "$copy") already exists; remove it or pick another layout"
        for m in ${held}; do
            [[ ",$(dsv41_copy_var "$copy" MODULES)," == *",$m,"* ]] &&
                dsv41_refuse "module $m (copy $copy) is held by a running container"
        done
    done
    if [[ -n "$ROUTER_PORT" ]]; then
        port_busy "$ROUTER_PORT" && dsv41_refuse "router port $ROUTER_PORT is already in use"
    fi
    docker image inspect "$IMAGE" >/dev/null 2>&1 || dsv41_refuse "docker image $IMAGE is not present"
}

# --device flags for MODULES: module ids are not accel indexes (module 0 is accel4 on this host),
# so resolve module_id from sysfs. InfiniBand uverbs nodes are mapped ONLY when BANZ_DSV41_ROCE_FP32=1
# for allowed TP4 modules 0 to 3 (0->uverbs1, 1->uverbs0, 2->uverbs2, 3->uverbs3 on this host),
# while explicitly refusing module 6, accel1, and uverbs4.
device_flags() {
    local modules="$1" sys="${SYS_ACCEL:-/sys/class/accel}" ib_dir="${DEV_INFINIBAND:-/dev/infiniband}"
    local d n mod verbs vname vnode cards=0
    DEV=()
    for d in "$sys"/accel[0-9]*; do
        [[ -f "$d/device/module_id" ]] || continue
        mod="$(cat "$d/device/module_id")"
        [[ ",$modules," == *",$mod,"* ]] || continue
        n="${d##*accel}"
        if [[ "$mod" == "6" || "$n" == "1" ]]; then
            dsv41_refuse "refusing card 6 (module $mod, accel$n)"
        fi
        cards=$((cards + 1))
        DEV+=(--device "/dev/accel/accel$n" --device "/dev/accel/accel_controlD$n")
        if [[ "${BANZ_DSV41_ROCE_FP32:-0}" == "1" ]]; then
            case "$mod" in
                0|1|2|3) ;;
                *) dsv41_refuse "BANZ_DSV41_ROCE_FP32=1 only permits TP4 modules 0 to 3 (got module $mod)" ;;
            esac
            for verbs in "$d"/device/infiniband_verbs/uverbs*; do
                [[ -e "$verbs" ]] || continue
                vname="${verbs##*/}"
                [[ "$vname" != "uverbs4" ]] || dsv41_refuse "refusing forbidden InfiniBand device uverbs4 (card 6) for module $mod"
                vnode="${ib_dir}/${vname}"
                if [[ -c "$vnode" ]]; then
                    DEV+=(--device "/dev/infiniband/${vname}")
                elif [[ -n "${SYS_ACCEL:-}" && "$SYS_ACCEL" != "/sys/class/accel" && -z "${DEV_INFINIBAND+x}" && "$GO" != "1" ]]; then
                    DEV+=(--device "/dev/infiniband/${vname}")
                fi
            done
        fi
    done
    [[ "$cards" -eq "$TP" ]] || dsv41_refuse "found $cards accel cards for modules $modules in $sys, want $TP"
}

forward_tuning_env() {
    local var
    for var in BANZ_ASYNC_CHAIN BANZ_DSV41_KERNEL_MODE BANZ_DSV41_BATCH_STEP \
               BANZ_DSV41_CHAIN BANZ_LEVER_CHAINED_STEP_ECB BANZ_CHAIN_CACHE_CAP \
               BANZ_DSV41_USE_BEST_CFG BANZ_DSV41_TILE_MIB BANZ_TILE_OVERLAP \
               BANZ_DSV41_PREFILL_DENSE_MOE BANZ_DSV41_PREFILL_DENSE_MIN_ROWS BANZ_DSV41_SCAL_CFG BANZ_DSV41_CHAIN_SLAB_MIB BANZ_DSV41_NEXTN \
               BANZ_DSV41_ROCE_FP32 BANZ_DSV41_ROCE_BF16 BANZ_DSV41_ACTIVE_IDX_SLOTS BANZ_DSV41_SKIP_SLOT_ZERO BANZ_DSV41_MERGE_ROUTED_RUNS BANZ_DSV41_SHARED_ENGRAM BANZ_DSV41_COMPACT_MOE_MME BANZ_DSV41_COMPACT_MOE_M BANZ_DSV41_MAX_BATCH_BUCKET BANZ_DSV41_BUCKETS \
               BANZ_CHAIN_DELTA_COMPACTION BANZ_DSV41_SPLIT_MOE_ROWS \
               BANZ_UNIFIED_KV_POOL BANZ_DSV41_KV_POOL_TOKENS BANZ_DSV41_KV_QUANT BANZ_DSV41_KV_QUANT_ORACLE \
               BANZ_DSV41_HOST_KV_GIB \
               BANZ_CHAIN_SINGLE_OP BANZ_CHAIN_TURBO BANZ_CHAIN_MME_B2B \
               BANZ_DSV41_CACHE_DENSE_BF16 BANZ_DSV41_PREFILL_CHUNK \
               BANZ_DSV41_ROCE_MIN_BYTES BANZ_DSV41_MTP_MAX_SLOTS KV_TOKENS MAX_SEQS RUNNER_EXTRA_ARGS ENGRAM_FLOOR_GIB; do
        if [[ -n "${!var:-}" ]]; then
            CMD+=(-e "${var}=${!var}")
        fi
    done
}

server_cmd() {
    local copy="$1" port modules numa cpus
    port="$(dsv41_copy_var "$copy" PORT)"
    modules="$(dsv41_copy_var "$copy" MODULES)"
    numa="$(dsv41_copy_var "$copy" NUMA)"
    cpus="$(dsv41_copy_var "$copy" CPUS)"
    device_flags "$modules"
    # Keep --network host: RDMA netns visibility requires it so hlibv_get_device_list
    # finds uverbs0-3 when BANZ_DSV41_ROCE_FP32=1 (--network none hides them).
    CMD=(docker run -d --name "$(container_name "$copy")" --restart no --network host --ipc host --cap-add=SYS_NICE --cap-add=IPC_LOCK "${DEV[@]}"
         -e "HABANA_VISIBLE_MODULES=$modules" -e "BANZ_ALLOWED_MODULES=$modules" -e "LD_LIBRARY_PATH=$RUNNER_LIB_DIR:/usr/lib/habanalabs"
         -e "DSV41_LAYOUT=$LAYOUT" -e "DSV41_COPY=$copy" -e "BANZ_DSV41_VISION=$BANZ_DSV41_VISION" -e "BANZ_DSV41_USE_BEST_CFG=${BANZ_DSV41_USE_BEST_CFG:-1}"
         -e "BANZ_DSV41_LONG_SLOT=$BANZ_DSV41_LONG_SLOT"
         -v /mnt/fastmodels:/mnt/fastmodels:ro -v /mnt/data1/banz-packs:/mnt/data1/banz-packs:ro
         -v "$MODEL_DIR:$MODEL_DIR:ro" -v "$LOG_DIR:/var/log/banz-f1")
    engram_flags
    forward_tuning_env
    [[ -z "$numa" ]] || CMD+=(--cpuset-mems "$numa")
    [[ -z "$cpus" ]] || CMD+=(--cpuset-cpus "$cpus")
    # The runner's own host tier replaces the server's block cache, which holds no DeepSeek KV.
    local server_kv_gib="${HOST_KV_GIB:-64}"
    [[ "${BANZ_DSV41_HOST_KV_GIB:-0}" == "0" ]] || server_kv_gib=0
    CMD+=("$IMAGE" "$SERVER_BIN" --serve --live --backend runner --bind "0.0.0.0:$port"
          --model "$MODEL_NAME" --spec "$SPEC" --tokenizer "$TOKENIZER" --weights "$PACK"
          --tp "$TP" --rank 0 --runner-bin "$RUNNER_WRAP" --runner-startup-timeout-secs 900 --runner-watchdog-timeout-secs 180 --runner-prefill-timeout-secs 900
          --max-context-tokens "$MAX_CONTEXT" --host-kv-gib "$server_kv_gib"
          --prefill-budget-tokens "${PREFILL_BUDGET_TOKENS:-8192}"
          --enable-prefix-prefill-skip --preserve-thinking --reasoning-effort high)
}

router_cmd() {
    local copy backends=""
    for copy in $COPIES; do
        backends="${backends:+$backends,}http://127.0.0.1:$(dsv41_copy_var "$copy" PORT)"
    done
    CMD=(docker run -d --name "banz-f1-dsv41-router" --restart no --network host
         -v /mnt/fastmodels:/mnt/fastmodels:ro "$IMAGE" python3 "$ROUTER_PY"
         --host 0.0.0.0 --port "$ROUTER_PORT" --backends "$backends" --read-timeout 600 --health-interval 2.0)
}

emit() {
    if [[ "$GO" == "1" ]]; then
        "${CMD[@]}"
    else
        printf 'DRY RUN:'
        printf ' %q' "${CMD[@]}"
        printf '\n'
    fi
}

main() {
    [[ $# -ge 1 ]] || dsv41_refuse "usage: deploy_dsv41.sh LAYOUT [--go] (layouts: tp4, dual_tp4, tp8)"
    GO=0
    [[ "${2:-}" == "--go" ]] && GO=1
    dsv41_load_layout "$1"
    dsv41_check_layout_modules
    check_files
    check_pack
    check_engram
    check_host
    if [[ "$GO" == "1" && "$BANZ_DSV41_ENGRAM_MODE" == "shm" ]]; then
        mkdir -p "$ENGRAM_SHM_DIR"
    fi
    local copy
    for copy in $COPIES; do
        server_cmd "$copy"
        emit
    done
    if [[ -n "$ROUTER_PORT" ]]; then
        router_cmd
        emit
    fi
    printf 'READY: layout %s, TP%s, copies %s, client port %s%s\n' "$LAYOUT" "$TP" "$COPIES" \
        "${ROUTER_PORT:-$(dsv41_copy_var a PORT)}" "$([[ "$GO" == "1" ]] && echo ' (started)' || echo ' (dry run)')"
}

main "$@"


