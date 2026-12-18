#!/usr/bin/env bash
# Dry-run tests of deploy_dsv41.sh and dsv41_runner_wrap.sh for the tp4, dual_tp4 and tp8 layouts.
# Usage: test_deploy_dsv41.sh SCRATCH_DIR   (made fresh; docker and ss are stubbed; nothing starts)
set -u
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
T="${1:?usage: test_deploy_dsv41.sh SCRATCH_DIR}"
PASS=0
FAIL=0
MARK="DeepSeek V4.1 1214 chat template render failed"

setup() {
    mkdir -p "$T/bin" "$T/stub" "$T/pack4/vision" "$T/pack8" "$T/tree"
    cp -r "$HERE/dsv41" "$HERE/deploy_dsv41.sh" "$HERE/dsv41_runner_wrap.sh" "$T/tree/"
    printf '#!/bin/sh\nexit 0\n' > "$T/bin/runner"
    printf '#!/bin/sh\n# %s\nexit 0\n' "$MARK" > "$T/bin/server"
    printf '#!/bin/sh\nexit 0\n' > "$T/bin/plain_server"
    printf '#!/bin/sh\ncase "$1" in ps) exit 0;; image) exit 0;; esac\nexit 0\n' > "$T/stub/docker"
    printf '#!/bin/sh\nexit 0\n' > "$T/stub/ss"
    chmod +x "$T/bin/"* "$T/stub/"*
    : > "$T/spec.json"
    : > "$T/tokenizer.json"
    printf '{"world_size": 4}\n' > "$T/pack4/manifest.json"
    printf '{"world_size": 8}\n' > "$T/pack8/manifest.json"
    for r in 0 1 2 3; do : > "$T/pack4/rank$r.bnzw"; done
    for r in 0 1 2 3 4 5 6 7; do : > "$T/pack8/rank$r.bnzw"; done
    printf 'LAYOUT=dual_test\nTP=2\nPACK="%s"\nCOPIES="a b"\na_MODULES="0,1"\na_PORT=18277\na_NUMA=0\nb_MODULES="2,3"\nb_PORT=18278\nb_NUMA=0\nROUTER_PORT=18275\n' \
        "$T/pack2" > "$T/tree/dsv41/layouts/dual_test.conf"
    local n ids=(2 6 7 3 0 4 1 5) uvs=(2 4 5 3 1 6 0 7)
    for n in 0 1 2 3 4 5 6 7; do
        mkdir -p "$T/sys/accel$n/device/infiniband_verbs/uverbs${uvs[$n]}"
        printf '%s\n' "${ids[$n]}" > "$T/sys/accel$n/device/module_id"
    done
    mkdir -p "$T/pack2"
    printf '{"world_size": 2}\n' > "$T/pack2/manifest.json"
    : > "$T/pack2/rank0.bnzw"
    : > "$T/pack2/rank1.bnzw"
    engram_setup
}

# A 1 MiB stand-in engram table, its hash tables, a host with 400 GiB available and a verified-looking shm stamp.
engram_setup() {
    mkdir -p "$T/engram" "$T/shm_staged" "$T/engram_no_table"
    head -c 1048577 /dev/urandom > "$T/engram/engram_host_table.bin"
    printf 'BZEG0001 stand in' > "$T/engram/engram_hash_tables.bin"
    cp "$T/engram/engram_hash_tables.bin" "$T/engram_no_table/"
    printf 'MemTotal:       523000000 kB\nMemAvailable:   419430400 kB\n' > "$T/meminfo"
    printf '{}\n' > "$T/shm_staged/engram_stage.json"
    printf '#!/bin/sh\necho "RUNNER $*"\n' > "$T/bin/echo_runner"
    chmod +x "$T/bin/echo_runner"
}

run_deploy() {
    env PATH="$T/stub:$PATH" RUNNER_BIN="$T/bin/runner" SERVER_BIN="${SRV:-$T/bin/server}" \
        RUNNER_WRAP="$T/bin/runner" SPEC="$T/spec.json" TOKENIZER="$T/tokenizer.json" ROUTER_PY="$T/spec.json" \
        PACK="${PK:-$T/pack4}" SYS_ACCEL="$T/sys" ENGRAM_DIR="$T/engram" ENGRAM_SHM_DIR="$T/shm" \
        MEMINFO="$T/meminfo" "$@" bash "$T/tree/deploy_dsv41.sh" "$LAYOUT_ARG" 2>&1
}

expect() {
    local name="$1" want="$2" got="$3"
    if [[ "$got" == *"$want"* ]]; then
        PASS=$((PASS + 1))
        printf 'ok   %s\n' "$name"
    else
        FAIL=$((FAIL + 1))
        printf 'FAIL %s: wanted [%s]\n---\n%s\n---\n' "$name" "$want" "$got"
    fi
}

deploy_cases() {
    LAYOUT_ARG=tp4
    local out
    out="$(run_deploy)"
    expect "tp4 ready" "READY: layout tp4, TP4, copies a, client port 18275 (dry run)" "$out"
    expect "tp4 binds 18275 on modules 0-3" "HABANA_VISIBLE_MODULES=0\\,1\\,2\\,3" "$out"
    expect "tp4 port" "0.0.0.0:18275" "$out"
    expect "tp4 maps module 0 to accel4" "--device /dev/accel/accel4 --device /dev/accel/accel_controlD4" "$out"
    [[ "$out" != *"accel1 "* ]] && expect "tp4 skips module 6 (accel1)" "" "" || expect "tp4 skips module 6 (accel1)" "no accel1" "$out"
    expect "tp4 context 500K by default" "--max-context-tokens 500000" "$out"
    expect "tp4 long slot off by default" "BANZ_DSV41_LONG_SLOT=0" "$out"
    expect "tp4 long slot opt in reaches 1,048,576" "--max-context-tokens 1048576" "$(run_deploy BANZ_DSV41_LONG_SLOT=1)"
    expect "tp4 no runner" "does not exist yet" "$(run_deploy RUNNER_BIN="$T/bin/none")"
    expect "tp4 unpatched server" "lacks the P3 1214 serve patch" "$(SRV="$T/bin/plain_server" run_deploy)"
    expect "tp4 wrong pack" "needs TP4" "$(PK="$T/pack8" run_deploy)"
    LAYOUT_ARG=dual_tp4
    expect "dual_tp4 refuses card 6" "the owner must free card 6 first" "$(run_deploy)"
    expect "dual_tp4 no override" "the owner must free card 6 first" "$(run_deploy BANZ_ALLOW_MODULE_6=1 BANZ_ALLOWED_MODULES=0,1,2,3,4,5,6,7)"
    LAYOUT_ARG=tp8
    expect "tp8 refuses card 6" "the owner must free card 6 first" "$(PK="$T/pack8" run_deploy)"
    LAYOUT_ARG=dual_test
    out="$(PK="$T/pack2" run_deploy)"
    expect "two copies plus router" "--backends http://127.0.0.1:18277\\,http://127.0.0.1:18278" "$out"
    expect "two copies ready" "READY: layout dual_test, TP2, copies a b, client port 18275 (dry run)" "$out"
    LAYOUT_ARG=nope
    expect "unknown layout" "unknown layout 'nope'" "$(run_deploy)"
}

wrap_cases() {
    local w="$T/tree/dsv41_runner_wrap.sh" out
    out="$(env RUNNER_BIN="$T/bin/runner" DSV41_LAYOUT=tp4 DSV41_WRAP_DRY_RUN=1 bash "$w" 2>&1)"
    expect "wrap tp4" "--tp 4 --modules 0\\,1\\,2\\,3" "$out"
    expect "wrap tp8 refuses card 6" "free card 6 first" "$(env RUNNER_BIN="$T/bin/runner" DSV41_LAYOUT=tp8 DSV41_WRAP_DRY_RUN=1 bash "$w" 2>&1)"
    expect "wrap dual b refuses card 6" "free card 6 first" "$(env RUNNER_BIN="$T/bin/runner" DSV41_LAYOUT=dual_tp4 DSV41_COPY=b DSV41_WRAP_DRY_RUN=1 bash "$w" 2>&1)"
    expect "wrap dual a refuses card 6" "free card 6 first" "$(env RUNNER_BIN="$T/bin/runner" DSV41_LAYOUT=dual_tp4 DSV41_COPY=a DSV41_WRAP_DRY_RUN=1 bash "$w" 2>&1)"
    expect "wrap no runner" "not built yet" "$(env RUNNER_BIN="$T/bin/none" DSV41_LAYOUT=tp4 DSV41_WRAP_DRY_RUN=1 bash "$w" 2>&1)"
}

expect_absent() {
    local name="$1" unwanted="$2" got="$3"
    if [[ "$got" != *"$unwanted"* ]]; then
        expect "$name" "" ""
    else
        expect "$name" "no [$unwanted]" "$got"
    fi
}

engram_deploy_cases() {
    LAYOUT_ARG=tp4
    local out
    out="$(run_deploy)"
    expect "engram lock mode by default" "BANZ_DSV41_ENGRAM_MODE=lock" "$out"
    expect "engram memlock unlimited" "--ulimit memlock=-1:-1" "$out"
    expect "engram floor passed on" "ENGRAM_FLOOR_GIB=150" "$out"
    expect_absent "engram lock mode mounts no RAM copy" "/shm:" "$out"
    out="$(run_deploy BANZ_DSV41_ENGRAM_MODE=shm)"
    expect "engram shm mode" "BANZ_DSV41_ENGRAM_MODE=shm" "$out"
    expect "engram shm mode mounts the RAM copy folder" "/shm:" "$out"
    expect "engram missing table refuses" "engram host table or hash tables missing" \
        "$(run_deploy ENGRAM_DIR="$T/engram_no_table")"
    expect "engram floor refuses" "under the floor of 400 GiB" "$(run_deploy ENGRAM_FLOOR_GIB=400)"
    expect "engram floor met at 399 GiB" "READY: layout tp4" "$(run_deploy ENGRAM_FLOOR_GIB=399)"
    expect "engram staged copy skips the shell floor" "READY: layout tp4" \
        "$(run_deploy BANZ_DSV41_ENGRAM_MODE=shm ENGRAM_SHM_DIR="$T/shm_staged" ENGRAM_FLOOR_GIB=400)"
    out="$(run_deploy BANZ_DSV41_ENGRAM_MODE=off ENGRAM_DIR="$T/none")"
    expect "engram off needs no table" "READY: layout tp4" "$out"
    expect "engram off passed on" "BANZ_DSV41_ENGRAM_MODE=off" "$out"
    expect "engram bad mode refuses" "is not lock, shm or off" "$(run_deploy BANZ_DSV41_ENGRAM_MODE=copy)"
}

run_wrap() {
    env RUNNER_BIN="$T/bin/echo_runner" DSV41_LAYOUT=tp4 ENGRAM_DIR="$T/engram" ENGRAM_FLOOR_GIB=0 \
        ENGRAM_TOOL="$HERE/../tools/dsv41_serve/engram_resident.py" ENGRAM_THREADS=2 "$@" \
        bash "$T/tree/dsv41_runner_wrap.sh" 2>&1
}

engram_wrap_cases() {
    local out
    out="$(run_wrap DSV41_WRAP_DRY_RUN=1)"
    expect "wrap engram dry run names the mode" "DRY RUN engram: mode lock" "$out"
    expect "wrap engram flags" "--engram-tables" "$out"
    expect_absent "wrap engram off passes no table" "--engram-table" "$(run_wrap DSV41_WRAP_DRY_RUN=1 BANZ_DSV41_ENGRAM_MODE=off)"
    out="$(run_wrap)"
    expect "wrap lock pins the table" "engram lock mode: resident 1048577" "$out"
    expect "wrap lock runs the runner on the pack table" "--engram-table $T/engram/engram_host_table.bin" "$out"
    sleep 1
    expect_absent "wrap holder exits with the runner" "hold" "$(pgrep -af "hold $T/engram/engram_host_table.bin")"
    out="$(run_wrap BANZ_DSV41_ENGRAM_MODE=shm ENGRAM_SHM_DIR="$T/shm_live")"
    expect "wrap shm stages the copy" "stage copy" "$out"
    expect "wrap shm runs the runner on the copy" "--engram-table $T/shm_live/engram_host_table.bin" "$out"
    cmp -s "$T/engram/engram_host_table.bin" "$T/shm_live/engram_host_table.bin" &&
        expect "wrap shm copy equals the table" "" "" || expect "wrap shm copy equals the table" "equal" "differs"
    expect "wrap shm second boot reuses" "reused the verified copy" \
        "$(run_wrap BANZ_DSV41_ENGRAM_MODE=shm ENGRAM_SHM_DIR="$T/shm_live")"
    expect "wrap refuses when the table never becomes resident" "did not become resident" \
        "$(run_wrap ENGRAM_DIR="$T/engram_no_table")"
    expect "wrap lock floor refuses" "under the floor" "$(run_wrap ENGRAM_FLOOR_GIB=100000)"
}

hardening_cases() {
    LAYOUT_ARG=tp4
    local out
    mkdir -p "$T/sys_partial/accel0/device/infiniband_verbs/uverbs2" "$T/sys_partial/accel4/device/infiniband_verbs/uverbs1"
    printf '2\n' > "$T/sys_partial/accel0/device/module_id"
    printf '0\n' > "$T/sys_partial/accel4/device/module_id"
    expect "tp4 refuses partial accel count (2 of 4)" "found 2 accel cards for modules 0,1,2,3" \
        "$(run_deploy SYS_ACCEL="$T/sys_partial")"

    out="$(unset BANZ_DSV41_ROCE_FP32; run_deploy)"
    expect_absent "uverbs omitted when BANZ_DSV41_ROCE_FP32 unset" "/dev/infiniband/uverbs" "$out"
    out="$(run_deploy BANZ_DSV41_ROCE_FP32=0)"
    expect_absent "uverbs omitted when BANZ_DSV41_ROCE_FP32=0" "/dev/infiniband/uverbs" "$out"

    out="$(run_deploy BANZ_DSV41_ROCE_FP32=1)"
    expect "roce fp32 keeps --network host for RDMA netns" "--network host" "$out"
    expect "roce fp32 mounts module 0 uverbs1" "--device /dev/infiniband/uverbs1" "$out"
    expect "roce fp32 mounts module 1 uverbs0" "--device /dev/infiniband/uverbs0" "$out"
    expect "roce fp32 mounts module 2 uverbs2" "--device /dev/infiniband/uverbs2" "$out"
    expect "roce fp32 mounts module 3 uverbs3" "--device /dev/infiniband/uverbs3" "$out"
    expect_absent "roce fp32 never mounts uverbs4 (card 6)" "/dev/infiniband/uverbs4" "$out"
    expect_absent "roce fp32 skips uverbs5" "/dev/infiniband/uverbs5" "$out"
    expect_absent "roce fp32 skips uverbs6" "/dev/infiniband/uverbs6" "$out"
    expect_absent "roce fp32 skips uverbs7" "/dev/infiniband/uverbs7" "$out"

    mkdir -p "$T/ib_check"
    ln -sf /dev/null "$T/ib_check/uverbs1"
    ln -sf /dev/null "$T/ib_check/uverbs4"
    printf 'not-a-char-dev\n' > "$T/ib_check/uverbs2"
    out="$(run_deploy BANZ_DSV41_ROCE_FP32=1 DEV_INFINIBAND="$T/ib_check")"
    expect "uverbs char device mounted" "--device /dev/infiniband/uverbs1" "$out"
    expect_absent "uverbs regular file skipped" "--device /dev/infiniband/uverbs2" "$out"
    expect_absent "uverbs missing device skipped" "--device /dev/infiniband/uverbs3" "$out"
    expect_absent "uverbs4 char device never mounted" "--device /dev/infiniband/uverbs4" "$out"

    cp -r "$T/sys" "$T/sys_bad_uv"
    rm -rf "$T/sys_bad_uv/accel4/device/infiniband_verbs/uverbs1"
    mkdir -p "$T/sys_bad_uv/accel4/device/infiniband_verbs/uverbs4"
    expect "roce fp32 refuses poisoned uverbs4 on allowed module" "refusing forbidden InfiniBand device uverbs4" \
        "$(run_deploy BANZ_DSV41_ROCE_FP32=1 SYS_ACCEL="$T/sys_bad_uv")"

    cp -r "$T/sys" "$T/sys_bad_accel1"
    printf '0\n' > "$T/sys_bad_accel1/accel1/device/module_id"
    printf '6\n' > "$T/sys_bad_accel1/accel4/device/module_id"
    expect "refuses accel1 even if labeled module 0" "refusing card 6" \
        "$(run_deploy BANZ_DSV41_ROCE_FP32=1 SYS_ACCEL="$T/sys_bad_accel1")"

    out="$(run_deploy BANZ_ASYNC_CHAIN=1 BANZ_DSV41_KERNEL_MODE=unpack_sram BANZ_DSV41_BATCH_STEP=0 \
        BANZ_DSV41_CHAIN=1 BANZ_LEVER_CHAINED_STEP_ECB=1 BANZ_CHAIN_CACHE_CAP=0 \
        BANZ_DSV41_USE_BEST_CFG=1 BANZ_DSV41_TILE_MIB=16 BANZ_TILE_OVERLAP=1 \
        BANZ_DSV41_PREFILL_DENSE_MOE=1 BANZ_DSV41_SCAL_CFG=scal-custom.json BANZ_DSV41_NEXTN=2 \
        BANZ_DSV41_ROCE_FP32=1 BANZ_DSV41_MAX_BATCH_BUCKET=32 \
        BANZ_CHAIN_DELTA_COMPACTION=1 BANZ_DSV41_SPLIT_MOE_ROWS=1)"
    expect "forwards BANZ_ASYNC_CHAIN" "BANZ_ASYNC_CHAIN=1" "$out"
    expect "forwards BANZ_DSV41_KERNEL_MODE" "BANZ_DSV41_KERNEL_MODE=unpack_sram" "$out"
    expect "forwards BANZ_DSV41_BATCH_STEP=0" "BANZ_DSV41_BATCH_STEP=0" "$out"
    expect "forwards BANZ_DSV41_CHAIN" "BANZ_DSV41_CHAIN=1" "$out"
    expect "forwards BANZ_LEVER_CHAINED_STEP_ECB" "BANZ_LEVER_CHAINED_STEP_ECB=1" "$out"
    expect "forwards BANZ_CHAIN_CACHE_CAP=0" "BANZ_CHAIN_CACHE_CAP=0" "$out"
    expect "forwards BANZ_DSV41_USE_BEST_CFG" "BANZ_DSV41_USE_BEST_CFG=1" "$out"
    expect "forwards BANZ_DSV41_TILE_MIB" "BANZ_DSV41_TILE_MIB=16" "$out"
    expect "forwards BANZ_TILE_OVERLAP" "BANZ_TILE_OVERLAP=1" "$out"
    expect "forwards BANZ_DSV41_PREFILL_DENSE_MOE=1" "BANZ_DSV41_PREFILL_DENSE_MOE=1" "$out"
    expect "forwards BANZ_DSV41_SCAL_CFG" "BANZ_DSV41_SCAL_CFG=scal-custom.json" "$out"
    expect "forwards BANZ_DSV41_NEXTN" "BANZ_DSV41_NEXTN=2" "$out"
    expect "forwards BANZ_DSV41_ROCE_FP32" "BANZ_DSV41_ROCE_FP32=1" "$out"
    expect "forwards BANZ_DSV41_MAX_BATCH_BUCKET" "BANZ_DSV41_MAX_BATCH_BUCKET=32" "$out"
    expect "forwards BANZ_CHAIN_DELTA_COMPACTION=1" "BANZ_CHAIN_DELTA_COMPACTION=1" "$out"
    expect "forwards BANZ_DSV41_SPLIT_MOE_ROWS=1" "BANZ_DSV41_SPLIT_MOE_ROWS=1" "$out"

    out="$(
        unset BANZ_ASYNC_CHAIN BANZ_DSV41_KERNEL_MODE BANZ_DSV41_BATCH_STEP \
            BANZ_DSV41_CHAIN BANZ_LEVER_CHAINED_STEP_ECB BANZ_CHAIN_CACHE_CAP \
            BANZ_DSV41_USE_BEST_CFG BANZ_DSV41_TILE_MIB BANZ_TILE_OVERLAP \
            BANZ_DSV41_PREFILL_DENSE_MOE BANZ_DSV41_SCAL_CFG BANZ_DSV41_NEXTN \
            BANZ_DSV41_ROCE_FP32 BANZ_DSV41_MAX_BATCH_BUCKET \
            BANZ_CHAIN_DELTA_COMPACTION BANZ_DSV41_SPLIT_MOE_ROWS
        run_deploy
    )"
    expect_absent "omits unset tuning env" "BANZ_ASYNC_CHAIN=" "$out"
    expect_absent "omits unset BANZ_CHAIN_CACHE_CAP" "BANZ_CHAIN_CACHE_CAP=" "$out"
    expect_absent "omits unset BANZ_DSV41_PREFILL_DENSE_MOE" "BANZ_DSV41_PREFILL_DENSE_MOE=" "$out"
    expect_absent "omits unset BANZ_DSV41_ROCE_FP32" "BANZ_DSV41_ROCE_FP32=" "$out"
    expect_absent "omits unset BANZ_DSV41_USE_BEST_CFG" "BANZ_DSV41_USE_BEST_CFG=" "$out"
    expect_absent "omits unset BANZ_CHAIN_DELTA_COMPACTION" "BANZ_CHAIN_DELTA_COMPACTION=" "$out"
    expect_absent "omits unset BANZ_DSV41_SPLIT_MOE_ROWS" "BANZ_DSV41_SPLIT_MOE_ROWS=" "$out"
}

setup
deploy_cases
wrap_cases
engram_deploy_cases
engram_wrap_cases
hardening_cases
printf 'deploy dry-run tests: %d passed, %d failed\n' "$PASS" "$FAIL"
[[ "$FAIL" -eq 0 ]]
