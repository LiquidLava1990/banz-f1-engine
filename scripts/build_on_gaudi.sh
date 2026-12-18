#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Safe CPU-only build & test runner for Banz F1 Engine on Gaudi server.
# - Runs container with --user uid:gid so build outputs stay owned by $(id -u):$(id -g).
# - NEVER mounts /dev/accel* or touches live serving containers.
# - Caps build parallelism to <= 8 threads (Gaudi host thread safety cap).
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
SDK_IMAGE="${GAUDI_SDK_IMAGE:-habana-gaudi2-sdk:latest}"
CPUSET="${BANZ_BUILD_CPUSET:-60-67}"
SCRATCH_DIR="${BANZ_SCRATCH_DIR:-/mnt/data2/Deletable Test/gemini}"
UID_GID="$(id -u):$(id -g)"

echo "=== [1/5] Compiling Banz F1 Gaudi 2 TPC-C kernels (kernels/src/*.c + tpc_kernels/*.c) ==="
docker run --rm --cpuset-cpus="$CPUSET" --cpuset-mems=1 --cpus=8 --user "$UID_GID" --entrypoint bash \
  -v "$REPO_ROOT:$REPO_ROOT" \
  -w "$REPO_ROOT" \
  "$SDK_IMAGE" -c '
    set -euo pipefail
    shopt -s nullglob
    mkdir -p build/tpc_elfs
    rm -f build/tpc_elfs/*.o
    count=0
    for src in kernels/src/*.c tpc_kernels/*.c; do
      base=$(basename "$src" .c)
      extra_flags=""
      # Selective vliw-td gives +15.2% NVFP4 & -8.8% .text on mxfp4_unpack
      # without adding VRF spills on pipelined INT4 kernels. Never pass -tpc-fma-opt (SIGSEGV 139).
      if [[ "$base" == "banz_mxfp4_weight_unpack_sram" ]]; then
        extra_flags="-mllvm --pre-RA-sched=vliw-td"
      elif [[ "$base" == "banz_splitkv_int4_attn_bf16" ]]; then
        # Silicon A/B winner: 10.190 vs 10.511 ms on B8 256K, 61,664 B .text, 0 spills.
        extra_flags="-DSKV_NO_L0CS"
      fi
      /opt/habanalabs/bin/tpc-clang -march=gaudi2 -O2 $extra_flags -Wall -Wextra -Werror \
        -Ikernels/src -Ikernels/common -Itpc_kernels \
        -c "$src" -o "build/tpc_elfs/${base}.o"
      text_hex=$(readelf -S -W "build/tpc_elfs/${base}.o" | sed -E '\''s/^ *\[ *[0-9]+\] *//'\'' | awk '\''$1==".text"{print $5; exit}'\'')
      text_sz=$((16#${text_hex:-0}))
      if [[ "${text_sz:-0}" -le 0 || "${text_sz:-0}" -ge 65536 ]]; then
        echo "[TPC_ELF_FAIL] ${base}.o .text=${text_sz} >= 65536 (exceeds 64 KiB I-cache!)" >&2
        exit 1
      fi
      # Direct-SCAL SFU LUT gate: .tpc_metadata[4] != 0x00 means hardware LUT / va 0x1a480 PMMU fault!
      meta4=$(readelf -x .tpc_metadata "build/tpc_elfs/${base}.o" 2>/dev/null | awk '\''/0x00000000/{print substr($3,1,2); exit}'\'')
      if [[ "${meta4:-00}" != "00" ]]; then
        echo "[TPC_ELF_FAIL] ${base}.o .tpc_metadata[4]=0x${meta4} != 0x00 (hidden SFU LUT risk!)" >&2
        exit 1
      fi
      echo "[TPC_ELF_OK] ${base}.o (elf=$(stat -c%s "build/tpc_elfs/${base}.o") B, .text=${text_sz} B, meta4=0x${meta4:-00})"
      count=$((count + 1))
    done
    if [[ "$count" -eq 0 ]]; then
      echo "[TPC_ELF_FAIL] No TPC kernel sources found under kernels/src/ or tpc_kernels/" >&2
      exit 1
    fi
    # Pinned builds of kernels whose source change waits for a card A/B (kernels/elf_pins/PINS.tsv).
    bash scripts/tpc_elf_pins.sh "$PWD" build/tpc_elfs
    echo "TOTAL_TPC_ELFS=$count"
  '

echo "=== [2/5] Building & testing Banz F1 C++20 Direct-SCAL core (CPU-only Habana SDK) ==="
docker run --rm --cpuset-cpus="$CPUSET" --cpuset-mems=1 --cpus=8 --user "$UID_GID" --entrypoint bash \
  -v "$REPO_ROOT:$REPO_ROOT" \
  -w "$REPO_ROOT" \
  "$SDK_IMAGE" -c '
    set -euo pipefail
    cmake -S . -B build/linux-x86_64 -G Ninja -DCMAKE_BUILD_TYPE=Release
    cmake --build build/linux-x86_64 -j 8
    ctest --test-dir build/linux-x86_64 --output-on-failure -V
  '

echo "=== [3/5] Running Banz F1 Gate Bench CPU self-test (live libscal.so ABI + ELF .text + AVX-512 FastArShm) ==="
docker run --rm --cpuset-cpus="$CPUSET" --cpuset-mems=1 --cpus=8 --user "$UID_GID" --entrypoint bash \
  -v "$REPO_ROOT:$REPO_ROOT" \
  -w "$REPO_ROOT" \
  "$SDK_IMAGE" -c '
    set -euo pipefail
    ./build/linux-x86_64/banz_gate_bench --cpu-selftest --tpc-dir build/tpc_elfs
    ./build/linux-x86_64/banz_dump_mme --list
  '

echo "=== [4/5] Building & testing Banz F1 Rust workspace on Gaudi host (<= 8 jobs, -D warnings) ==="
export PATH="$HOME/.cargo/bin:$PATH"
cd "$REPO_ROOT/server"
RUSTFLAGS="-D warnings" taskset -c "$CPUSET" cargo test --workspace --offline --jobs 8
taskset -c "$CPUSET" cargo run --offline --jobs 8 -- --list-models
taskset -c "$CPUSET" cargo run --offline --jobs 8 -- --list-levers >/dev/null

echo "=== [5/5] Running Banz F1 Python tools self-tests (banz_pack + banz_forge + banz_bench_suite) ==="
taskset -c "$CPUSET" python3 "$REPO_ROOT/tools/banz_pack.py" --self-test "$SCRATCH_DIR/banz_pack_selftest"
taskset -c "$CPUSET" python3 "$REPO_ROOT/tools/banz_forge.py" --self-test
taskset -c "$CPUSET" python3 "$REPO_ROOT/tools/banz_bench_suite.py" --self-test "$SCRATCH_DIR/banz_bench_selftest"
echo "=== BANZ_F1_UNIFIED_BUILD_GREEN ==="
