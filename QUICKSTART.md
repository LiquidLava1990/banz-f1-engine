# Quickstart Guide: Fresh Intel Gaudi 2 Machine to Serving

This guide takes you from a fresh Ubuntu 22.04/24.04 Intel Gaudi 2 Linux host to packing HuggingFace weights and serving OpenAI + Anthropic compatible streaming inference with `banz-f1-engine`.

---

## 1. Prerequisites & Driver Verification

Install the Intel Gaudi 2 Linux kernel driver (`habanalabs`) and runtime libraries (`libscal.so`, `libhbl.so.1`, `libibverbshl.so.1`, and `tpc-clang` from the Intel Gaudi Software Suite).

Verify your Gaudi 2 cards and runtime libraries are visible:

```bash
# Confirm Gaudi 2 devices are present
ls -l /dev/accel/accel*
hl-smi

# Confirm Direct-SCAL and RoCE userspace libraries exist
ls -l /usr/lib/habanalabs/libscal.so* /usr/lib/habanalabs/libhbl.so* /opt/habanalabs/bin/tpc-clang
```

Install host build prerequisites:

```bash
sudo apt-get update && sudo apt-get install -y \
  build-essential cmake ninja-build pkg-config libssl-dev \
  python3 python3-pip binutils curl git

# Install Rust toolchain (edition 2024 / rustc >= 1.85)
curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y
source "$HOME/.cargo/env"
```

---

## 2. Clone and Build

Always cap parallel compile jobs to `<= 8` threads on high-core-count Gaudi hosts for memory/bus stability.

```bash
git clone https://github.com/LiquidLava1990/banz-f1-engine.git
cd banz-f1-engine
```

### Step 2a: Compile All 82 LUT-Free TPC-C Kernels

```bash
mkdir -p build/tpc_elfs
for src in kernels/src/*.c tpc_kernels/*.c; do
  base="$(basename "$src" .c)"
  extra_flags=""
  if [[ "$base" == "banz_mxfp4_weight_unpack_sram" ]]; then
    extra_flags="-mllvm --pre-RA-sched=vliw-td"
  elif [[ "$base" == "banz_splitkv_int4_attn_bf16" ]]; then
    extra_flags="-DSKV_NO_L0CS"
  fi
  /opt/habanalabs/bin/tpc-clang -march=gaudi2 -O2 $extra_flags \
    -Wall -Wextra -Werror -Ikernels/src -Ikernels/common \
    -c "$src" -o "build/tpc_elfs/${base}.o"
done
```

### Step 2b: Build C++20 Compiler Library, CTest Suite, and Model Runners

```bash
cmake -S . -B build/linux-x86_64 -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build/linux-x86_64 -j 8
ctest --test-dir build/linux-x86_64 --output-on-failure

# Build standalone model runners (example: Unified, Qwen4 TP1, GLM-5.3 TP4)
mkdir -p build/bin
CXX_FLAGS="-std=c++20 -O3 -march=native -Iengine/include -Itools -Lbuild/linux-x86_64 -Wl,-rpath,\$ORIGIN/../linux-x86_64 -lbanz_f1 -ldl -lpthread -lrt"
g++ $CXX_FLAGS tools/banz_unified_runner.cpp -o build/bin/banz_unified_runner
g++ $CXX_FLAGS tools/banz_qwen4_runner.cpp   -o build/bin/banz_qwen4_runner
g++ $CXX_FLAGS tools/banz_glm53_runner.cpp   -o build/bin/banz_glm53_runner
```

### Step 2c: Build the Rust OpenAI/Anthropic HTTP/SSE Server

```bash
cd server
cargo build --release --jobs 8
cargo test --workspace --jobs 8
cd ..
```

---

## 3. Pack HuggingFace Weights with `banz_forge.py` and `banz_pack.py`

Point `banz_forge.py` at any local HuggingFace safetensors directory (e.g. `/data/models/Qwen4-35B-A3B-FP8` or `/data/models/GLM-5.3-Flash-FP8`):

```bash
# 1. Auto-inspect checkpoint, detect architecture primitives, and emit a validated ModelSpec JSON
python3 tools/banz_forge.py inspect /data/models/Qwen4-35B-A3B-FP8 \
  --out models/qwen4_custom.json

# 2. Run Day-1 safetensors diagnostics (RMSNorm +1 check, FP8 exponent range, fusable weights)
python3 tools/banz_forge.py oracle /data/models/Qwen4-35B-A3B-FP8

# 3. Generate architecture-driven speed lever plan
python3 tools/banz_forge.py lever-plan models/qwen4_custom.json --tp 1

# 4. Pack weights into fast mmap-ready .bnzw shards (capped at 8 threads)
python3 tools/banz_pack.py \
  --model /data/models/Qwen4-35B-A3B-FP8 \
  --spec models/qwen4_custom.json \
  --tp 1 --pack --out /data/packs/qwen4_tp1 --jobs 8

# 5. Verify pack checksums and alignment
python3 tools/banz_pack.py --verify /data/packs/qwen4_tp1
```

For 4-card TP4 models (such as GLM-5.3-Flash), pass `--tp 4` to both `lever-plan` and `banz_pack.py`.

---

## 4. Launch the OpenAI / Anthropic Server

### Option A: Single-Card (TP1) or Multi-Card (TP4) Server

```bash
export LD_LIBRARY_PATH="$PWD/build/linux-x86_64:/usr/lib/habanalabs:${LD_LIBRARY_PATH:-}"
export HABANA_VISIBLE_MODULES="0"   # or "0,1,2,3" for TP4

./server/target/release/banz-f1-server \
  --listen 0.0.0.0:8000 \
  --model-spec models/qwen4_35b_a3b.json \
  --runner-cmd "$PWD/build/bin/banz_qwen4_runner --pack /data/packs/qwen4_tp1 --tpc-dir $PWD/build/tpc_elfs --serve" \
  --radix-prefix-max-mib 32768 \
  --api-key "replace-with-your-secret-key"
# Optional: add --host-kv-gib <N> to enable tiered host RAM KV swap offload (defaults to 0 / off).
```

### Option B: Scale Across 4 Cards with Prefix-Sticky DP4 Routing

Launch 4 independent TP1 `banz-f1-server` workers on ports `8010..8013` (one per Gaudi 2 module), then front them with `banz_dp4_router.py`:

```bash
python3 tools/banz_dp4_router.py \
  --listen 0.0.0.0:8000 \
  --backends http://127.0.0.1:8010,http://127.0.0.1:8011,http://127.0.0.1:8012,http://127.0.0.1:8013 \
  --api-key "replace-with-your-secret-key"
```

### Optional: Read-Only VUART Hardware Health Monitor

```bash
python3 tools/banz_vuart_watch.py --interval 5 --out ./vuart_status.json
```

---

## 5. Verify with `curl`

### OpenAI Chat Completions (`/v1/chat/completions`)

```bash
curl -sS http://127.0.0.1:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer replace-with-your-secret-key" \
  -d '{
    "model": "qwen4-35b-a3b",
    "messages": [{"role": "user", "content": "Explain how Intel Gaudi 2 MME and TPC engines overlap work."}],
    "max_tokens": 128,
    "temperature": 0.0,
    "stream": true
  }'
```

### Anthropic Messages API (`/v1/messages`)

```bash
curl -sS http://127.0.0.1:8000/v1/messages \
  -H "Content-Type: application/json" \
  -H "x-api-key: replace-with-your-secret-key" \
  -H "anthropic-version: 2023-06-01" \
  -d '{
    "model": "qwen4-35b-a3b",
    "max_tokens": 128,
    "messages": [{"role": "user", "content": "Write a 3-line haiku about high-bandwidth HBM2E."}]
  }'
```

### Health & Prometheus Metrics

```bash
curl -sS http://127.0.0.1:8000/health
curl -sS -H "Authorization: Bearer replace-with-your-secret-key" http://127.0.0.1:8000/metrics | head -n 30
```

---

## 6. Offline Synthetic Frontier Lab (Zero Model Downloads)

Verify all 10 zero-download synthetic frontier model presets (6 families + 4 sibling variants) and `banz_forge.py` without downloading gigabytes of weights:

```bash
python3 tools/banz_forge.py --self-test
python3 tools/banz_synth_model_lab.py run --families all --root /tmp/banz_synth_lab
pytest tools/test_banz_synth_model_lab.py
```
