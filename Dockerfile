# SPDX-License-Identifier: AGPL-3.0-or-later
# Clean end-to-end build & serve Dockerfile for banz-f1-engine.
#
# Usage (CPU-only build & test):
#   docker build -t banz-f1-engine:latest .
#
# Usage (Gaudi 2 serving with Gaudi SDK base image):
#   docker build --build-arg BASE_IMAGE=<gaudi2-sdk-image> -t banz-f1-engine:gaudi2 .
#   docker run --rm --cpus=8 \
#     --device=/dev/accel/accel0 --device=/dev/accel/accel_controlD0 \
#     -e HABANA_VISIBLE_MODULES=0 \
#     -v /data/packs:/data/packs:ro \
#     -p 8000:8000 \
#     banz-f1-engine:gaudi2

ARG BASE_IMAGE=ubuntu:24.04
FROM ${BASE_IMAGE}

ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    cmake \
    ninja-build \
    pkg-config \
    libssl-dev \
    python3 \
    python3-pip \
    binutils \
    curl \
    ca-certificates \
    && rm -rf /var/lib/apt/lists/*

# Install Rust toolchain (edition 2024 support)
RUN curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --default-toolchain stable
ENV PATH="/root/.cargo/bin:${PATH}"

WORKDIR /opt/banz-f1-engine

COPY CMakeLists.txt LICENSE COMMERCIAL_LICENSE.md NOTICE README.md QUICKSTART.md BENCHMARKS.md ARCHITECTURE.md ./
COPY engine/ ./engine/
COPY kernels/ ./kernels/
COPY tpc_kernels/ ./tpc_kernels/
COPY models/ ./models/
COPY tests/ ./tests/
COPY tools/ ./tools/
COPY server/ ./server/
COPY scripts/ ./scripts/

# 1. Compile all 82 LUT-free Gaudi 2 TPC-C kernels if tpc-clang is available in the base image
RUN set -euo pipefail; \
    if [ -x /opt/habanalabs/bin/tpc-clang ]; then \
      mkdir -p /opt/banz-f1-engine/build/tpc_elfs; \
      for src in /opt/banz-f1-engine/kernels/src/*.c /opt/banz-f1-engine/tpc_kernels/*.c; do \
        base="$(basename "$src" .c)"; \
        extra_flags=""; \
        if [ "$base" = "banz_mxfp4_weight_unpack_sram" ]; then \
          extra_flags="-mllvm --pre-RA-sched=vliw-td"; \
        elif [ "$base" = "banz_splitkv_int4_attn_bf16" ]; then \
          extra_flags="-DSKV_NO_L0CS"; \
        fi; \
        /opt/habanalabs/bin/tpc-clang -march=gaudi2 -O2 $extra_flags \
          -Wall -Wextra -Werror -I/opt/banz-f1-engine/kernels/src -I/opt/banz-f1-engine/kernels/common \
          -c "$src" -o "/opt/banz-f1-engine/build/tpc_elfs/${base}.o"; \
        meta4="$(readelf -x .tpc_metadata "/opt/banz-f1-engine/build/tpc_elfs/${base}.o" 2>/dev/null | awk '/0x00000000/{print substr($3,1,2); exit}')"; \
        if [ "${meta4:-00}" != "00" ]; then \
          echo "ERROR: ${base}.o has non-zero SFU LUT metadata 0x${meta4}" >&2; \
          exit 1; \
        fi; \
      done; \
    fi

# 2. Build C++20 Direct-SCAL compiler library + CTest suite (capped at 8 threads)
RUN cmake -S /opt/banz-f1-engine -B /opt/banz-f1-engine/build/linux-x86_64 -G Ninja -DCMAKE_BUILD_TYPE=Release \
    && cmake --build /opt/banz-f1-engine/build/linux-x86_64 -j 8

# 3. Build Rust OpenAI/Anthropic HTTP/SSE server (capped at 8 jobs)
RUN cd /opt/banz-f1-engine/server && cargo build --release --jobs 8

ENV LD_LIBRARY_PATH="/opt/banz-f1-engine/build/linux-x86_64:/usr/lib/habanalabs"

EXPOSE 8000

ENTRYPOINT ["/opt/banz-f1-engine/server/target/release/banz-f1-server"]
CMD ["--list-models"]
