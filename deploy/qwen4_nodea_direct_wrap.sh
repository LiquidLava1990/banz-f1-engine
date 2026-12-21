#!/usr/bin/env bash
set -euo pipefail
export BANZ_QWEN4_RUNNER_BIN=/mnt/fastmodels/banz-f1/build/bin/banz_qwen4_runner.qmax3_direct
export BANZ_QWEN4_LIB_DIR=/mnt/fastmodels/banz-f1/build/qwen4_lib_direct
export BANZ_VISION=1
export BANZ_QWEN4_DIRECT_DECODE=1
export BANZ_QWEN4_DIRECT_DECODE_MAX_ROWS=32
export BANZ_QWEN4_DD_PREMIX_T8=0
export BANZ_QWEN4_DD_ASYNC_D2=1
export BANZ_QWEN4_DD_DEDUP_MOE=1
export BANZ_QWEN4_SCAL_CFG=/mnt/fastmodels/banz-f1/deploy/dsv41/scal-ep4-direct.json
export SCAL_CFG_OVERRIDE_PATH=/mnt/fastmodels/banz-f1/deploy/dsv41/scal-ep4-direct.json
exec /mnt/fastmodels/banz-f1/deploy/qwen4_nodea_runner_wrap.sh "$@" \
  --lever sram_hot_pin=off --lever mega_post_f8=on --lever router_topk_fast=on --lever hc_pre_mix_t1_fp8=on
