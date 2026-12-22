#!/usr/bin/env bash
set -euo pipefail
export BANZ_OWNER_RELEASE_CARD6="${BANZ_OWNER_RELEASE_CARD6:-1}"
export BANZ_QWEN4_RUNNER_BIN="${BANZ_QWEN4_RUNNER_BIN:-/mnt/fastmodels/banz-f1/build/bin/banz_qwen4_runner.qmax3_roof_w2b}"
export BANZ_QWEN4_ROOF_ELF_DIR="${BANZ_QWEN4_ROOF_ELF_DIR:-/mnt/fastmodels/banz-f1/build/tpc_elfs_roof_w2b}"
export BANZ_QWEN4_LIB_DIR="${BANZ_QWEN4_LIB_DIR:-/mnt/fastmodels/banz-f1/build/qwen4_lib_p3}"
export BANZ_VISION="${BANZ_VISION:-1}"
export BANZ_QWEN4_DIRECT_DECODE="${BANZ_QWEN4_DIRECT_DECODE:-1}"
export BANZ_QWEN4_DIRECT_DECODE_MAX_ROWS="${BANZ_QWEN4_DIRECT_DECODE_MAX_ROWS:-32}"
export BANZ_QWEN4_DD_PREMIX_T8="${BANZ_QWEN4_DD_PREMIX_T8:-0}"
export BANZ_QWEN4_DD_ASYNC_D2="${BANZ_QWEN4_DD_ASYNC_D2:-1}"
export BANZ_QWEN4_DD_DEDUP_MOE="${BANZ_QWEN4_DD_DEDUP_MOE:-1}"
export BANZ_QWEN4_DD_FUSED_SPEC="${BANZ_QWEN4_DD_FUSED_SPEC:-1}"
export BANZ_QWEN4_DD_OP_DIET="${BANZ_QWEN4_DD_OP_DIET:-0}"
export BANZ_QWEN4_DD_MME_B2B_NO_EB="${BANZ_QWEN4_DD_MME_B2B_NO_EB:-1}"
export BANZ_QWEN4_DD_GDN_W2="${BANZ_QWEN4_DD_GDN_W2:-1}"
export BANZ_QWEN4_DD_OP9_MOE="${BANZ_QWEN4_DD_OP9_MOE:-1}"
export BANZ_QWEN4_P3_GDN_TILE4_COW="${BANZ_QWEN4_P3_GDN_TILE4_COW:-1}"
export BANZ_QWEN4_P3_GRP_MOE="${BANZ_QWEN4_P3_GRP_MOE:-0}"
export BANZ_PROMPT_LOOKUP_FASTPATH="${BANZ_PROMPT_LOOKUP_FASTPATH:-0}"
export BANZ_LM_HEAD_FP8="${BANZ_LM_HEAD_FP8:-1}"
export BANZ_DF2_DRAFT_FP8="${BANZ_DF2_DRAFT_FP8:-0}"
export BANZ_DENSE_FP8_MME="${BANZ_DENSE_FP8_MME:-0}"
export BANZ_QWEN4_SCAL_CFG=/mnt/fastmodels/banz-f1/deploy/dsv41/scal-ep4-direct.json
export SCAL_CFG_OVERRIDE_PATH=/mnt/fastmodels/banz-f1/deploy/dsv41/scal-ep4-direct.json
exec /mnt/fastmodels/banz-f1/deploy/qwen4_nodea_runner_wrap.sh "$@" \
  --lever sram_hot_pin=off --lever mega_post_f8=on --lever router_topk_fast=on --lever hc_pre_mix_t1_fp8=on \
  --lever adaptive_spec_depth=off --lever dflash2_block_size=8 --lever df2_draft_fp8=off --lever lm_head_fp8=on
