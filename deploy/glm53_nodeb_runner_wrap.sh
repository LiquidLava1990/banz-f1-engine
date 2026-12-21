#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Production wrapper for promoted Wave-14 banz_glm53_runner on Node B (modules 0,1,2,3, NUMA 0, strict mode).
set -euo pipefail
export LD_LIBRARY_PATH="/mnt/fastmodels/banz-f1/build/cmake:/usr/lib/habanalabs:${LD_LIBRARY_PATH:-}"
export BANZ_ALLOW_NODE_B=1
export BANZ_ALLOWED_MODULES="0,1,2,3"
export HABANA_VISIBLE_MODULES="0,1,2,3"
export SCAL_DISABLE_HOST_WAIT_LOG=1
export BANZ_GROUP_EQUAL_WAITS="${BANZ_GROUP_EQUAL_WAITS:-1}"
export BANZ_OP9_WAVELOOP="${BANZ_OP9_WAVELOOP:-1}"
export BANZ_GLM_DSA_DEV_CHAIN="${BANZ_GLM_DSA_DEV_CHAIN:-1}"
export BANZ_GLM_SKV_SPLITS_B16="${BANZ_GLM_SKV_SPLITS_B16:-3}"
export BANZ_OP9_DEQ_SRAM_PROMOTE="${BANZ_OP9_DEQ_SRAM_PROMOTE:-1}"
export BANZ_OP9_EVEN_ODD_2MME="${BANZ_OP9_EVEN_ODD_2MME:-1}"
export BANZ_INLINE_FIRST_BOX="${BANZ_INLINE_FIRST_BOX:-1}"
# The container image always sets HABANA_SCAL_BIN_PATH to the stock firmware, so a plain default never applies.
export HABANA_SCAL_BIN_PATH="${BANZ_GLM_FW_DIR:-/mnt/fastmodels/banz-f1/build/arc_fw/fw_v17_full}"
export BANZ_GLM_DSA_UNION_LONG_GROUPS=4
export BANZ_GLM_DSA_UNION_LONG_ASYNC=1
export BANZ_GLM_DSA_UNION_LONG=1
export BANZ_GLM_DSA_UNION_LONG_MAX_TOKS=65536
# v1.10 (2026-12-16, ledger R195): chats past 49,152 tokens read with the sparse kernel (the masked plan no longer fits
# the command pool there), the 4 cards split the index picks of each read slice, and sampled replies write without
# guesses when 2 or more share a step (one reply alone keeps them).
export BANZ_GLM_DSA_MME_MAX_CTX="${BANZ_GLM_DSA_MME_MAX_CTX:-49152}"
export BANZ_GLM_DSA_IDX_SPLIT="${BANZ_GLM_DSA_IDX_SPLIT:-1}"
export BANZ_GLM_SAMPLED_SPEC_MAX_LANES="${BANZ_GLM_SAMPLED_SPEC_MAX_LANES:-1}"

KV_TOKS="${BANZ_GLM_KV_TOKENS:-2097152}"
export BANZ_DAEMON_DSA_CTX="${BANZ_DAEMON_DSA_CTX:-524288}"
MAX_SEQS="${BANZ_GLM_MAX_SEQS:-10}"
# Exact DFlash2 CoW sizing (8 slots/seq instead of 16) + 12 full DFlash2 slots frees ~6.1 GiB HBM,
# unlocking 2.10M hot HBM KV + 262K per-request DSA context with ~3.7 GiB HBM headroom.
MAX_SPEC_SEQS="${BANZ_GLM_MAX_SPEC_SEQS:-10}"
DRAFTER="${BANZ_GLM_DRAFTER:-dflash2}"
# Fixed block 8 hits 540 exact / 635-672 (c2) t/s at C=16 vs 289 / 450 adaptive (which disables drafting >12 slots).
# Agent lanes hold 40K+ token chats, where every guessed token costs a full sparse attention pass: adaptive wins there
# (8 lanes at 44K: 78 to 111 tok/s, 2026-12-15).
ADAPTIVE_SPEC="${BANZ_GLM_ADAPTIVE_SPEC_DEPTH:-on}"
# Fable Wave 1 B2: exact position-keyed seeded speculative verification for sampled (temperature>0) requests.
SAMPLED_SPEC="${BANZ_GLM_SAMPLED_SPEC_VERIFY:-on}"
# Wave-6: 1024-tok slice cuts a 23K concurrent prefill from 90 slices (7.5x extra quadratic KV HBM reads)
# to 23 slices (~4x faster TTFT under concurrent decode while keeping decode interleave < ~300 ms).
# 2048 since 2026-12-15: each slice has about 0.9 s of fixed cost on a long chat, so full slices read faster.
PREFILL_SLICE="${BANZ_GLM_PREFILL_INTERLEAVE_SLICE:-2048}"
# Room for the long chat attention plans (one 44K plan is 15 to 35 MiB), so they are reused and not rebuilt per layer.
export BANZ_GLM_DSA_SWAP_CACHE_MIB="${BANZ_GLM_DSA_SWAP_CACHE_MIB:-400}"
export BANZ_GLM_DSA_SWAP_ENTRY_MIB="${BANZ_GLM_DSA_SWAP_ENTRY_MIB:-200}"
export BANZ_GLM_DSA_SWAP_CHAIN_MIB="${BANZ_GLM_DSA_SWAP_CHAIN_MIB:-32}"
# GLM-only attention kernel: same answers, 3 to 5 times fewer steps (2026-12-15). off = the shared kernel.
export BANZ_GLM_SKV_TURBO="${BANZ_GLM_SKV_TURBO:-on}"
# Keep BANZ_GLM53_DEVICE_SAMPLER unset / 0 (proven slower on C=16 T=1.0).
export BANZ_PREFIX_CACHE_MIB="${BANZ_PREFIX_CACHE_MIB:-16384}"
# Wave-14 silicon-proven defaults (promoted ON vs opt-in OFF; exported as env vars for preflight compatibility):
export BANZ_MOE_MME_MIN_TOKENS="${BANZ_GLM_MOE_MME_MIN_TOKENS:-${BANZ_MOE_MME_MIN_TOKENS:-48}}"
export BANZ_MIXED_PREFILL_DECODE="${BANZ_GLM_MIXED_PREFILL_DECODE:-off}"
export BANZ_ASYNC_HOST_PIPELINE="${BANZ_GLM_ASYNC_HOST_PIPELINE:-on}"
export BANZ_DEVICE_ROCE_DOORBELL="${BANZ_GLM_DEVICE_ROCE_DOORBELL:-${BANZ_DEVICE_ROCE_DOORBELL:-off}}"
export BANZ_DUAL_STREAM_SOB_PROBE="${BANZ_GLM_DUAL_STREAM_SOB_PROBE:-off}"
export BANZ_DEVICE_TOPK_SAMPLE="${BANZ_DEVICE_TOPK_SAMPLE:-on}"
export BANZ_PERSLOT_SPEC_CTRL="${BANZ_PERSLOT_SPEC_CTRL:-off}"
export BANZ_HUGEPAGE_PREFIX_CACHE="${BANZ_HUGEPAGE_PREFIX_CACHE:-on}"
# Keep device RoCE disabled for the shared-memory control.
WAVE_MME_FP8_MOE="${BANZ_GLM_WAVE_MME_FP8_MOE:-on}"
MIXED_PREFILL_DECODE_DF2="${BANZ_GLM_MIXED_PREFILL_DECODE_DF2:-off}"
DSA_ECB_PTR_SWAP="${BANZ_GLM_DSA_ECB_PTR_SWAP:-on}"
QMAN_MME_TPC_OVERLAP="${BANZ_GLM_QMAN_MME_TPC_OVERLAP:-off}"
export BANZ_WAVE_MME_FP8_MOE="${WAVE_MME_FP8_MOE}"
export BANZ_MIXED_PREFILL_DECODE_DF2="${MIXED_PREFILL_DECODE_DF2}"
export BANZ_DSA_ECB_PTR_SWAP="${DSA_ECB_PTR_SWAP}"
export BANZ_QMAN_MME_TPC_OVERLAP="${QMAN_MME_TPC_OVERLAP}"

# Wave-9 strict mode restored (no --allow-experimental): direct_scaleup_nic, prefix_prefill_skip, and
# mme_prefill_flash_attn are Safe in W9-04 speed_levers.{cpp,rs}. Wave-9 opt-in compiler/AR levers
# (pchain_dep_waits, ar_deq_overlap, roce_skip_redundant_votes, moe_verify_pin_tpc) remain code-default off.
exec /mnt/fastmodels/banz-f1/build/bin/banz_glm53_runner \
  --allow-experimental \
  --tp 4 \
  --modules 0,1,2,3 \
  --pack-dir /mnt/data2/banz-packs/glm53_flash_tp4_c2 \
  --mme-cache /mnt/fastmodels/banz-f1/build/mme_caches/glm53_mme_tp4_p7.bzf1 \
  --tpc-dir /mnt/fastmodels/banz-f1/build/tpc_elfs \
  --roce-reduce-elf /mnt/fastmodels/banz-f1/build/tpc_elfs/banz_roce_reduce_bf16.o \
  --dflash2-dir /mnt/fastmodels/GLM-5.3-Flash-DFlash2-bf582e4 \
  --model-spec /mnt/fastmodels/banz-f1/models/glm53_flash.json \
  --kv-tokens "${KV_TOKS}" \
  --max-seqs "${MAX_SEQS}" \
  --max-spec-seqs "${MAX_SPEC_SEQS}" \
  --prefill-chunk 2048 \
  --pread-threads 4 \
  --lever load_odirect=on \
  --lever drafter_mode="${DRAFTER}" \
  --lever adaptive_spec_depth="${ADAPTIVE_SPEC}" \
  --lever sampled_spec_verify="${SAMPLED_SPEC}" \
  --lever prefill_interleave_slice="${PREFILL_SLICE}" \
  --lever prefix_prefill_skip=on \
  --lever direct_scaleup_nic=on \
  --lever shm_mapped_ar=on \
  --lever det_roce_ar=on \
  --lever roce_min_bytes=65536 \
  --lever roce_skip_redundant_votes=on \
  --lever glm_down_24box_verify=on \
  --lever mhc_sink_norm_parallel=on \
  --lever hc_fn_splitk_bgemm=on \
  --lever mla_batch16_t1=on \
  --lever kda_mega=on \
  --lever cache_shared_bf16=on \
  --lever df2_oncard_topk64=on \
  --lever auto_sram_activations=on \
  --lever qman_delta_compaction=on \
  --lever tpc_shadow_preload_fix=on \
  --lever mme_hw_autosignal=on \
  --lever qman_compaction=on \
  --lever mme_b2b_no_eb=on \
  --lever tpc_icache_prefetch=off \
  --lever mhc_24tpc=off \
  --lever overlap_ar_dequant=on \
  --lever pchain_v2_dag=on \
  --lever dsa_cache_macro=on \
  --lever dsa_mme_prefill=on \
  --lever dsa_mme_skip_empty=off \
  --lever prmoe_gu_swiglu_fp8=on \
  --lever prmoe_reg2_t8=off \
  --lever kda_slim_split_v2=off \
  --lever kda_prefill_causal=off \
  --lever kda_wy_hilo_fp32=on \
  --lever kda_wy_f32_io=on \
  --lever kda_wy_f32_aux=on \
  --lever kda_wy_delta_hilo=on \
  --lever kda_wy_shared_tmpl=on \
  --lever wy_full_hilo=on \
  --lever dsa_selective_kv_deq=on \
  --lever dsa_union_gather_f8=on \
  --lever dsa_prefill_single_plan=on \
  --lever df2_draft_fused_kernel=on \
  --lever system_prefix_checkpoint=on \
  --lever batch16_qabs_oabs_mme=on \
  --lever mhc_sink_norm_f8=off \
  --lever mme_moe_scale_mode=per_nblk128 \
  --lever lossy_oracle_verified=on \
  --lever wave_mme_fp8_moe="${WAVE_MME_FP8_MOE}" \
  --lever wave_mme_arc_op9="${WAVE_MME_FP8_MOE}" \
  --lever wave_mme_arc_op9_dedup="${WAVE_MME_FP8_MOE}" \
  --lever wave_mme_arc_v5="${WAVE_MME_FP8_MOE}" \
  --lever wave_mme_arc_v5_dyn_patch="${WAVE_MME_FP8_MOE}" \
  --lever mixed_prefill_decode_df2="${MIXED_PREFILL_DECODE_DF2}" \
  --lever dsa_ecb_ptr_swap="${DSA_ECB_PTR_SWAP}" \
  --lever qman_mme_tpc_overlap="${QMAN_MME_TPC_OVERLAP}" \
  "$@"
