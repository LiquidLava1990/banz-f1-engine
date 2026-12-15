#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Production wrapper for promoted Wave-14 banz_qwen4_runner (1-card TP1 champion on Node A card m).
set -euo pipefail
export LD_LIBRARY_PATH="/mnt/fastmodels/banz-f1/build/cmake:/usr/lib/habanalabs:${LD_LIBRARY_PATH:-}"
export SCAL_DISABLE_HOST_WAIT_LOG=1
export BANZ_GROUP_EQUAL_WAITS="${BANZ_GROUP_EQUAL_WAITS:-1}"
# Keep 0: with 1, builds before the template scanner fix fail every resident FlashAttn template
# check ("Sentinel non-tensor/SRF dword mismatch") and prefill attention drops to the slow TPC path.
# Re-enable only after the fixed runner build is live and [PREFILL-POOL] shows flash_layers > 0.
export BANZ_INLINE_FIRST_BOX="${BANZ_INLINE_FIRST_BOX:-0}"
export BANZ_QWEN4_HC_WDOWN_SPLIT2="${BANZ_QWEN4_HC_WDOWN_SPLIT2:-1}"

MOD="${BANZ_QWEN4_MODULE:?BANZ_QWEN4_MODULE must be set (4,5,6, or 7)}"
MAX_SEQ="${BANZ_QWEN4_MAX_SEQ:-131072}"
MAX_BATCH="${BANZ_QWEN4_MAX_BATCH:-16}"
DRAFTER="${BANZ_QWEN4_DRAFTER:-dflash2}"
PREFILL_SLICE="${BANZ_QWEN4_PREFILL_INTERLEAVE_SLICE:-1024}"
BATCH_PREFILL="${BANZ_QWEN4_BATCH_PREFILL_SERVE:-on}"
ASYNC_HOST_PIPE="${BANZ_QWEN4_ASYNC_HOST_PIPELINE:-on}"
ASYNC_STEP_RING="${BANZ_QWEN4_ASYNC_STEP_RING:-off}"
DEVICE_TOPK_SAMPLE="${BANZ_QWEN4_DEVICE_TOPK_SAMPLE:-on}"
DEVICE_PENALTY_MASK="${BANZ_QWEN4_DEVICE_PENALTY_MASK:-on}"
PERSLOT_SPEC_CTRL="${BANZ_QWEN4_PERSLOT_SPEC_CTRL:-off}"
HUGEPAGE_PREFIX_CACHE="${BANZ_QWEN4_HUGEPAGE_PREFIX_CACHE:-on}"
WAVE_MME_FP8_MOE="${BANZ_QWEN4_WAVE_MME_FP8_MOE:-off}"
QMAN_MME_TPC_OVERLAP="${BANZ_QWEN4_QMAN_MME_TPC_OVERLAP:-off}"
EDMA_SRAM_PREFETCH="${BANZ_QWEN4_EDMA_SRAM_PREFETCH:-off}"
# Wave-12 Item #11: 16 GiB host-RAM prefix checkpoint cache (up from 2/4 GiB) + 64 slots.
export BANZ_PREFIX_CACHE_MIB="${BANZ_PREFIX_CACHE_MIB:-16384}"
export BANZ_PREFIX_CACHE_MAX_MIB="${BANZ_PREFIX_CACHE_MAX_MIB:-${BANZ_PREFIX_CACHE_MIB}}"
export BANZ_PREFIX_CACHE_SLOTS="${BANZ_PREFIX_CACHE_SLOTS:-64}"

# --skip-crc keeps warm .bnzw pack load at 2.10 s (18.87 GB/s) vs 6.03 s with 8-thread parallel CRC32
# (Gate E receipt); verify pack CRC32 offline after producing or copying new .bnzw shards.
# --allow-experimental is passed solely to unlock silicon-proven #5 device_penalty_mask=on (W17 C5 proof);
# wave_mme_fp8_moe and all other experimental levers remain explicitly OFF.
exec /mnt/fastmodels/banz-f1/build/bin/banz_qwen4_runner \
  --allow-experimental \
  --module "${MOD}" \
  --model-spec /mnt/fastmodels/banz-f1/models/qwen4_35b_a3b.json \
  --pack /mnt/fastmodels/banz-packs/qwen4_tp1_g2fp8_nfast_c2 \
  --mme-fp8 /mnt/fastmodels/banz-f1/build/mme_caches/qwen4_mme_tp1_allfp8_p6.bzf1 \
  --mme-moe-cache /mnt/fastmodels/banz-f1/build/mme_caches/qwen4_mme_tp1_p6.bzf1 \
  --mme-wy-cache /mnt/fastmodels/banz-f1/build/mme_caches/qwen4_mme_tp1_p6.bzf1 \
  --mme-flash-cache /mnt/fastmodels/banz-f1/build/mme_caches/qwen4_mme_tp1_p6.bzf1 \
  --mme-flash-elf /mnt/fastmodels/banz-f1/build/tpc_elfs/banz_mme_prefill_flash_bf16.o \
  --tpc-dir /mnt/fastmodels/banz-f1/build/tpc_elfs \
  --qwen4-tpc-dir /mnt/fastmodels/banz-f1/build/tpc_elfs \
  --dflash2-dir /mnt/fastmodels/Qwen4-35B-A3B-Dflash2 \
  --moe-scale-mode sram_bf16 \
  --skip-crc \
  --max-seq "${MAX_SEQ}" \
  --max-m 2048 \
  --prefill-chunk 0 \
  --max-batch "${MAX_BATCH}" \
  --lever prefix_prefill_skip=on \
  --lever cascade_prefix_attn=off \
  --lever lm_head_fp8=off \
  --lever fused_swiglu_f8=off \
  --lever fused_hc_post_norm=on \
  --lever fused_hc_pre_mix=off \
  --lever fused_moe_epilogue=on \
  --lever fused_gdn_norm_sig=on \
  --lever fused_qsa_norm_rope=on \
  --lever spec_sampled_verify=on \
  --lever incr_kv_deq=on \
  --lever kv_quant_idx=on \
  --lever kv_deq_idx=on \
  --lever qwen4_gdn_mega=on \
  --lever df2_fast_draft=on \
  --lever mme_prefill_flash_resident=on \
  --lever c5_shared_m64_verify=on \
  --lever c5_tok_major_vec_sc=on \
  --lever c5_causal_ver_suf=on \
  --lever gdn_slim_split_v2=on \
  --lever c5_fast_f8_interior=off \
  --lever prmoe_f8mac_dedup_t8=off \
  --lever prmoe_f8mac_reg2_t8=off \
  --lever pchain_dep_waits=on \
  --lever dflash2_early_tap_overlap=on \
  --lever prmoe_f8mac_grp=off \
  --lever mme_prefill_flash_sm1p=off \
  --lever barrier_collapse=on \
  --lever b2b_no_fence=off \
  --lever raw_fence_spin=on \
  --lever depth2_enqueue=on \
  --lever decode_compact_elfs=on \
  --lever mme_prefill_flash_attn=on \
  --lever prefill_fa_bf16_shadow=on \
  --lever prefill_chunk_2048=on \
  --lever prmoe_gu_swiglu_fp8=on \
  --lever df2_draft_fused_kernel=on \
  --lever df2_draft_fused_norm=off \
  --lever df2_early_ov_fused=on \
  --lever hc_pre_mix_t8=off \
  --lever df2_topk_merge_oncard=on \
  --lever pchain_v2_dag=on \
  --lever qman_delta_compaction=on \
  --lever gdn_mega_24tpc=on \
  --lever auto_sram_activations=on \
  --lever mme_b2b_no_eb=on \
  --lever kv_idx_box1=on \
  --lever inchain_topk64=on \
  --lever prefill_fused_ops=off \
  --lever prefill_pool_trim=off \
  --lever prefill_interleave_slice="${PREFILL_SLICE}" \
  --lever batch_prefill_serve="${BATCH_PREFILL}" \
  --lever async_host_pipeline="${ASYNC_HOST_PIPE}" \
  --lever async_step_ring="${ASYNC_STEP_RING}" \
  --lever device_topk_sample="${DEVICE_TOPK_SAMPLE}" \
  --lever device_penalty_mask="${DEVICE_PENALTY_MASK}" \
  --lever perslot_spec_ctrl="${PERSLOT_SPEC_CTRL}" \
  --lever hugepage_prefix_cache="${HUGEPAGE_PREFIX_CACHE}" \
  --lever wave_mme_fp8_moe="${WAVE_MME_FP8_MOE}" \
  --lever qman_mme_tpc_overlap="${QMAN_MME_TPC_OVERLAP}" \
  --lever edma_sram_prefetch="${EDMA_SRAM_PREFETCH}" \
  --lever system_prefix_checkpoint=on \
  --lever drafter_mode="${DRAFTER}" \
  --lever dflash2_block_size=auto \
  --lever b16_wall_opt=on \
  --lever mixed_prefill_decode=on \
  --lever async_step_ring_v2=on \
  --lever splitkv_int4_24tpc=on \
  --lever qsa_sparse_idx=on \
  --lever o1_conv1d_cow=on \
  --lever lazy_cow_spec=on \
  --lever adaptive_spec_depth=on \
  "$@"
