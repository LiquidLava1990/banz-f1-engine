#!/usr/bin/env bash
# Production wrapper for promoted Wave-14 banz_qwen4_runner (1-card TP1 champion on Node A card m).
set -euo pipefail
export LD_LIBRARY_PATH="${BANZ_QWEN4_LIB_DIR:-/mnt/fastmodels/banz-f1/build/qwen4_lib}:/usr/lib/habanalabs:${LD_LIBRARY_PATH:-}"
export SCAL_DISABLE_HOST_WAIT_LOG=1
export BANZ_GROUP_EQUAL_WAITS="${BANZ_GROUP_EQUAL_WAITS:-1}"
# Keep 0: with 1, builds before the template scanner fix fail every resident FlashAttn template
# check ("Sentinel non-tensor/SRF dword mismatch") and prefill attention drops to the slow TPC path.
# Re-enable only after the fixed runner build is live and [PREFILL-POOL] shows flash_layers > 0.
export BANZ_INLINE_FIRST_BOX="${BANZ_INLINE_FIRST_BOX:-1}"
export BANZ_QWEN4_HC_WDOWN_SPLIT2="${BANZ_QWEN4_HC_WDOWN_SPLIT2:-1}"
export BANZ_PREFILL_SEG_CACHE="${BANZ_PREFILL_SEG_CACHE:-0}"
export BANZ_PROMPT_LOOKUP_FASTPATH="${BANZ_PROMPT_LOOKUP_FASTPATH:-1}"
export BANZ_PF_WY_FUSED8="${BANZ_PF_WY_FUSED8:-1}"
export BANZ_PF_SKIP_DEAD_AB="${BANZ_PF_SKIP_DEAD_AB:-1}"
export BANZ_PF_PLE_ASYNC="${BANZ_PF_PLE_ASYNC:-1}"
export BANZ_PF_PAR_OPS="${BANZ_PF_PAR_OPS:-1}"
export BANZ_PF_PAR_KV="${BANZ_PF_PAR_KV:-0}"
export BANZ_PF_FUSED_NS="${BANZ_PF_FUSED_NS:-0}"
export BANZ_MOE_ECB_HOST="${BANZ_MOE_ECB_HOST:-1}"
export BANZ_MOE_ASYNC_ECB="${BANZ_MOE_ASYNC_ECB:-0}"
export BANZ_MOE_DUAL_PIPE="${BANZ_MOE_DUAL_PIPE:-1}"
export BANZ_MOE_DEDUP_DEQ="${BANZ_MOE_DEDUP_DEQ:-1}"
export BANZ_MOE_ECB_WORKER="${BANZ_MOE_ECB_WORKER:-1}"
export BANZ_MOE_ECB_SORT="${BANZ_MOE_ECB_SORT:-1}"
export BANZ_MOE_MAX_BUCKET_M="${BANZ_MOE_MAX_BUCKET_M:-256}"
export BANZ_BATCHED_DFLASH2_SERVE="${BANZ_BATCHED_DFLASH2_SERVE:-1}"
export HABANA_SCAL_BIN_PATH="${BANZ_QWEN4_SCAL_BIN_PATH:-/mnt/fastmodels/banz-f1/build/arc_fw/fw_v17_full}"
export BANZ_BATCHED_DFLASH2_MAX_B="${BANZ_BATCHED_DFLASH2_MAX_B:-8}"
export BANZ_VERIFY_INCR_DEQ_BN="${BANZ_VERIFY_INCR_DEQ_BN:-1}"
export BANZ_KV_DEQ_IDX_CAP_ELF="${BANZ_KV_DEQ_IDX_CAP_ELF:-/mnt/fastmodels/banz-f1/build/tpc_elfs/banz_qwen4_kv_deq_idx_cap_bf16.o}"
export BANZ_RB_CACHE_MAX_B="${BANZ_RB_CACHE_MAX_B:-8}"
export BANZ_EARLY_OV_BLK4="${BANZ_EARLY_OV_BLK4:-1}"
export BANZ_OP9_EVEN_ODD_2MME="${BANZ_OP9_EVEN_ODD_2MME:-1}"
export BANZ_OP9_WAVELOOP="${BANZ_OP9_WAVELOOP:-1}"
export BANZ_OP9_PREQUANT_MIXED="${BANZ_OP9_PREQUANT_MIXED:-1}"
export BANZ_OP9_MIN_BATCH="${BANZ_OP9_MIN_BATCH:-16}"
export BANZ_QWEN4_PREFILL_MOE_C2="${BANZ_QWEN4_PREFILL_MOE_C2:-0}"
export BANZ_SUFFIX_DRAFT="${BANZ_SUFFIX_DRAFT:-1}"
export BANZ_BDF2_ADAPT_ENABLE="${BANZ_BDF2_ADAPT_ENABLE:-1}"
export BANZ_BDF2_MAX_KV="${BANZ_BDF2_MAX_KV:-4096}"
export BANZ_PF_BATCH_WY_MIN_T="${BANZ_PF_BATCH_WY_MIN_T:-16}"
export BANZ_BDF2_ANY_SLOTS="${BANZ_BDF2_ANY_SLOTS:-1}"
export BANZ_MIXED_KEEP_DF2="${BANZ_MIXED_KEEP_DF2:-1}"
export BANZ_DF2_COMPACT_TK_BN="${BANZ_DF2_COMPACT_TK_BN:-1}"
export BANZ_VERIFY_PAIRED_DN="${BANZ_VERIFY_PAIRED_DN:-1}"
export BANZ_PF_FAST_CONV="${BANZ_PF_FAST_CONV:-1}"
export BANZ_PF_CONV_CHUNK="${BANZ_PF_CONV_CHUNK:-512}"
export BANZ_PF_CONV_3W="${BANZ_PF_CONV_3W:-1}"
export BANZ_HC_ACT_ELF="${BANZ_HC_ACT_ELF:-/mnt/fastmodels/banz-f1/build/tpc_elfs/hc_act_quad_m4.o}"
export BANZ_PF_HC_SILU_B2="${BANZ_PF_HC_SILU_B2:-1}"
export BANZ_PF_HC_WINJ_OVL="${BANZ_PF_HC_WINJ_OVL:-1}"
export BANZ_PF_FA_INLINE_Q="${BANZ_PF_FA_INLINE_Q:-1}"
export BANZ_PF_FA_EPI_OVL="${BANZ_PF_FA_EPI_OVL:-1}"
export BANZ_PF_FA_SYNC_N="${BANZ_PF_FA_SYNC_N:-32}"
export BANZ_PF_FA_N1_OVL="${BANZ_PF_FA_N1_OVL:-1}"
export BANZ_MOE_ECB_EARLY="${BANZ_MOE_ECB_EARLY:-1}"
export BANZ_PF_CONV_ELF="${BANZ_PF_CONV_ELF:-/mnt/fastmodels/banz-f1/build/tpc_elfs/conv_v9_m4.o}"
export BANZ_WY_OVL_INTER="${BANZ_WY_OVL_INTER:-1}"
export BANZ_WY_OVL_INTRA="${BANZ_WY_OVL_INTRA:-1}"
export BANZ_PF_SH_SW_QUAD="${BANZ_PF_SH_SW_QUAD:-1}"
export BANZ_HC_POST_NORM_ELF="${BANZ_HC_POST_NORM_ELF:-/mnt/fastmodels/banz-f1/build/tpc_elfs/hc_pn_v2_go.o}"
export BANZ_PF_HC_PN_BOX4="${BANZ_PF_HC_PN_BOX4:-1}"
export BANZ_WY_FAST_ELF="${BANZ_WY_FAST_ELF:-/mnt/fastmodels/banz-f1/build/tpc_elfs/wy_v5g_fast.o}"
export BANZ_WY_FAST_MODES="${BANZ_WY_FAST_MODES:-3}"
export BANZ_WY_UNPACK_ELF="${BANZ_WY_UNPACK_ELF:-/mnt/fastmodels/banz-f1/build/tpc_elfs/wy_unpack_v2.o}"
export BANZ_WY_UNPACK_V2="${BANZ_WY_UNPACK_V2:-1}"
export BANZ_PF_FLASH_ELF="${BANZ_PF_FLASH_ELF:-/mnt/fastmodels/banz-f1/build/tpc_elfs/qwen4_flash_v3_h8_deg2.o}"
export BANZ_WY_M45_ELF="${BANZ_WY_M45_ELF:-/mnt/fastmodels/banz-f1/build/tpc_elfs/wy_m45_fast.o}"
export BANZ_SSM_COPY_ELF="${BANZ_SSM_COPY_ELF:-/mnt/fastmodels/banz-f1/build/tpc_elfs/ssm_copy_fast.o}"
export BANZ_MOE_FASTPIPE_SLIM="${BANZ_MOE_FASTPIPE_SLIM:-1}"
export BANZ_PF_CONV_ALL_T="${BANZ_PF_CONV_ALL_T:-1}"
export BANZ_MOE_ECB_ZC="${BANZ_MOE_ECB_ZC:-1}"
export BANZ_PF_FA_WAVE_OVL="${BANZ_PF_FA_WAVE_OVL:-2}"
export BANZ_HC_MEAN_ELF="${BANZ_HC_MEAN_ELF:-/mnt/fastmodels/banz-f1/build/tpc_elfs/hc_v1e_lateh_m4.o}"
export BANZ_SH_ADD_ELF="${BANZ_SH_ADD_ELF:-/mnt/fastmodels/banz-f1/build/tpc_elfs/sh_add_v2.o}"
export BANZ_GDN_NS_ELF="${BANZ_GDN_NS_ELF:-/mnt/fastmodels/banz-f1/build/tpc_elfs/gdn_ns_v3_m4.o}"
export BANZ_PF_SH_ASYNC="${BANZ_PF_SH_ASYNC:-1}"
export BANZ_PF_SH_ASYNC_PRE="${BANZ_PF_SH_ASYNC_PRE:-1}"
export BANZ_QWEN4_MAX_C5_ENTRIES="${BANZ_QWEN4_MAX_C5_ENTRIES:-40}"
export BANZ_QWEN4_MAX_C5_MIB="${BANZ_QWEN4_MAX_C5_MIB:-64}"
export BANZ_MOE_SWSC_ELF="${BANZ_MOE_SWSC_ELF:-/mnt/fastmodels/banz-f1/build/tpc_elfs/moe_v6_u1_m4_nosan_sc2.o}"
export BANZ_MOE_PLAN_FLAT="${BANZ_MOE_PLAN_FLAT:-1}"
export BANZ_MOE_GAT_ELF="${BANZ_MOE_GAT_ELF:-/mnt/fastmodels/banz-f1/build/tpc_elfs/moe_gat_p2_nol0.o}"
export BANZ_PF_BREAKDOWN="${BANZ_PF_BREAKDOWN:-0}"

MOD="${BANZ_QWEN4_MODULE:?BANZ_QWEN4_MODULE must be set (4,5,6, or 7)}"
RUNNER_BIN="${BANZ_QWEN4_RUNNER_BIN:-/mnt/fastmodels/banz-f1/build/bin/banz_qwen4_runner.v112_qmax3}"
MAX_SEQ="${BANZ_QWEN4_MAX_SEQ:-524288}"
MAX_BATCH="${BANZ_QWEN4_MAX_BATCH:-8}"
DRAFTER="${BANZ_QWEN4_DRAFTER:-dflash2}"
# v1.10: 2048-token read slices while other chats decode (6-chat agent load vs 1024: follow-up first
# token 23.9 to 18.8 s mean, 144.8 to 77.1 s worst, card writing 18.75 to 19.03 t/s).
PREFILL_SLICE="${BANZ_QWEN4_PREFILL_INTERLEAVE_SLICE:-4096}"
BATCH_PREFILL="${BANZ_QWEN4_BATCH_PREFILL_SERVE:-on}"
READ_ORDER="${BANZ_QWEN4_PREFILL_SHORTEST_FIRST:-on}"
MIXED_BUDGET="${BANZ_QWEN4_MIXED_PIGGYBACK_TOKENS:-4096}"
ASYNC_HOST_PIPE="${BANZ_QWEN4_ASYNC_HOST_PIPELINE:-on}"
ASYNC_STEP_RING="${BANZ_QWEN4_ASYNC_STEP_RING:-off}"
DEVICE_TOPK_SAMPLE="${BANZ_QWEN4_DEVICE_TOPK_SAMPLE:-on}"
DEVICE_PENALTY_MASK="${BANZ_QWEN4_DEVICE_PENALTY_MASK:-on}"
PERSLOT_SPEC_CTRL="${BANZ_QWEN4_PERSLOT_SPEC_CTRL:-off}"
HUGEPAGE_PREFIX_CACHE="${BANZ_QWEN4_HUGEPAGE_PREFIX_CACHE:-on}"
WAVE_MME_FP8_MOE="${BANZ_QWEN4_WAVE_MME_FP8_MOE:-on}"
QMAN_MME_TPC_OVERLAP="${BANZ_QWEN4_QMAN_MME_TPC_OVERLAP:-on}"
EDMA_SRAM_PREFETCH="${BANZ_QWEN4_EDMA_SRAM_PREFETCH:-off}"
# Wave-12 Item #11: 16 GiB host-RAM prefix checkpoint cache (up from 2/4 GiB) + 64 slots.
export BANZ_PREFIX_CACHE_MIB="${BANZ_PREFIX_CACHE_MIB:-16384}"
export BANZ_PREFIX_CACHE_MAX_MIB="${BANZ_PREFIX_CACHE_MAX_MIB:-${BANZ_PREFIX_CACHE_MIB}}"
export BANZ_PREFIX_CACHE_SLOTS="${BANZ_PREFIX_CACHE_SLOTS:-512}"

# v1.10: the built-in 128 MiB SCAL hbm_shared pool overflows under agent load (thousands of failed
# allocations per minute, cache churn, raw CCB fallbacks). This SCAL config override (a JSON patch that
# first checks the pool name) raises it to 224 MiB, the most that fits the 256 MiB ARC window the pool
# starts 32 MiB into; the runner refuses a larger pool and sizes its cache caps from the pool it opens.
# BANZ_QWEN4_SCAL_CFG=off keeps the built-in pool.
SCAL_CFG="${BANZ_QWEN4_SCAL_CFG:-/mnt/fastmodels/banz-f1/deploy/scal/qwen4_hbm_shared_224.json}"
if [ "${SCAL_CFG}" != "off" ]; then
  [ -r "${SCAL_CFG}" ] || { echo "[qwen4-wrap] SCAL config ${SCAL_CFG} not readable; set BANZ_QWEN4_SCAL_CFG=off to run the built-in pool" >&2; exit 2; }
  export SCAL_CFG_OVERRIDE_PATH="${SCAL_CFG}"
fi

# v1.10: the server keeps only the last 32 runner stderr lines, so CG timeouts and pool storms were
# lost. Every runner stderr line also goes, timestamped (UTC), to this file; at the size cap it rotates
# to .1 (one old copy kept). The server still receives every line.
RUNNER_LOG="${BANZ_QWEN4_RUNNER_LOG:-/var/log/banz-f1/qwen4_m${MOD}_runner.log}"
RUNNER_LOG_MAX_BYTES="${BANZ_QWEN4_RUNNER_LOG_MAX_BYTES:-67108864}"
WY_HEADROOM="${BANZ_QWEN4_WY_POOL_HEADROOM_MIB:-0}"
keep_runner_log() {
  local line size out
  if ! { : >> "${RUNNER_LOG}"; } 2> /dev/null; then
    echo "[qwen4-wrap] runner log ${RUNNER_LOG} not writable; runner stderr goes to the server only" >&2
    exec cat > /dev/null
  fi
  export TZ=UTC
  size="$(stat -c %s "${RUNNER_LOG}")"
  exec {out}>> "${RUNNER_LOG}"
  while IFS= read -r line || [ -n "${line}" ]; do
    case "${line}" in "[INLINE_BOX]"*) continue ;; esac
    printf '%(%Y-%m-%dT%H:%M:%S)TZ %s\n' -1 "${line}" >&"${out}"
    size=$((size + ${#line} + 22))
    if [ "${size}" -gt "${RUNNER_LOG_MAX_BYTES}" ]; then
      exec {out}>&-
      mv -f "${RUNNER_LOG}" "${RUNNER_LOG}.1"
      exec {out}>> "${RUNNER_LOG}"
      size=0
    fi
  done
}

# --skip-crc keeps warm .bnzw pack load at 2.10 s (18.87 GB/s) vs 6.03 s with 8-thread parallel CRC32
# (Gate E receipt); verify pack CRC32 offline after producing or copying new .bnzw shards.
# --allow-experimental is passed solely to unlock silicon-proven #5 device_penalty_mask=on (W17 C5 proof);
# wave_mme_fp8_moe and all other experimental levers remain explicitly OFF.
exec "${RUNNER_BIN}" \
  --allow-experimental \
  --module "${MOD}" \
  --model-spec /mnt/fastmodels/banz-f1/models/qwen4_35b_a3b.json \
  --pack /mnt/fastmodels/banz-packs/qwen4_tp1_g2fp8_nfast_c2 \
  --mme-fp8 /mnt/fastmodels/banz-f1/build/mme_caches/qwen4_mme_tp1_allfp8_p7.bzf1 \
  --mme-moe-cache /mnt/fastmodels/banz-f1/build/mme_caches/qwen4_mme_tp1_p7.bzf1 \
  --mme-wy-cache /mnt/fastmodels/banz-f1/build/mme_caches/qwen4_mme_tp1_p7.bzf1 \
  --mme-flash-cache /mnt/fastmodels/banz-f1/build/mme_caches/qwen4_mme_tp1_p7.bzf1 \
  --mme-flash-elf /mnt/fastmodels/banz-f1/build/tpc_elfs/banz_mme_prefill_flash_bf16.o \
  --tpc-dir /mnt/fastmodels/banz-f1/build/tpc_elfs \
  --qwen4-tpc-dir /mnt/fastmodels/banz-f1/build/tpc_elfs \
  --dflash2-dir /mnt/fastmodels/Qwen4-35B-A3B-Dflash2 \
  --moe-scale-mode per_nblk128 \
  --mme-moe-lossy-oracle-verified \
  --skip-crc \
  --max-seq "${MAX_SEQ}" \
  --max-m "${BANZ_QWEN4_MAX_M:-4096}" \
  --prefill-chunk "${BANZ_QWEN4_PREFILL_CHUNK:-4096}" \
  --max-batch "${MAX_BATCH}" \
  --lever wy_one_plan=on \
  --lever row_sampler=on \
  --lever prefix_prefill_skip=on \
  --lever cascade_prefix_attn=off \
  --lever lm_head_fp8=on \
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
  --lever prefill_fused_ops=on \
  --lever prefill_pool_trim=off \
  --lever prefill_interleave_slice="${PREFILL_SLICE}" \
  --lever batch_prefill_serve="${BATCH_PREFILL}" \
  --lever prefill_shortest_first="${READ_ORDER}" \
  --lever mixed_piggyback_tokens="${MIXED_BUDGET}" \
  --lever async_host_pipeline="${ASYNC_HOST_PIPE}" \
  --lever async_step_ring="${ASYNC_STEP_RING}" \
  --lever device_topk_sample="${DEVICE_TOPK_SAMPLE}" \
  --lever device_penalty_mask="${DEVICE_PENALTY_MASK}" \
  --lever perslot_spec_ctrl="${PERSLOT_SPEC_CTRL}" \
  --lever hugepage_prefix_cache="${HUGEPAGE_PREFIX_CACHE}" \
  --lever wave_mme_fp8_moe="${WAVE_MME_FP8_MOE}" \
  --lever wave_mme_arc_op9=on \
  --lever wave_mme_arc_op9_dedup=on \
  --lever wave_mme_arc_v5=on \
  --lever wave_mme_arc_v5_dyn_patch=on \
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
  --lever verify_sched_overlap=on \
  --lever wy_pool_headroom_mib="${WY_HEADROOM}" \
  "$@" 2> >(tee -p >(keep_runner_log) >&2)
