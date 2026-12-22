// SPDX-License-Identifier: Apache-2.0
// Batched MME paged attention for DeepSeek V4.1 1214 Direct Decode, rows in {6, 8, 24, 48, 64, 72, 96}
// (`tools/banz_dsv41_dd_mme_attn.hpp`, `DdBatchedMmeAttn`).
//
// The engine's live chain (`detail_dag::build_paged_attn_chain_ops`, Op 6) runs QK, softmax, sink and PV of every
// row on the TPCs (`mla_dsa_attn_decode_sink_bf16`). This builder replaces that one launch with five kinds of
// launches per group of rows. The three ELFs ship with the image (the prefill MME attention uses them); the two
// BGEMM shapes are new, nothing in the image builds them yet (`tools/banz_dsv41_mme_attn.hpp` asks for batch 1):
//   G  `banz_dsv4_kv_gather_bf16` (mode 0): each row's keys (window ring + sparse list) -> SRAM `[512, keys, g]`
//   Q  MME BGEMM, batch = rows of the group: q `[g][16][512]` x K^T `[g][keys][512]` -> S FP32 `[g][16][keys]`
//   X  `banz_mme_dsa_softmax_bf16`: S -> P BF16 + {m, l} per query row (one mask bit a key)
//   P  MME BGEMM: P `[g][16][keys]` x K `[g][keys][512]` -> O FP32 `[g][16][512]`
//   M  `banz_mme_prefill_flash_sink_bf16` Mode 3 (reset + finalize + sink): O / (l + exp(sink - m)) -> out BF16
// A row attends only its own keys, so the GEMMs are batched over rows (one batch a row) and no cross-row product is
// computed. All keys of a row sit in one tile, so the merge is a single reset + finalize launch a group.
//
// SRAM: the tiles go behind the engine's attention scratch (`DirectDecodeAttnSramLayout`), and the two together
// stay under the 47 MiB cap. `DdMmeAttnShape::plan` picks the largest group that fits; more than one group gets
// two tile banks so the next group's gather and QK overlap the softmax and PV of the one ahead.
//
// What the caller owns (the module fails closed without them, `blocker()` names the gap):
//   - The three ELFs and two BGEMM templates (`DdMmeAttnShape::qk_key` / `pv_key`) from the MME cache.
//   - Per step, the key lists of every row in the gather kernel's own ABI, `u_pb` / `u_sl` I32 `[keys, rows]`
//     (pb >= 0: paged block, pb < 0: window ring of chat slot ~pb, sl < 0: a zero row), and the mask words U32
//     `[keys / 32, rows]`. `DdMmeAttnKeyLists` writes them on the host from explicit (block, slot) pairs; turning a
//     row's `seq_meta` and index list into those pairs is the paged kernel's own walk and is not repeated here.
//
// `dd_mme_attn_reference_*` are the CPU models the unit test holds against each other: the paged kernel's math
// (online softmax over blocks of 64 keys, BF16 probabilities, sink in the denominator) and this pipeline's math
// (log2 space softmax, optionally with the softmax ELF's degree 3 exp2 polynomial). Both are models written from
// the kernel sources; neither is kernel output, so the parity they show still has to be repeated on a card.

#include "banz_dsv41_dd_4op_moe.hpp"

#ifndef BANZ_DSV41_DD_MME_ATTN_HPP
#define BANZ_DSV41_DD_MME_ATTN_HPP

namespace banz::dsv41 {

inline constexpr const char* kEnvDdMmeAttn         = "BANZ_DSV41_DD_MME_ATTN";
inline constexpr const char* kDdMmeAttnKeylistElf  = "banz_dsv4_dd_kv_keylist.o";
inline constexpr const char* kDdMmeAttnGatherElf   = "banz_dsv4_kv_gather_bf16.o";
inline constexpr const char* kDdMmeAttnSoftmaxElf  = "banz_mme_dsa_softmax_bf16.o";
inline constexpr const char* kDdMmeAttnMergeElf    = "banz_mme_prefill_flash_sink_bf16.o";
inline constexpr uint32_t    kDdMmeAttnMinRows     = 6u;    // down to R=6 (1-user spec verify)
inline constexpr uint32_t    kDdMmeAttnDim         = 512u;
inline constexpr uint32_t    kDdMmeAttnHeads       = 16u;
inline constexpr uint32_t    kDdMmeAttnKeyStep     = 128u;  // softmax `tile_len` granularity
inline constexpr uint32_t    kDdMmeAttnShortKeys   = 256u;  // specialized short-context MME key bucket
inline constexpr uint32_t    kDdMmeAttnLongKeys    = 640u;  // specialized sparse-context MME key bucket
inline constexpr uint32_t    kDdMmeAttnMaxKeys     = 8192u; // softmax lane-mask cache (`g_keep[128]`)
inline constexpr uint32_t    kDdMmeAttnDefaultMaxGroups = 8u; // 40 launches a layer; more rarely beats one TPC launch
inline constexpr uint32_t    kDdMmeAttnMergeMode   = 3u;
inline constexpr uint32_t    kDdMmeAttnFlagReset   = 1u << 10; // PF_FLAG_RESET_ACC
inline constexpr uint32_t    kDdMmeAttnFlagFinal   = 1u << 11; // PF_FLAG_FINALIZE
inline constexpr uint32_t    kDdMmeAttnFlagSink    = 1u << 16; // PF_FLAG_SINK
inline constexpr float       kDdMmeAttnLog2e       = 1.4426950408889634f;
inline constexpr uint32_t    kDdKvKeylistModeDense  = 0u;
inline constexpr uint32_t    kDdKvKeylistModeSparse = 1u;
inline constexpr int32_t     kDdKvKeylistSobSlot    = 15; // dedicated TPC SOB slot inside paged attention pool
inline constexpr std::array<uint32_t, 2> kDdMmeAttnKeyBuckets = {kDdMmeAttnShortKeys, kDdMmeAttnLongKeys};
inline constexpr std::array<uint32_t, 6> kDdMmeAttnBuckets    = {6u, 24u, 48u, 64u, 72u, 96u};
inline constexpr std::array<uint32_t, 7> kDdMmeAttnAllBuckets = {6u, 8u, 24u, 48u, 64u, 72u, 96u};

// Pads a TPC launch grid up to an exact 24-core multiple when `grid0` leaves trailing cores without a box
// (e.g. R=8 -> q=128 -> box=6 -> 22 boxes; padded to 144 -> 24 x 6 boxes). Gather, softmax and merge all clamp
// `end[0]` to their tensor dim and exit cleanly on out-of-range boxes while completing the 24-TPC SOB signal.
inline constexpr uint32_t dd_tpc_padded_grid_for_24_cores(uint32_t grid0) noexcept {
    const uint32_t box = dd_ceil_div(grid0, kDirectDecodeDefaultTpcCores);
    return (grid0 == 0u || dd_tpc_grid_covers_all_cores(grid0)) ? grid0 : (box * kDirectDecodeDefaultTpcCores);
}

// Opt-in ("0" default): supported Direct Decode row buckets run their paged attention through the MME.
inline bool dd_mme_attn_on() noexcept {
    return dd_env_flag(kEnvDdMmeAttn, false);
}

// How one bucket's rows are cut into BGEMM groups.
struct DdMmeAttnShape {
    uint32_t rows         = 0u;
    uint32_t keys_per_row = 0u; // window + sparse list entries a row, padded to n x 128
    uint32_t group_rows   = 0u; // rows of one BGEMM (divides `rows`)
    uint32_t banks        = 1u; // SRAM tile banks: 2 when there is more than one group

    constexpr uint32_t groups() const noexcept { return group_rows ? rows / group_rows : 0u; }
    constexpr uint32_t query_rows() const noexcept { return group_rows * kDdMmeAttnHeads; }
    constexpr uint32_t group_keys() const noexcept { return group_rows * keys_per_row; }
    constexpr uint32_t mask_words() const noexcept { return keys_per_row / 32u; }
    // Every TPC launch of a group (its keys, its query rows) must put a box on each of the 24 cores: the wait
    // planner's proofs count on a complete launch meaning complete on every core.
    static constexpr bool group_covers_all_cores(uint32_t g, uint32_t keys) noexcept {
        return dd_tpc_grid_covers_all_cores(g * kDdMmeAttnHeads) && dd_tpc_grid_covers_all_cores(g * keys);
    }
    // Single-group R=8 (q=128) pads softmax/merge grid0 to 144 (24 x 6) so all 24 TPC cores execute and signal
    // SOB cleanly; all multi-group splits require native 24-core coverage on both query rows and keys.
    static constexpr bool group_launch_covers_all_cores(uint32_t rows_in, uint32_t g, uint32_t keys) noexcept {
        if (group_covers_all_cores(g, keys)) return true;
        return rows_in == 8u && g == 8u && dd_tpc_grid_covers_all_cores(g * keys);
    }
    static constexpr bool is_specialized_keys(uint32_t keys) noexcept {
        return keys == kDdMmeAttnShortKeys || keys == kDdMmeAttnLongKeys;
    }
    // Picks the smallest specialized key bucket (256 or 640) covering `needed_keys`, else rounds up to n x 128.
    static constexpr uint32_t select_key_bucket(uint32_t needed_keys) noexcept {
        if (needed_keys <= kDdMmeAttnShortKeys) return kDdMmeAttnShortKeys;
        if (needed_keys <= kDdMmeAttnLongKeys) return kDdMmeAttnLongKeys;
        const uint32_t aligned = dd_align_up(needed_keys, kDdMmeAttnKeyStep);
        return aligned <= kDdMmeAttnMaxKeys ? aligned : 0u;
    }
    constexpr bool valid() const noexcept {
        return rows > 0u && group_rows >= 2u && (rows % group_rows) == 0u && keys_per_row >= kDdMmeAttnKeyStep &&
               (keys_per_row % kDdMmeAttnKeyStep) == 0u && keys_per_row <= kDdMmeAttnMaxKeys &&
               banks == (groups() > 1u ? 2u : 1u) && group_launch_covers_all_cores(rows, group_rows, keys_per_row);
    }

    // QK^T: A `[batch][16][512]` BF16, B `[batch][keys][512]` (trans_b), C `[batch][16][keys]` FP32.
    ::ge::MmeShapeKey qk_key() const noexcept {
        return ::ge::MmeShapeKey{kDdMmeAttnHeads, kDdMmeAttnDim, keys_per_row, ::ge::MmeDType::BF16, 0u, 1u,
                                 ::ge::MmeDType::FP32, group_rows};
    }
    // PV: A `[batch][16][keys]` BF16, B `[batch][keys][512]`, C `[batch][16][512]` FP32.
    ::ge::MmeShapeKey pv_key() const noexcept {
        return ::ge::MmeShapeKey{kDdMmeAttnHeads, keys_per_row, kDdMmeAttnDim, ::ge::MmeDType::BF16, 0u, 0u,
                                 ::ge::MmeDType::FP32, group_rows};
    }

    // SRAM bytes of one tile bank for `g` rows (every tile rounded to the arena's 256 B lines).
    static constexpr uint64_t bank_bytes(uint32_t g, uint32_t keys) noexcept {
        const uint64_t q = uint64_t(g) * kDdMmeAttnHeads;
        return dd_align_up(uint64_t(g) * keys * kDdMmeAttnDim * 2ULL, 256ULL) + // K BF16
               dd_align_up(q * keys * 4ULL, 256ULL) +                          // S FP32
               dd_align_up(q * keys * 2ULL, 256ULL) +                          // P BF16
               dd_align_up(q * kDdMmeAttnDim * 4ULL, 256ULL) * 2ULL +          // O and O_acc FP32
               dd_align_up(q * 16ULL, 256ULL) + dd_align_up(q * 8ULL, 256ULL); // ml [4, q] and ml_acc [2, q]
    }

    static constexpr bool is_bucket(uint32_t rows) noexcept {
        for (uint32_t b : kDdMmeAttnAllBuckets) {
            if (b == rows) return true;
        }
        return false;
    }

    // The fewest groups (at most `max_groups`, five launches each) whose tile banks fit in `free_bytes` and whose
    // launches cover every TPC core. False when no such split exists; the caller keeps its TPC attention.
    static bool plan(uint32_t rows, uint32_t keys_per_row, uint64_t free_bytes, DdMmeAttnShape& out,
                     std::string* err = nullptr, uint32_t max_groups = kDdMmeAttnDefaultMaxGroups) {
        const bool keys_ok = keys_per_row >= kDdMmeAttnKeyStep && (keys_per_row % kDdMmeAttnKeyStep) == 0u &&
                             keys_per_row <= kDdMmeAttnMaxKeys;
        if (!is_bucket(rows) || !keys_ok) {
            if (err != nullptr) {
                *err = "DdMmeAttnShape: rows must be 6, 8, 24, 48, 64, 72 or 96 and keys n x 128 up to 8192";
            }
            return false;
        }
        for (uint32_t n = 1u; n <= max_groups && n * 2u <= rows; ++n) {
            const uint32_t g     = rows / n;
            const uint32_t banks = (n > 1u) ? 2u : 1u;
            if ((rows % n) != 0u || !group_launch_covers_all_cores(rows, g, keys_per_row)) continue;
            if (banks * bank_bytes(g, keys_per_row) > free_bytes) continue;
            out = DdMmeAttnShape{rows, keys_per_row, g, banks};
            return true;
        }
        if (err != nullptr) {
            *err = "DdMmeAttnShape: no split into at most " + std::to_string(max_groups) +
                   " groups fits the free SRAM with every launch on all 24 TPCs";
        }
        return false;
    }
};

// The tile banks, laid out behind the engine's attention scratch.
struct DdMmeAttnSramLayout {
    uint64_t base        = 0ULL;
    uint64_t total_bytes = 0ULL; // this module's tiles only
    uint64_t attn_bytes  = 0ULL; // the engine layout ahead of them

    uint64_t k_tile[2]  = {0ULL, 0ULL}; // [512, keys * g] BF16
    uint64_t s_tile[2]  = {0ULL, 0ULL}; // [keys, 16 * g] FP32
    uint64_t p_tile[2]  = {0ULL, 0ULL}; // [keys, 16 * g] BF16
    uint64_t o_tile[2]  = {0ULL, 0ULL}; // [512, 16 * g] FP32
    uint64_t ml_tile[2] = {0ULL, 0ULL}; // [4, 16 * g] FP32
    uint64_t o_acc[2]   = {0ULL, 0ULL}; // [512, 16 * g] FP32
    uint64_t ml_acc[2]  = {0ULL, 0ULL}; // [2, 16 * g] FP32

    std::vector<SramRegion> regions;

    bool     ready() const noexcept { return k_tile[0] != 0ULL && ml_acc[0] != 0ULL; }
    uint64_t combined_bytes() const noexcept { return attn_bytes + total_bytes; }

    // SRAM left under the cap once `attn` is laid out.
    static uint64_t free_after(const DirectDecodeAttnSramLayout& attn,
                               uint64_t cap_bytes = kDirectDecodeMaxSramBytes) noexcept {
        return attn.total_bytes < cap_bytes ? cap_bytes - attn.total_bytes : 0ULL;
    }

    static bool build_after(const DirectDecodeAttnSramLayout& attn, const DdMmeAttnShape& shape,
                            DdMmeAttnSramLayout& out, std::string* err = nullptr,
                            uint64_t cap_bytes = kDirectDecodeMaxSramBytes) {
        if (!shape.valid() || attn.base == 0ULL || attn.rows != shape.rows) {
            if (err != nullptr) *err = "DdMmeAttnSramLayout: shape and attention layout do not describe one bucket";
            return false;
        }
        SramArenaBuilder    ab(attn.base + attn.total_bytes, free_after(attn, cap_bytes));
        DdMmeAttnSramLayout s{};
        const uint64_t      q = shape.query_rows(), keys = shape.keys_per_row, g = shape.group_rows;
        s.base       = ab.base();
        s.attn_bytes = attn.total_bytes;
        for (uint32_t b = 0u; b < shape.banks; ++b) {
            s.k_tile[b]  = ab.alloc("mme_attn_k", g * keys * kDdMmeAttnDim * 2ULL);
            s.s_tile[b]  = ab.alloc("mme_attn_s", q * keys * 4ULL);
            s.p_tile[b]  = ab.alloc("mme_attn_p", q * keys * 2ULL);
            s.o_tile[b]  = ab.alloc("mme_attn_o", q * kDdMmeAttnDim * 4ULL);
            s.o_acc[b]   = ab.alloc("mme_attn_o_acc", q * kDdMmeAttnDim * 4ULL);
            s.ml_tile[b] = ab.alloc("mme_attn_ml", q * 16ULL);
            s.ml_acc[b]  = ab.alloc("mme_attn_ml_acc", q * 8ULL);
        }
        if (!ab.validate(err)) return false;
        s.total_bytes = ab.used_bytes();
        s.regions     = ab.regions();
        out           = std::move(s);
        return true;
    }
};

struct DdMmeAttnKernels {
    DirectDecodeKernelEntry gather;  // banz_dsv4_kv_gather_bf16 (5T, 2 SRF in mode 0)
    DirectDecodeKernelEntry softmax; // banz_mme_dsa_softmax_bf16 (4T, 9 SRF)
    DirectDecodeKernelEntry merge;   // banz_mme_prefill_flash_sink_bf16 (8T, 13 SRF)

    bool loaded() const noexcept { return gather.valid() && softmax.valid() && merge.valid(); }
};

// What the chain reads and writes besides its own tiles.
struct DdMmeAttnBindings {
    ::ge::BlockTpcTensor k_cache{};   // paged KV pool (paged attention tensor 1)
    ::ge::BlockTpcTensor win_cache{}; // window ring (tensor 9)
    ::ge::BlockTpcTensor out{};       // attention output, BF16 (tensor 6 on the caller's buffer)
    ::ge::BlockTpcTensor attn_sink{}; // FP32 [16] sink logits (tensor 8)
    uint64_t q_va             = 0ULL; // BF16 [512, 16, rows]
    uint64_t gather_pb_va     = 0ULL; // I32 [keys, rows]
    uint64_t gather_sl_va     = 0ULL; // I32 [keys, rows]
    uint64_t mask_va          = 0ULL; // U32 [keys / 32, rows]
    uint32_t scale_log2e_bits = 0u;   // softmax_scale * log2(e)

    bool ready() const noexcept {
        return q_va != 0ULL && gather_pb_va != 0ULL && gather_sl_va != 0ULL && mask_va != 0ULL &&
               dd_tensor_va(k_cache) != 0ULL && dd_tensor_va(win_cache) != 0ULL && dd_tensor_va(out) != 0ULL &&
               dd_tensor_va(attn_sink) != 0ULL;
    }

    // Takes the KV pool, ring, sink and scale from the bound paged attention launch (`mla_dsa_attn_decode_sink_bf16`:
    // q, k_cache, v_cache, block_tables, seq_meta, indices, out, out_lse, attn_sink, win_cache, row_slots) and puts
    // q and out on the caller's buffers, as the engine does for that launch. Refuses any other mask mode or shape.
    static bool from_paged_attn(const ::ge::TpcLaunchParams& mla_attn, uint64_t q_va, uint64_t out_va,
                                DdMmeAttnBindings& b, std::string* err = nullptr) {
        const bool sized = mla_attn.tensors.size() >= 11u && mla_attn.srfs.size() >= 8u;
        if (!sized || mla_attn.srfs[1] != 3u || mla_attn.srfs[4] != 1u || mla_attn.srfs[5] != 0u ||
            mla_attn.tensors[0].dim_0_size != kDdMmeAttnDim || mla_attn.tensors[0].dim_1_size != kDdMmeAttnHeads) {
            if (err != nullptr) {
                *err = "DdMmeAttnBindings: the bound launch is not sparse (mask mode 3) 16-head, 512-wide MLA "
                       "attention with one KV head and a normalized output";
            }
            return false;
        }
        float scale = 0.0f;
        std::memcpy(&scale, &mla_attn.srfs[0], sizeof(scale));
        const float scale_log2e = scale * kDdMmeAttnLog2e;
        std::memcpy(&b.scale_log2e_bits, &scale_log2e, sizeof(scale_log2e));
        b.k_cache            = mla_attn.tensors[1];
        b.win_cache          = mla_attn.tensors[9];
        b.attn_sink          = mla_attn.tensors[8];
        b.out                = mla_attn.tensors[6];
        b.out.base_addr_low  = static_cast<uint32_t>(out_va & 0xFFFFFFFFULL);
        b.out.base_addr_high = static_cast<uint32_t>(out_va >> 32u);
        b.q_va               = q_va;
        return true;
    }
};

// Where the block sits in its chain: what its QK launches wait for (q ready), the slot its last launch signals, and
// the SOB slots it may use in between. `paged()` fits `build_paged_attn_chain_ops`: q is ready on TPC slot 2 (no
// wait on a split layer, whose post chain starts here), the block ends on TPC slot 3 as the TPC attention launch
// does, and it keeps to TPC slots 10..15 and MME slots 3, 4 and 7, which that chain leaves unused.
struct DdMmeAttnChainSlots {
    uint32_t             entry_wait_mask        = 0u; // QK waits on q ready (e.g. TPC slot 2)
    uint32_t             gather_entry_wait_mask = 0u; // G0 waits on on-device kv_keylist (0 when host-staged)
    int32_t              exit_signal_slot       = -1;
    std::vector<uint8_t> tpc_slots;
    std::vector<uint8_t> mme_slots;

    static DdMmeAttnChainSlots paged(bool split_for_idx) {
        DdMmeAttnChainSlots s{};
        s.entry_wait_mask        = split_for_idx ? 0u : detail_dag::tpc_sob_bit(2u);
        s.gather_entry_wait_mask = 0u;
        s.exit_signal_slot       = 3;
        s.tpc_slots              = DdSobWaitPlanner::slot_range(10u, 6u);
        s.mme_slots              = {3u, 4u, 7u};
        return s;
    }

    // Slot plan for an unbroken on-device `kv_keylist -> gather -> QK -> softmax -> PV -> merge` block:
    // `kv_keylist` signals TPC slot `kDdKvKeylistSobSlot` (15), `G0` waits on it, and the MME attention
    // stages stay strictly inside TPC slots 10..14 and MME slots 3, 4, 7.
    static DdMmeAttnChainSlots paged_with_keylist(bool split_for_idx) {
        DdMmeAttnChainSlots s{};
        s.entry_wait_mask        = split_for_idx ? 0u : detail_dag::tpc_sob_bit(2u);
        s.gather_entry_wait_mask = detail_dag::tpc_sob_bit(static_cast<uint32_t>(kDdKvKeylistSobSlot));
        s.exit_signal_slot       = 3;
        s.tpc_slots              = DdSobWaitPlanner::slot_range(10u, 5u);
        s.mme_slots              = {3u, 4u, 7u};
        return s;
    }
};

// Launch parameters for the on-device TPC key-list builder (`banz_dsv4_dd_kv_keylist.o`), which
// materializes `out_pb [K, R]`, `out_sl [K, R]`, and `out_mask [K / 32, R]` directly on-device
// from `row_slots`, `seq_meta`, `sparse_list`, and `block_table` (zero host drains, D2H, or H2D).
struct DdKvKeylistParams {
    DirectDecodeKernelEntry kernel{};                // banz_dsv4_dd_kv_keylist.o (7T, 8 SRF)
    ::ge::BlockTpcTensor    row_slots{};             // I32 [R]
    ::ge::BlockTpcTensor    seq_meta{};              // I32 [4, R]
    ::ge::BlockTpcTensor    sparse_list{};           // I32 [list_width, R] (unread in dense mode 0)
    ::ge::BlockTpcTensor    block_table{};           // I32 [max_blocks, R]
    uint64_t                out_pb_va        = 0ULL; // I32 [K_keys, R]
    uint64_t                out_sl_va        = 0ULL; // I32 [K_keys, R]
    uint64_t                out_mask_va      = 0ULL; // U32 [K_keys / 32, R]
    uint32_t                rows             = 0u;
    uint32_t                keys_per_row     = 0u;   // multiple of 128 (e.g. 256 or 640)
    uint32_t                mode             = kDdKvKeylistModeSparse;
    uint32_t                win_size         = 0u;   // sliding window W (0 = pure paged)
    uint32_t                ring_rows        = 0u;   // win_cache.dim_1_size
    uint32_t                ring_slots       = 0u;   // win_cache.dim_3_size
    uint32_t                block_tokens     = 0u;   // k_cache.dim_1_size (0 = window-only layer)
    uint32_t                num_cache_blocks = 0u;   // k_cache.dim_3_size
    uint32_t                wait_mask        = 0u;
    int32_t                 signal_slot      = kDdKvKeylistSobSlot;

    bool ready() const noexcept {
        return kernel.valid() && rows > 0u &&
               keys_per_row >= kDdMmeAttnKeyStep && (keys_per_row % kDdMmeAttnKeyStep) == 0u &&
               keys_per_row <= kDdMmeAttnMaxKeys &&
               (mode == kDdKvKeylistModeDense || mode == kDdKvKeylistModeSparse) &&
               dd_tensor_va(row_slots) != 0ULL && dd_tensor_va(seq_meta) != 0ULL &&
               dd_tensor_va(sparse_list) != 0ULL && dd_tensor_va(block_table) != 0ULL &&
               out_pb_va != 0ULL && out_sl_va != 0ULL && out_mask_va != 0ULL;
    }

    // Extracts on-device metadata tensors and KV pool dimensions directly from the bound
    // `mla_dsa_attn_decode_sink_bf16` launch (tensors 1=k_cache, 3=block_tables, 4=seq_meta,
    // 5=indices, 9=win_cache, 10=row_slots; srfs[2]=sliding_window).
    static bool from_paged_attn(const ::ge::TpcLaunchParams& mla_attn,
                                const DirectDecodeKernelEntry& keylist_kernel,
                                uint32_t rows_in, uint32_t keys_in, uint32_t mode_in,
                                uint64_t out_pb, uint64_t out_sl, uint64_t out_mask,
                                uint32_t wait_m, int32_t sig_slot,
                                DdKvKeylistParams& out, std::string* err = nullptr) {
        if (mla_attn.tensors.size() < 11u || mla_attn.srfs.size() < 8u || mla_attn.srfs[1] != 3u) {
            if (err != nullptr) {
                *err = "DdKvKeylistParams: bound launch is not 11-tensor sparse mla_dsa_attn_decode_sink_bf16";
            }
            return false;
        }
        DdKvKeylistParams p{};
        p.kernel           = keylist_kernel;
        p.row_slots        = mla_attn.tensors[10];
        p.seq_meta         = mla_attn.tensors[4];
        p.sparse_list      = mla_attn.tensors[5];
        p.block_table      = mla_attn.tensors[3];
        p.out_pb_va        = out_pb;
        p.out_sl_va        = out_sl;
        p.out_mask_va      = out_mask;
        p.rows             = rows_in;
        p.keys_per_row     = keys_in;
        p.mode             = mode_in;
        p.win_size         = mla_attn.srfs[2];
        p.ring_rows        = mla_attn.tensors[9].dim_1_size;
        p.ring_slots       = mla_attn.tensors[9].dim_3_size;
        p.block_tokens     = mla_attn.tensors[1].dim_1_size;
        p.num_cache_blocks = mla_attn.tensors[1].dim_3_size;
        p.wait_mask        = wait_m;
        p.signal_slot      = sig_slot;
        if (!p.ready()) {
            if (err != nullptr) {
                *err = "DdKvKeylistParams: invalid kernel, shape, mode, or workspace output VAs";
            }
            return false;
        }
        out = std::move(p);
        return true;
    }
};

// Produces the `ge::ChainOpSpec` for `banz_dsv4_dd_kv_keylist` (grid `{R, 1, 1}`, 1 TPC per row up to 24),
// enabling `kv_keylist -> gather_kv -> MME_QK -> softmax -> MME_PV -> merge` in one unbroken on-device chain.
inline bool build_dd_kv_keylist_tpc_op(const DdKvKeylistParams& p, ::ge::ChainOpSpec& out,
                                       std::string* err = nullptr) {
    if (!p.ready()) {
        if (err != nullptr) *err = "build_dd_kv_keylist_tpc_op: invalid kernel, shape, mode, or tensor VAs";
        return false;
    }
    const uint32_t mask_words = p.keys_per_row / 32u;
    std::vector<::ge::BlockTpcTensor> tensors = {
        p.row_slots,
        p.seq_meta,
        p.sparse_list,
        p.block_table,
        dd_make_tpc_tensor_2d(p.out_pb_va,   ::ge::kTpcDtInt32,  p.keys_per_row, p.rows),
        dd_make_tpc_tensor_2d(p.out_sl_va,   ::ge::kTpcDtInt32,  p.keys_per_row, p.rows),
        dd_make_tpc_tensor_2d(p.out_mask_va, ::ge::kTpcDtUint32, mask_words,     p.rows),
    };
    std::vector<uint32_t> srfs = {
        p.rows,
        p.keys_per_row,
        p.mode,
        p.win_size,
        p.ring_rows,
        p.ring_slots,
        p.block_tokens,
        p.num_cache_blocks,
    };
    out = detail_dag::make_tpc_op(p.kernel, std::move(tensors), std::move(srfs),
                                  p.rows, dd_active_tpcs(p.rows), p.wait_mask, p.signal_slot);
    return true;
}

enum class DdMmeAttnStepKind : uint8_t { kGather = 0u, kMmeQk = 1u, kSoftmax = 2u, kMmePv = 3u, kMerge = 4u };

struct DdMmeAttnStep {
    DdMmeAttnStepKind kind        = DdMmeAttnStepKind::kGather;
    uint32_t          group       = 0u;
    uint32_t          wait_mask   = 0u;
    int32_t           signal_slot = -1;

    constexpr bool is_mme() const noexcept {
        return kind == DdMmeAttnStepKind::kMmeQk || kind == DdMmeAttnStepKind::kMmePv;
    }
};

// A base address of `ops[op_index]` a host may re-point between steps: TPC tensor `index`, or MME operand `index`
// (0 = A, 1 = B, 2 = C). The launch holds `base + offset`, where `base` is the binding of `role` and `offset` this
// launch's row group inside it, so a new base must be written as `new_base + offset`. `tag` is the engine's
// Host-ECB tag when the address is one of its sentinels.
enum class DdMmeAttnPatchRole : uint8_t { kKCache = 0u, kWinCache, kGatherPb, kGatherSl, kMask, kQuery, kOut, kSink };

struct DdMmeAttnPatchSite {
    uint32_t           op_index = 0u;
    uint8_t            index    = 0u;
    DdMmeAttnPatchRole role     = DdMmeAttnPatchRole::kKCache;
    EcbPatchTag        tag      = EcbPatchTag::kNone;
    uint64_t           offset   = 0ULL;
};

struct DdMmeAttnChain {
    std::vector<::ge::ChainOpSpec>  ops;
    std::vector<DdMmeAttnStep>      steps;
    std::vector<DdMmeAttnPatchSite> patch_sites;
};

// Everything one bucket needs, prepared once at init and handed to the chain builder per layer.
struct DdMmeAttnPlan {
    DdMmeAttnShape                     shape{};
    DdMmeAttnSramLayout                sram{};
    DdMmeAttnKernels                   kernels{};
    const ::ge::MmeDescriptorTemplate* qk_tmpl      = nullptr;
    const ::ge::MmeDescriptorTemplate* pv_tmpl      = nullptr;
    uint64_t                           gather_pb_va = 0ULL;
    uint64_t                           gather_sl_va = 0ULL;
    uint64_t                           mask_va      = 0ULL;
};

namespace detail_ddattn {

inline constexpr uint32_t kBufK   = 0u;
inline constexpr uint32_t kBufS   = 2u;
inline constexpr uint32_t kBufP   = 4u;
inline constexpr uint32_t kBufMl  = 6u;
inline constexpr uint32_t kBufO   = 8u;
inline constexpr uint32_t kBufAcc = 10u;

inline constexpr uint64_t buf_bit(uint32_t base, uint32_t bank) noexcept {
    return 1ULL << (base + (bank & 1u));
}

// Every launch splits its grid over the TPCs (or the MME pair) the same way for a given bank, so each buffer is
// lane-local for the launches of its own kind; the planner still orders them against the other engine group.
inline DdSobWaitPlanner::Launch step_buffers(const DdMmeAttnStep& st, uint32_t bank) noexcept {
    DdSobWaitPlanner::Launch use{};
    use.is_mme = st.is_mme();
    switch (st.kind) {
        case DdMmeAttnStepKind::kGather:  use.writes = buf_bit(kBufK, bank); break;
        case DdMmeAttnStepKind::kMmeQk:   use.reads = buf_bit(kBufK, bank); use.writes = buf_bit(kBufS, bank); break;
        case DdMmeAttnStepKind::kSoftmax:
            use.reads  = buf_bit(kBufS, bank);
            use.writes = buf_bit(kBufP, bank) | buf_bit(kBufMl, bank);
            break;
        case DdMmeAttnStepKind::kMmePv:
            use.reads  = buf_bit(kBufP, bank) | buf_bit(kBufK, bank);
            use.writes = buf_bit(kBufO, bank);
            break;
        case DdMmeAttnStepKind::kMerge:
            use.reads  = buf_bit(kBufO, bank) | buf_bit(kBufMl, bank);
            use.writes = buf_bit(kBufAcc, bank);
            break;
    }
    use.lane_local = use.writes | (st.kind == DdMmeAttnStepKind::kMerge ? buf_bit(kBufMl, bank) : 0ULL);
    return use;
}

// Chain order: G0 Q0, then per group i >= 1: G(i) Q(i) X(i-1) P(i-1) M(i-2), then the tail X P M M. With two banks
// the TPCs run X and M of one group and G of the next while the MME runs the other bank's Q and P.
inline std::vector<DdMmeAttnStep> plan_steps(uint32_t groups) {
    using K = DdMmeAttnStepKind;
    std::vector<DdMmeAttnStep> s;
    auto push = [&s](K kind, uint32_t group) { s.push_back(DdMmeAttnStep{kind, group, 0u, -1}); };
    push(K::kGather, 0u);
    push(K::kMmeQk, 0u);
    for (uint32_t i = 1u; i < groups; ++i) {
        push(K::kGather, i);
        push(K::kMmeQk, i);
        push(K::kSoftmax, i - 1u);
        push(K::kMmePv, i - 1u);
        if (i >= 2u) push(K::kMerge, i - 2u);
    }
    push(K::kSoftmax, groups - 1u);
    push(K::kMmePv, groups - 1u);
    if (groups >= 2u) push(K::kMerge, groups - 2u);
    push(K::kMerge, groups - 1u);
    return s;
}

inline bool assign_sob_waits(std::vector<DdMmeAttnStep>& steps, uint32_t banks, const DdMmeAttnChainSlots& slots,
                             std::string* err) {
    DdSobWaitPlanner planner(slots.tpc_slots, slots.mme_slots);
    for (size_t i = 0u; i < steps.size(); ++i) {
        const bool               last = (i + 1u == steps.size());
        DdSobWaitPlanner::Launch use  = step_buffers(steps[i], banks > 1u ? (steps[i].group & 1u) : 0u);
        DdSobWaitPlanner::Slots  got{};
        std::string              why;
        if (steps[i].kind == DdMmeAttnStepKind::kGather && steps[i].group == 0u) {
            use.extra_wait_mask = slots.gather_entry_wait_mask;
        }
        if (steps[i].kind == DdMmeAttnStepKind::kMmeQk) use.extra_wait_mask = slots.entry_wait_mask;
        if (last) use.forced_signal_slot = slots.exit_signal_slot;
        if (!planner.add(use, !last, got, &why)) {
            if (err != nullptr) *err = "DdBatchedMmeAttn: step " + std::to_string(i) + ": " + why;
            return false;
        }
        steps[i].wait_mask   = got.wait_mask;
        steps[i].signal_slot = got.signal_slot;
    }
    return true;
}

struct BuildCtx {
    const DdMmeAttnShape&      shape;
    const DdMmeAttnSramLayout& S;
    const DdMmeAttnKernels&    kernels;
    const DdMmeAttnBindings&   bind;

    uint32_t bank(uint32_t group) const noexcept { return shape.banks > 1u ? (group & 1u) : 0u; }
    uint32_t first_row(uint32_t group) const noexcept { return group * shape.group_rows; }
    // Byte offsets of a group's rows inside the key lists, the mask and q.
    uint64_t list_offset(uint32_t group) const noexcept {
        return uint64_t(first_row(group)) * shape.keys_per_row * sizeof(int32_t);
    }
    uint64_t mask_offset(uint32_t group) const noexcept {
        return uint64_t(first_row(group)) * shape.mask_words() * sizeof(uint32_t);
    }
    uint64_t query_offset(uint32_t group) const noexcept {
        return uint64_t(first_row(group)) * kDdMmeAttnHeads * kDdMmeAttnDim * 2ULL;
    }
};

inline ::ge::ChainOpSpec make_gather_op(const BuildCtx& c, const DdMmeAttnStep& st) {
    const uint32_t count = c.shape.group_keys();
    const uint64_t skip  = c.list_offset(st.group);
    std::vector<::ge::BlockTpcTensor> t = {
        c.bind.k_cache,
        c.bind.win_cache,
        dd_make_tpc_tensor_2d(c.bind.gather_pb_va + skip, ::ge::kTpcDtInt32, count, 1u),
        dd_make_tpc_tensor_2d(c.bind.gather_sl_va + skip, ::ge::kTpcDtInt32, count, 1u),
        dd_make_tpc_tensor_2d(c.S.k_tile[c.bank(st.group)], ::ge::kTpcDtBf16, kDdMmeAttnDim, count),
    };
    return detail_dag::make_tpc_op(c.kernels.gather, std::move(t), {count, 0u /*mode 0: BF16*/}, count,
                                   kDirectDecodeDefaultTpcCores, st.wait_mask, st.signal_slot);
}

inline ::ge::ChainOpSpec make_softmax_op(const BuildCtx& c, const DdMmeAttnStep& st) {
    const uint32_t b = c.bank(st.group), q = c.shape.query_rows(), keys = c.shape.keys_per_row;
    const uint64_t mask_skip = c.mask_offset(st.group);
    std::vector<::ge::BlockTpcTensor> t = {
        dd_make_tpc_tensor_2d(c.S.s_tile[b], ::ge::kTpcDtFp32, keys, q),
        dd_make_tpc_tensor_2d(c.bind.mask_va + mask_skip, ::ge::kTpcDtUint32, c.shape.mask_words(), c.shape.group_rows),
        dd_make_tpc_tensor_2d(c.S.p_tile[b], ::ge::kTpcDtBf16, keys, q),
        dd_make_tpc_tensor_2d(c.S.ml_tile[b], ::ge::kTpcDtFp32, 4u, q),
    };
    // tile_len, k_start, q_start, t_q, t_kv, q_offset, q_per_kv, flags, scale_log2e
    return detail_dag::make_tpc_op(c.kernels.softmax, std::move(t),
                                   {keys, 0u, 0u, c.shape.group_rows, keys, 0u, kDdMmeAttnHeads, 0u,
                                    c.bind.scale_log2e_bits},
                                   dd_tpc_padded_grid_for_24_cores(q), kDirectDecodeDefaultTpcCores,
                                   st.wait_mask, st.signal_slot);
}

inline ::ge::ChainOpSpec make_merge_op(const BuildCtx& c, const DdMmeAttnStep& st) {
    const uint32_t b = c.bank(st.group), q = c.shape.query_rows();
    const ::ge::BlockTpcTensor idle = dd_make_tpc_tensor_2d(c.S.ml_acc[b], ::ge::kTpcDtFp32, 1u, 1u);
    std::vector<::ge::BlockTpcTensor> t = {
        dd_make_tpc_tensor_2d(c.S.o_tile[b], ::ge::kTpcDtFp32, kDdMmeAttnDim, q),
        dd_make_tpc_tensor_2d(c.S.ml_tile[b], ::ge::kTpcDtFp32, 4u, q),
        dd_make_tpc_tensor_2d(c.S.o_acc[b], ::ge::kTpcDtFp32, kDdMmeAttnDim, q),
        dd_make_tpc_tensor_2d(c.S.ml_acc[b], ::ge::kTpcDtFp32, 2u, q),
        c.bind.out,
        idle,
        c.bind.attn_sink,
        idle,
    };
    const uint32_t flags = kDdMmeAttnFlagReset | kDdMmeAttnFlagFinal | kDdMmeAttnFlagSink;
    return detail_dag::make_tpc_op(c.kernels.merge, std::move(t),
                                   {kDdMmeAttnMergeMode, flags, 0u, 0u, kDdMmeAttnHeads, c.first_row(st.group), 0u,
                                    c.shape.rows, 0u, 0u, 0u, 0u, 0u},
                                   dd_tpc_padded_grid_for_24_cores(q), kDirectDecodeDefaultTpcCores,
                                   st.wait_mask, st.signal_slot);
}

inline ::ge::ChainOpSpec make_step_op(const BuildCtx& c, const DdMmeAttnStep& st,
                                      const ::ge::MmeDescriptorTemplate* qk, const ::ge::MmeDescriptorTemplate* pv) {
    const uint32_t b = c.bank(st.group);
    const uint64_t q_skip = c.query_offset(st.group);
    switch (st.kind) {
        case DdMmeAttnStepKind::kGather:  return make_gather_op(c, st);
        case DdMmeAttnStepKind::kSoftmax: return make_softmax_op(c, st);
        case DdMmeAttnStepKind::kMerge:   return make_merge_op(c, st);
        case DdMmeAttnStepKind::kMmeQk:
            return detail_dag::make_mme_op(qk, c.bind.q_va + q_skip, c.S.k_tile[b], c.S.s_tile[b], st.wait_mask,
                                           st.signal_slot);
        case DdMmeAttnStepKind::kMmePv:   break;
    }
    return detail_dag::make_mme_op(pv, c.S.p_tile[b], c.S.k_tile[b], c.S.o_tile[b], st.wait_mask, st.signal_slot);
}

// The engine's tag of a base VA that still holds its Host-ECB sentinel, else kNone.
inline EcbPatchTag sentinel_va_tag(uint64_t va, EcbPatchTag tag) noexcept {
    return va == make_ecb_sentinel_va(tag) ? tag : EcbPatchTag::kNone;
}

inline EcbPatchTag sentinel_tag(const ::ge::BlockTpcTensor& t, EcbPatchTag tag) noexcept {
    return sentinel_va_tag(dd_tensor_va(t), tag);
}

inline void record_patch_sites(const BuildCtx& c, const DdMmeAttnStep& st, uint32_t op,
                               std::vector<DdMmeAttnPatchSite>& out) {
    using R = DdMmeAttnPatchRole;
    auto add = [&](uint8_t index, R role, uint64_t offset = 0ULL, EcbPatchTag tag = EcbPatchTag::kNone) {
        out.push_back(DdMmeAttnPatchSite{op, index, role, tag, offset});
    };
    switch (st.kind) {
        case DdMmeAttnStepKind::kGather:
            add(0u, R::kKCache, 0ULL, sentinel_tag(c.bind.k_cache, EcbPatchTag::kCompKvAddr));
            add(1u, R::kWinCache, 0ULL, sentinel_tag(c.bind.win_cache, EcbPatchTag::kWinKvAddr));
            add(2u, R::kGatherPb, c.list_offset(st.group),
                sentinel_va_tag(c.bind.gather_pb_va, EcbPatchTag::kDdAttnGatherPbAddr));
            add(3u, R::kGatherSl, c.list_offset(st.group),
                sentinel_va_tag(c.bind.gather_sl_va, EcbPatchTag::kDdAttnGatherSlAddr));
            break;
        case DdMmeAttnStepKind::kMmeQk:   add(0u, R::kQuery, c.query_offset(st.group)); break;
        case DdMmeAttnStepKind::kSoftmax:
            add(1u, R::kMask, c.mask_offset(st.group),
                sentinel_va_tag(c.bind.mask_va, EcbPatchTag::kDdAttnMaskAddr));
            break;
        case DdMmeAttnStepKind::kMerge:
            add(4u, R::kOut); // the whole output tensor; the launch's first query row is its SRF 5
            add(6u, R::kSink);
            break;
        case DdMmeAttnStepKind::kMmePv:   break;
    }
}

inline bool mme_key_is(const ::ge::MmeDescriptorTemplate* t, const ::ge::MmeShapeKey& want) noexcept {
    return t != nullptr && DirectDecodeMmeBank::tmpl_ready(*t) && t->key == want &&
           dd_mme_tmpl_runs_on_both_engines(*t);
}

} // namespace detail_ddattn

class DdBatchedMmeAttn {
public:
    // Why this bucket cannot run its attention on the MME, or nullptr when it can.
    static const char* blocker(const DdMmeAttnShape& shape, const DdMmeAttnSramLayout& S,
                               const DdMmeAttnKernels& kernels, const ::ge::MmeDescriptorTemplate* qk_tmpl,
                               const ::ge::MmeDescriptorTemplate* pv_tmpl, const DdMmeAttnBindings& bind,
                               const DdMmeAttnChainSlots& slots) noexcept {
        if (!shape.valid() || !DdMmeAttnShape::is_bucket(shape.rows)) return "row bucket or key count is not supported";
        if (shape.rows < kDdMmeAttnMinRows) return "rows below 6 keep the TPC attention launch";
        if (!S.ready() || (shape.banks > 1u && S.k_tile[1] == 0ULL)) return "SRAM tiles are not laid out";
        if (S.combined_bytes() > kDirectDecodeMaxSramBytes) return "attention scratch plus tiles exceed 47 MiB";
        if (!kernels.loaded()) {
            return "gather, softmax or merge ELF is not loaded (banz_dsv4_kv_gather_bf16, "
                   "banz_mme_dsa_softmax_bf16, banz_mme_prefill_flash_sink_bf16)";
        }
        if (!detail_ddattn::mme_key_is(qk_tmpl, shape.qk_key())) {
            return "MME QK BGEMM template [rows][16, 512] x [512, keys] BF16 -> FP32 is missing from the cache";
        }
        if (!detail_ddattn::mme_key_is(pv_tmpl, shape.pv_key())) {
            return "MME PV BGEMM template [rows][16, keys] x [keys, 512] BF16 -> FP32 is missing from the cache";
        }
        if (!bind.ready()) return "KV pool, window ring, sink, q, out, key list or mask address is missing";
        if (slots.tpc_slots.empty() || slots.mme_slots.size() < 3u || slots.exit_signal_slot < 0) {
            return "SOB slot plan needs TPC slots, three MME slots and an exit slot";
        }
        return nullptr;
    }

    static bool can_emit(const DdMmeAttnPlan& plan, const DdMmeAttnBindings& bind, const DdMmeAttnChainSlots& slots,
                         std::string* why = nullptr) {
        const char* b = blocker(plan.shape, plan.sram, plan.kernels, plan.qk_tmpl, plan.pv_tmpl, bind, slots);
        if (b != nullptr && why != nullptr) *why = b;
        return b == nullptr;
    }

    // Builds the block for one layer into `out`. False leaves `out` empty and the caller keeps its TPC launch.
    static bool emit_batched_mme_attn(const DdMmeAttnPlan& plan, const DdMmeAttnBindings& bind,
                                      const DdMmeAttnChainSlots& slots, DdMmeAttnChain& out,
                                      std::string* err = nullptr) {
        out = DdMmeAttnChain{};
        if (!can_emit(plan, bind, slots, err)) return false;
        std::vector<DdMmeAttnStep> steps = detail_ddattn::plan_steps(plan.shape.groups());
        if (!detail_ddattn::assign_sob_waits(steps, plan.shape.banks, slots, err)) return false;
        const detail_ddattn::BuildCtx c{plan.shape, plan.sram, plan.kernels, bind};
        out.ops.reserve(steps.size());
        for (size_t i = 0u; i < steps.size(); ++i) {
            out.ops.push_back(detail_ddattn::make_step_op(c, steps[i], plan.qk_tmpl, plan.pv_tmpl));
            detail_ddattn::record_patch_sites(c, steps[i], static_cast<uint32_t>(i), out.patch_sites);
        }
        out.steps = std::move(steps);
        return true;
    }

    // The same from the engine's bound paged attention launch: q at `q_va`, output at `out_va` (`S.q_all`,
    // `S.mla_pv`), key lists and mask from `plan`.
    static bool emit_batched_mme_attn(const DdMmeAttnPlan& plan, const ::ge::TpcLaunchParams& mla_attn,
                                      uint64_t q_va, uint64_t out_va, const DdMmeAttnChainSlots& slots,
                                      DdMmeAttnChain& out, std::string* err = nullptr) {
        DdMmeAttnBindings bind{};
        out = DdMmeAttnChain{};
        if (!DdMmeAttnBindings::from_paged_attn(mla_attn, q_va, out_va, bind, err)) return false;
        bind.gather_pb_va = plan.gather_pb_va;
        bind.gather_sl_va = plan.gather_sl_va;
        bind.mask_va      = plan.mask_va;
        return emit_batched_mme_attn(plan, bind, slots, out, err);
    }
};

// Host side writer of one row's key list in the gather kernel's ABI. Unused entries get `sl = -1` (the kernel
// writes a zero row) and a clear mask bit, so they never reach the softmax.
struct DdMmeAttnKeyLists {
    uint32_t  rows         = 0u;
    uint32_t  keys_per_row = 0u;
    int32_t*  pb           = nullptr; // [rows][keys]
    int32_t*  sl           = nullptr; // [rows][keys]
    uint32_t* mask         = nullptr; // [rows][keys / 32]

    // Window ring entry of chat slot `slot`, as the gather kernel decodes it.
    static constexpr int32_t ring_block(uint32_t slot) noexcept { return ~static_cast<int32_t>(slot); }

    // Writes `count` (block, slot-in-block) pairs as row `row`'s keys. False when they do not fit.
    bool set_row(uint32_t row, const int32_t* blocks, const int32_t* slots_in_block, uint32_t count) const noexcept {
        if (row >= rows || count > keys_per_row || pb == nullptr || sl == nullptr || mask == nullptr) return false;
        const size_t   base  = size_t(row) * keys_per_row;
        const size_t   mbase = size_t(row) * (keys_per_row / 32u);
        for (uint32_t w = 0u; w < keys_per_row / 32u; ++w) mask[mbase + w] = 0u;
        for (uint32_t i = 0u; i < keys_per_row; ++i) {
            const bool live = (i < count) && slots_in_block[i] >= 0;
            pb[base + i]    = live ? blocks[i] : 0;
            sl[base + i]    = live ? slots_in_block[i] : -1;
            if (live) mask[mbase + i / 32u] |= 1u << (i % 32u);
        }
        return true;
    }
};

// ---- CPU reference math ----------------------------------------------------------------------------------------

struct DdMmeAttnRefInput {
    uint32_t        rows  = 0u;
    uint32_t        keys  = 0u;      // keys a row (padded)
    const float*    q     = nullptr; // [rows][16][512]
    const float*    k     = nullptr; // [rows][keys][512], the gathered latents (K and V are the same rows)
    const uint32_t* mask  = nullptr; // [rows][keys / 32]
    const float*    sink  = nullptr; // [16]
    float           scale = 0.0f;
};

struct DdMmeAttnRefOptions {
    bool bf16_tiles = true;  // P and the output go through BF16, as on the card
    bool exp2_poly  = false; // the softmax ELF's degree 3 Remez exp2 instead of the exact one
};

namespace detail_ddattn {

inline float bf16_round(float v) noexcept {
    return direct_bf16_to_f32(direct_f32_to_bf16_rtne(v));
}

inline bool key_live(const DdMmeAttnRefInput& in, uint32_t row, uint32_t key) noexcept {
    return ((in.mask[size_t(row) * (in.keys / 32u) + key / 32u] >> (key % 32u)) & 1u) != 0u;
}

inline float dot512(const float* a, const float* b) noexcept {
    float acc = 0.0f;
    for (uint32_t d = 0u; d < kDdMmeAttnDim; ++d) acc += a[d] * b[d];
    return acc;
}

// 2^x as `banz_mme_dsa_softmax_bf16` evaluates it: nearest-integer split, degree 3 minimax on [-0.5, 0.5].
inline float exp2_remez3(float x) noexcept {
    const float n = std::nearbyint(x);
    const float f = x - n;
    const float p = 9.9992805719e-01f + f * (6.9326096773e-01f + f * (2.4261112511e-01f + f * 5.5171668530e-02f));
    return std::ldexp(p, static_cast<int>(n));
}

// One (row, head) of the paged TPC kernel: online softmax over blocks of 64 keys, the dot scaled after the sum,
// BF16 probabilities into PV with the FP32 sum of the unrounded ones, sink added once, then o / l.
inline void direct_head(const DdMmeAttnRefInput& in, uint32_t row, uint32_t head, bool bf16, float* out) {
    const float* q = in.q + (size_t(row) * kDdMmeAttnHeads + head) * kDdMmeAttnDim;
    std::array<float, kDdMmeAttnDim> o{};
    std::vector<float> s(64u);
    float m = -1.0e30f, l = 0.0f;
    for (uint32_t k0 = 0u; k0 < in.keys; k0 += 64u) {
        float m_new = m;
        for (uint32_t j = 0u; j < 64u; ++j) {
            const bool live = key_live(in, row, k0 + j);
            s[j] = live ? in.scale * dot512(q, in.k + (size_t(row) * in.keys + k0 + j) * kDdMmeAttnDim) : -1.0e30f;
            m_new = std::max(m_new, s[j]);
        }
        const float shrink = std::exp(m - m_new);
        l *= shrink;
        for (float& v : o) v *= shrink;
        for (uint32_t j = 0u; j < 64u; ++j) {
            if (s[j] <= -1.0e30f) continue;
            const float  p  = std::exp(s[j] - m_new);
            const float  pw = bf16 ? bf16_round(p) : p;
            const float* kv = in.k + (size_t(row) * in.keys + k0 + j) * kDdMmeAttnDim;
            l += p;
            for (uint32_t d = 0u; d < kDdMmeAttnDim; ++d) o[d] += pw * kv[d];
        }
        m = m_new;
    }
    l += std::exp(in.sink[head] - m);
    for (uint32_t d = 0u; d < kDdMmeAttnDim; ++d) {
        const float v = (l > 0.0f && m > -1.0e30f) ? o[d] / l : 0.0f;
        out[d] = bf16 ? bf16_round(v) : v;
    }
}

// One (row, head) of the MME pipeline: S = q K^T, log2 space softmax over the row's tile, P to BF16, O = P K, and
// the finalize with the sink.
inline void batched_head(const DdMmeAttnRefInput& in, uint32_t row, uint32_t head, const DdMmeAttnRefOptions& opt,
                         float* out) {
    const float* q    = in.q + (size_t(row) * kDdMmeAttnHeads + head) * kDdMmeAttnDim;
    const float  sl2e = in.scale * kDdMmeAttnLog2e;
    std::vector<float> s(in.keys, -1.0e30f);
    float m2 = -1.0e30f;
    for (uint32_t j = 0u; j < in.keys; ++j) {
        if (!key_live(in, row, j)) continue;
        s[j] = dot512(q, in.k + (size_t(row) * in.keys + j) * kDdMmeAttnDim) * sl2e;
        m2   = std::max(m2, s[j]);
    }
    std::array<float, kDdMmeAttnDim> o{};
    float l = 0.0f;
    for (uint32_t j = 0u; j < in.keys; ++j) {
        if (s[j] <= -1.0e30f) continue;
        const float  p  = opt.exp2_poly ? exp2_remez3(s[j] - m2) : std::exp2(s[j] - m2);
        const float  pw = opt.bf16_tiles ? bf16_round(p) : p;
        const float* kv = in.k + (size_t(row) * in.keys + j) * kDdMmeAttnDim;
        l += p;
        for (uint32_t d = 0u; d < kDdMmeAttnDim; ++d) o[d] += pw * kv[d];
    }
    l += std::exp2(in.sink[head] * kDdMmeAttnLog2e - m2);
    for (uint32_t d = 0u; d < kDdMmeAttnDim; ++d) {
        const float v = (l > 0.0f && m2 > -1.0e30f) ? o[d] / l : 0.0f;
        out[d] = opt.bf16_tiles ? bf16_round(v) : v;
    }
}

} // namespace detail_ddattn

// `out` `[rows][16][512]`: what the paged TPC attention launch computes for the same keys.
inline void dd_mme_attn_reference_direct(const DdMmeAttnRefInput& in, bool bf16, std::vector<float>& out) {
    out.assign(size_t(in.rows) * kDdMmeAttnHeads * kDdMmeAttnDim, 0.0f);
    for (uint32_t r = 0u; r < in.rows; ++r) {
        for (uint32_t h = 0u; h < kDdMmeAttnHeads; ++h) {
            detail_ddattn::direct_head(in, r, h, bf16, out.data() + (size_t(r) * kDdMmeAttnHeads + h) * kDdMmeAttnDim);
        }
    }
}

// `out` `[rows][16][512]`: what the batched MME block computes, group by group as the chain runs it.
inline void dd_mme_attn_reference_batched(const DdMmeAttnRefInput& in, const DdMmeAttnShape& shape,
                                          const DdMmeAttnRefOptions& opt, std::vector<float>& out) {
    out.assign(size_t(in.rows) * kDdMmeAttnHeads * kDdMmeAttnDim, 0.0f);
    for (uint32_t g = 0u; g < shape.groups(); ++g) {
        for (uint32_t r = g * shape.group_rows; r < (g + 1u) * shape.group_rows; ++r) {
            for (uint32_t h = 0u; h < kDdMmeAttnHeads; ++h) {
                detail_ddattn::batched_head(in, r, h, opt,
                                            out.data() + (size_t(r) * kDdMmeAttnHeads + h) * kDdMmeAttnDim);
            }
        }
    }
}

} // namespace banz::dsv41

#endif // BANZ_DSV41_DD_MME_ATTN_HPP
