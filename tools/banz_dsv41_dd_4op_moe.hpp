// SPDX-License-Identifier: Apache-2.0
// Double-buffered routed MoE chain builder for DeepSeek V4.1 1214 Direct Decode, rows >= 24
// (`tools/banz_dsv41_dd_4op_moe.hpp`, `Dd4OpDoubleBufMoe`).
//
// The engine's chain (`detail_dag::build_rmw_moe_chain_ops`) keeps one `w13` SRAM tile, so per expert the TPCs wait
// for the `w13` MME before they may unpack the next expert, and the MME waits for Mode 1. This builder gives `w13`
// two SRAM banks, `bank[k & 1]`, so the unpack of one expert runs while the MME still reads the other bank. It emits
// four launches an expert from the kernels and MME templates the engine already loads:
//   U(k)  `banz_dsv4_dec_rmw_2op_f8` Mode 0: gather x + unpack contiguous w1||w3 -> bank[k & 1] (+ one ScatterAdd)
//   A(k)  MME w13: x_tile x bank -> gu_raw
//   V(k)  `banz_dsv4_dec_rmw_2op_f8` Mode 1: SwiGLU + FP8 quant + unpack w2 (+ one ScatterAdd)
//   B(k)  MME w2: hq_tile x w2 -> out_raw
// and the engine's own closing launch (Mode 2 send, or a Mode 0 ScatterAdd for a chunk that is not the layer's last).
//
// Two SRAM layouts, both checked against the 47 MiB cap:
//   - EP4 (intermediate 2304): four 11.25 MiB slots are all that fit (46.64 MiB with the cap 32 tiles, byte for byte
//     the engine's `DirectDecodeRmwSramLayout`). Bank b is two slots; `w2(k)` is unpacked over the first half of
//     `bank[k & 1]` once the `w13(k)` MME has read it. Experts run in pairs: U U A A V V B B.
//   - TP4 (intermediate 576): two `w13` banks and two `w2` banks of their own (16.9 MiB plus tiles). Experts
//     alternate: U(k+1) A(k+1) V(k) B(k). This layout is built and tested as a chain only. The engine runs a
//     TP4-sharded pack on its own 4-slot layout instead (`emit_double_buf_rmw_chunk` below: the same paired
//     schedule as EP4 with 576 wide tiles, one route set of 96 experts a chunk).
// Every wait is derived from the buffers a launch reads and writes (`DdSobWaitPlanner`), and a chain the planner
// cannot prove free of buffer hazards is not emitted. `engine/tests/test_dsv41_dd_mme_attn_and_4op.cpp` runs the
// emitted descriptors on a model of the card; that model takes the kernel's per-TPC work split as given, the same
// way the planner does.
//
// Limits, all fail closed (`blocker()` names the reason and the engine keeps its own chain):
//   - Needs a pack whose `w1` and `w3` are back to back with one expert stride (tools/banz_dsv41_repack_tp4_moe.py
//     `--contig-w13-only`); per-expert `.bnzw` VA patching is refused.
//   - TP4 needs two things, each vouched for by a `Dd4OpKernelCaps` flag. A Mode 1 that takes an intermediate
//     ending in a 64 wide tail (`kernels/src/banz_dsv4_dec_rmw_2op_f8.c` does: `has_tail64` in SwiGLU and in the
//     `w2` unpack; an ELF built before that returns early and must not be vouched for). And channel code and scale
//     tables built for the sharded experts (`MoeChanScaleTable` at 384 experts x 576: `w_up_code_stride == 576`).
//     On a card TP4 is not bit equal to EP4 (the SwiGLU output is quantized per row over 576 values a rank).
//   - Rows below 24 keep the engine's chain (`BANZ_DSV41_DD_4OP_MOE=1` opts rows >= 24 in).
//
// Include note: the engine header is included ahead of this file's guard on purpose. `banz_dsv41_direct_decode.hpp`
// may include this file from its middle (right after `detail_dag::mme_sob_bit`, with its namespaces closed around
// the include); `#pragma once` there turns the include below into nothing and the body lands where the types it
// needs are complete, whichever of the two headers a source file names first.

#include "banz_dsv41_direct_decode.hpp"

#ifndef BANZ_DSV41_DD_4OP_MOE_HPP
#define BANZ_DSV41_DD_4OP_MOE_HPP

namespace banz::dsv41 {

inline constexpr const char* kEnvDd4OpMoe         = "BANZ_DSV41_DD_4OP_MOE";
inline constexpr uint32_t    kDd4OpMinRows        = kDirectDecodeTwoTierMinRows;
inline constexpr uint32_t    kDd4OpMaxChunkExperts = 256u;
inline constexpr uint32_t    kDd4OpTpcSobSlots    = 16u;
inline constexpr uint32_t    kDd4OpMmeSobSlots    = 8u;

// Opt-in ("0" default): rows >= 24 build their routed MoE chunks with the double-buffered `w13` schedule.
inline bool dd_4op_moe_on() noexcept {
    return dd_env_flag(kEnvDd4OpMoe, false);
}

// The routed expert shape one rank holds.
struct Dd4OpGeometry {
    uint32_t hidden        = 5120u;
    uint32_t inter         = 2304u; // 2304 on an EP4 pack, 576 on a TP4-sharded one
    uint32_t local_experts = 96u;   // 96 on an EP4 pack, 384 on a TP4-sharded one
    float    swiglu_limit  = 10.0f;
    bool     tp_sharded    = false; // every rank holds a slice of every expert

    static Dd4OpGeometry ep4(const DirectDecodeDims& d) noexcept {
        return Dd4OpGeometry{d.hidden_size, d.moe_inter, d.local_experts, d.swiglu_limit, false};
    }
    static Dd4OpGeometry tp4(const DirectDecodeDims& d) noexcept {
        return Dd4OpGeometry{d.hidden_size, d.moe_inter / std::max(1u, d.world_size), d.num_routed_experts,
                             d.swiglu_limit, true};
    }
    // What one chunk of the engine addresses on the pack `d` describes: the experts of one route set (96) at the
    // rank's intermediate, 2304 on an EP4 pack and 576 on a TP4-sharded one.
    static Dd4OpGeometry route_set(const DirectDecodeDims& d) noexcept {
        return Dd4OpGeometry{d.hidden_size, d.rank_moe_inter(), d.local_experts, d.swiglu_limit, d.moe_tp_sharded};
    }
    constexpr uint64_t w2_fp8_bytes() const noexcept { return w1_fp8_bytes(); }       // [inter, hidden] FP8
    constexpr uint64_t w13_bf16_bytes() const noexcept { return 2ULL * w13_fp8_bytes(); }
    constexpr uint64_t w1_fp8_bytes() const noexcept { return uint64_t(inter) * hidden; }
    constexpr uint64_t w13_fp8_bytes() const noexcept { return 2ULL * w1_fp8_bytes(); }
    constexpr bool     inter_tail64() const noexcept { return (inter % 256u) != 0u; }
    constexpr bool     valid() const noexcept {
        return hidden >= 256u && (hidden % 256u) == 0u && inter >= 64u && (inter % 64u) == 0u && local_experts > 0u;
    }
};

// What the caller vouches for. Both are needed for a TP4-sharded geometry: an ELF built before the 64 wide tail
// stops at intermediates of n x 256, and the channel code and scale tables (`cc13`, `cs13`, `cc2`, `cs2`) must have
// been built for the sharded experts at the rank's intermediate.
struct Dd4OpKernelCaps {
    bool mode1_inter_tail64 = false; // Mode 1 SwiGLU and the `w2` unpack take an intermediate that is not n x 256
    bool tp_channel_tables  = false; // the four channel tables are built `[2 x inter | hidden, local_experts]`

    // The engine's own word for the pack `d` and the kernels `kb`.
    static Dd4OpKernelCaps of(const DirectDecodeDims& d, const DirectDecodeKernelBank& kb) noexcept {
        return Dd4OpKernelCaps{kb.rmw_inter_tail64, d.moe_tp_sharded};
    }
};

// Two `w13` banks, two `w2` banks and the double-buffered activation tiles of one cap tier.
struct Dd4OpSramLayout {
    uint64_t base            = 0ULL;
    uint64_t total_bytes     = 0ULL;
    uint32_t cap_max         = 0u;
    bool     w2_overlays_w13 = false; // `w2_bank[b] == w13_bank[b]`: no room for `w2` banks of their own

    uint64_t w13_bank[2] = {0ULL, 0ULL}; // [H, 2 * I] FP8_143, w1 then w3
    uint64_t w2_bank[2]  = {0ULL, 0ULL}; // [I, H] FP8_143
    uint64_t x_tile[2]   = {0ULL, 0ULL}; // [H, cap] FP8_143
    uint64_t xs_tile[2]  = {0ULL, 0ULL}; // [cap] FP32
    uint64_t hq_tile[2]  = {0ULL, 0ULL}; // [I, cap] FP8_143
    uint64_t hs_tile[2]  = {0ULL, 0ULL}; // [cap] FP32
    uint64_t gu_raw[2]   = {0ULL, 0ULL}; // [2 * I, cap] BF16
    uint64_t out_raw[2]  = {0ULL, 0ULL}; // [H, cap] BF16

    std::vector<SramRegion> regions;

    bool ready() const noexcept { return w13_bank[0] != 0ULL && w13_bank[1] != 0ULL && out_raw[1] != 0ULL; }

    // Bytes of the twelve activation tiles, each rounded to the arena's 256 B lines.
    static uint64_t tile_bytes(uint32_t cap, const Dd4OpGeometry& g) noexcept {
        const uint64_t c = cap;
        const uint64_t one = dd_align_up(c * g.hidden, 256ULL) + dd_align_up(c * 4ULL, 256ULL) * 2ULL +
                             dd_align_up(c * g.inter, 256ULL) + dd_align_up(c * 4ULL * g.inter, 256ULL) +
                             dd_align_up(c * 2ULL * g.hidden, 256ULL);
        return 2ULL * one;
    }

    // Lays the banks out from `sram_base`. `w2` gets its own banks when they fit under the cap; else it shares.
    static bool build(uint64_t sram_base, uint64_t sram_total_bytes, uint32_t cap_max, const Dd4OpGeometry& g,
                      Dd4OpSramLayout& out, std::string* err = nullptr) {
        if (!g.valid() || cap_max == 0u || sram_total_bytes <= kDirectDecodeSramReservedBottom) {
            if (err != nullptr) *err = "Dd4OpSramLayout: bad geometry, cap or SRAM window";
            return false;
        }
        const uint64_t budget = std::min<uint64_t>(sram_total_bytes - kDirectDecodeSramReservedBottom,
                                                   kDirectDecodeMaxSramBytes);
        SramArenaBuilder ab(sram_base + kDirectDecodeSramReservedBottom, budget);
        Dd4OpSramLayout  s{};
        s.base            = ab.base();
        s.cap_max         = cap_max;
        s.w2_overlays_w13 = 2ULL * g.w13_fp8_bytes() + 2ULL * g.w1_fp8_bytes() + tile_bytes(cap_max, g) > budget;
        s.w13_bank[0]     = ab.alloc("w13_bank0", g.w13_fp8_bytes());
        s.w13_bank[1]     = ab.alloc("w13_bank1", g.w13_fp8_bytes());
        s.w2_bank[0]      = s.w2_overlays_w13 ? s.w13_bank[0] : ab.alloc("w2_bank0", g.w1_fp8_bytes());
        s.w2_bank[1]      = s.w2_overlays_w13 ? s.w13_bank[1] : ab.alloc("w2_bank1", g.w1_fp8_bytes());
        alloc_tiles(ab, cap_max, g, s);
        if (!ab.validate(err)) return false;
        s.total_bytes = ab.used_bytes();
        s.regions     = ab.regions();
        out           = std::move(s);
        return true;
    }

    // The engine's own 4-slot layout seen as two banks: slots 0..1 and 2..3, `w2` over each bank's first slot.
    static bool from_rmw_layout(const DirectDecodeRmwSramLayout& S, const Dd4OpGeometry& g, Dd4OpSramLayout& out,
                                std::string* err = nullptr) {
        const uint64_t slot = g.w1_fp8_bytes();
        if (S.rmw_slot[0] == 0ULL || S.rmw_slot[1] != S.rmw_slot[0] + slot || S.rmw_slot[3] != S.rmw_slot[2] + slot) {
            if (err != nullptr) *err = "Dd4OpSramLayout: rmw_slot[0..1] and rmw_slot[2..3] must each be contiguous";
            return false;
        }
        Dd4OpSramLayout s{};
        s.base            = S.base;
        s.total_bytes     = S.total_bytes;
        s.cap_max         = S.cap_max;
        s.w2_overlays_w13 = true;
        for (uint32_t b = 0u; b < 2u; ++b) {
            s.w13_bank[b] = S.rmw_slot[2u * b];
            s.w2_bank[b]  = S.rmw_slot[2u * b];
            s.x_tile[b]   = S.x_tile[b];
            s.xs_tile[b]  = S.xs_tile[b];
            s.hq_tile[b]  = S.hq_tile[b];
            s.hs_tile[b]  = S.hs_tile[b];
            s.gu_raw[b]   = S.gu_raw[b];
            s.out_raw[b]  = S.out_raw[b];
        }
        s.regions = S.regions;
        out       = std::move(s);
        return true;
    }

private:
    // Same order as `DirectDecodeRmwSramLayout::build`, so an EP4 layout lands on the engine's addresses.
    static void alloc_tiles(SramArenaBuilder& ab, uint32_t cap, const Dd4OpGeometry& g, Dd4OpSramLayout& s) {
        const uint64_t c = cap;
        s.x_tile[0]  = ab.alloc("x_tile_0", c * g.hidden);
        s.x_tile[1]  = ab.alloc("x_tile_1", c * g.hidden);
        s.xs_tile[0] = ab.alloc("xs_tile_0", c * 4ULL);
        s.xs_tile[1] = ab.alloc("xs_tile_1", c * 4ULL);
        s.hq_tile[0] = ab.alloc("hq_tile_0", c * g.inter);
        s.hq_tile[1] = ab.alloc("hq_tile_1", c * g.inter);
        s.hs_tile[0] = ab.alloc("hs_tile_0", c * 4ULL);
        s.hs_tile[1] = ab.alloc("hs_tile_1", c * 4ULL);
        s.gu_raw[0]  = ab.alloc("gu_raw_0", c * 2ULL * g.inter * 2ULL);
        s.gu_raw[1]  = ab.alloc("gu_raw_1", c * 2ULL * g.inter * 2ULL);
        s.out_raw[0] = ab.alloc("out_raw_0", c * g.hidden * 2ULL);
        s.out_raw[1] = ab.alloc("out_raw_1", c * g.hidden * 2ULL);
    }
};

// The per-layer addresses a chunk reads. `sentinels()` stamps the engine's Host-ECB sentinels, so the image is
// patched per layer by the engine's own scanner and `EcbPatchValues`; real addresses build a fixed chain.
struct Dd4OpLayerVas {
    uint64_t pk13              = 0ULL; // U8  [H/2, 2I, E]  packed w1||w3
    uint64_t st13              = 0ULL; // U8  [H/32, 2I, E] UE8M0 scales
    uint64_t cc13              = 0ULL; // U8  [2I, E]       channel codes
    uint64_t cs13              = 0ULL; // F32 [2I, E]       channel scales
    uint64_t pk2               = 0ULL; // U8  [I/2, H, E]   packed w2
    uint64_t st2               = 0ULL; // U8  [I/32, H, E]
    uint64_t cc2               = 0ULL; // U8  [H, E]
    uint64_t cs2               = 0ULL; // F32 [H, E]
    uint64_t shared_down_scale = 0ULL; // F32 [H]
    uint64_t meta              = 0ULL; // I32 [cap + 1, slots]
    uint64_t tok_w             = 0ULL; // F32 [cap, slots]
    uint64_t fin_dst           = 0ULL; // BF16 [H, rows] AllReduce send buffer
    bool     patched           = false;

    static Dd4OpLayerVas sentinels() noexcept {
        Dd4OpLayerVas v{};
        v.pk13              = make_ecb_sentinel_va(EcbPatchTag::kFp4Pk13Addr);
        v.st13              = make_ecb_sentinel_va(EcbPatchTag::kFp4St13Addr);
        v.cc13              = make_ecb_sentinel_va(EcbPatchTag::kFp4Cc13Addr);
        v.cs13              = make_ecb_sentinel_va(EcbPatchTag::kFp4Cs13Addr);
        v.pk2               = make_ecb_sentinel_va(EcbPatchTag::kFp4Pk2Addr);
        v.st2               = make_ecb_sentinel_va(EcbPatchTag::kFp4St2Addr);
        v.cc2               = make_ecb_sentinel_va(EcbPatchTag::kFp4Cc2Addr);
        v.cs2               = make_ecb_sentinel_va(EcbPatchTag::kFp4Cs2Addr);
        v.shared_down_scale = make_ecb_sentinel_va(EcbPatchTag::kSharedDownScaleAddr);
        v.meta              = make_ecb_sentinel_va(EcbPatchTag::kRmwMetaAddr);
        v.tok_w             = make_ecb_sentinel_va(EcbPatchTag::kRmwWeightAddr);
        v.fin_dst           = make_ecb_sentinel_va(EcbPatchTag::kFinDstAddr);
        v.patched           = true;
        return v;
    }
};

struct Dd4OpChunkRequest {
    uint32_t k_exp                  = 0u; // experts in this chunk (exact-K)
    uint32_t cap                    = kDirectDecodeCapSmall;
    uint32_t total_slots            = kDirectDecodeMaxM8Slots;
    uint32_t start_slot             = 0u;
    uint32_t rows                   = 0u;
    bool     emit_final_bf16        = true; // Mode 2 send; false leaves FP32 in `comm_acc` for the next chunk
    bool     add_shared_in_epilogue = true;
    uint32_t fp4_w13_stride         = 0u; // bytes between two experts in `pk13`; 0 means back to back per tensor
                                          // kind, as `build_rmw_moe_chain_ops` takes it (no `.bnzw` pack is)
    uint32_t fp4_s13_stride         = 0u;
    uint32_t fp4_w2_stride          = 0u;
    uint32_t fp4_s2_stride          = 0u;
};

enum class Dd4OpStepKind : uint8_t {
    kUnpackW13      = 0u, // TPC Mode 0: gather + unpack w13
    kMmeW13         = 1u,
    kSwigluUnpackW2 = 2u, // TPC Mode 1
    kMmeW2          = 3u,
    kScatterOnly    = 4u, // TPC Mode 0 with no expand
    kEpilogue       = 5u, // TPC Mode 2
};

// One launch of the chunk, in chain order (`ops[i]` is `steps[i]`).
struct Dd4OpStep {
    Dd4OpStepKind kind           = Dd4OpStepKind::kUnpackW13;
    int32_t       expert         = -1; // chunk-local expert this launch unpacks, multiplies or activates
    int32_t       scatter_expert = -1; // chunk-local expert whose `out_raw` this launch adds into `comm_acc`
    uint32_t      wait_mask      = 0u;
    int32_t       signal_slot    = -1;

    constexpr bool is_mme() const noexcept {
        return kind == Dd4OpStepKind::kMmeW13 || kind == Dd4OpStepKind::kMmeW2;
    }
};

// A tensor base address of `ops[op_index]` that holds a Host-ECB sentinel (patched per layer or per chunk).
struct Dd4OpPatchSite {
    uint32_t    op_index     = 0u;
    uint8_t     tensor_index = 0u;
    EcbPatchTag tag          = EcbPatchTag::kNone;
};

struct Dd4OpChunk {
    std::vector<::ge::ChainOpSpec> ops;
    std::vector<Dd4OpStep>         steps;
    std::vector<Dd4OpPatchSite>    patch_sites;
};

// Explicit SOB waits for a block of TPC and MME launches, derived from the SRAM buffers they touch (also used by
// `tools/banz_dsv41_dd_mme_attn.hpp`).
//
// Model, the PreparedChain compiler's explicit-slot semantics: a launch runs on every engine of its group, each
// engine runs its group's launches in chain order, and a wait on a slot holds a launch until every earlier launch
// that signals the slot is complete on all engines. So launch `a` is complete before launch `b` starts when b waits
// for a, or waits for a later launch of a's group, or comes after a launch of its own group for which that holds.
// Two launches of one group need no such proof on a buffer they are both lane-local on (each engine touches the
// same bytes in both, so its own order is enough).
// For every launch the planner finds the launches it must not overlap (the last writer of what it touches and, for
// what it writes, the readers since), waits for the latest of them in the other group, and then requires the
// completion proof for all of them. A missing proof, or a wait whose slot was reused in between, refuses the
// launch. The model needs every launch to run on all engines of its group: 24 TPC boxes, both MME engines
// (`dd_tpc_grid_covers_all_cores`, `dd_mme_tmpl_runs_on_both_engines`).
inline constexpr bool dd_tpc_grid_covers_all_cores(uint32_t grid0) noexcept {
    const uint32_t box = dd_ceil_div(grid0, kDirectDecodeDefaultTpcCores);
    return grid0 > 0u && dd_ceil_div(grid0, box) == kDirectDecodeDefaultTpcCores;
}

inline bool dd_mme_tmpl_runs_on_both_engines(const ::ge::MmeDescriptorTemplate& t) noexcept {
    bool seen[2] = {t.descs.empty(), t.descs.empty()};
    for (const ::ge::MmeEngineDesc& d : t.descs) {
        if (d.engine_id < 2u) seen[d.engine_id] = true;
    }
    return seen[0] && seen[1];
}

class DdSobWaitPlanner {
public:
    static constexpr uint32_t kMaxBuffers = 64u;

    struct Launch {
        bool     is_mme             = false;
        uint64_t reads              = 0ULL; // one bit a buffer
        uint64_t writes             = 0ULL;
        uint64_t lane_local         = 0ULL; // buffers split across the group's engines the same way every time
        uint32_t extra_wait_mask    = 0u;   // waits on launches ahead of the planned block
        int32_t  forced_signal_slot = -1;   // signal this slot instead of the next pooled one
    };
    struct Slots {
        uint32_t wait_mask   = 0u;
        int32_t  signal_slot = -1;
    };

    static std::vector<uint8_t> slot_range(uint32_t first, uint32_t count) {
        std::vector<uint8_t> out(count);
        for (uint32_t i = 0u; i < count; ++i) out[i] = static_cast<uint8_t>(first + i);
        return out;
    }

    DdSobWaitPlanner(std::vector<uint8_t> tpc_pool, std::vector<uint8_t> mme_pool)
        : pool_{std::move(tpc_pool), std::move(mme_pool)} {
        last_writer_.fill(-1);
    }

    size_t size() const noexcept { return nodes_.size(); }

    // True when launch `a` is proven complete on every engine before launch `b` starts on any.
    bool done_before(size_t a, size_t b) const noexcept {
        return a < b && b < nodes_.size() && test(nodes_[b].done, a);
    }

    // Appends the next launch in chain order. `signals` gives it the next pooled slot of its group.
    bool add(const Launch& l, bool signals, Slots& out, std::string* err = nullptr) {
        Node                 node{};
        std::vector<int32_t> must_be_done;
        uint32_t             wait_mask    = l.extra_wait_mask;
        int32_t              latest_other = -1; // complete only once every earlier launch of its group is
        node.launch = l;
        for (int32_t r : requirements(l)) {
            const Node& other = nodes_[static_cast<size_t>(r)];
            if (other.launch.is_mme == l.is_mme && lane_local_pair(other.launch, l)) continue;
            must_be_done.push_back(r);
            if (other.launch.is_mme != l.is_mme) latest_other = std::max(latest_other, r);
        }
        if (latest_other >= 0 && !wait_bit(nodes_[static_cast<size_t>(latest_other)], wait_mask)) {
            return refuse(err, "a wait reaches past the SOB slot reuse window");
        }
        node.done = done_set(l.is_mme, wait_mask);
        for (int32_t r : must_be_done) {
            if (!test(node.done, static_cast<size_t>(r))) {
                return refuse(err, "two launches share a buffer and no wait proves the first complete");
            }
        }
        assign_slot(node, signals);
        track(l, static_cast<int32_t>(nodes_.size()));
        out.wait_mask   = wait_mask;
        out.signal_slot = node.slot;
        nodes_.push_back(std::move(node));
        return true;
    }

private:
    struct Node {
        Launch                launch{};
        int32_t               slot         = -1;
        uint32_t              signal_index = 0u;
        bool                  pooled       = false;
        std::vector<uint64_t> done; // launches complete before this one starts, one bit each
    };

    static bool refuse(std::string* err, const char* why) {
        if (err != nullptr) *err = why;
        return false;
    }
    static bool test(const std::vector<uint64_t>& bits, size_t i) noexcept {
        return (i / 64u) < bits.size() && ((bits[i / 64u] >> (i % 64u)) & 1ULL) != 0ULL;
    }
    static void merge(std::vector<uint64_t>& into, const std::vector<uint64_t>& from) noexcept {
        for (size_t w = 0u; w < std::min(into.size(), from.size()); ++w) into[w] |= from[w];
    }
    static uint32_t slot_bit(const Node& n) noexcept {
        return n.launch.is_mme ? detail_dag::mme_sob_bit(static_cast<uint32_t>(n.slot))
                               : detail_dag::tpc_sob_bit(static_cast<uint32_t>(n.slot));
    }
    static bool lane_local_pair(const Launch& a, const Launch& b) noexcept {
        const uint64_t shared = (a.writes & (b.reads | b.writes)) | (a.reads & b.writes);
        return (shared & ~(a.lane_local & b.lane_local)) == 0ULL;
    }

    // The earlier launches `l` must not overlap: last writers of what it touches, readers of what it overwrites.
    std::vector<int32_t> requirements(const Launch& l) const {
        std::vector<int32_t> req;
        for (uint32_t b = 0u; b < kMaxBuffers; ++b) {
            const uint64_t bit = 1ULL << b;
            if (((l.reads | l.writes) & bit) == 0ULL) continue;
            if (last_writer_[b] >= 0) req.push_back(last_writer_[b]);
            if ((l.writes & bit) != 0ULL) req.insert(req.end(), readers_[b].begin(), readers_[b].end());
        }
        std::sort(req.begin(), req.end());
        req.erase(std::unique(req.begin(), req.end()), req.end());
        return req;
    }

    bool wait_bit(const Node& dep, uint32_t& mask) const noexcept {
        const uint32_t g = dep.launch.is_mme ? 1u : 0u;
        if (dep.slot < 0) return false;
        if (dep.pooled && signals_[g] - dep.signal_index > pool_[g].size()) return false;
        mask |= slot_bit(dep);
        return true;
    }

    // Everything complete before a launch of group `is_mme` with `wait_mask` starts, per the model above.
    std::vector<uint64_t> done_set(bool is_mme, uint32_t wait_mask) const {
        const size_t          n = nodes_.size();
        std::vector<uint64_t> done(n / 64u + 1u, 0ULL);
        for (size_t i = n; i-- > 0u;) {
            if (nodes_[i].launch.is_mme != is_mme) continue;
            merge(done, nodes_[i].done);
            break;
        }
        for (size_t i = 0u; i < n; ++i) {
            const Node& waited = nodes_[i];
            if (waited.slot < 0 || (wait_mask & slot_bit(waited)) == 0u) continue;
            merge(done, waited.done);
            for (size_t j = 0u; j <= i; ++j) {
                if (nodes_[j].launch.is_mme == waited.launch.is_mme) done[j / 64u] |= 1ULL << (j % 64u);
            }
        }
        return done;
    }

    void assign_slot(Node& node, bool signals) noexcept {
        const uint32_t g = node.launch.is_mme ? 1u : 0u;
        if (node.launch.forced_signal_slot >= 0) {
            node.slot = node.launch.forced_signal_slot;
            return;
        }
        if (!signals || pool_[g].empty()) return;
        node.pooled       = true;
        node.signal_index = signals_[g];
        node.slot         = pool_[g][signals_[g] % pool_[g].size()];
        ++signals_[g];
    }

    void track(const Launch& l, int32_t idx) {
        for (uint32_t b = 0u; b < kMaxBuffers; ++b) {
            const uint64_t bit = 1ULL << b;
            if ((l.writes & bit) != 0ULL) {
                last_writer_[b] = idx;
                readers_[b].clear();
            } else if ((l.reads & bit) != 0ULL) {
                readers_[b].push_back(idx);
            }
        }
    }

    std::array<std::vector<uint8_t>, 2>              pool_;
    std::array<uint32_t, 2>                          signals_{0u, 0u};
    std::array<int32_t, kMaxBuffers>                 last_writer_{};
    std::array<std::vector<int32_t>, kMaxBuffers>    readers_{};
    std::vector<Node>                                nodes_;
};

namespace detail_dd4op {

// SRAM buffers a launch reads or writes, one bit each (`base + bank`).
inline constexpr uint32_t kBufW13Lo = 0u;
inline constexpr uint32_t kBufW13Hi = 2u;
inline constexpr uint32_t kBufW2    = 4u;
inline constexpr uint32_t kBufX     = 6u;
inline constexpr uint32_t kBufXs    = 8u;
inline constexpr uint32_t kBufGu    = 10u;
inline constexpr uint32_t kBufHq    = 12u;
inline constexpr uint32_t kBufHs    = 14u;
inline constexpr uint32_t kBufOut   = 16u;
inline constexpr uint32_t kBufAcc   = 18u; // `comm_acc`, one buffer for both banks

inline constexpr uint64_t buf_bit(uint32_t base, uint32_t bank) noexcept {
    return 1ULL << (base + (bank & 1u));
}

// What `step` touches. With `overlay`, `w2` of bank b is the first half of `w13` bank b, written by Mode 1 in
// another split than Mode 0 uses, so it is lane-local only when `w2` has banks of its own. Mode 0 gathers and
// Mode 1 activates row m on TPC m % 24; ScatterAdd reads `out_raw` and `hs_tile` from every TPC.
// The lane-local marks restate the loops of `kernels/src/banz_dsv4_dec_rmw_2op_f8.c` (rows `m = tid` step 24 at
// :395 and :641, the unpack's column split at :657, ScatterAdd and the epilogue by column block `cb = tid` step 24
// at :473 and :539). They are read from that source, not derived; a kernel that splits its work another way needs
// them revisited.
inline DdSobWaitPlanner::Launch step_buffers(const Dd4OpStep& step, bool overlay) noexcept {
    const uint32_t b    = static_cast<uint32_t>(std::max(0, step.expert)) & 1u;
    const uint64_t w2   = buf_bit(overlay ? kBufW13Lo : kBufW2, b);
    const uint64_t w13  = buf_bit(kBufW13Lo, b) | buf_bit(kBufW13Hi, b);
    const uint64_t rows = buf_bit(kBufXs, b) | buf_bit(kBufHq, b) | buf_bit(kBufHs, b);
    DdSobWaitPlanner::Launch use{};
    use.is_mme = step.is_mme();
    switch (step.kind) {
        case Dd4OpStepKind::kUnpackW13:
            use.writes     = w13 | buf_bit(kBufX, b) | buf_bit(kBufXs, b);
            use.lane_local = use.writes;
            break;
        case Dd4OpStepKind::kMmeW13:
            use.reads      = w13 | buf_bit(kBufX, b);
            use.writes     = buf_bit(kBufGu, b);
            use.lane_local = use.writes;
            break;
        case Dd4OpStepKind::kSwigluUnpackW2:
            use.reads      = buf_bit(kBufGu, b) | buf_bit(kBufXs, b);
            use.writes     = buf_bit(kBufHq, b) | buf_bit(kBufHs, b) | w2;
            use.lane_local = rows | (overlay ? 0ULL : w2);
            break;
        case Dd4OpStepKind::kMmeW2:
            use.reads      = buf_bit(kBufHq, b) | w2;
            use.writes     = buf_bit(kBufOut, b);
            use.lane_local = use.writes;
            break;
        case Dd4OpStepKind::kScatterOnly:
        case Dd4OpStepKind::kEpilogue:       break;
    }
    if (step.scatter_expert >= 0) {
        const uint32_t sb = static_cast<uint32_t>(step.scatter_expert) & 1u;
        use.reads |= buf_bit(kBufOut, sb) | buf_bit(kBufHs, sb);
    }
    // ScatterAdd and the Mode 2 epilogue update `comm_acc` in place, TPC t owning column blocks t, t + 24, ...
    if (step.scatter_expert >= 0 || step.kind == Dd4OpStepKind::kEpilogue) {
        use.writes     |= buf_bit(kBufAcc, 0u);
        use.lane_local |= buf_bit(kBufAcc, 0u);
    }
    return use;
}

inline Dd4OpStep make_step(Dd4OpStepKind kind, int32_t expert, int32_t scatter_expert = -1) noexcept {
    Dd4OpStep s{};
    s.kind           = kind;
    s.expert         = expert < 0 ? -1 : expert;
    s.scatter_expert = scatter_expert < 0 ? -1 : scatter_expert;
    return s;
}

// Mode 1 writes `hs_tile` of its own bank before its ScatterAdd reads `hs_tile` of the scattered expert, so the two
// must sit in different banks.
inline constexpr bool step_is_sound(const Dd4OpStep& st) noexcept {
    return st.kind != Dd4OpStepKind::kSwigluUnpackW2 || st.scatter_expert < 0 ||
           ((st.scatter_expert ^ st.expert) & 1) != 0;
}

// Shared `w2`: experts in pairs (U U A A V V B B). `out(j)` is added by U(j + 2), which already waits for B(j); the
// odd expert of an odd-sized chunk takes its neighbour's ScatterAdd in its Mode 1.
inline std::vector<Dd4OpStep> plan_overlay_steps(uint32_t k_exp, std::vector<bool>& scattered) {
    using K = Dd4OpStepKind;
    std::vector<Dd4OpStep> s;
    for (int32_t e0 = 0; e0 < static_cast<int32_t>(k_exp); e0 += 2) {
        const bool pair = (e0 + 1 < static_cast<int32_t>(k_exp));
        s.push_back(make_step(K::kUnpackW13, e0, e0 - 2));
        if (pair) s.push_back(make_step(K::kUnpackW13, e0 + 1, e0 - 1));
        s.push_back(make_step(K::kMmeW13, e0));
        if (pair) s.push_back(make_step(K::kMmeW13, e0 + 1));
        s.push_back(make_step(K::kSwigluUnpackW2, e0, pair ? -1 : e0 - 1));
        if (pair) s.push_back(make_step(K::kSwigluUnpackW2, e0 + 1));
        s.push_back(make_step(K::kMmeW2, e0));
        if (pair) s.push_back(make_step(K::kMmeW2, e0 + 1));
    }
    for (const Dd4OpStep& st : s) {
        if (st.scatter_expert >= 0) scattered[static_cast<size_t>(st.scatter_expert)] = true;
    }
    return s;
}

// `w2` banks of their own: U(k + 1) A(k + 1) V(k) B(k), with `out(k - 1)` added by V(k) as in the engine's chain.
inline std::vector<Dd4OpStep> plan_separate_steps(uint32_t k_exp, std::vector<bool>& scattered) {
    using K = Dd4OpStepKind;
    std::vector<Dd4OpStep> s;
    s.push_back(make_step(K::kUnpackW13, 0));
    s.push_back(make_step(K::kMmeW13, 0));
    for (int32_t k = 0; k < static_cast<int32_t>(k_exp); ++k) {
        if (k + 1 < static_cast<int32_t>(k_exp)) {
            s.push_back(make_step(K::kUnpackW13, k + 1));
            s.push_back(make_step(K::kMmeW13, k + 1));
        }
        s.push_back(make_step(K::kSwigluUnpackW2, k, k - 1));
        s.push_back(make_step(K::kMmeW2, k));
        if (k >= 1) scattered[static_cast<size_t>(k - 1)] = true;
    }
    return s;
}

// The launches of one chunk in chain order: the expert pipeline, a ScatterAdd for every expert still pending but
// the last, then the closing launch that adds the last one.
inline std::vector<Dd4OpStep> plan_steps(uint32_t k_exp, bool overlay, bool emit_final_bf16) {
    std::vector<bool>      scattered(k_exp, false);
    std::vector<Dd4OpStep> s = overlay ? plan_overlay_steps(k_exp, scattered) : plan_separate_steps(k_exp, scattered);
    for (int32_t j = 0; j + 1 < static_cast<int32_t>(k_exp); ++j) {
        if (!scattered[static_cast<size_t>(j)]) s.push_back(make_step(Dd4OpStepKind::kScatterOnly, -1, j));
    }
    const Dd4OpStepKind last = emit_final_bf16 ? Dd4OpStepKind::kEpilogue : Dd4OpStepKind::kScatterOnly;
    s.push_back(make_step(last, -1, static_cast<int32_t>(k_exp) - 1));
    return s;
}

// Fills `wait_mask` and `signal_slot` of every step (every launch but the last signals) and proves the chunk free
// of buffer hazards on the way; false names the first step the planner refuses.
inline bool assign_sob_waits(std::vector<Dd4OpStep>& steps, bool overlay, std::string* err) {
    DdSobWaitPlanner planner(DdSobWaitPlanner::slot_range(0u, kDd4OpTpcSobSlots),
                             DdSobWaitPlanner::slot_range(0u, kDd4OpMmeSobSlots));
    for (size_t i = 0u; i < steps.size(); ++i) {
        DdSobWaitPlanner::Slots slots{};
        std::string             why;
        if (!step_is_sound(steps[i])) why = "Mode 1 would scatter its own bank";
        if (why.empty() && !planner.add(step_buffers(steps[i], overlay), i + 1u < steps.size(), slots, &why)) {
            if (why.empty()) why = "refused";
        }
        if (!why.empty()) {
            if (err != nullptr) *err = "Dd4OpDoubleBufMoe: step " + std::to_string(i) + ": " + why;
            return false;
        }
        steps[i].wait_mask   = slots.wait_mask;
        steps[i].signal_slot = slots.signal_slot;
    }
    return true;
}

// Everything the launch builders share.
struct BuildCtx {
    const Dd4OpChunkRequest&        rq;
    const Dd4OpGeometry&            g;
    const Dd4OpSramLayout&          S;
    const DirectDecodeKernelEntry&  kernel;
    const DirectDecodeWorkspaceVas& ws;
    const Dd4OpLayerVas&            va;
    uint32_t                        w13_stride;
    uint32_t                        s13_stride;
    uint32_t                        w2_stride;
    uint32_t                        s2_stride;

    int32_t slot_of(int32_t expert) const noexcept {
        return expert < 0 ? -1 : static_cast<int32_t>(rq.start_slot) + expert;
    }
};

// The three tensors every mode shares at T4, T5 and T7, and the ScatterAdd inputs at T12..T14.
inline void append_meta_and_scatter(const BuildCtx& c, uint32_t sc_bank, std::vector<::ge::BlockTpcTensor>& t,
                                    ::ge::BlockTpcTensor t6, ::ge::BlockTpcTensor t8, ::ge::BlockTpcTensor t9,
                                    ::ge::BlockTpcTensor t10, ::ge::BlockTpcTensor t11) {
    const uint32_t H = c.g.hidden, E = c.g.local_experts, cap = c.rq.cap;
    t.push_back(dd_make_tpc_tensor_2d(c.va.meta, ::ge::kTpcDtInt32, cap + 1u, c.rq.total_slots));
    t.push_back(dd_make_tpc_tensor_2d(c.va.tok_w, ::ge::kTpcDtFp32, cap, c.rq.total_slots));
    t.push_back(t6);
    t.push_back(dd_make_tpc_tensor_2d(c.va.cs2, ::ge::kTpcDtFp32, H, E));
    t.push_back(t8);
    t.push_back(t9);
    t.push_back(t10);
    t.push_back(t11);
    t.push_back(dd_make_tpc_tensor_2d(c.S.out_raw[sc_bank & 1u], ::ge::kTpcDtBf16, H, cap));
    t.push_back(dd_make_tpc_tensor_1d(c.S.hs_tile[sc_bank & 1u], ::ge::kTpcDtFp32, cap));
    t.push_back(dd_make_tpc_tensor_2d(c.ws.comm_acc_f32_va, ::ge::kTpcDtFp32, H, c.rq.rows));
}

inline ::ge::ChainOpSpec finish_tpc_op(const BuildCtx& c, const Dd4OpStep& st, std::vector<::ge::BlockTpcTensor> t,
                                       std::vector<uint32_t> srfs) {
    return detail_dag::make_tpc_op(c.kernel, std::move(t), std::move(srfs), kDirectDecodeDefaultTpcCores,
                                   kDirectDecodeDefaultTpcCores, st.wait_mask, st.signal_slot);
}

// Mode 0: [ScatterAdd(scatter_expert)] + gather x + unpack w1||w3 of `st.expert` into its bank. `st.expert < 0`
// is the engine's ScatterAdd-only launch.
inline ::ge::ChainOpSpec make_mode0_op(const BuildCtx& c, const Dd4OpStep& st) {
    const uint32_t H = c.g.hidden, I = c.g.inter, E = c.g.local_experts, cap = c.rq.cap;
    const uint32_t b   = static_cast<uint32_t>(std::max(0, st.expert)) & 1u;
    const uint32_t scb = static_cast<uint32_t>(std::max(0, st.scatter_expert)) & 1u;
    std::vector<::ge::BlockTpcTensor> t = {
        dd_make_tpc_tensor_3d_strided(c.va.pk13, ::ge::kTpcDtUint8, H / 2u, 2u * I, H / 2u, E, c.w13_stride),
        dd_make_tpc_tensor_3d_strided(c.va.st13, ::ge::kTpcDtUint8, H / 32u, 2u * I, H / 32u, E, c.s13_stride),
        dd_make_tpc_tensor_2d(c.va.cc13, ::ge::kTpcDtUint8, 2u * I, E),
        dd_make_tpc_tensor_2d(c.S.w13_bank[b], ::ge::kTpcDtFp8_143, H, 2u * I),
    };
    append_meta_and_scatter(c, scb, t, dd_make_tpc_tensor_2d(c.va.cs13, ::ge::kTpcDtFp32, 2u * I, E),
                            dd_make_tpc_tensor_2d(c.ws.ffn_x_fp8_va, ::ge::kTpcDtFp8_143, H, c.rq.rows),
                            dd_make_tpc_tensor_1d(c.ws.ffn_x_scale_va, ::ge::kTpcDtFp32, c.rq.rows),
                            dd_make_tpc_tensor_2d(c.S.x_tile[b], ::ge::kTpcDtFp8_143, H, cap),
                            dd_make_tpc_tensor_1d(c.S.xs_tile[b], ::ge::kTpcDtFp32, cap));
    const uint32_t flags = ((st.expert >= 0) ? 1u /*do_gather*/ : 0u) | 4u /*w_in_swiglu*/;
    return finish_tpc_op(c, st, std::move(t),
                         {0u, static_cast<uint32_t>(-1), static_cast<uint32_t>(c.slot_of(st.scatter_expert)),
                          static_cast<uint32_t>(c.slot_of(st.expert)), cap, dd_f32_bits(c.g.swiglu_limit), flags});
}

// Mode 1: SwiGLU + FP8 quant of `st.expert`, [ScatterAdd(scatter_expert)], unpack w2 of `st.expert`.
inline ::ge::ChainOpSpec make_mode1_op(const BuildCtx& c, const Dd4OpStep& st) {
    const uint32_t H = c.g.hidden, I = c.g.inter, E = c.g.local_experts, cap = c.rq.cap;
    const uint32_t b   = static_cast<uint32_t>(st.expert) & 1u;
    const uint32_t scb = (st.scatter_expert >= 0) ? (static_cast<uint32_t>(st.scatter_expert) & 1u) : (b ^ 1u);
    std::vector<::ge::BlockTpcTensor> t = {
        dd_make_tpc_tensor_3d_strided(c.va.pk2, ::ge::kTpcDtUint8, I / 2u, H, I / 2u, E, c.w2_stride),
        dd_make_tpc_tensor_3d_strided(c.va.st2, ::ge::kTpcDtUint8, I / 32u, H, I / 32u, E, c.s2_stride),
        dd_make_tpc_tensor_2d(c.va.cc2, ::ge::kTpcDtUint8, H, E),
        dd_make_tpc_tensor_2d(c.S.w2_bank[b], ::ge::kTpcDtFp8_143, I, H),
    };
    append_meta_and_scatter(c, scb, t, dd_make_tpc_tensor_2d(c.va.cs13, ::ge::kTpcDtFp32, 2u * I, E),
                            dd_make_tpc_tensor_2d(c.S.gu_raw[b], ::ge::kTpcDtBf16, 2u * I, cap),
                            dd_make_tpc_tensor_1d(c.S.xs_tile[b], ::ge::kTpcDtFp32, cap),
                            dd_make_tpc_tensor_2d(c.S.hq_tile[b], ::ge::kTpcDtFp8_143, I, cap),
                            dd_make_tpc_tensor_1d(c.S.hs_tile[b], ::ge::kTpcDtFp32, cap));
    return finish_tpc_op(c, st, std::move(t),
                         {1u, static_cast<uint32_t>(c.slot_of(st.expert)),
                          static_cast<uint32_t>(c.slot_of(st.scatter_expert)),
                          static_cast<uint32_t>(c.slot_of(st.expert)), cap, dd_f32_bits(c.g.swiglu_limit),
                          4u /*w_in_swiglu*/ | 8u /*apply_q32*/});
}

// Mode 2: the engine's epilogue (ScatterAdd + shared_down on the rank that adds it + BF16 send + zero `comm_acc`).
inline ::ge::ChainOpSpec make_mode2_op(const BuildCtx& c, const Dd4OpStep& st) {
    const uint32_t H = c.g.hidden, I = c.g.inter, E = c.g.local_experts, cap = c.rq.cap, rows = c.rq.rows;
    const uint32_t scb   = static_cast<uint32_t>(std::max(0, st.scatter_expert)) & 1u;
    const uint64_t idle  = c.S.w13_bank[1]; // unread in Mode 2 (the engine binds `rmw_slot[2]` here)
    std::vector<::ge::BlockTpcTensor> t = {
        dd_make_tpc_tensor_2d(idle, ::ge::kTpcDtUint8, I / 2u, H),
        dd_make_tpc_tensor_2d(idle, ::ge::kTpcDtUint8, I / 32u, H),
        dd_make_tpc_tensor_2d(c.va.cc2, ::ge::kTpcDtUint8, H, E),
        dd_make_tpc_tensor_2d(idle, ::ge::kTpcDtFp8_143, I, H),
    };
    append_meta_and_scatter(c, scb, t, dd_make_tpc_tensor_1d(c.va.shared_down_scale, ::ge::kTpcDtFp32, H),
                            dd_make_tpc_tensor_2d(c.ws.se_out_hbm_va, ::ge::kTpcDtBf16, H, rows),
                            dd_make_tpc_tensor_1d(c.ws.se_hs_hbm_va, ::ge::kTpcDtFp32, rows),
                            dd_make_tpc_tensor_2d(c.va.fin_dst, ::ge::kTpcDtBf16, H, rows),
                            dd_make_tpc_tensor_1d(c.ws.se_hs_hbm_va, ::ge::kTpcDtFp32, rows));
    const uint32_t flags = 4u /*w_in_swiglu*/ | 64u /*zero_acc*/ |
                           (c.rq.add_shared_in_epilogue ? 32u /*sh_rescale*/ : 16u /*skip_shared*/);
    return finish_tpc_op(c, st, std::move(t),
                         {2u, static_cast<uint32_t>(-1), static_cast<uint32_t>(c.slot_of(st.scatter_expert)),
                          static_cast<uint32_t>(-1), (rows << 16u) | cap, dd_f32_bits(c.g.swiglu_limit), flags});
}

inline ::ge::ChainOpSpec make_step_op(const BuildCtx& c, const Dd4OpStep& st,
                                      const ::ge::MmeDescriptorTemplate* w13_tmpl,
                                      const ::ge::MmeDescriptorTemplate* w2_tmpl) {
    const uint32_t b = static_cast<uint32_t>(std::max(0, st.expert)) & 1u;
    switch (st.kind) {
        case Dd4OpStepKind::kMmeW13:
            return detail_dag::make_mme_op(w13_tmpl, c.S.x_tile[b], c.S.w13_bank[b], c.S.gu_raw[b], st.wait_mask,
                                           st.signal_slot);
        case Dd4OpStepKind::kMmeW2:
            return detail_dag::make_mme_op(w2_tmpl, c.S.hq_tile[b], c.S.w2_bank[b], c.S.out_raw[b], st.wait_mask,
                                           st.signal_slot);
        case Dd4OpStepKind::kSwigluUnpackW2: return make_mode1_op(c, st);
        case Dd4OpStepKind::kEpilogue:       return make_mode2_op(c, st);
        case Dd4OpStepKind::kUnpackW13:
        case Dd4OpStepKind::kScatterOnly:    break;
    }
    return make_mode0_op(c, st);
}

// The sentinel-bearing tensors of one launch (the engine patches them through its scanned `EcbPatchTable`).
inline void record_patch_sites(const Dd4OpStep& st, uint32_t op_index, std::vector<Dd4OpPatchSite>& out) {
    using T = EcbPatchTag;
    auto add = [&](uint8_t tensor, T tag) { out.push_back(Dd4OpPatchSite{op_index, tensor, tag}); };
    if (st.is_mme()) return;
    add(4u, T::kRmwMetaAddr);
    add(5u, T::kRmwWeightAddr);
    add(7u, T::kFp4Cs2Addr);
    if (st.kind == Dd4OpStepKind::kEpilogue) {
        add(2u, T::kFp4Cc2Addr);
        add(6u, T::kSharedDownScaleAddr);
        add(10u, T::kFinDstAddr);
        return;
    }
    const bool mode1 = (st.kind == Dd4OpStepKind::kSwigluUnpackW2);
    add(0u, mode1 ? T::kFp4Pk2Addr : T::kFp4Pk13Addr);
    add(1u, mode1 ? T::kFp4St2Addr : T::kFp4St13Addr);
    add(2u, mode1 ? T::kFp4Cc2Addr : T::kFp4Cc13Addr);
    add(6u, T::kFp4Cs13Addr);
}

inline bool mme_key_is(const ::ge::MmeDescriptorTemplate* t, uint32_t m, uint32_t k, uint32_t n) noexcept {
    return t != nullptr && DirectDecodeMmeBank::tmpl_ready(*t) && t->key.m == m && t->key.k == k && t->key.n == n &&
           t->key.dtype == ::ge::MmeDType::FP8_143 && dd_mme_tmpl_runs_on_both_engines(*t);
}

} // namespace detail_dd4op

class Dd4OpDoubleBufMoe {
public:
    // Why this chunk cannot be built, or nullptr when it can. Nothing is emitted for a blocked chunk.
    static const char* blocker(const Dd4OpChunkRequest& rq, const Dd4OpGeometry& g, const Dd4OpSramLayout& S,
                               const DirectDecodeKernelEntry& kernel, const ::ge::MmeDescriptorTemplate* w13_tmpl,
                               const ::ge::MmeDescriptorTemplate* w2_tmpl, const Dd4OpKernelCaps& caps,
                               bool per_expert_va_patch) noexcept {
        if (!g.valid()) return "geometry: hidden must be n x 256 and the intermediate n x 64";
        if (rq.rows < kDd4OpMinRows) return "rows below 24 keep the engine's single-buffer chain";
        if (rq.k_exp == 0u || rq.k_exp > kDd4OpMaxChunkExperts) return "chunk expert count outside [1, 256]";
        if (rq.start_slot + rq.k_exp > rq.total_slots) return "chunk runs past the route table's slots";
        if (!S.ready()) return "SRAM layout is not built";
        if (rq.cap == 0u || rq.cap > S.cap_max || rq.cap > 128u) return "cap exceeds the SRAM tiles (or the kernel's 128)";
        if (per_expert_va_patch) {
            return "pack is not contiguous w1||w3 with one expert stride (run tools/banz_dsv41_repack_tp4_moe.py)";
        }
        if (!kernel.valid()) return "banz_dsv4_dec_rmw_2op_f8 is not loaded";
        if (g.inter_tail64() && !caps.mode1_inter_tail64) {
            return "banz_dsv4_dec_rmw_2op_f8 Mode 1 refuses an intermediate that is not n x 256 (needs the 64-wide "
                   "tail ELF)";
        }
        if (g.tp_sharded && !caps.tp_channel_tables) {
            return "no channel code and scale tables exist for TP-sharded experts (the session builds them per EP4 "
                   "expert at the full intermediate)";
        }
        if (!detail_dd4op::mme_key_is(w13_tmpl, rq.cap, g.hidden, 2u * g.inter)) {
            return "MME w13 template [cap, hidden] x [hidden, 2 x inter] FP8_143 on both engines is missing from the "
                   "cache";
        }
        if (!detail_dd4op::mme_key_is(w2_tmpl, rq.cap, g.inter, g.hidden)) {
            return "MME w2 template [cap, inter] x [inter, hidden] FP8_143 on both engines is missing from the cache";
        }
        return nullptr;
    }

    static bool can_emit(const Dd4OpChunkRequest& rq, const Dd4OpGeometry& g, const Dd4OpSramLayout& S,
                         const DirectDecodeKernelEntry& kernel, const ::ge::MmeDescriptorTemplate* w13_tmpl,
                         const ::ge::MmeDescriptorTemplate* w2_tmpl, const Dd4OpKernelCaps& caps = {},
                         bool per_expert_va_patch = false, std::string* why = nullptr) {
        const char* b = blocker(rq, g, S, kernel, w13_tmpl, w2_tmpl, caps, per_expert_va_patch);
        if (b != nullptr && why != nullptr) *why = b;
        return b == nullptr;
    }

    // Builds one exact-K chunk into `out` (ops, their steps and the Host-ECB patch sites). False leaves `out` empty.
    static bool emit_double_buf_rmw_chunk(const Dd4OpChunkRequest& rq, const Dd4OpGeometry& g,
                                          const Dd4OpSramLayout& S, const DirectDecodeKernelEntry& kernel,
                                          const ::ge::MmeDescriptorTemplate* w13_tmpl,
                                          const ::ge::MmeDescriptorTemplate* w2_tmpl,
                                          const DirectDecodeWorkspaceVas& ws, const Dd4OpLayerVas& va,
                                          Dd4OpChunk& out, std::string* err = nullptr,
                                          const Dd4OpKernelCaps& caps = {}, bool per_expert_va_patch = false) {
        out = Dd4OpChunk{};
        if (!can_emit(rq, g, S, kernel, w13_tmpl, w2_tmpl, caps, per_expert_va_patch, err)) return false;
        std::vector<Dd4OpStep> steps = detail_dd4op::plan_steps(rq.k_exp, S.w2_overlays_w13, rq.emit_final_bf16);
        if (!detail_dd4op::assign_sob_waits(steps, S.w2_overlays_w13, err)) return false;
        const uint32_t H = g.hidden, I = g.inter;
        const detail_dd4op::BuildCtx c{rq, g, S, kernel, ws, va,
                                       rq.fp4_w13_stride ? rq.fp4_w13_stride : (H / 2u) * (2u * I),
                                       rq.fp4_s13_stride ? rq.fp4_s13_stride : (H / 32u) * (2u * I),
                                       rq.fp4_w2_stride ? rq.fp4_w2_stride : (I / 2u) * H,
                                       rq.fp4_s2_stride ? rq.fp4_s2_stride : (I / 32u) * H};
        out.ops.reserve(steps.size());
        for (size_t i = 0u; i < steps.size(); ++i) {
            out.ops.push_back(detail_dd4op::make_step_op(c, steps[i], w13_tmpl, w2_tmpl));
            if (va.patched) detail_dd4op::record_patch_sites(steps[i], static_cast<uint32_t>(i), out.patch_sites);
        }
        out.steps = std::move(steps);
        return true;
    }
};

// Drop-in for `detail_dag::build_rmw_moe_chain_ops` (same arguments without `use_3op`): the chunk on the engine's
// own 4-slot SRAM layout with Host-ECB sentinels, or an empty vector when the chunk is blocked so the caller keeps
// its single-buffer chain. On a TP4-sharded pack (`d.moe_tp_sharded`) the tiles are 576 wide and a chunk runs the
// experts of one route set; the caps come from the kernel bank (`rmw_inter_tail64`).
inline std::vector<::ge::ChainOpSpec> emit_double_buf_rmw_chunk(uint32_t k_exp, uint32_t cap, uint32_t total_slots,
                                                                uint32_t start_slot, uint32_t rows,
                                                                bool emit_final_bf16, const DirectDecodeDims& d,
                                                                const DirectDecodeRmwSramLayout& S,
                                                                const DirectDecodeKernelBank& kb,
                                                                const ::ge::MmeDescriptorTemplate* w13_tmpl,
                                                                const ::ge::MmeDescriptorTemplate* w2_tmpl,
                                                                const DirectDecodeWorkspaceVas& ws,
                                                                uint32_t fp4_w13_stride = 0u,
                                                                uint32_t fp4_s13_stride = 0u,
                                                                uint32_t fp4_w2_stride = 0u,
                                                                uint32_t fp4_s2_stride = 0u,
                                                                bool per_expert_va_patch = false,
                                                                bool add_shared_in_epilogue = true,
                                                                std::string* why_not = nullptr) {
    const Dd4OpGeometry g = Dd4OpGeometry::route_set(d);
    Dd4OpSramLayout     layout{};
    if (!Dd4OpSramLayout::from_rmw_layout(S, g, layout, why_not)) return {};
    const Dd4OpChunkRequest rq{k_exp, cap, total_slots, start_slot, rows, emit_final_bf16, add_shared_in_epilogue,
                               fp4_w13_stride, fp4_s13_stride, fp4_w2_stride, fp4_s2_stride};
    Dd4OpChunk chunk{};
    if (!Dd4OpDoubleBufMoe::emit_double_buf_rmw_chunk(rq, g, layout, kb.rmw_2op_f8, w13_tmpl, w2_tmpl, ws,
                                                      Dd4OpLayerVas::sentinels(), chunk, why_not,
                                                      Dd4OpKernelCaps::of(d, kb), per_expert_va_patch)) {
        return {};
    }
    return std::move(chunk.ops);
}

} // namespace banz::dsv41

#endif // BANZ_DSV41_DD_4OP_MOE_HPP
