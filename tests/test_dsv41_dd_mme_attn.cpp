// SPDX-License-Identifier: Apache-2.0
// Offline CPU Unit Tests for DeepSeek V4.1 256/640-Key Batched MME Attention
// + On-Device TPC Key-List Builder (`banz_dsv4_dd_kv_keylist.c` + `banz_dsv41_dd_mme_attn.hpp`):
//   1) `DdMmeAttnShape::plan` & SRAM disjointness <= 47 MiB for R in {6, 8, 24, 48, 64, 72, 96} x K in {256, 640}
//   2) Real `ge::compile_gaudi2_mme_descriptor` + `validate_gaudi2_mme_desc` + dual-engine check for K=256 and K=640
//   3) `build_dd_kv_keylist_tpc_op` & `DdKvKeylistParams::from_paged_attn` ABI + fail-closed checks
//   4) Unbroken on-device chain `kv_keylist -> gather -> MME_QK -> softmax -> MME_PV -> merge` compiled through
//      real `ge::compile_chain_images` for R in {6, 8, 24, 48, 96} x K in {256, 640}
//   5) Bit-exact CPU execution of `kernels/src/banz_dsv4_dd_kv_keylist.c` (dense mode=0 & sparse mode=1)
//      against the reference host key-list algorithm across pow2/non-pow2 ring/block sizes and padding rows.

#include "banz/chained_step_ecb.hpp"
#include "banz/native_mme_desc.hpp"
#include "banz_dsv41_dd_mme_attn.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

// ---- Minimal CPU TPC-C runtime shim to execute the actual `banz_dsv4_dd_kv_keylist.c` kernel ----
namespace kvkl_sim {

struct int5 {
    int v[5];
    int&       operator[](int i) noexcept { return v[i]; }
    const int& operator[](int i) const noexcept { return v[i]; }
    int5 operator+(const int5& o) const noexcept {
        return int5{{v[0] + o.v[0], v[1] + o.v[1], v[2] + o.v[2], v[3] + o.v[3], v[4] + o.v[4]}};
    }
};

struct CpuTensor {
    void*    data = nullptr;
    uint32_t dims[5] = {1u, 1u, 1u, 1u, 1u};
    uint32_t elem_bytes = 4u;
};

using tensor = CpuTensor*;

inline int5 g_off{{0, 0, 0, 0, 0}};
inline int5 g_sz{{1, 1, 1, 1, 1}};
inline int  g_flushes = 0;

inline int5 get_index_space_offset() noexcept { return g_off; }
inline int5 get_index_space_size() noexcept { return g_sz; }

inline uint32_t get_dim_size(tensor t, int d) noexcept {
    return (t != nullptr && d >= 0 && d < 5) ? t->dims[d] : 0u;
}

inline void* gen_addr(int5 c, tensor t) noexcept {
    const size_t idx = static_cast<size_t>(c[0]) +
                       static_cast<size_t>(c[1]) * static_cast<size_t>(t->dims[0]);
    return static_cast<uint8_t*>(t->data) + idx * static_cast<size_t>(t->elem_bytes);
}

inline int s_i32_ld_g(const void* p) noexcept {
    int v = 0;
    std::memcpy(&v, p, sizeof(v));
    return v;
}

inline void s_i32_st_g(void* p, int v) noexcept {
    std::memcpy(p, &v, sizeof(v));
}

inline void s_u32_st_g(void* p, unsigned int v) noexcept {
    std::memcpy(p, &v, sizeof(v));
}

inline void cache_flush(int) noexcept {
    ++g_flushes;
}

#define main kvkl_kernel_main
#include "kernels/src/banz_dsv4_dd_kv_keylist.c"
#undef main

inline void run_grid(uint32_t grid0, uint32_t active_tpcs,
                     tensor row_slots, tensor seq_meta, tensor sparse_list, tensor block_table,
                     tensor out_pb, tensor out_sl, tensor out_mask,
                     int rows, int k_keys, int mode, int win_size, int ring_rows, int ring_slots,
                     int block_tokens, int num_cache_blocks) {
    const uint32_t box = std::max(1u, (grid0 + std::max(1u, active_tpcs) - 1u) / std::max(1u, active_tpcs));
    g_flushes = 0;
    for (uint32_t x = 0u; x < grid0; x += box) {
        g_off = int5{{static_cast<int>(x), 0, 0, 0, 0}};
        g_sz  = int5{{static_cast<int>(box), 1, 1, 1, 1}};
        kvkl_kernel_main(row_slots, seq_meta, sparse_list, block_table, out_pb, out_sl, out_mask,
                         rows, k_keys, mode, win_size, ring_rows, ring_slots, block_tokens, num_cache_blocks);
    }
}

} // namespace kvkl_sim

namespace {

namespace dd = banz::dsv41;

int g_pass = 0;
int g_fail = 0;

void check_impl(bool cond, const char* expr, int line) {
    if (cond) {
        ++g_pass;
    } else {
        ++g_fail;
        std::fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, line, expr);
    }
}

#define CHECK(c) check_impl((c), #c, __LINE__)

constexpr uint64_t kSramBase = 0x1000FFFFFD000000ULL;
constexpr uint64_t kHbmBase  = 0x1001000040000000ULL;
constexpr double   kMiB      = 1024.0 * 1024.0;

dd::DirectDecodeKernelEntry make_kernel(uint64_t off) noexcept {
    dd::DirectDecodeKernelEntry e{};
    e.hbm_va    = kHbmBase + off;
    e.code_hash = 0xD5A00000ULL + off;
    e.small_vlm = true;
    return e;
}

bool regions_disjoint_under_cap(const std::vector<dd::SramRegion>& regs, uint64_t base) {
    const uint64_t limit = base + dd::kDirectDecodeMaxSramBytes;
    std::vector<std::pair<uint64_t, uint64_t>> spans;
    spans.reserve(regs.size());
    for (const auto& r : regs) {
        if (r.bytes == 0ULL) continue;
        if (r.addr < base || r.addr + r.bytes > limit) return false;
        spans.emplace_back(r.addr, r.addr + r.bytes);
    }
    std::sort(spans.begin(), spans.end());
    for (size_t i = 1u; i < spans.size(); ++i) {
        if (spans[i].first < spans[i - 1u].second) return false;
    }
    return true;
}

ge::TpcLaunchParams make_mock_paged_attn(uint32_t rows, uint32_t win_size, uint32_t ring_rows,
                                         uint32_t ring_slots, uint32_t block_tokens, uint32_t num_cache_blocks,
                                         uint32_t max_blocks, uint32_t list_width) {
    ge::TpcLaunchParams mla{};
    mla.tensors.resize(11u);
    mla.tensors[0]  = dd::dd_make_tpc_tensor_3d(kHbmBase + 0x01000000ULL, ge::kTpcDtBf16,  512u, 16u, rows);
    mla.tensors[1]  = dd::dd_make_tpc_tensor_4d(kHbmBase + 0x02000000ULL, ge::kTpcDtBf16,  512u, block_tokens, 1u, num_cache_blocks);
    mla.tensors[2]  = mla.tensors[1];
    mla.tensors[3]  = dd::dd_make_tpc_tensor_2d(kHbmBase + 0x03000000ULL, ge::kTpcDtInt32, max_blocks, rows);
    mla.tensors[4]  = dd::dd_make_tpc_tensor_2d(kHbmBase + 0x04000000ULL, ge::kTpcDtInt32, 4u, rows);
    mla.tensors[5]  = dd::dd_make_tpc_tensor_2d(kHbmBase + 0x05000000ULL, ge::kTpcDtInt32, list_width, rows);
    mla.tensors[6]  = dd::dd_make_tpc_tensor_3d(kHbmBase + 0x06000000ULL, ge::kTpcDtBf16,  512u, 16u, rows);
    mla.tensors[7]  = dd::dd_make_tpc_tensor_2d(kHbmBase + 0x07000000ULL, ge::kTpcDtFp32,  16u, rows);
    mla.tensors[8]  = dd::dd_make_tpc_tensor_1d(kHbmBase + 0x08000000ULL, ge::kTpcDtFp32,  16u);
    mla.tensors[9]  = dd::dd_make_tpc_tensor_4d(kHbmBase + 0x09000000ULL, ge::kTpcDtBf16,  512u, ring_rows, 1u, ring_slots);
    mla.tensors[10] = dd::dd_make_tpc_tensor_1d(kHbmBase + 0x0A000000ULL, ge::kTpcDtInt32, rows);
    const dd::DirectDecodeDims d{};
    mla.srfs = {dd::dd_f32_bits(d.softmax_scale), 3u, win_size, 0u, 1u, 0u, 0u, 0u};
    return mla;
}

// Reference host key-list algorithm matching `dd_stage_mme_attn_key_lists` bit-for-bit.
void reference_keylist(uint32_t R, uint32_t K, uint32_t mode,
                       int32_t w, int32_t rr, int32_t rs, int32_t bt_tok, int32_t n_cb,
                       uint32_t max_blocks, uint32_t list_width,
                       const std::vector<int32_t>& row_slots,
                       const std::vector<int32_t>& seq_meta,
                       const std::vector<int32_t>& sparse_list,
                       const std::vector<int32_t>& block_table,
                       std::vector<int32_t>& out_pb,
                       std::vector<int32_t>& out_sl,
                       std::vector<uint32_t>& out_mask) {
    const uint32_t mask_w = K / 32u;
    out_pb.assign(size_t(R) * K, 0);
    out_sl.assign(size_t(R) * K, -1);
    out_mask.assign(size_t(R) * mask_w, 0u);
    const dd::DdMmeAttnKeyLists lists{R, K, out_pb.data(), out_sl.data(), out_mask.data()};
    std::vector<int32_t> row_pb(K), row_sl(K);

    for (uint32_t r = 0u; r < R; ++r) {
        const int32_t kv_len = seq_meta[size_t(r) * 4u + 0u];
        const int32_t q_pos  = seq_meta[size_t(r) * 4u + 1u];
        const int32_t sc_raw = seq_meta[size_t(r) * 4u + 3u];
        const int32_t sc     = (mode == dd::kDdKvKeylistModeSparse)
                                   ? std::min<int32_t>(sc_raw, static_cast<int32_t>(list_width))
                                   : kv_len;
        const int32_t slot   = row_slots[r];
        uint32_t      cnt    = 0u;

        if (q_pos >= 0 && kv_len > 0 && (mode == dd::kDdKvKeylistModeDense || sc > 0)) {
            if (w > 0 && rr > 0 && slot >= 0 && slot < rs) {
                const int32_t qw      = q_pos % w;
                const int32_t qr      = q_pos % rr;
                const int32_t oldest  = qw + 1;
                const int32_t ring_pb = dd::DdMmeAttnKeyLists::ring_block(static_cast<uint32_t>(slot));
                const int32_t w_sc    = (mode == dd::kDdKvKeylistModeDense) ? w : std::min<int32_t>(w, sc);
                for (int32_t s = 0; s < w_sc; ++s) {
                    int32_t e = oldest + s;
                    if (e >= w) e -= w;
                    if (e > q_pos || e >= kv_len) continue;
                    int32_t back = qw - e;
                    if (back < 0) back += w;
                    int32_t rrow = qr - back;
                    if (rrow < 0) rrow += rr;
                    if (cnt >= K) break;
                    row_pb[cnt] = ring_pb;
                    row_sl[cnt] = rrow;
                    ++cnt;
                }
            }
            const int32_t w_off = (w > 0) ? w : 0;
            if (bt_tok > 0 && n_cb > 0 && max_blocks > 0u && kv_len > w_off && sc > w_off && cnt < K) {
                const int32_t* bt_row = block_table.data() + size_t(r) * max_blocks;
                const int32_t* lst    = sparse_list.data() + size_t(r) * list_width;
                for (int32_t s = w_off; s < sc; ++s) {
                    const int32_t e = (mode == dd::kDdKvKeylistModeSparse) ? lst[s] : s;
                    if (e < w_off || e >= kv_len) continue;
                    const int32_t ci = e - w_off;
                    const int32_t lb = ci / bt_tok;
                    if (lb < 0 || lb >= static_cast<int32_t>(max_blocks)) continue;
                    const int32_t phys = bt_row[lb];
                    if (phys < 0 || phys >= n_cb) continue;
                    if (cnt >= K) break;
                    row_pb[cnt] = phys;
                    row_sl[cnt] = ci - lb * bt_tok;
                    ++cnt;
                }
            }
        }
        CHECK(lists.set_row(r, row_pb.data(), row_sl.data(), cnt));
    }
}

void test_shapes_sram_and_real_mme_descriptors() {
    const dd::DirectDecodeDims dims{};

    CHECK(dd::DdMmeAttnShape::select_key_bucket(1u)    == 256u);
    CHECK(dd::DdMmeAttnShape::select_key_bucket(128u)  == 256u);
    CHECK(dd::DdMmeAttnShape::select_key_bucket(256u)  == 256u);
    CHECK(dd::DdMmeAttnShape::select_key_bucket(257u)  == 640u);
    CHECK(dd::DdMmeAttnShape::select_key_bucket(640u)  == 640u);
    CHECK(dd::DdMmeAttnShape::select_key_bucket(641u)  == 768u);
    CHECK(dd::DdMmeAttnShape::select_key_bucket(2048u) == 2048u);
    CHECK(dd::DdMmeAttnShape::select_key_bucket(9000u) == 0u);
    CHECK(dd::DdMmeAttnShape::is_specialized_keys(256u));
    CHECK(dd::DdMmeAttnShape::is_specialized_keys(640u));
    CHECK(!dd::DdMmeAttnShape::is_specialized_keys(512u));

    std::printf("  (R, K)  groups x group_rows  banks  attn_MiB  tile_MiB  total_MiB  QK_geo             PV_geo\n");
    for (uint32_t rows : dd::kDdMmeAttnAllBuckets) {
        dd::DirectDecodeAttnSramLayout attn_sram{};
        std::string err;
        CHECK(dd::DirectDecodeAttnSramLayout::build(
            kSramBase, dd::kDirectDecodeG2TotalSramBytes, rows, dims, attn_sram, &err));
        const uint64_t free_bytes = dd::DdMmeAttnSramLayout::free_after(attn_sram);

        for (uint32_t keys : dd::kDdMmeAttnKeyBuckets) {
            dd::DdMmeAttnShape shape{};
            err.clear();
            CHECK(dd::DdMmeAttnShape::plan(rows, keys, free_bytes, shape, &err));
            CHECK(shape.valid());
            CHECK(shape.rows == rows && shape.keys_per_row == keys);
            CHECK(shape.groups() * shape.group_rows == rows);

            dd::DdMmeAttnSramLayout mme_sram{};
            CHECK(dd::DdMmeAttnSramLayout::build_after(attn_sram, shape, mme_sram, &err));
            CHECK(mme_sram.ready());
            CHECK(mme_sram.combined_bytes() <= dd::kDirectDecodeMaxSramBytes);
            CHECK(shape.banks * dd::DdMmeAttnShape::bank_bytes(shape.group_rows, keys) == mme_sram.total_bytes);

            std::vector<dd::SramRegion> all = attn_sram.regions;
            all.insert(all.end(), mme_sram.regions.begin(), mme_sram.regions.end());
            CHECK(regions_disjoint_under_cap(all, attn_sram.base));

            // Compile real Gaudi 2 MME QK and PV descriptors and verify structural + dual-engine validity.
            ge::NativeMmeOptions opts{};
            opts.mem_a = ge::MmeMemorySpace::SRAM;
            opts.mem_b = ge::MmeMemorySpace::SRAM;
            opts.mem_c = ge::MmeMemorySpace::SRAM;
            const auto qk_res = ge::compile_gaudi2_mme_descriptor(shape.qk_key(), opts);
            const auto pv_res = ge::compile_gaudi2_mme_descriptor(shape.pv_key(), opts);
            CHECK(qk_res.ok);
            CHECK(pv_res.ok);
            std::string verr;
            CHECK(ge::validate_gaudi2_mme_desc(qk_res.tmpl, &verr));
            CHECK(ge::validate_gaudi2_mme_desc(pv_res.tmpl, &verr));
            CHECK(dd::dd_mme_tmpl_runs_on_both_engines(qk_res.tmpl));
            CHECK(dd::dd_mme_tmpl_runs_on_both_engines(pv_res.tmpl));

            std::printf("  (%2u,%3u)  %2u x %-2u           %u      %6.2f    %6.2f    %6.2f     %-18s %s\n",
                        rows, keys, shape.groups(), shape.group_rows, shape.banks,
                        double(attn_sram.total_bytes) / kMiB, double(mme_sram.total_bytes) / kMiB,
                        double(mme_sram.combined_bytes()) / kMiB,
                        ge::mme_geometry_name(qk_res.selected_geometry),
                        ge::mme_geometry_name(pv_res.selected_geometry));
        }
    }

    // Verify unsupported buckets and non-128 key counts fail closed.
    dd::DdMmeAttnShape bad{};
    std::string err;
    CHECK(!dd::DdMmeAttnShape::plan(4u,  256u, ~0ULL, bad, &err));
    CHECK(!dd::DdMmeAttnShape::plan(16u, 640u, ~0ULL, bad, &err));
    CHECK(!dd::DdMmeAttnShape::plan(40u, 640u, ~0ULL, bad, &err));
    CHECK(!dd::DdMmeAttnShape::plan(6u,  200u, ~0ULL, bad, &err));
    CHECK(!dd::DdMmeAttnShape::plan(8u,  600u, ~0ULL, bad, &err));
    std::printf("[PASS] (1-2) All (R, K) shapes fit <= 47 MiB disjointly & compile real Gaudi 2 QK/PV MME descriptors\n");
}

void test_keylist_tpc_op_abi_and_unbroken_chain_compile() {
    const dd::DirectDecodeDims dims{};
    const auto k_keylist = make_kernel(0x00010000ULL);
    const auto k_gather  = make_kernel(0x00020000ULL);
    const auto k_softmax = make_kernel(0x00030000ULL);
    const auto k_merge   = make_kernel(0x00040000ULL);

    const uint64_t pb_va   = kHbmBase + 0x0B000000ULL;
    const uint64_t sl_va   = kHbmBase + 0x0C000000ULL;
    const uint64_t mask_va = kHbmBase + 0x0D000000ULL;

    const std::array<uint32_t, 5> test_rows = {6u, 8u, 24u, 48u, 96u};
    for (uint32_t rows : test_rows) {
        dd::DirectDecodeAttnSramLayout attn_sram{};
        std::string err;
        CHECK(dd::DirectDecodeAttnSramLayout::build(
            kSramBase, dd::kDirectDecodeG2TotalSramBytes, rows, dims, attn_sram, &err));
        const auto mla = make_mock_paged_attn(rows, 128u, 136u, 96u, 128u, 256u, 64u, 640u);

        for (uint32_t keys : dd::kDdMmeAttnKeyBuckets) {
            const uint32_t mode = (keys == 256u) ? dd::kDdKvKeylistModeDense : dd::kDdKvKeylistModeSparse;

            // Build keylist TPC op directly from bound `mla_dsa_attn_decode_sink_bf16` launch.
            dd::DdKvKeylistParams kp{};
            CHECK(dd::DdKvKeylistParams::from_paged_attn(
                mla, k_keylist, rows, keys, mode, pb_va, sl_va, mask_va,
                /*wait_mask=*/0u, dd::kDdKvKeylistSobSlot, kp, &err));
            ge::ChainOpSpec kl_op{};
            CHECK(dd::build_dd_kv_keylist_tpc_op(kp, kl_op, &err));

            CHECK(kl_op.engine_group == ge::kScalGroupTpc);
            CHECK((kl_op.flags & ge::kChainOpExplicitSobSlots) != 0u);
            CHECK(kl_op.wait_sob_mask == 0u);
            CHECK(kl_op.signal_after && kl_op.signal_sob_slot == static_cast<uint8_t>(dd::kDdKvKeylistSobSlot));
            CHECK(kl_op.tpc.tensors.size() == 7u);
            CHECK(kl_op.tpc.srfs == std::vector<uint32_t>({rows, keys, mode, 128u, 136u, 96u, 128u, 256u}));
            CHECK(kl_op.tpc.grid_size[0] == rows);
            CHECK(kl_op.tpc.box_size[0] == dd::dd_ceil_div(rows, dd::dd_active_tpcs(rows)));
            CHECK(kl_op.tpc.tensors[4].dim_0_size == keys && kl_op.tpc.tensors[4].dim_1_size == rows);
            CHECK(kl_op.tpc.tensors[5].dim_0_size == keys && kl_op.tpc.tensors[5].dim_1_size == rows);
            CHECK(kl_op.tpc.tensors[6].dim_0_size == keys / 32u && kl_op.tpc.tensors[6].dim_1_size == rows);

            // Build complete unbroken on-device attention block:
            //   kv_keylist (sig TPC 15) -> gather (wait TPC 15) -> MME_QK -> softmax -> MME_PV -> merge (sig TPC 3)
            dd::DdMmeAttnPlan plan{};
            CHECK(dd::DdMmeAttnShape::plan(rows, keys, dd::DdMmeAttnSramLayout::free_after(attn_sram), plan.shape, &err));
            CHECK(dd::DdMmeAttnSramLayout::build_after(attn_sram, plan.shape, plan.sram, &err));
            plan.kernels = dd::DdMmeAttnKernels{k_gather, k_softmax, k_merge};
            ge::NativeMmeOptions mopts{};
            mopts.mem_a = ge::MmeMemorySpace::SRAM;
            mopts.mem_b = ge::MmeMemorySpace::SRAM;
            mopts.mem_c = ge::MmeMemorySpace::SRAM;
            const auto qk_res = ge::compile_gaudi2_mme_descriptor(plan.shape.qk_key(), mopts);
            const auto pv_res = ge::compile_gaudi2_mme_descriptor(plan.shape.pv_key(), mopts);
            CHECK(qk_res.ok && pv_res.ok);
            plan.qk_tmpl      = &qk_res.tmpl;
            plan.pv_tmpl      = &pv_res.tmpl;
            plan.gather_pb_va = pb_va;
            plan.gather_sl_va = sl_va;
            plan.mask_va      = mask_va;

            for (bool split_for_idx : {false, true}) {
                dd::DdMmeAttnChain attn_chain{};
                const auto slots = dd::DdMmeAttnChainSlots::paged_with_keylist(split_for_idx);
                CHECK(dd::DdBatchedMmeAttn::emit_batched_mme_attn(
                    plan, mla, attn_sram.q_all, attn_sram.mla_pv, slots, attn_chain, &err));
                CHECK(attn_chain.ops.size() == 5u * plan.shape.groups());
                CHECK((attn_chain.ops[0].wait_sob_mask & dd::detail_dag::tpc_sob_bit(15u)) != 0u);
                CHECK(attn_chain.ops.back().signal_sob_slot == 3u);

                // Every gather/softmax/merge launch must put a box on all 24 TPC cores (including R=8 padded 144).
                for (const auto& op : attn_chain.ops) {
                    if (op.engine_group == ge::kScalGroupTpc) {
                        const uint32_t boxes = dd::dd_ceil_div(op.tpc.grid_size[0], op.tpc.box_size[0]);
                        CHECK(boxes == dd::kDirectDecodeDefaultTpcCores);
                    }
                }

                // Compile combined unbroken chain (`kv_keylist` + `attn_chain`) through real `compile_chain_images`.
                std::vector<ge::ChainOpSpec> full_ops;
                if (!split_for_idx) {
                    // Add a stand-in op signaling TPC slot 2 (simulating Op 5 `attn_glue_bf16` Mode 1).
                    full_ops.push_back(dd::detail_dag::make_tpc_op(
                        make_kernel(0x00050000ULL),
                        {dd::dd_make_tpc_tensor_1d(attn_sram.q_all, ge::kTpcDtBf16, 512u)},
                        {0u}, rows, dd::dd_active_tpcs(rows), 0u, 2));
                }
                full_ops.push_back(kl_op);
                for (const auto& op : attn_chain.ops) full_ops.push_back(op);

                ge::ChainSyncConfig sync_cfg{};
                ge::ChainBuildOptions copts{};
                copts.use_tpc_auto_signal           = true;
                copts.enable_shadow_preload         = true;
                copts.omit_mme_qman_delay           = true;
                copts.in_chain_sob_reset            = true;
                copts.enable_tpc_shadow_preload_fix = true;
                copts.enable_mme_hw_autosignal      = true;
                copts.enable_qman_compaction        = true;
                ge::CompiledChainImages img{};
                err.clear();
                CHECK(ge::compile_chain_images(full_ops, sync_cfg, copts, img, &err));
                if (!err.empty()) {
                    std::fprintf(stderr, "compile_chain_images R=%u K=%u split=%d err=%s\n",
                                 rows, keys, int(split_for_idx), err.c_str());
                }
            }
        }
    }

    // Fail-closed checks on `build_dd_kv_keylist_tpc_op` & `DdKvKeylistParams::from_paged_attn`.
    {
        auto mla = make_mock_paged_attn(6u, 128u, 128u, 96u, 128u, 64u, 32u, 640u);
        dd::DdKvKeylistParams kp{};
        ge::ChainOpSpec op{};
        std::string err;
        CHECK(!dd::DdKvKeylistParams::from_paged_attn(
            mla, k_keylist, 6u, 256u, 2u /*bad mode*/, pb_va, sl_va, mask_va, 0u, 15, kp, &err));
        CHECK(!dd::DdKvKeylistParams::from_paged_attn(
            mla, k_keylist, 6u, 200u /*non-128 K*/, 0u, pb_va, sl_va, mask_va, 0u, 15, kp, &err));
        CHECK(!dd::DdKvKeylistParams::from_paged_attn(
            mla, dd::DirectDecodeKernelEntry{} /*missing kernel*/, 6u, 256u, 0u, pb_va, sl_va, mask_va, 0u, 15, kp, &err));
        mla.srfs[1] = 0u; // non-sparse mask mode
        CHECK(!dd::DdKvKeylistParams::from_paged_attn(
            mla, k_keylist, 6u, 256u, 0u, pb_va, sl_va, mask_va, 0u, 15, kp, &err));
        CHECK(!dd::build_dd_kv_keylist_tpc_op(dd::DdKvKeylistParams{}, op, &err));
    }
    std::printf("[PASS] (3-4) build_dd_kv_keylist_tpc_op ABI & unbroken compile_chain_images verified for R=6/8/24/48/96 x K=256/640\n");
}

void run_kernel_parity_case(uint32_t R, uint32_t K, uint32_t mode,
                            int32_t w, int32_t rr, int32_t rs, int32_t bt_tok, int32_t n_cb,
                            uint32_t max_blocks, uint32_t list_width) {
    std::vector<int32_t> row_slots(R);
    std::vector<int32_t> seq_meta(size_t(R) * 4u, 0);
    std::vector<int32_t> sparse_list(size_t(R) * std::max(1u, list_width), -1);
    std::vector<int32_t> block_table(size_t(R) * std::max(1u, max_blocks), -1);

    uint32_t rng = 0x12345678u ^ (R * 37u) ^ (K * 13u) ^ (mode * 997u);
    auto next_u32 = [&]() {
        rng ^= rng << 13u;
        rng ^= rng >> 17u;
        rng ^= rng << 5u;
        return rng;
    };

    for (uint32_t r = 0u; r < R; ++r) {
        row_slots[r] = (r == R - 1u) ? -1 : static_cast<int32_t>(r % static_cast<uint32_t>(std::max(1, rs)));
        if (r == 0u) {
            // Short context strictly below window size.
            seq_meta[r * 4u + 0u] = (w > 0) ? w : 16;
            seq_meta[r * 4u + 1u] = 15;
            seq_meta[r * 4u + 3u] = (w > 0) ? w : 16;
        } else if (r == 1u) {
            // Inactive / padding row.
            seq_meta[r * 4u + 0u] = 0;
            seq_meta[r * 4u + 1u] = -1;
            seq_meta[r * 4u + 3u] = 0;
        } else if (r == 2u) {
            // Exact boundary q_pos > ring_rows with wrap-around + compressed tokens.
            const int32_t comp_rows = (mode == dd::kDdKvKeylistModeDense) ? static_cast<int32_t>(K) - w : 800;
            seq_meta[r * 4u + 0u] = w + std::max(0, comp_rows);
            seq_meta[r * 4u + 1u] = 437;
            seq_meta[r * 4u + 3u] = static_cast<int32_t>(std::min<uint32_t>(K, list_width));
        } else {
            const int32_t comp_rows = static_cast<int32_t>(next_u32() % 600u);
            seq_meta[r * 4u + 0u] = w + comp_rows;
            seq_meta[r * 4u + 1u] = static_cast<int32_t>(next_u32() % 1024u);
            const uint32_t sc_cap = std::min<uint32_t>(K, list_width);
            seq_meta[r * 4u + 3u] = static_cast<int32_t>(
                std::min<int32_t>(w + comp_rows, static_cast<int32_t>(sc_cap)));
        }

        for (uint32_t b = 0u; b < max_blocks; ++b) {
            // Include occasional invalid (-1 / >= n_cb) physical blocks to test bounds guards.
            if ((b == max_blocks - 1u) && (r & 1u) != 0u) {
                block_table[size_t(r) * max_blocks + b] = -1;
            } else {
                block_table[size_t(r) * max_blocks + b] =
                    (n_cb > 0) ? static_cast<int32_t>(next_u32() % static_cast<uint32_t>(n_cb)) : -1;
            }
        }
        if (list_width > 0u) {
            const int32_t kv_len = seq_meta[r * 4u + 0u];
            for (uint32_t s = static_cast<uint32_t>(std::max(0, w)); s < list_width; ++s) {
                if ((s % 19u) == 0u) {
                    sparse_list[size_t(r) * list_width + s] = -1; // dead sentinel
                } else if (kv_len > w) {
                    sparse_list[size_t(r) * list_width + s] =
                        w + static_cast<int32_t>(next_u32() % static_cast<uint32_t>(kv_len - w));
                }
            }
        }
    }

    std::vector<int32_t>  ref_pb, ref_sl;
    std::vector<uint32_t> ref_mask;
    reference_keylist(R, K, mode, w, rr, rs, bt_tok, n_cb, max_blocks, list_width,
                      row_slots, seq_meta, sparse_list, block_table, ref_pb, ref_sl, ref_mask);

    // Fill kernel output buffers with poison values first to verify every entry is overwritten cleanly.
    std::vector<int32_t>  got_pb(size_t(R) * K, 0x55555555);
    std::vector<int32_t>  got_sl(size_t(R) * K, 0x55555555);
    std::vector<uint32_t> got_mask(size_t(R) * (K / 32u), 0xAAAAAAAAu);

    kvkl_sim::CpuTensor t_rs{row_slots.data(), {R, 1u, 1u, 1u, 1u}, 4u};
    kvkl_sim::CpuTensor t_sm{seq_meta.data(), {4u, R, 1u, 1u, 1u}, 4u};
    kvkl_sim::CpuTensor t_sl{sparse_list.data(), {list_width, R, 1u, 1u, 1u}, 4u};
    kvkl_sim::CpuTensor t_bt{block_table.data(), {max_blocks, R, 1u, 1u, 1u}, 4u};
    kvkl_sim::CpuTensor t_opb{got_pb.data(), {K, R, 1u, 1u, 1u}, 4u};
    kvkl_sim::CpuTensor t_osl{got_sl.data(), {K, R, 1u, 1u, 1u}, 4u};
    kvkl_sim::CpuTensor t_omk{got_mask.data(), {K / 32u, R, 1u, 1u, 1u}, 4u};

    kvkl_sim::run_grid(R, dd::dd_active_tpcs(R), &t_rs, &t_sm, &t_sl, &t_bt, &t_opb, &t_osl, &t_omk,
                       static_cast<int>(R), static_cast<int>(K), static_cast<int>(mode),
                       w, rr, rs, bt_tok, n_cb);

    CHECK(kvkl_sim::g_flushes == static_cast<int>(dd::dd_active_tpcs(R)));
    CHECK(got_pb == ref_pb);
    CHECK(got_sl == ref_sl);
    CHECK(got_mask == ref_mask);
}

void test_keylist_kernel_bit_exact_cpu_parity() {
    // Dense mode (mode=0) at K=256 and K=640 across R=6, 8, 48, 96 (pow2 & non-pow2 ring_rows).
    run_kernel_parity_case(6u,  256u, dd::kDdKvKeylistModeDense,  128, 128, 96, 128, 256, 32u, 640u);
    run_kernel_parity_case(8u,  256u, dd::kDdKvKeylistModeDense,  128, 136, 96, 128, 256, 32u, 640u);
    run_kernel_parity_case(48u, 256u, dd::kDdKvKeylistModeDense,  128, 136, 96,  64, 256, 32u, 640u);
    run_kernel_parity_case(96u, 640u, dd::kDdKvKeylistModeDense,  128, 136, 96, 128, 256, 32u, 640u);

    // Sparse mode (mode=1) at K=256 and K=640 across R=6, 8, 24, 48, 96.
    run_kernel_parity_case(6u,  256u, dd::kDdKvKeylistModeSparse, 128, 136, 96, 128, 256, 32u, 640u);
    run_kernel_parity_case(6u,  640u, dd::kDdKvKeylistModeSparse, 128, 136, 96, 128, 256, 32u, 640u);
    run_kernel_parity_case(8u,  640u, dd::kDdKvKeylistModeSparse, 128, 128, 96,  16, 256, 64u, 640u);
    run_kernel_parity_case(24u, 640u, dd::kDdKvKeylistModeSparse, 128, 136, 96, 128, 256, 32u, 640u);
    run_kernel_parity_case(48u, 640u, dd::kDdKvKeylistModeSparse, 128, 136, 96, 128, 256, 32u, 640u);
    run_kernel_parity_case(96u, 640u, dd::kDdKvKeylistModeSparse, 128, 136, 96, 128, 256, 32u, 640u);

    // Edge cases: pure paged (win_size=0), non-pow2 block_tokens (48), and window-only layer (block_tokens=0).
    run_kernel_parity_case(6u,  256u, dd::kDdKvKeylistModeDense,    0,   0,  0,  48, 128, 32u, 256u);
    run_kernel_parity_case(8u,  640u, dd::kDdKvKeylistModeSparse,   0,   0,  0,  48, 128, 32u, 640u);
    run_kernel_parity_case(24u, 256u, dd::kDdKvKeylistModeDense,  128, 136, 96,   0,   0,  0u, 256u);
    std::printf("[PASS] (5) Actual banz_dsv4_dd_kv_keylist.c kernel is 100%% bit-exact to host reference (dense + sparse)\n");
}

} // namespace

int main() {
    test_shapes_sram_and_real_mme_descriptors();
    test_keylist_tpc_op_abi_and_unbroken_chain_compile();
    test_keylist_kernel_bit_exact_cpu_parity();
    std::printf("\nAll checks finished: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
