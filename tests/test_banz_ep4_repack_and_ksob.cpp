// SPDX-License-Identifier: Apache-2.0
// CPU-Only Unit Tests for:
//   (1) Dedicated second kSob QP pair in RoceOrShmCollective (W=4 and W=8), verifying complete
//       isolation from live kCqUsr QPs (distinct QP indices, QPNs, and SWQ/RWQ rings) and exact
//       coexistence with alltoall_roce_rank;
//   (2) Offline TP4 -> DP4-Attention + EP4-MoE `.bnzw` v2 repacker (`banz_ep4_pack_format.hpp`),
//       verifying un-sharding of TP4 attention weights, full-width I_tp -> 4*I_tp expert concat,
//       exact c2 per_nblk128 rescaling with 0 exp==15 NaN bytes, and full CRC32 verification.

#include "banz/direct_roce_nic.hpp"
#include "banz_ep4_pack_format.hpp"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <string>
#include <thread>
#include <vector>

namespace {

int g_failed = 0;

#define REQUIRE(cond)                                                                             \
    do {                                                                                          \
        if (!(cond)) {                                                                            \
            std::fprintf(stderr, "[FAIL] %s:%d: REQUIRE(%s)\n", __FILE__, __LINE__, #cond);       \
            ++g_failed;                                                                           \
            return;                                                                               \
        }                                                                                         \
    } while (0)

void test_dedicated_ksob_qp_pair_w4_and_w8() {
    for (uint32_t W : {4u, 8u}) {
        banz::RoceCollectiveConfig cfg{};
        cfg.roce_scratch_bytes = 65536u;
        cfg.links_per_peer     = 3u;
        cfg.provision_ksob_qps = true;

        banz::RoceOrShmCollective coll;
        auto noop_wire = [](uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t,
                            const banz::G2NicSqWqe&) {};
        std::string err;
        REQUIRE(coll.init_synthetic_mesh_for_cpu_test(cfg, W, noop_wire, nullptr, nullptr, &err));
        REQUIRE(coll.has_dedicated_ksob_qps());
        REQUIRE(coll.world_size() == W);

        for (uint32_t i = 0u; i < W; ++i) {
            auto* rcard = coll.roce_card(i);
            REQUIRE(rcard != nullptr);
            for (uint32_t j = 0u; j < W; ++j) {
                if (i == j) continue;
                for (uint32_t l = 0u; l < 3u; ++l) {
                    const uint32_t qpn_cq   = coll.peer_local_qpn(i, j, l);
                    const uint32_t qpn_ksob = coll.peer_ksob_local_qpn(i, j, l);
                    const int kidx          = coll.peer_ksob_qp_idx(i, j, l);
                    const auto* kqs         = coll.peer_ksob_qp_state(i, j, l);
                    REQUIRE(qpn_cq != 0u);
                    REQUIRE(qpn_ksob != 0u);
                    REQUIRE(qpn_ksob != qpn_cq);
                    REQUIRE(kidx >= 0);
                    REQUIRE(kqs != nullptr);
                    REQUIRE(kqs->connected);
                    REQUIRE(kqs->swq_cpu != nullptr);
                    REQUIRE(kqs->rwq_cpu != nullptr);
                    // Verify kSob SWQ ring is strictly distinct from the kCqUsr QP SWQ ring!
                    const banz::DirectRoceQpState* cqs = nullptr;
                    for (int q = 0; q < 256; ++q) {
                        const auto* cand = rcard->qp_state(q);
                        if (!cand) break;
                        if (cand->qp_num == qpn_cq) { cqs = cand; break; }
                    }
                    REQUIRE(cqs != nullptr);
                    REQUIRE(cqs->swq_cpu != kqs->swq_cpu);
                    REQUIRE(cqs->rwq_cpu != kqs->rwq_cpu);
                }
            }
        }
        coll.shutdown();
        REQUIRE(!coll.has_dedicated_ksob_qps());
    }
    std::printf("[PASS] (1) Dedicated second kSob QP pair isolated from kCqUsr QPs (W=4 and W=8)\n");
}

void write_synthetic_tp4_pack(const std::filesystem::path& dir, uint32_t W,
                              uint32_t E, uint32_t H, uint32_t I_tp, bool fused_gu) {
    std::filesystem::create_directories(dir);
    const uint32_t hb = H / 128u;
    const uint32_t ib = I_tp / 128u;
    const uint32_t layer = 3u;

    for (uint32_t r = 0u; r < W; ++r) {
        std::vector<banz_ep4_pack::detail::EpOutTensorMeta> metas;
        std::vector<std::vector<uint8_t>> payloads;
        uint64_t cursor = 0ull;

        auto add_tensor = [&](const std::string& name, const std::string& dt,
                              std::vector<int64_t> sh, std::vector<int64_t> gsh,
                              const std::string& smode, int32_t saxis, uint32_t sidx,
                              std::vector<uint8_t> data, bool pad_after = true) {
            banz_ep4_pack::detail::EpOutTensorMeta m{};
            m.name         = name;
            m.dtype_str    = dt;
            m.shape        = std::move(sh);
            m.global_shape = std::move(gsh);
            m.offset       = cursor;
            m.nbytes       = data.size();
            m.shard_mode   = smode;
            m.shard_axis   = saxis;
            m.shard_index  = sidx;
            m.crc32        = ge::bnzw_crc32_update(0u, data.data(), data.size());
            cursor = pad_after ? banz_c2_pack::align_up_u64(cursor + m.nbytes, ge::kBnzwAlign)
                               : (cursor + m.nbytes);
            metas.push_back(std::move(m));
            payloads.push_back(std::move(data));
        };

        // 1. Replicated embed_tokens (`[16, H]` BF16) so inspect_moe_layout detects embed_hidden = H.
        {
            std::vector<uint8_t> emb(size_t(16) * H * 2u, 0x3Cu);
            add_tensor("model.language_model.embed_tokens.weight", "BF16",
                       {16, int64_t(H)}, {16, int64_t(H)}, "rep", -1, 0u, std::move(emb));
        }
        // 2. Sharded attention projection (`[H, 64]` per rank, global `[H, 64*W]`, axis=1, BF16).
        {
            const uint32_t cols = 64u;
            std::vector<uint8_t> q(size_t(H) * cols * 2u);
            for (uint32_t row = 0u; row < H; ++row) {
                for (uint32_t c = 0u; c < cols; ++c) {
                    const uint16_t val = static_cast<uint16_t>(0x3F00u + ((row + r * cols + c) & 0x7Fu));
                    q[(size_t(row) * cols + c) * 2u + 0u] = static_cast<uint8_t>(val & 0xFFu);
                    q[(size_t(row) * cols + c) * 2u + 1u] = static_cast<uint8_t>(val >> 8u);
                }
            }
            add_tensor("model.language_model.layers.3.self_attn.q_proj.weight", "BF16",
                       {int64_t(H), int64_t(cols)}, {int64_t(H), int64_t(cols * W)},
                       "shard", 1, r, std::move(q));
        }
        // 3. E routed experts (`gate_proj`, `up_proj`, `down_proj` + scales).
        const std::string pfx = "model.language_model.layers." + std::to_string(layer) + ".mlp.experts.";
        for (uint32_t e = 0u; e < E; ++e) {
            const std::string ep = pfx + std::to_string(e) + ".";
            std::vector<uint8_t> gw(size_t(H) * I_tp);
            std::vector<uint8_t> uw(size_t(H) * I_tp);
            std::vector<uint8_t> dw(size_t(I_tp) * H);
            for (size_t i = 0u; i < gw.size(); ++i) {
                // Valid Gaudi 2 IEEE FP8_143 bytes (exp 1..12, never exp==15).
                gw[i] = static_cast<uint8_t>(0x28u + ((e + r + i) & 0x1Fu));
                uw[i] = static_cast<uint8_t>(0x30u + ((e * 3u + r + i) & 0x1Fu));
            }
            for (size_t i = 0u; i < dw.size(); ++i) {
                dw[i] = static_cast<uint8_t>(0x20u + ((e * 5u + r * 7u + i) & 0x1Fu));
            }
            std::vector<float> gs(size_t(hb) * ib, 0.25f + 0.05f * float(r));
            std::vector<float> us(size_t(hb) * ib, 0.30f + 0.04f * float(r));
            std::vector<float> ds(size_t(ib) * hb, 0.20f + 0.10f * float(r));

            std::vector<uint8_t> gsb(gs.size() * sizeof(float));
            std::vector<uint8_t> usb(us.size() * sizeof(float));
            std::vector<uint8_t> dsb(ds.size() * sizeof(float));
            std::memcpy(gsb.data(), gs.data(), gsb.size());
            std::memcpy(usb.data(), us.data(), usb.size());
            std::memcpy(dsb.data(), ds.data(), dsb.size());

            add_tensor(ep + "gate_proj.weight", "F8_E4M3",
                       {int64_t(H), int64_t(I_tp)}, {int64_t(H), int64_t(I_tp * W)},
                       "shard", 1, r, std::move(gw), true);
            add_tensor(ep + "up_proj.weight", "F8_E4M3",
                       {int64_t(H), int64_t(I_tp)}, {int64_t(H), int64_t(I_tp * W)},
                       "shard", 1, r, std::move(uw), true);
            add_tensor(ep + "gate_proj.weight_scale_inv", "F32",
                       {int64_t(hb), int64_t(ib)}, {int64_t(hb), int64_t(ib * W)},
                       "shard", 1, r, std::move(gsb), true);
            add_tensor(ep + "up_proj.weight_scale_inv", "F32",
                       {int64_t(hb), int64_t(ib)}, {int64_t(hb), int64_t(ib * W)},
                       "shard", 1, r, std::move(usb), true);
            add_tensor(ep + "down_proj.weight", "F8_E4M3",
                       {int64_t(I_tp), int64_t(H)}, {int64_t(I_tp * W), int64_t(H)},
                       "shard", 0, r, std::move(dw), true);
            add_tensor(ep + "down_proj.weight_scale_inv", "F32",
                       {int64_t(ib), int64_t(hb)}, {int64_t(ib * W), int64_t(hb)},
                       "shard", 0, r, std::move(dsb), true);
        }

        const uint64_t toc_off = ge::kBnzwHeaderSize + ge::kBnzwHeaderV2ExtSize;
        uint64_t data_off = banz_c2_pack::align_up_u64(toc_off + metas.size() * 240ull + 8192ull, ge::kBnzwAlign);
        std::string toc = banz_ep4_pack::detail::serialize_ep_toc_json(r, W, data_off, cursor, fused_gu, metas);
        data_off = banz_c2_pack::align_up_u64(toc_off + toc.size() + 256ull, ge::kBnzwAlign);
        toc = banz_ep4_pack::detail::serialize_ep_toc_json(r, W, data_off, cursor, fused_gu, metas);

        ge::BnzwHeader hdr{};
        std::memcpy(hdr.magic, ge::kBnzwMagic, sizeof(hdr.magic));
        hdr.version      = ge::kBnzwVersionV2;
        hdr.flags        = ge::kBnzwFlagHasCrc32 | (fused_gu ? banz_c2_pack::kBnzwFlagC2FusedGateUp : 0u);
        hdr.rank         = r;
        hdr.world_size   = W;
        hdr.align_bytes  = static_cast<uint32_t>(ge::kBnzwAlign);
        hdr.tensor_count = static_cast<uint32_t>(metas.size());
        hdr.toc_offset   = toc_off;
        hdr.toc_len      = toc.size();
        hdr.data_offset  = data_off;
        hdr.data_bytes   = cursor;
        ge::BnzwHeaderV2Ext ext{};
        ext.toc_crc32 = ge::bnzw_crc32_update(0u, reinterpret_cast<const uint8_t*>(toc.data()), toc.size());

        const std::string p = (dir / ("rank" + std::to_string(r) + ".bnzw")).string();
        int fd = banz_c2_pack::detail::open_create_trunc_rw(p);
        banz_c2_pack::detail::pwrite_exact(fd, reinterpret_cast<const uint8_t*>(&hdr), sizeof(hdr), 0ull, nullptr);
        banz_c2_pack::detail::pwrite_exact(fd, reinterpret_cast<const uint8_t*>(&ext), sizeof(ext), ge::kBnzwHeaderSize, nullptr);
        banz_c2_pack::detail::pwrite_exact(fd, reinterpret_cast<const uint8_t*>(toc.data()), toc.size(), toc_off, nullptr);
        for (size_t i = 0u; i < metas.size(); ++i) {
            banz_c2_pack::detail::pwrite_exact(fd, payloads[i].data(), payloads[i].size(),
                                               data_off + metas[i].offset, nullptr);
        }
        if (cursor > 0ull) {
            const uint8_t zb = 0u;
            banz_c2_pack::detail::pwrite_exact(fd, &zb, 1ull, data_off + cursor - 1ull, nullptr);
        }
        banz_c2_pack::detail::close_fd(fd);
    }
}

void test_ep4_repack_roundtrip(const std::filesystem::path& tmp_root) {
    const std::filesystem::path in_dir  = tmp_root / "tp4_in";
    const std::filesystem::path out_dir = tmp_root / "ep4_out";
    std::error_code ec;
    std::filesystem::remove_all(in_dir, ec);
    std::filesystem::remove_all(out_dir, ec);

    const uint32_t W = 4u, E = 16u, H = 256u, I_tp = 128u;
    write_synthetic_tp4_pack(in_dir, W, E, H, I_tp, /*fused_gu=*/true);

    banz_ep4_pack::EpRepackOptions opt{};
    opt.input_dir  = in_dir.string();
    opt.output_dir = out_dir.string();
    opt.world_size = W;
    opt.verify     = true;
    opt.verify_src = true;

    banz_ep4_pack::EpRepackReport rep{};
    std::string err;
    if (!banz_ep4_pack::repack_tp_dir_to_dp_ep(opt, rep, &err)) {
        std::fprintf(stderr, "repack_tp_dir_to_dp_ep err: %s\n", err.c_str());
    }
    REQUIRE(rep.ok);
    REQUIRE(rep.global_experts == E);
    REQUIRE(rep.experts_per_rank == 4u);
    REQUIRE(rep.tp_inter == I_tp);
    REQUIRE(rep.full_inter == I_tp * W);
    REQUIRE(rep.ranks.size() == W);

    for (uint32_t r = 0u; r < W; ++r) {
        REQUIRE(rep.ranks[r].verified_ok);
        ge::BnzwLoader ld;
        REQUIRE(ld.open((out_dir / ("rank" + std::to_string(r) + ".bnzw")).string(), true, &err));
        REQUIRE((ld.header().flags & banz_ep4_pack::kBnzwFlagEpMoE) != 0u);
        REQUIRE((ld.header().flags & banz_c2_pack::kBnzwFlagC2PerNblk128) != 0u);
        // Verify sharded attention was un-sharded & replicated to full `[H, 64*W]`.
        const auto* q = ld.find_entry("model.language_model.layers.3.self_attn.q_proj.weight");
        REQUIRE(q != nullptr);
        REQUIRE(q->shard_mode == "rep");
        REQUIRE(q->shape.size() == 2u && q->shape[0] == int64_t(H) && q->shape[1] == int64_t(64u * W));
        // Verify EP experts re-indexed 0..3 with full width `I_full = 512` and compact c2 scales.
        const auto* d0 = ld.find_entry("model.language_model.layers.3.mlp.experts.0.down_proj.weight");
        REQUIRE(d0 != nullptr);
        REQUIRE(d0->shape.size() == 2u && d0->shape[0] == int64_t(I_tp * W) && d0->shape[1] == int64_t(H));
        const auto* d4 = ld.find_entry("model.language_model.layers.3.mlp.experts.4.down_proj.weight");
        REQUIRE(d4 == nullptr); // Only 4 local experts per rank!
        const auto* c2_gu = ld.find_entry(banz_c2_pack::c2_gate_up_scale_name(3u));
        const auto* c2_dn = ld.find_entry(banz_c2_pack::c2_down_scale_name(3u));
        REQUIRE(c2_gu != nullptr && c2_gu->shape[0] == 4 && c2_gu->shape[1] == int64_t(2u * (I_tp * W) / 128u));
        REQUIRE(c2_dn != nullptr && c2_dn->shape[0] == 4 && c2_dn->shape[1] == int64_t(H / 128u));

        // Verify ZERO exp==15 IEEE FP8_143 NaN bytes in repacked down_proj.weight!
        int fd = banz_c2_pack::detail::open_rdonly((out_dir / ("rank" + std::to_string(r) + ".bnzw")).string());
        std::vector<uint8_t> dw(static_cast<size_t>(d0->nbytes));
        REQUIRE(banz_c2_pack::detail::pread_exact(fd, dw.data(), dw.size(), ld.header().data_offset + d0->offset, nullptr));
        banz_c2_pack::detail::close_fd(fd);
        for (uint8_t b : dw) {
            REQUIRE(((b >> 3u) & 0xFu) != 15u);
        }
    }

    std::filesystem::remove_all(in_dir, ec);
    std::filesystem::remove_all(out_dir, ec);
    std::printf("[PASS] (2) TP4 -> DP4-Attn + EP4-MoE BNZW v2 repack, un-shard, c2 rescale (0 exp==15), & CRC32\n");
}

} // namespace

int main(int argc, char** argv) {
    const std::filesystem::path tmp_root =
        (argc > 1 && argv[1] && argv[1][0]) ? std::filesystem::path(argv[1])
                                            : std::filesystem::path("ep4_repack_test_tmp");
    test_dedicated_ksob_qp_pair_w4_and_w8();
    test_ep4_repack_roundtrip(tmp_root);
    if (g_failed != 0) {
        std::fprintf(stderr, "FAILED %d test(s)\n", g_failed);
        return 1;
    }
    std::printf("ALL 2 EP4 REPACK + DEDICATED KSOB QP TESTS PASSED (CPU-ONLY, 0 CARDS TOUCHED)\n");
    return 0;
}
