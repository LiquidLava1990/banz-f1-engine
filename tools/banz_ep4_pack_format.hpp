// SPDX-License-Identifier: Apache-2.0
// Banz F1 Engine: Offline TP{W} -> DP{W}-Attention + EP{W}-MoE `.bnzw` v2 Pack Repacker Core.
//
// Converts a TP-sharded `.bnzw` pack directory (`rank0.bnzw .. rank{W-1}.bnzw`, e.g.
// `glm53_flash_tp4_c2` or `glm53_flash_tp4_allfp8_c2`) into a DP{W}-Attention + EP{W}-MoE
// `.bnzw` v2 pack where:
//   - Every non-routed-MoE tensor (embeddings, lm_head, KDA, MLA/DSA, shared experts, dense L0..2,
//     routers, mHC, norms) is automatically un-sharded along its recorded `shard_axis` (when
//     `shard_mode == "shard"` and `shape != global_shape`) and stored as a replicated global
//     tensor (`shard_mode = "rep"`) on every EP rank, enabling zero-AllReduce DP-Attention!
//   - Routed MoE experts (`*.mlp.experts.{e}.*`) are partitioned across EP ranks:
//       rank r owns experts `e in [r * E_local, (r + 1) * E_local)` (`E_local = E / W`, e.g. 72),
//       re-indexed locally `0 .. E_local - 1`, with their `W` TP slices concatenated into FULL
//       intermediate width (`I_full = W * I_tp`, e.g. `4 * 512 = 2048`):
//         * `gate_proj.weight` (`[H, I_full]`) and `up_proj.weight` (`[H, I_full]`):
//           concatenated along axis 1 (contiguous per-row `[I_tp]` chunks from ranks `0..W-1`);
//           when input is fused `kBnzwFlagC2FusedGateUp` (`[H, 2*I_tp]` across the contiguous
//           `gate+up` span), un-interleaves each rank's `(gate_tp, up_tp)` and re-fuses into
//           `[H, 2*I_full]` N-fastest!
//         * `down_proj.weight` (`[I_full, H]`):
//           concatenated along axis 0 (rows `r * I_tp .. (r+1) * I_tp - 1`) and rescaled to a
//           unified `per_nblk128` `smax` along `K = I_full` (Gaudi 2 IEEE FP8_143 max=240.0/0x77,
//           0 `exp==15` NaN bytes) so `c2_down_scale` (`F32 [E_local, H/128]`) is 100% splitk=0!
//         * Compact `c2_gate_up_scale` (`F32 [E_local, 2*I_full/128]`) and `c2_down_scale`
//           (`F32 [E_local, H/128]`) emitted 256B-aligned with IEEE CRC-32 checksums.
//
// NEVER mutates input files! Publishes every output `rank{r}.bnzw` atomically via temp+rename.
#pragma once

#include "banz/bnzw_loader.hpp"
#include "banz_c2_pack_format.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

namespace banz_ep4_pack {

// Header flag bit identifying a DP{W}-Attention + EP{W}-MoE `.bnzw` v2 shard.
inline constexpr uint32_t kBnzwFlagEpMoE = 1u << 7;

struct EpRepackOptions {
    std::string input_dir;
    std::string output_dir;
    uint32_t    world_size   = 4u; // 2, 4, or 8
    bool        dry_run      = false;
    bool        verify       = false;
    bool        verify_src   = true;
    bool        quiet        = false;
};

struct EpRankReport {
    uint32_t rank              = 0u;
    uint32_t experts_owned     = 0u;
    uint64_t out_tensors       = 0u;
    uint64_t non_moe_bytes     = 0u;
    uint64_t moe_expert_bytes  = 0u;
    uint64_t out_data_bytes    = 0u;
    uint64_t out_file_bytes    = 0u;
    bool     verified_ok       = false;
};

struct EpRepackReport {
    bool                      ok               = false;
    uint32_t                  world_size       = 0u;
    uint32_t                  num_moe_layers   = 0u;
    uint32_t                  global_experts   = 0u;
    uint32_t                  experts_per_rank = 0u;
    uint32_t                  hidden           = 0u;
    uint32_t                  tp_inter         = 0u;
    uint32_t                  full_inter       = 0u;
    bool                      fused_gate_up    = false;
    std::vector<EpRankReport> ranks;
};

namespace detail {

inline void set_err(std::string* err, const std::string& msg) {
    if (err) *err = msg;
}

inline std::string json_escape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 8u);
    for (unsigned char c : s) {
        switch (c) {
            case '"':  out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\n': out += "\\n";  break;
            case '\r': out += "\\r";  break;
            case '\t': out += "\\t";  break;
            default:   out.push_back(static_cast<char>(c)); break;
        }
    }
    return out;
}

inline std::string hex_crc32(uint32_t v) {
    char buf[16];
    std::snprintf(buf, sizeof(buf), "0x%08x", v);
    return std::string(buf);
}

struct ParsedExpertKey {
    bool        is_expert = false;
    bool        is_c2_scale = false;
    uint32_t    layer_id  = 0u;
    uint32_t    expert_id = 0u;
    std::string prefix; // e.g. "model.language_model.layers.3.mlp.experts."
    std::string suffix; // e.g. "gate_proj.weight"
};

inline ParsedExpertKey parse_expert_tensor_name(const std::string& name) {
    ParsedExpertKey out{};
    const std::string marker = ".mlp.experts.";
    const size_t pos = name.find(marker);
    if (pos == std::string::npos) return out;

    const std::string ltag = "layers.";
    const size_t lpos = name.rfind(ltag, pos);
    if (lpos == std::string::npos) return out;
    const size_t ldig = lpos + ltag.size();
    uint32_t lid = 0u;
    size_t p = ldig;
    if (p >= pos || name[p] < '0' || name[p] > '9') return out;
    while (p < pos && name[p] >= '0' && name[p] <= '9') {
        lid = lid * 10u + static_cast<uint32_t>(name[p] - '0');
        ++p;
    }
    if (p != pos) return out;

    out.layer_id = lid;
    out.prefix   = name.substr(0u, pos + marker.size());
    const std::string tail = name.substr(pos + marker.size());
    if (tail == "c2_gate_up_scale" || tail == "c2_down_scale") {
        out.is_c2_scale = true;
        out.suffix = tail;
        return out;
    }

    const size_t dot = tail.find('.');
    if (dot == std::string::npos || dot == 0u) return out;
    uint32_t eid = 0u;
    for (size_t i = 0u; i < dot; ++i) {
        if (tail[i] < '0' || tail[i] > '9') return out;
        eid = eid * 10u + static_cast<uint32_t>(tail[i] - '0');
    }
    out.is_expert = true;
    out.expert_id = eid;
    out.suffix    = tail.substr(dot + 1u);
    return out;
}

inline bool read_tensor_bytes(int fd, uint64_t data_offset, const ge::BnzwTensorEntry& e,
                              bool verify_crc, std::vector<uint8_t>& dst, std::string* err) {
    dst.resize(static_cast<size_t>(e.nbytes));
    if (e.nbytes == 0ull) return true;
    if (!banz_c2_pack::detail::pread_exact(fd, dst.data(), static_cast<size_t>(e.nbytes),
                                           data_offset + e.offset, nullptr)) {
        set_err(err, "pread_exact failed for " + e.name);
        return false;
    }
    if (verify_crc && e.has_crc32) {
        const uint32_t got = ge::bnzw_crc32_update(0u, dst.data(), dst.size());
        if (got != e.crc32) {
            set_err(err, "CRC32 mismatch reading " + e.name);
            return false;
        }
    }
    return true;
}

// Concatenates `W` equal-shaped tensor shards along `axis` (generic N-D row-major concat).
inline bool concat_nd_shards(const std::vector<std::vector<uint8_t>>& shards,
                             const std::vector<int64_t>& shard_shape,
                             int32_t axis,
                             uint32_t elem_bytes,
                             std::vector<uint8_t>& out,
                             std::vector<int64_t>& out_shape,
                             std::string* err) {
    if (shards.empty() || shard_shape.empty() || axis < 0 ||
        static_cast<size_t>(axis) >= shard_shape.size()) {
        set_err(err, "concat_nd_shards: invalid axis or shape");
        return false;
    }
    const size_t W = shards.size();
    uint64_t outer = 1ull;
    for (int32_t d = 0; d < axis; ++d) outer *= static_cast<uint64_t>(shard_shape[static_cast<size_t>(d)]);
    uint64_t inner_elems = 1ull;
    for (size_t d = static_cast<size_t>(axis); d < shard_shape.size(); ++d) {
        inner_elems *= static_cast<uint64_t>(shard_shape[d]);
    }
    const uint64_t slice_bytes = inner_elems * elem_bytes;
    for (size_t r = 0u; r < W; ++r) {
        if (shards[r].size() != outer * slice_bytes) {
            set_err(err, "concat_nd_shards: unexpected shard byte size");
            return false;
        }
    }
    out_shape = shard_shape;
    out_shape[static_cast<size_t>(axis)] *= static_cast<int64_t>(W);
    out.resize(static_cast<size_t>(outer * W * slice_bytes));
    for (uint64_t o = 0ull; o < outer; ++o) {
        for (size_t r = 0u; r < W; ++r) {
            std::memcpy(out.data() + (o * W + r) * slice_bytes,
                        shards[r].data() + o * slice_bytes,
                        static_cast<size_t>(slice_bytes));
        }
    }
    return true;
}

// Rescales FP8_143 `[K, N]` (N-fastest) tensor whose 2D scales are `[K/128, N/128]` into a unified
// K-invariant `per_nblk128` FP8_143 tensor (Gaudi 2 IEEE FP8_143 max=240.0/0x77, 0 exp==15) +
// compact `[N/128]` FP32 scales + broadcast `[K/128, N/128]` FP32 scales.
inline void rescale_fp8_per_nblk128(const uint8_t* src_w,
                                    const float* src_sc,
                                    uint32_t K,
                                    uint32_t N,
                                    uint8_t* dst_w,
                                    float* dst_sc_2d,
                                    float* dst_sc_compact) {
    const uint32_t kb = K / 128u;
    const uint32_t nb = N / 128u;
    for (uint32_t j = 0u; j < nb; ++j) {
        float smax = 0.0f;
        for (uint32_t i = 0u; i < kb; ++i) {
            const float s = src_sc[size_t(i) * nb + j];
            if (std::isfinite(s) && s > smax) smax = s;
        }
        if (!(smax > 0.0f)) smax = 1e-12f;
        dst_sc_compact[j] = smax;
        for (uint32_t i = 0u; i < kb; ++i) {
            dst_sc_2d[size_t(i) * nb + j] = smax;
            const float s_old = src_sc[size_t(i) * nb + j];
            const float ratio = (std::isfinite(s_old) && s_old > 0.0f) ? (s_old / smax) : 0.0f;
            uint8_t lut[256];
            for (int b = 0; b < 256; ++b) {
                const float v = banz_c2_pack::g2fp8_143_to_f32(static_cast<uint8_t>(b));
                lut[b] = banz_c2_pack::f32_to_g2fp8_143_rne(v * ratio);
            }
            const uint32_t k0 = i * 128u;
            const uint32_t n0 = j * 128u;
            for (uint32_t kr = 0u; kr < 128u; ++kr) {
                const uint8_t* sp = src_w + size_t(k0 + kr) * N + n0;
                uint8_t*       dp = dst_w + size_t(k0 + kr) * N + n0;
                for (uint32_t nc = 0u; nc < 128u; ++nc) {
                    dp[nc] = lut[sp[nc]];
                }
            }
        }
    }
}

struct EpOutTensorMeta {
    std::string          name;
    std::string          dtype_str;
    std::vector<int64_t> shape;
    std::vector<int64_t> global_shape;
    uint64_t             offset      = 0ull;
    uint64_t             nbytes      = 0ull;
    std::string          shard_mode  = "rep";
    int32_t              shard_axis  = -1;
    uint32_t             shard_index = 0u;
    uint32_t             crc32       = 0u;
};

inline std::string serialize_ep_toc_json(uint32_t rank,
                                         uint32_t world_size,
                                         uint64_t data_offset,
                                         uint64_t data_bytes,
                                         bool fused_gate_up,
                                         const std::vector<EpOutTensorMeta>& tensors) {
    std::ostringstream os;
    os << "{\"format\":\"bnzw\",\"version\":2,\"layout\":\"dp_attn_ep_moe\",\"rank\":" << rank
       << ",\"world_size\":" << world_size
       << ",\"ep_world_size\":" << world_size
       << ",\"c2_fused_gate_up\":" << (fused_gate_up ? "true" : "false")
       << ",\"data_offset\":" << data_offset
       << ",\"data_bytes\":" << data_bytes
       << ",\"tensors\":[";
    for (size_t i = 0u; i < tensors.size(); ++i) {
        const auto& t = tensors[i];
        if (i > 0u) os << ",";
        os << "{\"name\":\"" << json_escape(t.name)
           << "\",\"dtype\":\"" << json_escape(t.dtype_str) << "\",\"shape\":[";
        for (size_t d = 0u; d < t.shape.size(); ++d) {
            if (d > 0u) os << ",";
            os << t.shape[d];
        }
        os << "],\"global_shape\":[";
        for (size_t d = 0u; d < t.global_shape.size(); ++d) {
            if (d > 0u) os << ",";
            os << t.global_shape[d];
        }
        os << "],\"offset\":" << t.offset
           << ",\"nbytes\":" << t.nbytes
           << ",\"shard_mode\":\"" << json_escape(t.shard_mode)
           << "\",\"shard_axis\":" << t.shard_axis
           << ",\"shard_index\":" << t.shard_index
           << ",\"crc32\":\"" << hex_crc32(t.crc32) << "\"}";
    }
    os << "]}";
    return os.str();
}

} // namespace detail

// Converts a TP{W} `.bnzw` directory (`rank0.bnzw .. rank{W-1}.bnzw`) into a DP{W}-Attention +
// EP{W}-MoE `.bnzw` v2 directory (`rank0.bnzw .. rank{W-1}.bnzw`).
inline bool repack_tp_dir_to_dp_ep(const EpRepackOptions& opt,
                                   EpRepackReport& report,
                                   std::string* err = nullptr) {
    report = EpRepackReport{};
    const uint32_t W = opt.world_size;
    if (W != 2u && W != 4u && W != 8u) {
        detail::set_err(err, "repack_tp_dir_to_dp_ep: world_size must be 2, 4, or 8");
        return false;
    }
    if (opt.input_dir.empty() || opt.output_dir.empty()) {
        detail::set_err(err, "repack_tp_dir_to_dp_ep: input_dir and output_dir are required");
        return false;
    }
    const std::filesystem::path in_root(opt.input_dir);
    const std::filesystem::path out_root(opt.output_dir);
    if (!opt.dry_run && std::filesystem::exists(out_root)) {
        std::error_code ec;
        if (std::filesystem::equivalent(in_root, out_root, ec)) {
            detail::set_err(err, "repack_tp_dir_to_dp_ep: refusing in-place overwrite of input_dir");
            return false;
        }
    }

    // Open all W TP input shards & inspect MoE layout.
    std::vector<ge::BnzwLoader> loaders(W);
    std::vector<int>            in_fds(W, -1);
    std::vector<std::string>    in_paths(W);
    struct FdGuard {
        std::vector<int>& fds;
        ~FdGuard() {
            for (int& fd : fds) {
                if (fd >= 0) {
                    banz_c2_pack::detail::close_fd(fd);
                    fd = -1;
                }
            }
        }
    } fd_guard{in_fds};

    for (uint32_t r = 0u; r < W; ++r) {
        in_paths[r] = (in_root / ("rank" + std::to_string(r) + ".bnzw")).string();
        if (!loaders[r].open(in_paths[r], true, err)) {
            detail::set_err(err, "failed to open " + in_paths[r] + ": " + (err ? *err : ""));
            return false;
        }
        if (loaders[r].header().world_size != W || loaders[r].header().rank != r) {
            detail::set_err(err, "rank/world_size mismatch in " + in_paths[r]);
            return false;
        }
        in_fds[r] = banz_c2_pack::detail::open_rdonly(in_paths[r]);
        if (in_fds[r] < 0) {
            detail::set_err(err, "failed to open raw fd for " + in_paths[r]);
            return false;
        }
    }

    banz_c2_pack::C2PackInfo info{};
    std::string ierr;
    if (!banz_c2_pack::inspect_moe_layout(loaders[0], info, &ierr) || !info.ok) {
        detail::set_err(err, "inspect_moe_layout failed on rank0.bnzw: " + ierr);
        return false;
    }
    if ((info.num_experts % W) != 0u) {
        detail::set_err(err, "num_experts (" + std::to_string(info.num_experts) +
                                 ") not divisible by world_size (" + std::to_string(W) + ")");
        return false;
    }
    const uint32_t E_global = info.num_experts;
    const uint32_t E_local  = E_global / W;
    const uint32_t H        = info.hidden;
    const uint32_t I_tp     = info.moe_inter;
    const uint32_t I_full   = I_tp * W;
    const bool fused_gu     = (loaders[0].header().flags & banz_c2_pack::kBnzwFlagC2FusedGateUp) != 0u;

    report.world_size       = W;
    report.num_moe_layers   = info.num_moe_layers;
    report.global_experts   = E_global;
    report.experts_per_rank = E_local;
    report.hidden           = H;
    report.tp_inter         = I_tp;
    report.full_inter       = I_full;
    report.fused_gate_up    = fused_gu;
    report.ranks.resize(W);

    // Partition rank0 TOC into non-MoE tensors and MoE layer list.
    std::vector<const ge::BnzwTensorEntry*> non_moe_entries;
    for (const auto& t : loaders[0].manifest().tensors) {
        const auto pk = detail::parse_expert_tensor_name(t.name);
        if (!pk.is_expert && !pk.is_c2_scale) {
            non_moe_entries.push_back(&t);
        }
    }

    // Pre-compute non-MoE replicated sizes for exact reporting / dry-run.
    uint64_t non_moe_rep_bytes = 0ull;
    for (const auto* e0 : non_moe_entries) {
        uint64_t g_elems = 1ull;
        const auto& gshape = e0->global_shape.empty() ? e0->shape : e0->global_shape;
        for (int64_t d : gshape) g_elems *= static_cast<uint64_t>(d);
        const uint64_t nb = g_elems * ge::bnzw_dtype_bytes(e0->dtype);
        non_moe_rep_bytes += banz_c2_pack::align_up_u64(nb, ge::kBnzwAlign);
    }

    const uint32_t hb     = H / 128u;
    const uint32_t ib_ful = I_full / 128u;
    const uint64_t exp_w_gu_bytes  = uint64_t(H) * uint64_t(I_full); // gate or up each
    const uint64_t exp_sc_gu_bytes = uint64_t(hb) * uint64_t(ib_ful) * sizeof(float);
    const uint64_t exp_w_dn_bytes  = uint64_t(I_full) * uint64_t(H);
    const uint64_t exp_sc_dn_bytes = uint64_t(ib_ful) * uint64_t(hb) * sizeof(float);
    const uint64_t c2_gu_sc_bytes  = uint64_t(E_local) * uint64_t(2u * ib_ful) * sizeof(float);
    const uint64_t c2_dn_sc_bytes  = uint64_t(E_local) * uint64_t(hb) * sizeof(float);

    const uint64_t per_layer_moe_bytes =
        uint64_t(E_local) * (2ull * exp_w_gu_bytes + 2ull * exp_sc_gu_bytes +
                             banz_c2_pack::align_up_u64(exp_w_dn_bytes, ge::kBnzwAlign) +
                             banz_c2_pack::align_up_u64(exp_sc_dn_bytes, ge::kBnzwAlign)) +
        banz_c2_pack::align_up_u64(c2_gu_sc_bytes, ge::kBnzwAlign) +
        banz_c2_pack::align_up_u64(c2_dn_sc_bytes, ge::kBnzwAlign);

    if (opt.dry_run) {
        for (uint32_t r = 0u; r < W; ++r) {
            auto& rr = report.ranks[r];
            rr.rank             = r;
            rr.experts_owned    = E_local;
            rr.non_moe_bytes    = non_moe_rep_bytes;
            rr.moe_expert_bytes = uint64_t(info.num_moe_layers) * per_layer_moe_bytes;
            rr.out_data_bytes   = rr.non_moe_bytes + rr.moe_expert_bytes;
            rr.out_file_bytes   = rr.out_data_bytes + (4ull << 20);
            rr.out_tensors      = non_moe_entries.size() +
                                  uint64_t(info.num_moe_layers) * (6ull * E_local + 2ull);
        }
        report.ok = true;
        return true;
    }

    std::error_code mk_ec;
    std::filesystem::create_directories(out_root, mk_ec);
    if (mk_ec) {
        detail::set_err(err, "failed to create output_dir: " + mk_ec.message());
        return false;
    }

    // Build all W EP output shards (streaming tensor-by-tensor for low RAM footprint!).
    for (uint32_t out_r = 0u; out_r < W; ++out_r) {
        const std::string final_path = (out_root / ("rank" + std::to_string(out_r) + ".bnzw")).string();
        const std::string tmp_path   = final_path + ".eprepack.tmp." +
                                       std::to_string(banz_c2_pack::detail::current_pid());

        // Pass 1: Build exact output TOC schema (offsets + shapes) before streaming payload bytes.
        std::vector<detail::EpOutTensorMeta> out_meta;
        out_meta.reserve(non_moe_entries.size() + info.moe_layers.size() * (6u * E_local + 2u));
        uint64_t cursor = 0ull;

        for (const auto* e0 : non_moe_entries) {
            detail::EpOutTensorMeta m{};
            m.name         = e0->name;
            m.dtype_str    = e0->dtype_str;
            m.shape        = e0->global_shape.empty() ? e0->shape : e0->global_shape;
            m.global_shape = m.shape;
            uint64_t elems = 1ull;
            for (int64_t d : m.shape) elems *= static_cast<uint64_t>(d);
            m.nbytes       = elems * ge::bnzw_dtype_bytes(e0->dtype);
            m.offset       = cursor;
            m.shard_mode   = "rep";
            m.shard_axis   = -1;
            m.shard_index  = 0u;
            cursor = banz_c2_pack::align_up_u64(cursor + m.nbytes, ge::kBnzwAlign);
            out_meta.push_back(std::move(m));
        }

        const uint32_t e_begin = out_r * E_local;
        for (const auto& ml : info.moe_layers) {
            const std::string pfx = "model.language_model.layers." + std::to_string(ml.layer_id) + ".mlp.experts.";
            for (uint32_t le = 0u; le < E_local; ++le) {
                const std::string ep = pfx + std::to_string(le) + ".";
                // Keep gate_proj.weight & up_proj.weight strictly contiguous (zero pad between them)
                // so fused `[H, 2*I_full]` c2 gate+up matches GLM-5.3's exact HBM layout!
                {
                    detail::EpOutTensorMeta m{};
                    m.name         = ep + "gate_proj.weight";
                    m.dtype_str    = "F8_E4M3";
                    m.shape        = {int64_t(H), int64_t(I_full)};
                    m.global_shape = {int64_t(H), int64_t(I_full)};
                    m.offset       = cursor;
                    m.nbytes       = exp_w_gu_bytes;
                    m.shard_mode   = "ep";
                    m.shard_axis   = 0;
                    m.shard_index  = out_r;
                    cursor = banz_c2_pack::align_up_u64(cursor + m.nbytes, ge::kBnzwAlign); // 0 pad when multiple of 256B (GLM-5.3)
                    out_meta.push_back(std::move(m));
                }
                {
                    detail::EpOutTensorMeta m{};
                    m.name         = ep + "up_proj.weight";
                    m.dtype_str    = "F8_E4M3";
                    m.shape        = {int64_t(H), int64_t(I_full)};
                    m.global_shape = {int64_t(H), int64_t(I_full)};
                    m.offset       = cursor;
                    m.nbytes       = exp_w_gu_bytes;
                    m.shard_mode   = "ep";
                    m.shard_axis   = 0;
                    m.shard_index  = out_r;
                    cursor = banz_c2_pack::align_up_u64(cursor + m.nbytes, ge::kBnzwAlign);
                    out_meta.push_back(std::move(m));
                }
                {
                    detail::EpOutTensorMeta m{};
                    m.name         = ep + "gate_proj.weight_scale_inv";
                    m.dtype_str    = "F32";
                    m.shape        = {int64_t(hb), int64_t(ib_ful)};
                    m.global_shape = {int64_t(hb), int64_t(ib_ful)};
                    m.offset       = cursor;
                    m.nbytes       = exp_sc_gu_bytes;
                    m.shard_mode   = "ep";
                    m.shard_axis   = 0;
                    m.shard_index  = out_r;
                    cursor = banz_c2_pack::align_up_u64(cursor + m.nbytes, ge::kBnzwAlign); // 0 pad when multiple of 256B (GLM-5.3)
                    out_meta.push_back(std::move(m));
                }
                {
                    detail::EpOutTensorMeta m{};
                    m.name         = ep + "up_proj.weight_scale_inv";
                    m.dtype_str    = "F32";
                    m.shape        = {int64_t(hb), int64_t(ib_ful)};
                    m.global_shape = {int64_t(hb), int64_t(ib_ful)};
                    m.offset       = cursor;
                    m.nbytes       = exp_sc_gu_bytes;
                    m.shard_mode   = "ep";
                    m.shard_axis   = 0;
                    m.shard_index  = out_r;
                    cursor = banz_c2_pack::align_up_u64(cursor + m.nbytes, ge::kBnzwAlign);
                    out_meta.push_back(std::move(m));
                }
                {
                    detail::EpOutTensorMeta m{};
                    m.name         = ep + "down_proj.weight";
                    m.dtype_str    = "F8_E4M3";
                    m.shape        = {int64_t(I_full), int64_t(H)};
                    m.global_shape = {int64_t(I_full), int64_t(H)};
                    m.offset       = cursor;
                    m.nbytes       = exp_w_dn_bytes;
                    m.shard_mode   = "ep";
                    m.shard_axis   = 0;
                    m.shard_index  = out_r;
                    cursor = banz_c2_pack::align_up_u64(cursor + m.nbytes, ge::kBnzwAlign);
                    out_meta.push_back(std::move(m));
                }
                {
                    detail::EpOutTensorMeta m{};
                    m.name         = ep + "down_proj.weight_scale_inv";
                    m.dtype_str    = "F32";
                    m.shape        = {int64_t(ib_ful), int64_t(hb)};
                    m.global_shape = {int64_t(ib_ful), int64_t(hb)};
                    m.offset       = cursor;
                    m.nbytes       = exp_sc_dn_bytes;
                    m.shard_mode   = "ep";
                    m.shard_axis   = 0;
                    m.shard_index  = out_r;
                    cursor = banz_c2_pack::align_up_u64(cursor + m.nbytes, ge::kBnzwAlign);
                    out_meta.push_back(std::move(m));
                }
            }
            {
                detail::EpOutTensorMeta m{};
                m.name         = banz_c2_pack::c2_gate_up_scale_name(ml.layer_id);
                m.dtype_str    = "F32";
                m.shape        = {int64_t(E_local), int64_t(2u * ib_ful)};
                m.global_shape = {int64_t(E_global), int64_t(2u * ib_ful)};
                m.offset       = cursor;
                m.nbytes       = c2_gu_sc_bytes;
                m.shard_mode   = "ep";
                m.shard_axis   = 0;
                m.shard_index  = out_r;
                cursor = banz_c2_pack::align_up_u64(cursor + m.nbytes, ge::kBnzwAlign);
                out_meta.push_back(std::move(m));
            }
            {
                detail::EpOutTensorMeta m{};
                m.name         = banz_c2_pack::c2_down_scale_name(ml.layer_id);
                m.dtype_str    = "F32";
                m.shape        = {int64_t(E_local), int64_t(hb)};
                m.global_shape = {int64_t(E_global), int64_t(hb)};
                m.offset       = cursor;
                m.nbytes       = c2_dn_sc_bytes;
                m.shard_mode   = "ep";
                m.shard_axis   = 0;
                m.shard_index  = out_r;
                cursor = banz_c2_pack::align_up_u64(cursor + m.nbytes, ge::kBnzwAlign);
                out_meta.push_back(std::move(m));
            }
        }
        const uint64_t out_data_bytes = cursor;
        const uint64_t toc_offset     = ge::kBnzwHeaderSize + ge::kBnzwHeaderV2ExtSize;
        uint64_t out_data_offset      = banz_c2_pack::align_up_u64(toc_offset + out_meta.size() * 220ull + 65536ull, ge::kBnzwAlign);
        std::string toc_json;
        for (int it = 0; it < 4; ++it) {
            toc_json = detail::serialize_ep_toc_json(out_r, W, out_data_offset, out_data_bytes, fused_gu, out_meta);
            const uint64_t needed = banz_c2_pack::align_up_u64(toc_offset + toc_json.size() + 256ull, ge::kBnzwAlign);
            if (needed == out_data_offset) break;
            out_data_offset = needed;
        }

        int out_fd = banz_c2_pack::detail::open_create_trunc_rw(tmp_path);
        if (out_fd < 0) {
            detail::set_err(err, "failed to create temp output " + tmp_path);
            return false;
        }
        bool keep_tmp = false;
        struct OutGuard {
            int& fd;
            const std::string& p;
            bool& keep;
            ~OutGuard() {
                if (fd >= 0) { banz_c2_pack::detail::close_fd(fd); fd = -1; }
                if (!keep) { std::error_code ec; std::filesystem::remove(p, ec); }
            }
        } out_guard{out_fd, tmp_path, keep_tmp};

        size_t meta_idx = 0u;
        // Write un-sharded / replicated non-MoE tensors.
        for (const auto* e0 : non_moe_entries) {
            auto& om = out_meta[meta_idx++];
            std::vector<uint8_t> buf;
            const bool is_sharded = (e0->shard_mode == "shard") && (e0->shard_axis >= 0) &&
                                    !e0->global_shape.empty() && (e0->shape != e0->global_shape);
            if (!is_sharded) {
                if (!detail::read_tensor_bytes(in_fds[0], loaders[0].header().data_offset, *e0,
                                               opt.verify_src, buf, err)) {
                    return false;
                }
            } else {
                std::vector<std::vector<uint8_t>> shards(W);
                for (uint32_t r = 0u; r < W; ++r) {
                    const auto* er = loaders[r].find_entry(e0->name);
                    if (!er) {
                        detail::set_err(err, "missing tensor " + e0->name + " in rank" + std::to_string(r));
                        return false;
                    }
                    if (!detail::read_tensor_bytes(in_fds[r], loaders[r].header().data_offset, *er,
                                                   opt.verify_src, shards[r], err)) {
                        return false;
                    }
                }
                std::vector<int64_t> out_sh;
                if (!detail::concat_nd_shards(shards, e0->shape, e0->shard_axis,
                                              ge::bnzw_dtype_bytes(e0->dtype), buf, out_sh, err)) {
                    return false;
                }
            }
            if (buf.size() != om.nbytes) {
                detail::set_err(err, "size mismatch writing replicated " + om.name);
                return false;
            }
            om.crc32 = ge::bnzw_crc32_update(0u, buf.data(), buf.size());
            if (!banz_c2_pack::detail::pwrite_exact(out_fd, buf.data(), buf.size(),
                                                    out_data_offset + om.offset, nullptr)) {
                detail::set_err(err, "pwrite_exact failed for " + om.name);
                return false;
            }
        }

        // Write EP-owned full-width `I_full = W * I_tp` experts for rank `out_r`.
        const uint32_t ib_tp = I_tp / 128u;
        for (const auto& ml : info.moe_layers) {
            const std::string pfx = "model.language_model.layers." + std::to_string(ml.layer_id) + ".mlp.experts.";
            std::vector<float> c2_gu_layer(size_t(E_local) * size_t(2u * ib_ful), 0.0f);
            std::vector<float> c2_dn_layer(size_t(E_local) * size_t(hb), 0.0f);

            for (uint32_t le = 0u; le < E_local; ++le) {
                const uint32_t ge_id = e_begin + le;
                const std::string src_ep = pfx + std::to_string(ge_id) + ".";

                // Read W TP slices of gate, up, gate_sc, up_sc, down, down_sc.
                std::vector<uint8_t> full_g(exp_w_gu_bytes, 0u);
                std::vector<uint8_t> full_u(exp_w_gu_bytes, 0u);
                std::vector<float>   full_gs(size_t(hb) * size_t(ib_ful), 0.0f);
                std::vector<float>   full_us(size_t(hb) * size_t(ib_ful), 0.0f);
                std::vector<uint8_t> raw_dn(exp_w_dn_bytes, 0u);
                std::vector<float>   raw_ds(size_t(ib_ful) * size_t(hb), 0.0f);

                for (uint32_t r = 0u; r < W; ++r) {
                    const auto* eg  = loaders[r].find_entry(src_ep + "gate_proj.weight");
                    const auto* eu  = loaders[r].find_entry(src_ep + "up_proj.weight");
                    const auto* egs = loaders[r].find_entry(src_ep + "gate_proj.weight_scale_inv");
                    const auto* eus = loaders[r].find_entry(src_ep + "up_proj.weight_scale_inv");
                    const auto* ed  = loaders[r].find_entry(src_ep + "down_proj.weight");
                    const auto* eds = loaders[r].find_entry(src_ep + "down_proj.weight_scale_inv");
                    if (!eg || !eu || !egs || !eus || !ed || !eds) {
                        detail::set_err(err, "missing expert tensor " + src_ep + " in rank" + std::to_string(r));
                        return false;
                    }
                    std::vector<uint8_t> bg, bu, bgs, bus, bd, bds;
                    if (!detail::read_tensor_bytes(in_fds[r], loaders[r].header().data_offset, *eg, opt.verify_src, bg, err) ||
                        !detail::read_tensor_bytes(in_fds[r], loaders[r].header().data_offset, *eu, opt.verify_src, bu, err) ||
                        !detail::read_tensor_bytes(in_fds[r], loaders[r].header().data_offset, *egs, opt.verify_src, bgs, err) ||
                        !detail::read_tensor_bytes(in_fds[r], loaders[r].header().data_offset, *eus, opt.verify_src, bus, err) ||
                        !detail::read_tensor_bytes(in_fds[r], loaders[r].header().data_offset, *ed, opt.verify_src, bd, err) ||
                        !detail::read_tensor_bytes(in_fds[r], loaders[r].header().data_offset, *eds, opt.verify_src, bds, err)) {
                        return false;
                    }

                    // Handle both fused `[H, 2*I_tp]` (across contiguous bg+bu) and separate `[H, I_tp]`.
                    if (fused_gu) {
                        std::vector<uint8_t> comb(bg.size() + bu.size());
                        std::memcpy(comb.data(), bg.data(), bg.size());
                        std::memcpy(comb.data() + bg.size(), bu.data(), bu.size());
                        std::vector<uint8_t> comb_s(bgs.size() + bus.size());
                        std::memcpy(comb_s.data(), bgs.data(), bgs.size());
                        std::memcpy(comb_s.data() + bgs.size(), bus.data(), bus.size());
                        const auto* cs_f = reinterpret_cast<const float*>(comb_s.data());
                        for (uint32_t h = 0u; h < H; ++h) {
                            const uint8_t* row = comb.data() + size_t(h) * (2u * I_tp);
                            std::memcpy(full_g.data() + size_t(h) * I_full + size_t(r) * I_tp, row, I_tp);
                            std::memcpy(full_u.data() + size_t(h) * I_full + size_t(r) * I_tp, row + I_tp, I_tp);
                        }
                        for (uint32_t kh = 0u; kh < hb; ++kh) {
                            const float* srow = cs_f + size_t(kh) * (2u * ib_tp);
                            std::memcpy(full_gs.data() + size_t(kh) * ib_ful + size_t(r) * ib_tp,
                                        srow, ib_tp * sizeof(float));
                            std::memcpy(full_us.data() + size_t(kh) * ib_ful + size_t(r) * ib_tp,
                                        srow + ib_tp, ib_tp * sizeof(float));
                        }
                    } else {
                        const auto* gs_f = reinterpret_cast<const float*>(bgs.data());
                        const auto* us_f = reinterpret_cast<const float*>(bus.data());
                        for (uint32_t h = 0u; h < H; ++h) {
                            std::memcpy(full_g.data() + size_t(h) * I_full + size_t(r) * I_tp,
                                        bg.data() + size_t(h) * I_tp, I_tp);
                            std::memcpy(full_u.data() + size_t(h) * I_full + size_t(r) * I_tp,
                                        bu.data() + size_t(h) * I_tp, I_tp);
                        }
                        for (uint32_t kh = 0u; kh < hb; ++kh) {
                            std::memcpy(full_gs.data() + size_t(kh) * ib_ful + size_t(r) * ib_tp,
                                        gs_f + size_t(kh) * ib_tp, ib_tp * sizeof(float));
                            std::memcpy(full_us.data() + size_t(kh) * ib_ful + size_t(r) * ib_tp,
                                        us_f + size_t(kh) * ib_tp, ib_tp * sizeof(float));
                        }
                    }

                    // Down projection concatenates along axis 0 (`I_tp` rows per rank).
                    std::memcpy(raw_dn.data() + size_t(r) * size_t(I_tp) * size_t(H), bd.data(), bd.size());
                    std::memcpy(raw_ds.data() + size_t(r) * size_t(ib_tp) * size_t(hb),
                                bds.data(), bds.size());
                }

                // Rescale gate, up, and down cleanly to unified `per_nblk128` Gaudi 2 IEEE FP8_143!
                std::vector<uint8_t> c2_g(exp_w_gu_bytes, 0u);
                std::vector<uint8_t> c2_u(exp_w_gu_bytes, 0u);
                std::vector<float>   c2_gs(size_t(hb) * size_t(ib_ful), 0.0f);
                std::vector<float>   c2_us(size_t(hb) * size_t(ib_ful), 0.0f);
                std::vector<uint8_t> c2_dn(exp_w_dn_bytes, 0u);
                std::vector<float>   c2_ds(size_t(ib_ful) * size_t(hb), 0.0f);

                float* gu_row = c2_gu_layer.data() + size_t(le) * size_t(2u * ib_ful);
                float* dn_row = c2_dn_layer.data() + size_t(le) * size_t(hb);
                detail::rescale_fp8_per_nblk128(full_g.data(), full_gs.data(), H, I_full,
                                                c2_g.data(), c2_gs.data(), gu_row);
                detail::rescale_fp8_per_nblk128(full_u.data(), full_us.data(), H, I_full,
                                                c2_u.data(), c2_us.data(), gu_row + ib_ful);
                detail::rescale_fp8_per_nblk128(raw_dn.data(), raw_ds.data(), I_full, H,
                                                c2_dn.data(), c2_ds.data(), dn_row);

                // Re-interleave into fused `[H, 2*I_full]` across contiguous (gate, up) if fused_gu!
                std::vector<uint8_t> out_g = std::move(c2_g);
                std::vector<uint8_t> out_u = std::move(c2_u);
                std::vector<float>   out_gs = std::move(c2_gs);
                std::vector<float>   out_us = std::move(c2_us);
                if (fused_gu) {
                    std::vector<uint8_t> fused_w(2ull * exp_w_gu_bytes, 0u);
                    std::vector<float>   fused_s(2ull * size_t(hb) * size_t(ib_ful), 0.0f);
                    for (uint32_t h = 0u; h < H; ++h) {
                        uint8_t* row = fused_w.data() + size_t(h) * (2u * I_full);
                        std::memcpy(row, out_g.data() + size_t(h) * I_full, I_full);
                        std::memcpy(row + I_full, out_u.data() + size_t(h) * I_full, I_full);
                    }
                    for (uint32_t kh = 0u; kh < hb; ++kh) {
                        float* srow = fused_s.data() + size_t(kh) * (2u * ib_ful);
                        std::memcpy(srow, out_gs.data() + size_t(kh) * ib_ful, ib_ful * sizeof(float));
                        std::memcpy(srow + ib_ful, out_us.data() + size_t(kh) * ib_ful, ib_ful * sizeof(float));
                    }
                    std::memcpy(out_g.data(), fused_w.data(), exp_w_gu_bytes);
                    std::memcpy(out_u.data(), fused_w.data() + exp_w_gu_bytes, exp_w_gu_bytes);
                    std::memcpy(out_gs.data(), fused_s.data(), exp_sc_gu_bytes);
                    std::memcpy(out_us.data(), reinterpret_cast<const uint8_t*>(fused_s.data()) + exp_sc_gu_bytes,
                                exp_sc_gu_bytes);
                }

                auto write_meta_buf = [&](const void* ptr, size_t nbytes) -> bool {
                    auto& om = out_meta[meta_idx++];
                    const auto* bp = static_cast<const uint8_t*>(ptr);
                    om.crc32 = ge::bnzw_crc32_update(0u, bp, nbytes);
                    if (!banz_c2_pack::detail::pwrite_exact(out_fd, bp, nbytes,
                                                            out_data_offset + om.offset, nullptr)) {
                        detail::set_err(err, "pwrite_exact failed for " + om.name);
                        return false;
                    }
                    return true;
                };
                if (!write_meta_buf(out_g.data(), out_g.size()) ||
                    !write_meta_buf(out_u.data(), out_u.size()) ||
                    !write_meta_buf(out_gs.data(), out_gs.size() * sizeof(float)) ||
                    !write_meta_buf(out_us.data(), out_us.size() * sizeof(float)) ||
                    !write_meta_buf(c2_dn.data(), c2_dn.size()) ||
                    !write_meta_buf(c2_ds.data(), c2_ds.size() * sizeof(float))) {
                    return false;
                }
            }

            // Write layer compact c2 scales.
            {
                auto& om = out_meta[meta_idx++];
                const auto* bp = reinterpret_cast<const uint8_t*>(c2_gu_layer.data());
                om.crc32 = ge::bnzw_crc32_update(0u, bp, c2_gu_layer.size() * sizeof(float));
                if (!banz_c2_pack::detail::pwrite_exact(out_fd, bp, c2_gu_layer.size() * sizeof(float),
                                                        out_data_offset + om.offset, nullptr)) {
                    detail::set_err(err, "pwrite_exact failed for " + om.name);
                    return false;
                }
            }
            {
                auto& om = out_meta[meta_idx++];
                const auto* bp = reinterpret_cast<const uint8_t*>(c2_dn_layer.data());
                om.crc32 = ge::bnzw_crc32_update(0u, bp, c2_dn_layer.size() * sizeof(float));
                if (!banz_c2_pack::detail::pwrite_exact(out_fd, bp, c2_dn_layer.size() * sizeof(float),
                                                        out_data_offset + om.offset, nullptr)) {
                    detail::set_err(err, "pwrite_exact failed for " + om.name);
                    return false;
                }
            }
        }

        // Finalize TOC JSON + v2 header + atomic rename.
        const std::string final_toc =
            detail::serialize_ep_toc_json(out_r, W, out_data_offset, out_data_bytes, fused_gu, out_meta);
        if (toc_offset + final_toc.size() > out_data_offset) {
            detail::set_err(err, "EP TOC overflowed reserved header region");
            return false;
        }
        ge::BnzwHeader hdr{};
        std::memcpy(hdr.magic, ge::kBnzwMagic, sizeof(hdr.magic));
        hdr.version      = ge::kBnzwVersionV2;
        hdr.flags        = ge::kBnzwFlagHasCrc32 | banz_c2_pack::kBnzwFlagC2PerNblk128 | kBnzwFlagEpMoE |
                           (fused_gu ? banz_c2_pack::kBnzwFlagC2FusedGateUp : 0u);
        hdr.rank         = out_r;
        hdr.world_size   = W;
        hdr.align_bytes  = static_cast<uint32_t>(ge::kBnzwAlign);
        hdr.tensor_count = static_cast<uint32_t>(out_meta.size());
        hdr.toc_offset   = toc_offset;
        hdr.toc_len      = final_toc.size();
        hdr.data_offset  = out_data_offset;
        hdr.data_bytes   = out_data_bytes;

        ge::BnzwHeaderV2Ext ext{};
        ext.toc_crc32 = ge::bnzw_crc32_update(
            0u, reinterpret_cast<const uint8_t*>(final_toc.data()), final_toc.size());

        if (!banz_c2_pack::detail::pwrite_exact(out_fd, reinterpret_cast<const uint8_t*>(&hdr), sizeof(hdr), 0ull, nullptr) ||
            !banz_c2_pack::detail::pwrite_exact(out_fd, reinterpret_cast<const uint8_t*>(&ext), sizeof(ext), ge::kBnzwHeaderSize, nullptr) ||
            !banz_c2_pack::detail::pwrite_exact(out_fd, reinterpret_cast<const uint8_t*>(final_toc.data()), final_toc.size(), toc_offset, nullptr)) {
            detail::set_err(err, "pwrite_exact failed writing EP header/TOC");
            return false;
        }
        if (out_data_bytes > 0ull) {
            const uint8_t zero_byte = 0u;
            if (!banz_c2_pack::detail::pwrite_exact(out_fd, &zero_byte, 1ull,
                                                    out_data_offset + out_data_bytes - 1ull, nullptr)) {
                detail::set_err(err, "pwrite_exact failed writing EP trailing alignment byte");
                return false;
            }
        }
        banz_c2_pack::detail::close_fd(out_fd);
        out_fd = -1;

        if (opt.verify) {
            ge::BnzwLoader chk;
            if (!chk.open(tmp_path, true, err)) {
                return false;
            }
            const auto vr = chk.verify_cpu(true);
            if (!vr.ok) {
                detail::set_err(err, "EP output verify_cpu failed");
                return false;
            }
        }
        std::error_code ren_ec;
        std::filesystem::rename(tmp_path, final_path, ren_ec);
        if (ren_ec) {
            detail::set_err(err, "atomic rename failed: " + ren_ec.message());
            return false;
        }
        keep_tmp = true;

        auto& rr = report.ranks[out_r];
        rr.rank             = out_r;
        rr.experts_owned    = E_local;
        rr.out_tensors      = out_meta.size();
        rr.non_moe_bytes    = non_moe_rep_bytes;
        rr.moe_expert_bytes = out_data_bytes - non_moe_rep_bytes;
        rr.out_data_bytes   = out_data_bytes;
        rr.out_file_bytes   = out_data_offset + out_data_bytes;
        rr.verified_ok      = opt.verify;
    }

    report.ok = true;
    return true;
}

} // namespace banz_ep4_pack
