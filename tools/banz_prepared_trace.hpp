#pragma once
#include "banz/hw_direct_scal.hpp"
#include "banz_chain_trace_export.hpp"
#include <cstdlib>
#include <mutex>
#include <functional>
namespace banz::chaintrace {

inline uint64_t mme_dtype_bytes_x2(ge::MmeDType d) {
    switch (d) {
        case ge::MmeDType::FP8_143:
        case ge::MmeDType::FP8_152: return 2u; // 1 byte, stored x2 for integer math
        case ge::MmeDType::FP32:    return 8u;
        default:                    return 4u; // BF16 / FP16
    }
}

// Appends one CSV row per op. `namer(op_index, op)` may return a kernel/GEMM name and layer id
// (runner-side knowledge); without it TPC rows use the kernel text VA and layer -1.
using ChainOpNamer = std::function<std::string(size_t, const ge::ChainOpSpec&, int64_t& layer)>;

inline bool append_chain_csv(const char* path, const std::vector<ge::ChainOpSpec>& ops,
                             uint32_t segment, const ChainOpNamer* namer = nullptr) {
    std::FILE* f = std::fopen(path, "a");
    if (!f) return false;
    for (size_t i = 0; i < ops.size(); ++i) {
        const auto& s = ops[i];
        OpRecord r{};
        int64_t layer = -1;
        std::string name;
        if (namer) name = (*namer)(i, s, layer);
        if (s.kind == ge::ChainOpKind::kWaveMmeOp9) {
            r.engine = Engine::kOp9;
            r.weight_static = false;
        } else if (s.engine_group == ge::kScalGroupMme) {
            r.engine = Engine::kMme;
            if (s.mme_tmpl) {
                const auto& k = s.mme_tmpl->key;
                r.weight_bytes = uint64_t(k.k) * uint64_t(k.n) * uint64_t(k.batch) *
                                 mme_dtype_bytes_x2(k.dtype) / 2u;
                r.act_bytes = uint64_t(k.m) * (uint64_t(k.k) + uint64_t(k.n)) * 2u; // estimate: BF16 A in + C out
                r.write_bytes = uint64_t(k.m) * uint64_t(k.n) * 2u;
                if (name.empty()) name = "mme_" + std::to_string(k.m) + "x" + std::to_string(k.k) + "x" + std::to_string(k.n);
            }
        } else {
            r.engine = Engine::kTpc;
            uint64_t boxes = 1u;
            for (int d = 0; d < 5; ++d) {
                const uint32_t bs = s.tpc.box_size[d] ? s.tpc.box_size[d] : 1u;
                boxes *= (s.tpc.grid_size[d] + bs - 1u) / bs;
            }
            r.tpc_boxes = uint32_t(boxes > 0xFFFFu ? 0xFFFFu : boxes); // uncapped; simulator clamps
            if (name.empty()) {
                char buf[40];
                std::snprintf(buf, sizeof(buf), "tpc_%llx", (unsigned long long)s.tpc.kernel_text_hbm_va);
                name = buf;
            }
        }
        r.name = name;
        r.layer = (layer < 0) ? hbmsched::kNoLayer : uint32_t(layer);
        r.barrier_before = (s.wait_before != ge::ChainBarrierMode::kNone) ||
                           ((s.flags & ge::kChainOpExplicitSobSlots) != 0u && s.wait_sob_mask != 0u);
        r.sibling_of_prev = (s.flags & ge::kChainOpSameGroupAsPrev) != 0u;
        if (std::fprintf(f, "%s\n", to_csv_line(segment, uint32_t(i), r).c_str()) < 0) {
            std::fclose(f);
            return false;
        }
    }
    return std::fclose(f) == 0;
}

// One output per process. Serialize whole segments when multiple threads prepare chains.
inline void trace_prepared_segment(const std::vector<ge::ChainOpSpec>& ops) {
    const char* path = std::getenv("BANZ_CHAIN_TRACE");
    if (!path || !*path) return;
    static std::mutex lock;
    static uint32_t segment = 0;
    std::lock_guard<std::mutex> guard(lock);
    if (!append_chain_csv(path, ops, segment++))
        std::fprintf(stderr, "BANZ_CHAIN_TRACE failed to append %s\n", path);
}
} // namespace banz::chaintrace

