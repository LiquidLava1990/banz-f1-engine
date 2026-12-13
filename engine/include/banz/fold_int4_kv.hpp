#pragma once
#include "banz/scal_packets.hpp"
#include <optional>
#include <span>

namespace ge {
// Dense decode slots share a pitch but may have different prefix lengths.
// Every prefix must already be resident in the persistent BF16 cache.
inline bool can_append_kv_batch(uint32_t slots, uint32_t pitch, uint32_t capacity,
        std::span<const uint32_t> valid, const uint32_t* positions,
        uint32_t uniform_position, bool remapped, uint64_t dummy_mask) noexcept {
    if (slots<2 || slots>32 || slots>capacity || slots>valid.size() ||
        remapped || dummy_mask || !pitch || uint64_t(slots)*pitch>0x7fffffffU)
        return false;
    for (uint32_t i=0;i<slots;++i) {
        const uint32_t pos=positions ? positions[i] : uniform_position;
        if (pos>=pitch || pos>valid[i]) return false;
    }
    return true;
}

// INT4 KV rows have one FP32 scale per 256 values. Flatten the prefix
// of each slot into tiles while preserving each tensor's slot pitch.
// The dequantizer addresses tiles along dimension 0 and slots along 1.
struct FoldedKv {
    BlockTpcTensor packed, scales, output;
    uint32_t tiles, box;
};
inline std::optional<FoldedKv> fold_int4_kv(uint64_t packed, uint64_t scales,
        uint64_t output, uint32_t slots, uint32_t rows, uint32_t pitch,
        uint32_t width) noexcept {
    if (!packed || !scales || !output || slots < 2 || slots > 32 || !rows ||
        rows >= pitch || !width || width%256 || uint64_t(width)*pitch > 0x7fffffffu)
        return std::nullopt;
    const uint32_t tiles = rows*(width/256);
    // Keep scale vectors aligned and use the 16-tile vector loop throughout.
    if (tiles%64 || (pitch*(width/256))%64) return std::nullopt;
    const uint32_t chunks = (24u + slots - 1u) / slots;
    const uint32_t box = ((tiles/64u + chunks-1u) / chunks) * 64u;
    auto view = [&](uint64_t va, TpcTensorDataType type, uint32_t elements) {
        auto t = make_tpc_tensor_2d(va, type, elements * rows, slots);
        t.dim_1_stride = elements * pitch;
        return t;
    };
    return FoldedKv{view(packed,kTpcDtUint8,width/2), view(scales,kTpcDtFp32,width/256),
                    view(output,kTpcDtBf16,width), tiles, box};
}
} // namespace ge
