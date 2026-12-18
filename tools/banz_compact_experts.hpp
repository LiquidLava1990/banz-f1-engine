#pragma once
#include "banz/hw_direct_scal.hpp"
#include <array>
#include <span>
#include <vector>

namespace banz::compact {
#if defined(BANZ_COMPACT_V5) && BANZ_COMPACT_V5
inline constexpr bool enabled = true;
#else
inline constexpr bool enabled = false;
#endif
constexpr bool selected(unsigned tokens) { return enabled && (tokens == 16 || tokens == 32); }
inline constexpr auto pack_elf = enabled ? "banz_moe_dedup_pack_compact_v5.o" : "banz_moe_dedup_pack_f8_bf16.o";
constexpr unsigned rows_per_slot = 8, max_slots = 256, emit_count = 16;

// Capacity is a worst-case bound. Firmware consumes only the occupied prefix.
struct Layout {
    unsigned tokens, top_k, experts;
    unsigned slots() const { return tokens * top_k; }
    unsigned rows() const { return slots() * rows_per_slot; }
    bool valid() const {
        return tokens <= 32 && top_k && top_k <= 32 && experts && experts <= 512 &&
               slots() <= max_slots;
    }
};

// Caller allocates the uniform M8 layout before constructing any tensors.
// Count is the aligned two-word view of the same v5 record used by both GEMMs.
inline bool bind_count(ge::TpcLaunchParams& p, const ge::BlockTpcTensor& count,
                       uint64_t expected_va, unsigned scratch_rows) {
    const auto& s = p.srfs;
    if (s.size() != 11 || p.tensors.size() != 11 || s[0] || (s[9] & ~1u)) return false;
    Layout l{s[2], s[3], s[4]};
    if (!l.valid() || !l.tokens || s[5] != l.slots() || s[6] || s[7] || s[8] ||
        scratch_rows < l.rows() || p.grid_size[0] != l.rows() ||
        !expected_va || expected_va % 8 || count.dim_0_size != 2 || count.dim_0_stride != 1 ||
        (uint64_t(count.base_addr_high) << 32 | count.base_addr_low) != expected_va ||
        (count.tensor_config & 15u) != ge::kTpcDtInt32 ||
        p.tensors[4].dim_0_size != l.slots() || p.tensors[5].dim_0_size < l.rows() ||
        p.tensors[6].dim_0_size < l.rows() || p.tensors[8].dim_1_size < l.rows() ||
        p.tensors[9].dim_0_size < l.rows()) return false;
    p.tensors[10] = count;
    p.srfs[9] |= emit_count;
    return true;
}

// Independent CPU reference for mode 0 and fixed-order mode 1.
struct Plan {
    std::vector<int> slot_expert, row_route, route_row;
    unsigned active = 0;
};
inline bool pack(Layout l, std::span<const int> ids, Plan& out) {
    out = {};
    if (!l.valid() || ids.size() != l.slots()) return false;
    std::array<unsigned,512> counts{}, cursor{};
    for (int id : ids) {
        if (id < 0 || unsigned(id) >= l.experts) return false;
        ++counts[id];
    }
    out.slot_expert.assign(l.slots(), -1);
    out.row_route.assign(l.rows(), -1);
    out.route_row.resize(ids.size());
    for (unsigned e = 0; e < l.experts; ++e) {
        cursor[e] = out.active * rows_per_slot;
        for (unsigned n = 0; n < counts[e]; n += rows_per_slot)
            out.slot_expert[out.active++] = int(e);
    }
    for (unsigned i = 0; i < ids.size(); ++i) {
        const auto row = cursor[ids[i]]++;
        out.route_row[i] = int(row);
        out.row_route[row] = int(i);
    }
    return true;
}
} // namespace banz::compact
