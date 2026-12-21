// SPDX-License-Identifier: Apache-2.0
// CPU test of the two Direct Decode drop-in chain builders for rows >= 24:
//   tools/banz_dsv41_dd_4op_moe.hpp  (`Dd4OpDoubleBufMoe`, double-buffered contiguous w13 routed MoE)
//   tools/banz_dsv41_dd_mme_attn.hpp (`DdBatchedMmeAttn`, batched MME paged attention)
//
// What it holds them to:
//   1. SRAM: every layout under the 47 MiB cap with no overlapping region (EP4 and TP4 MoE at cap 8 and cap 32,
//      attention tiles behind the engine's attention scratch at rows 24, 48, 64, 72, 96).
//   2. Hazards: each emitted chain is run through a model of the card built here from the launch descriptors alone
//      (every TPC and MME engine runs its launches in chain order, a wait holds a launch until the SOB counters
//      reach the count of the earlier signals, every engine has its own random speed). No launch may touch a buffer
//      while a launch that conflicts with it is still running, every read must see the data of the expert or row
//      group it belongs to, and the chain must finish. The engine's own single-buffer chain goes through the same
//      model as a control, and chains broken on purpose must fail it.
//      Limit of this check: which bytes each TPC of a launch touches (the "lane" of a touch below) is taken from the
//      kernel sources, the same reading the builders rely on (`banz_dsv4_dec_rmw_2op_f8.c`: rows `m = tid` step 24
//      at :395 and :641, the unpack's column split at :657, ScatterAdd and the epilogue by column block at :473 and
//      :539; the softmax and merge ELFs split query rows by index-space box). The model proves the waits given
//      those splits; it does not derive the splits, and it models launches that fill every engine of their group.
//   3. Overlap: the next expert's w13 unpack starts while the w13 MME of the one ahead still runs (never in the
//      engine's chain).
//   4. Host-ECB: the engine's scanner finds exactly the patch sites the builders list, and a patched image equals
//      the image built from the real addresses byte for byte.
//   5. Attention math: the MME pipeline against the paged TPC kernel's math (cosine and max difference).
//   6. Fail closed: every missing kernel, MME shape, pack layout or SRAM byte blocks the builder with a reason.
//
// Build: g++ -std=c++20 -Wall -Wextra -Wpedantic -Werror -O2 -mno-ms-bitfields -Iengine/include -Itools
//            engine/tests/test_dsv41_dd_mme_attn_and_4op.cpp -o test_dsv41_dd_mme_attn_and_4op -pthread

#include "../../tools/banz_dsv41_dd_mme_attn.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <map>
#include <string>
#include <vector>

namespace {

int g_passed = 0;
int g_failed = 0;

#define CHECK(cond, msg)                                                                           \
    do {                                                                                           \
        if (!(cond)) {                                                                             \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, std::string(msg).c_str()); \
            ++g_failed;                                                                            \
            return;                                                                                \
        }                                                                                          \
    } while (0)

#define RUN_TEST(fn)                                                                               \
    do {                                                                                           \
        const int before_fail = g_failed;                                                          \
        fn();                                                                                      \
        if (g_failed == before_fail) {                                                             \
            ++g_passed;                                                                            \
            std::printf("PASS: %s\n", #fn);                                                        \
        }                                                                                          \
    } while (0)

using namespace banz::dsv41;

constexpr uint64_t kSramBase = 0x00007FFC00000000ULL;
constexpr double   kMiB      = 1024.0 * 1024.0;

struct SplitMix64 {
    uint64_t state;
    explicit SplitMix64(uint64_t seed) noexcept : state(seed) {}
    uint64_t next_u64() noexcept {
        uint64_t z = (state += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30u)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27u)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31u);
    }
    double unit() noexcept { return static_cast<double>(next_u64() >> 11u) * (1.0 / 9007199254740992.0); }
    float  bf16(float scale) noexcept {
        return direct_bf16_to_f32(direct_f32_to_bf16_rtne(static_cast<float>((unit() * 2.0 - 1.0) * scale)));
    }
};

DirectDecodeKernelEntry kernel_at(uint64_t va) {
    DirectDecodeKernelEntry e{};
    e.hbm_va    = va;
    e.code_hash = va ^ 0xA5A5A5A55A5A5A5AULL;
    e.small_vlm = true;
    return e;
}

::ge::MmeDescriptorTemplate mme_tmpl(const ::ge::MmeShapeKey& key, int64_t delta_b = 0LL) {
    ::ge::MmeDescriptorTemplate t{};
    t.key     = key;
    t.delta_b = delta_b;
    t.dwords.fill(0x12340000u | (key.n & 0xFFFFu));
    return t;
}

::ge::MmeDescriptorTemplate moe_tmpl(uint32_t m, uint32_t k, uint32_t n) {
    ::ge::MmeShapeKey key{};
    key.m     = m;
    key.k     = k;
    key.n     = n;
    key.dtype = ::ge::MmeDType::FP8_143;
    return mme_tmpl(key);
}

DirectDecodeWorkspaceVas make_ws() {
    DirectDecodeWorkspaceVas ws{};
    uint64_t va = 0x0000100200000000ULL;
    auto next = [&va]() { return va += 0x400000ULL; };
    ws.ffn_x_fp8_va      = next();
    ws.ffn_x_scale_va    = next();
    ws.se_out_hbm_va     = next();
    ws.se_hs_hbm_va      = next();
    ws.comm_acc_f32_va   = next();
    ws.rmw_meta_cap8_va  = next();
    ws.rmw_w_cap8_va     = next();
    ws.rmw_meta_cap32_va = next();
    ws.rmw_w_cap32_va    = next();
    ws.comm_tx_hbm_va    = next();
    return ws;
}

Dd4OpLayerVas real_layer_vas() {
    Dd4OpLayerVas v{};
    uint64_t va = 0x0000100300000000ULL;
    auto next = [&va]() { return va += 0x8000000ULL; };
    v.pk13 = next(); v.st13 = next(); v.cc13 = next(); v.cs13 = next();
    v.pk2  = next(); v.st2  = next(); v.cc2  = next(); v.cs2  = next();
    v.shared_down_scale = next(); v.meta = next(); v.tok_w = next(); v.fin_dst = next();
    return v;
}

// ---------------------------------------------------------------------------------------------------------------
// A model of the card, independent of the builders: launches as buffer touches plus their SOB wait and signal.
// ---------------------------------------------------------------------------------------------------------------

enum Tag : int { kTagNone = 0, kTagX, kTagXs, kTagW13, kTagW2, kTagGu, kTagHq, kTagHs, kTagOut,
                 kTagQ, kTagK, kTagS, kTagP, kTagMl, kTagO, kTagAcc, kTagRows, kTagComm };

constexpr int kInherit = -1; // the launch's unit (expert or row group) is whatever its reads carry

struct Touch {
    uint64_t lo    = 0ULL;
    uint64_t bytes = 0ULL;
    int      lane  = 0; // > 0: every engine touches the same bytes in each launch of this lane class
    int      tag   = kTagNone;
    int      unit  = kInherit;
};

struct SimOp {
    bool               is_mme      = false;
    uint32_t           wait_mask   = 0u;
    int                signal_slot = -1; // 0..15 TPC, 16..23 MME
    char               role        = '?';
    int                unit        = kInherit;
    int                scatter     = -1;
    double             cost        = 1.0;
    std::vector<Touch> reads;
    std::vector<Touch> writes;
};

struct SimResult {
    bool                ok = false;
    std::string         err;
    std::vector<double> start;  // first engine in
    std::vector<double> finish; // last engine out
    std::vector<int>    unit;   // resolved unit of every launch
    double              makespan = 0.0;
};

SimOp sim_op_from(const ::ge::ChainOpSpec& op) {
    SimOp s{};
    s.is_mme    = (op.engine_group == ::ge::kScalGroupMme);
    s.wait_mask = op.wait_sob_mask;
    if (op.signal_after) s.signal_slot = static_cast<int>(op.signal_sob_slot) + (s.is_mme ? 16 : 0);
    return s;
}

class CardModel {
public:
    CardModel(const std::vector<SimOp>& ops, uint32_t n_tpc, uint32_t n_mme) : ops_(ops) {
        engines_per_group_[0] = n_tpc;
        engines_per_group_[1] = n_mme;
        std::array<uint32_t, 24> signalled{};
        for (size_t i = 0u; i < ops.size(); ++i) {
            targets_.push_back(signalled);
            order_[ops[i].is_mme ? 1 : 0].push_back(i);
            if (ops[i].signal_slot >= 0) {
                signalled[static_cast<size_t>(ops[i].signal_slot)] += engines_per_group_[ops[i].is_mme ? 1 : 0];
            }
        }
    }

    // Runs the chain with `jitter` in [0, 1): every (launch, engine) takes cost x (1 - jitter .. 1 + 3 jitter).
    SimResult run(SplitMix64& rng, double jitter) {
        SimResult r{};
        r.start.assign(ops_.size(), -1.0);
        r.finish.assign(ops_.size(), -1.0);
        r.unit.assign(ops_.size(), kInherit);
        std::vector<Engine> eng;
        for (uint32_t g = 0u; g < 2u; ++g) {
            for (uint32_t e = 0u; e < engines_per_group_[g]; ++e) eng.push_back(Engine{g});
        }
        std::vector<uint32_t> left(ops_.size());
        for (size_t i = 0u; i < ops_.size(); ++i) left[i] = engines_per_group_[ops_[i].is_mme ? 1 : 0];
        sob_.fill(0u);
        mem_.clear();
        double now = 0.0;
        while (r.err.empty()) {
            start_ready(eng, now, rng, jitter, r);
            Engine* next = nullptr;
            for (Engine& e : eng) {
                if (e.running && (next == nullptr || e.t_done < next->t_done)) next = &e;
            }
            if (next == nullptr) break;
            now = next->t_done;
            finish_one(*next, now, left, r);
        }
        for (size_t i = 0u; i < ops_.size() && r.err.empty(); ++i) {
            if (r.finish[i] < 0.0) r.err = "launch " + std::to_string(i) + " never ran (the chain deadlocks)";
        }
        if (r.err.empty()) r.err = first_hazard(r);
        r.makespan = now;
        r.ok       = r.err.empty();
        return r;
    }

private:
    struct Engine {
        uint32_t group   = 0u;
        size_t   pos     = 0u;
        bool     running = false;
        double   t_done  = 0.0;
    };

    bool waits_met(size_t op) const {
        for (uint32_t s = 0u; s < 24u; ++s) {
            if ((ops_[op].wait_mask >> s) & 1u) {
                if (sob_[s] < targets_[op][s]) return false;
            }
        }
        return true;
    }

    void start_ready(std::vector<Engine>& eng, double now, SplitMix64& rng, double jitter, SimResult& r) {
        for (Engine& e : eng) {
            if (e.running || e.pos >= order_[e.group].size()) continue;
            const size_t op = order_[e.group][e.pos];
            if (!waits_met(op)) continue;
            if (r.start[op] < 0.0) {
                r.start[op] = now;
                resolve_reads(op, r);
            }
            e.running = true;
            e.t_done  = now + ops_[op].cost * (1.0 - jitter + 4.0 * jitter * rng.unit());
        }
    }

    void finish_one(Engine& e, double now, std::vector<uint32_t>& left, SimResult& r) {
        const size_t op = order_[e.group][e.pos];
        e.running = false;
        ++e.pos;
        if (ops_[op].signal_slot >= 0) ++sob_[static_cast<size_t>(ops_[op].signal_slot)];
        if (--left[op] != 0u) return;
        r.finish[op] = now;
        for (const Touch& w : ops_[op].writes) {
            mem_[w.lo] = {w.tag, w.unit == kInherit ? r.unit[op] : w.unit};
        }
    }

    // A launch's reads must all carry the tag it expects and one unit: its own when it names one.
    void resolve_reads(size_t op, SimResult& r) {
        int unit = ops_[op].unit;
        for (const Touch& rd : ops_[op].reads) {
            const auto it = mem_.find(rd.lo);
            if (it == mem_.end() || it->second.first != rd.tag) {
                r.err = "launch " + std::to_string(op) + " reads a buffer that does not hold what it expects";
                return;
            }
            const int want = (rd.unit == kInherit) ? unit : rd.unit;
            if (want != kInherit && want != it->second.second) {
                r.err = "launch " + std::to_string(op) + " reads another expert's or group's data";
                return;
            }
            if (rd.unit == kInherit) unit = it->second.second;
        }
        r.unit[op] = unit;
    }

    static bool overlaps(const Touch& a, const Touch& b) {
        return a.lo < b.lo + b.bytes && b.lo < a.lo + a.bytes;
    }

    // True when launch `a` (earlier in the chain) and `b` touch the same bytes in a way that needs `a` complete on
    // every engine before `b` starts on any.
    bool conflict(size_t a, size_t b) const {
        const bool same_group = (ops_[a].is_mme == ops_[b].is_mme);
        auto clash = [&](const std::vector<Touch>& x, const std::vector<Touch>& y) {
            for (const Touch& p : x) {
                for (const Touch& q : y) {
                    const bool lane_ok = same_group && p.lane > 0 && p.lane == q.lane && p.lo == q.lo;
                    if (overlaps(p, q) && !lane_ok) return true;
                }
            }
            return false;
        };
        return clash(ops_[a].writes, ops_[b].writes) || clash(ops_[a].writes, ops_[b].reads) ||
               clash(ops_[a].reads, ops_[b].writes);
    }

    std::string first_hazard(const SimResult& r) const {
        for (size_t b = 0u; b < ops_.size(); ++b) {
            for (size_t a = 0u; a < b; ++a) {
                if (conflict(a, b) && r.finish[a] > r.start[b] + 1e-12) {
                    return "launch " + std::to_string(b) + " (" + ops_[b].role + ") starts while launch " +
                           std::to_string(a) + " (" + ops_[a].role + ") still uses a buffer they share";
                }
            }
        }
        return {};
    }

    const std::vector<SimOp>&             ops_;
    std::array<uint32_t, 2>               engines_per_group_{};
    std::array<std::vector<size_t>, 2>    order_;
    std::vector<std::array<uint32_t, 24>> targets_;
    std::array<uint32_t, 24>              sob_{};
    std::map<uint64_t, std::pair<int, int>> mem_;
};

// Runs `ops` once with fixed speeds and `trials` times with random ones; the first failure is returned.
SimResult run_trials(const std::vector<SimOp>& ops, uint32_t trials, uint64_t seed) {
    CardModel  model(ops, 24u, 2u);
    SplitMix64 rng(seed);
    SimResult  fixed = model.run(rng, 0.0);
    if (!fixed.ok) return fixed;
    for (uint32_t t = 0u; t < trials; ++t) {
        SimResult r = model.run(rng, 0.2 + 0.15 * static_cast<double>(t % 5u));
        if (!r.ok) return r;
    }
    return fixed;
}

// ---------------------------------------------------------------------------------------------------------------
// Routed MoE: launches of `banz_dsv4_dec_rmw_2op_f8` and the two MME shapes, decoded from their descriptors.
// ---------------------------------------------------------------------------------------------------------------

// Model launch times in arbitrary units (nothing here is measured): TPC unpack 13 and the rest 10 by default.
struct MoeCosts {
    double unpack_w13 = 13.0;
    double mme        = 10.0;
    double swiglu_w2  = 10.0;
};

struct MoeDims {
    uint32_t                           hidden = 0u;
    uint32_t                           inter  = 0u;
    uint32_t                           cap    = 0u;
    const ::ge::MmeDescriptorTemplate* w13    = nullptr;
    const ::ge::MmeDescriptorTemplate* w2     = nullptr;
    MoeCosts                           costs{};
};

uint32_t tpc_boxes(const ::ge::ChainOpSpec& op) {
    return dd_ceil_div(op.tpc.grid_size[0], std::max(1u, op.tpc.box_size[0]));
}

// The card model runs every launch on all engines of its group, so every TPC launch must fill all 24 cores.
bool every_tpc_launch_fills_24_cores(const std::vector<::ge::ChainOpSpec>& ops) {
    return std::all_of(ops.begin(), ops.end(), [](const ::ge::ChainOpSpec& op) {
        return op.engine_group != ::ge::kScalGroupTpc || tpc_boxes(op) == kDirectDecodeDefaultTpcCores;
    });
}

void model_moe_mme(const ::ge::ChainOpSpec& op, const MoeDims& d, SimOp& s) {
    const uint64_t half = uint64_t(d.inter) * d.hidden;
    s.cost = d.costs.mme;
    if (op.mme_tmpl == d.w13) {
        s.role = 'A';
        s.reads  = {{op.mme_addr_a, uint64_t(d.cap) * d.hidden, 0, kTagX, kInherit},
                    {op.mme_addr_b, half, 0, kTagW13, kInherit},
                    {op.mme_addr_b + half, half, 0, kTagW13, kInherit}};
        s.writes = {{op.mme_addr_c, uint64_t(d.cap) * 4u * d.inter, 4, kTagGu, kInherit}};
        return;
    }
    s.role = 'B';
    s.reads  = {{op.mme_addr_a, uint64_t(d.cap) * d.inter, 0, kTagHq, kInherit},
                {op.mme_addr_b, half, 0, kTagW2, kInherit}};
    s.writes = {{op.mme_addr_c, uint64_t(d.cap) * 2u * d.hidden, 5, kTagOut, kInherit}};
}

void model_moe_tpc(const ::ge::ChainOpSpec& op, const MoeDims& d, int start_slot, SimOp& s) {
    const auto& t      = op.tpc.tensors;
    const auto  va     = [&t](size_t i) { return dd_tensor_va(t[i]); };
    const int   mode   = static_cast<int>(op.tpc.srfs[0]);
    const int   sw     = static_cast<int>(op.tpc.srfs[1]);
    const int   sc     = static_cast<int>(op.tpc.srfs[2]);
    const int   ex     = static_cast<int>(op.tpc.srfs[3]);
    const uint64_t half = uint64_t(d.inter) * d.hidden, cap = d.cap;
    if (mode == 0 && ex >= 0) {
        s.role = 'U';
        s.unit = ex - start_slot;
        s.cost = d.costs.unpack_w13;
        s.writes = {{va(3), half, 1, kTagW13, s.unit}, {va(3) + half, half, 1, kTagW13, s.unit}};
        if (op.tpc.srfs[6] & 1u) {
            s.writes.push_back({va(10), cap * d.hidden, 2, kTagX, s.unit});
            s.writes.push_back({va(11), cap * 4u, 2, kTagXs, s.unit});
        }
    } else if (mode == 1 && sw >= 0) {
        s.role = 'V';
        s.unit = sw - start_slot;
        s.cost = d.costs.swiglu_w2;
        s.reads  = {{va(8), cap * 4u * d.inter, 2, kTagGu, s.unit}, {va(9), cap * 4u, 2, kTagXs, s.unit}};
        s.writes = {{va(10), cap * d.inter, 2, kTagHq, s.unit}, {va(11), cap * 4u, 2, kTagHs, s.unit}};
        if (ex >= 0) s.writes.push_back({va(3), half, 3, kTagW2, ex - start_slot});
    } else {
        s.role = (mode == 2) ? 'E' : 'S';
        s.cost = 4.0;
    }
    if (sc >= 0) {
        s.scatter = sc - start_slot;
        s.reads.push_back({va(12), cap * 2u * d.hidden, 0, kTagOut, s.scatter});
        s.reads.push_back({va(13), cap * 4u, 0, kTagHs, s.scatter});
    }
    if (sc >= 0 || mode == 2) { // `comm_acc` is updated in place, TPC t owning column blocks t, t + 24, ...
        s.writes.push_back({va(14), uint64_t(t[14].dim_0_size) * t[14].dim_1_size * 4u, 7, kTagComm, 0});
    }
}

std::vector<SimOp> model_moe(const std::vector<::ge::ChainOpSpec>& ops, const MoeDims& d, int start_slot) {
    std::vector<SimOp> out;
    for (const ::ge::ChainOpSpec& op : ops) {
        SimOp s = sim_op_from(op);
        if (s.is_mme) {
            model_moe_mme(op, d, s);
        } else {
            model_moe_tpc(op, d, start_slot, s);
        }
        out.push_back(std::move(s));
    }
    return out;
}

int find_op(const std::vector<SimOp>& ops, const SimResult& r, char role, int unit) {
    for (size_t i = 0u; i < ops.size(); ++i) {
        if (ops[i].role == role && r.unit[i] == unit) return static_cast<int>(i);
    }
    return -1;
}

// Every expert of the chunk is unpacked, multiplied, activated and added into the accumulator exactly once.
std::string moe_coverage(const std::vector<SimOp>& ops, const SimResult& r, uint32_t k_exp) {
    for (int e = 0; e < static_cast<int>(k_exp); ++e) {
        int scatters = 0;
        for (const SimOp& s : ops) scatters += (s.scatter == e) ? 1 : 0;
        if (scatters != 1) return "expert " + std::to_string(e) + " is added " + std::to_string(scatters) + " times";
        for (char role : {'U', 'A', 'V', 'B'}) {
            if (find_op(ops, r, role, e) < 0) return std::string("expert ") + std::to_string(e) + " has no " + role;
        }
    }
    return {};
}

struct MoeFixture {
    DirectDecodeDims            dims{};
    Dd4OpGeometry               geom{};
    Dd4OpSramLayout             sram{};
    DirectDecodeKernelEntry     kernel = kernel_at(0x0000100020050000ULL);
    DirectDecodeWorkspaceVas    ws     = make_ws();
    ::ge::MmeDescriptorTemplate w13{};
    ::ge::MmeDescriptorTemplate w2{};
    Dd4OpKernelCaps             caps{};
    uint32_t                    cap = 0u;

    static MoeFixture make(bool tp4, uint32_t cap) {
        MoeFixture f{};
        f.geom = tp4 ? Dd4OpGeometry::tp4(f.dims) : Dd4OpGeometry::ep4(f.dims);
        f.cap  = cap;
        f.w13  = moe_tmpl(cap, f.geom.hidden, 2u * f.geom.inter);
        f.w2   = moe_tmpl(cap, f.geom.inter, f.geom.hidden);
        f.caps.mode1_inter_tail64 = tp4; // TP4 chains are built here as if the missing ELF and tables existed
        f.caps.tp_channel_tables  = tp4;
        std::string err;
        if (!Dd4OpSramLayout::build(kSramBase, kDirectDecodeG2TotalSramBytes, cap, f.geom, f.sram, &err)) {
            std::fprintf(stderr, "fixture SRAM layout failed: %s\n", err.c_str());
        }
        return f;
    }

    Dd4OpChunkRequest request(uint32_t k_exp, bool final_bf16) const {
        Dd4OpChunkRequest rq{};
        rq.k_exp           = k_exp;
        rq.cap             = cap;
        rq.total_slots     = 96u;
        rq.rows            = 48u;
        rq.emit_final_bf16 = final_bf16;
        return rq;
    }

    bool emit(uint32_t k_exp, bool final_bf16, const Dd4OpLayerVas& va, Dd4OpChunk& chunk, std::string& err) const {
        return Dd4OpDoubleBufMoe::emit_double_buf_rmw_chunk(request(k_exp, final_bf16), geom, sram, kernel, &w13, &w2,
                                                            ws, va, chunk, &err, caps);
    }

    MoeDims model_dims(const MoeCosts& costs = {}) const {
        return MoeDims{geom.hidden, geom.inter, cap, &w13, &w2, costs};
    }
};

bool regions_disjoint_under_cap(const std::vector<SramRegion>& regions, uint64_t base) {
    for (size_t i = 0u; i < regions.size(); ++i) {
        if (regions[i].addr < base || regions[i].addr + regions[i].bytes > base + kDirectDecodeMaxSramBytes) return false;
        for (size_t j = i + 1u; j < regions.size(); ++j) {
            const bool apart = regions[i].addr + regions[i].bytes <= regions[j].addr ||
                               regions[j].addr + regions[j].bytes <= regions[i].addr;
            if (!apart) return false;
        }
    }
    return !regions.empty();
}

void test_4op_sram_layouts_fit_47_mib() {
    for (uint32_t cap : {kDirectDecodeCapSmall, kDirectDecodeCapLarge}) {
        const MoeFixture ep4 = MoeFixture::make(false, cap);
        CHECK(ep4.sram.ready() && ep4.sram.w2_overlays_w13, "EP4 has room for two w13 banks only when w2 shares them");
        CHECK(ep4.sram.total_bytes <= kDirectDecodeMaxSramBytes, "EP4 double-buffer layout must fit 47 MiB");
        CHECK(regions_disjoint_under_cap(ep4.sram.regions, ep4.sram.base), "EP4 regions overlap or leave the cap");
        CHECK(ep4.sram.w2_bank[0] == ep4.sram.w13_bank[0] && ep4.sram.w2_bank[1] == ep4.sram.w13_bank[1],
              "EP4 w2 must sit on the first half of its w13 bank");

        // The same bytes the engine already reserves: no SRAM is added on an EP4 pack.
        DirectDecodeRmwSramLayout engine{};
        std::string err;
        CHECK(DirectDecodeRmwSramLayout::build(kSramBase, kDirectDecodeG2TotalSramBytes, cap, ep4.dims, engine, &err), err);
        Dd4OpSramLayout view{};
        CHECK(Dd4OpSramLayout::from_rmw_layout(engine, ep4.geom, view, &err), err);
        CHECK(view.total_bytes == ep4.sram.total_bytes && view.w13_bank[0] == ep4.sram.w13_bank[0] &&
              view.w13_bank[1] == ep4.sram.w13_bank[1] && view.out_raw[1] == ep4.sram.out_raw[1] &&
              view.x_tile[0] == ep4.sram.x_tile[0] && view.gu_raw[1] == ep4.sram.gu_raw[1],
              "EP4 layout must land on the engine's 4-slot layout");

        const MoeFixture tp4 = MoeFixture::make(true, cap);
        CHECK(tp4.sram.ready() && !tp4.sram.w2_overlays_w13, "TP4 has room for w2 banks of its own");
        CHECK(tp4.sram.total_bytes <= kDirectDecodeMaxSramBytes, "TP4 double-buffer layout must fit 47 MiB");
        CHECK(regions_disjoint_under_cap(tp4.sram.regions, tp4.sram.base), "TP4 regions overlap or leave the cap");
        std::printf("  SRAM cap=%-2u  EP4 (inter 2304) %.2f MiB   TP4 (inter 576) %.2f MiB   limit 47.00 MiB\n", cap,
                    static_cast<double>(ep4.sram.total_bytes) / kMiB, static_cast<double>(tp4.sram.total_bytes) / kMiB);
    }
}

bool same_tpc_op(const ::ge::ChainOpSpec& a, const ::ge::ChainOpSpec& b, int skip_tensor) {
    if (a.tpc.tensors.size() != b.tpc.tensors.size() || a.tpc.srfs != b.tpc.srfs) return false;
    if (a.tpc.kernel_text_hbm_va != b.tpc.kernel_text_hbm_va || a.tpc.small_vlm != b.tpc.small_vlm) return false;
    if (std::memcmp(a.tpc.grid_size, b.tpc.grid_size, sizeof(a.tpc.grid_size)) != 0 ||
        std::memcmp(a.tpc.box_size, b.tpc.box_size, sizeof(a.tpc.box_size)) != 0) {
        return false;
    }
    for (size_t i = 0u; i < a.tpc.tensors.size(); ++i) {
        if (static_cast<int>(i) == skip_tensor) continue;
        if (std::memcmp(&a.tpc.tensors[i], &b.tpc.tensors[i], sizeof(::ge::BlockTpcTensor)) != 0) return false;
    }
    return true;
}

// One expert: the same five launches as the engine's chain, field for field. Only where w2 lands differs (the
// first half of the w13 bank instead of `rmw_slot[2]`).
void test_4op_single_expert_matches_engine_launches() {
    const MoeFixture f = MoeFixture::make(false, kDirectDecodeCapSmall);
    DirectDecodeRmwSramLayout engine{};
    DirectDecodeKernelBank    kb{};
    std::string               err;
    kb.rmw_2op_f8 = f.kernel;
    CHECK(DirectDecodeRmwSramLayout::build(kSramBase, kDirectDecodeG2TotalSramBytes, f.cap, f.dims, engine, &err), err);
    for (bool final_bf16 : {true, false}) {
        const auto ref = detail_dag::build_rmw_moe_chain_ops(1u, f.cap, 96u, 0u, 48u, final_bf16, true, f.dims, engine,
                                                             kb, &f.w13, &f.w2, f.ws);
        const auto got = emit_double_buf_rmw_chunk(1u, f.cap, 96u, 0u, 48u, final_bf16, f.dims, engine, kb, &f.w13,
                                                   &f.w2, f.ws);
        CHECK(ref.size() == 5u && got.size() == 5u, "one expert is five launches in both chains");
        for (size_t i = 0u; i < 5u; ++i) {
            CHECK(ref[i].engine_group == got[i].engine_group && ref[i].flags == got[i].flags &&
                  ref[i].wait_sob_mask == got[i].wait_sob_mask && ref[i].signal_after == got[i].signal_after &&
                  ref[i].signal_sob_slot == got[i].signal_sob_slot,
                  "launch " + std::to_string(i) + ": engine group, waits and signal must match the engine's chain");
            if (ref[i].engine_group == ::ge::kScalGroupMme) {
                CHECK(ref[i].mme_tmpl == got[i].mme_tmpl && ref[i].mme_addr_a == got[i].mme_addr_a &&
                      ref[i].mme_addr_c == got[i].mme_addr_c, "MME operands A and C must match");
                CHECK(i == 3u || ref[i].mme_addr_b == got[i].mme_addr_b, "the w13 MME reads the same bank");
            } else {
                CHECK(same_tpc_op(ref[i], got[i], i == 2u ? 3 : -1), "TPC launch " + std::to_string(i) + " differs");
            }
        }
        CHECK(dd_tensor_va(got[2].tpc.tensors[3]) == engine.rmw_slot[0] && got[3].mme_addr_b == engine.rmw_slot[0],
              "w2 is unpacked over the first half of its own w13 bank and read from there");
    }
}

void check_moe_chunk(const MoeFixture& f, uint32_t k_exp, bool final_bf16, uint32_t trials) {
    Dd4OpChunk  chunk{};
    std::string err;
    CHECK(f.emit(k_exp, final_bf16, Dd4OpLayerVas::sentinels(), chunk, err), err);
    const bool   overlay = f.sram.w2_overlays_w13;
    const size_t tail    = (overlay && k_exp >= 2u && (k_exp % 2u) == 0u) ? 2u : 1u;
    CHECK(chunk.ops.size() == 4u * k_exp + tail && chunk.steps.size() == chunk.ops.size(),
          "four launches an expert plus the closing ones");
    CHECK(every_tpc_launch_fills_24_cores(chunk.ops), "every TPC launch must run on all 24 cores");
    const std::vector<SimOp> ops = model_moe(chunk.ops, f.model_dims(), 0);
    const SimResult r = run_trials(ops, trials, 0xD0E5ULL + k_exp * 131u + (final_bf16 ? 7u : 0u));
    CHECK(r.ok, "K=" + std::to_string(k_exp) + (overlay ? " shared-w2: " : " own-w2: ") + r.err);
    const std::string gap = moe_coverage(ops, r, k_exp);
    CHECK(gap.empty(), "K=" + std::to_string(k_exp) + ": " + gap);
    CHECK(ops.back().role == (final_bf16 ? 'E' : 'S') && ops.back().signal_slot < 0, "closing launch kind");
}

void test_4op_ep4_chunks_are_hazard_free() {
    const MoeFixture small = MoeFixture::make(false, kDirectDecodeCapSmall);
    for (uint32_t k = 1u; k <= kDirectDecodeMaxExactKSmall; ++k) {
        for (bool fin : {true, false}) check_moe_chunk(small, k, fin, 24u);
    }
    const MoeFixture large = MoeFixture::make(false, kDirectDecodeCapLarge);
    for (uint32_t k = 1u; k <= kDirectDecodeMaxExactKLarge; ++k) {
        for (bool fin : {true, false}) check_moe_chunk(large, k, fin, 24u);
    }
    check_moe_chunk(small, 64u, true, 6u); // far past one slot period of both pools
}

void test_4op_tp4_chunks_are_hazard_free() {
    for (uint32_t cap : {kDirectDecodeCapSmall, kDirectDecodeCapLarge}) {
        const MoeFixture f = MoeFixture::make(true, cap);
        for (uint32_t k = 1u; k <= kDirectDecodeMaxExactKSmall; ++k) {
            for (bool fin : {true, false}) check_moe_chunk(f, k, fin, 16u);
        }
        check_moe_chunk(f, 64u, true, 6u);
    }
}

// The model must also pass the chain the engine runs on silicon today, or it would be too strict to trust.
void test_engine_single_buffer_chain_passes_the_model() {
    const MoeFixture f = MoeFixture::make(false, kDirectDecodeCapSmall);
    DirectDecodeRmwSramLayout engine{};
    DirectDecodeKernelBank    kb{};
    std::string               err;
    kb.rmw_2op_f8 = f.kernel;
    CHECK(DirectDecodeRmwSramLayout::build(kSramBase, kDirectDecodeG2TotalSramBytes, f.cap, f.dims, engine, &err), err);
    for (uint32_t k : {1u, 2u, 3u, 9u, 22u}) {
        const auto base = detail_dag::build_rmw_moe_chain_ops(k, f.cap, 96u, 0u, 48u, true, true, f.dims, engine, kb,
                                                              &f.w13, &f.w2, f.ws);
        const std::vector<SimOp> ops = model_moe(base, f.model_dims(), 0);
        const SimResult r = run_trials(ops, 24u, 0xBA5EULL + k);
        CHECK(r.ok, "engine chain K=" + std::to_string(k) + ": " + r.err);
        CHECK(moe_coverage(ops, r, k).empty(), "engine chain coverage");
    }
}

// How many of the experts 0..K-2 have their successor's w13 unpack under way before their own w13 MME is done,
// and the model time per expert, at fixed launch times.
struct OverlapCount {
    bool     ok         = false;
    uint32_t overlapped = 0u;
    double   per_expert = 0.0;
};

OverlapCount count_unpack_overlap(const std::vector<::ge::ChainOpSpec>& chain, const MoeDims& dims, uint32_t k_exp) {
    const std::vector<SimOp> ops = model_moe(chain, dims, 0);
    CardModel  model(ops, 24u, 2u);
    SplitMix64 rng(1u);
    const SimResult r = model.run(rng, 0.0);
    OverlapCount out{};
    if (!r.ok) return out;
    for (int k = 0; k + 1 < static_cast<int>(k_exp); ++k) {
        const int a = find_op(ops, r, 'A', k), u = find_op(ops, r, 'U', k + 1);
        if (a < 0 || u < 0) return out;
        if (r.start[static_cast<size_t>(u)] < r.finish[static_cast<size_t>(a)]) ++out.overlapped;
    }
    out.per_expert = r.makespan / k_exp;
    out.ok         = true;
    return out;
}

// Two fixed regimes, in model units that are not measurements. With quick TPC launches (the MME is the slower
// engine) the next expert's unpack runs while the w13 MME of the one ahead still does: for every expert with w2
// banks of their own, for every even expert when w2 shares the w13 bank (the odd ones wait for that bank). With
// slow TPC launches the TPCs never idle. The engine's single-buffer chain never overlaps the two in either regime.
void test_4op_unpack_overlaps_the_w13_mme() {
    const uint32_t k_exp = 16u;
    const MoeCosts quick_tpc{6.0, 10.0, 5.0}, slow_tpc{13.0, 10.0, 10.0};
    const MoeFixture ep4 = MoeFixture::make(false, kDirectDecodeCapSmall);
    const MoeFixture tp4 = MoeFixture::make(true, kDirectDecodeCapSmall);
    Dd4OpChunk  ep4_chunk{}, tp4_chunk{};
    std::string err;
    CHECK(ep4.emit(k_exp, true, Dd4OpLayerVas::sentinels(), ep4_chunk, err), err);
    CHECK(tp4.emit(k_exp, true, Dd4OpLayerVas::sentinels(), tp4_chunk, err), err);
    DirectDecodeRmwSramLayout engine{};
    DirectDecodeKernelBank    kb{};
    kb.rmw_2op_f8 = ep4.kernel;
    CHECK(DirectDecodeRmwSramLayout::build(kSramBase, kDirectDecodeG2TotalSramBytes, ep4.cap, ep4.dims, engine, &err), err);
    const auto base = detail_dag::build_rmw_moe_chain_ops(k_exp, ep4.cap, 96u, 0u, 48u, true, true, ep4.dims, engine, kb,
                                                          &ep4.w13, &ep4.w2, ep4.ws);
    for (const MoeCosts& costs : {quick_tpc, slow_tpc}) {
        const OverlapCount e = count_unpack_overlap(ep4_chunk.ops, ep4.model_dims(costs), k_exp);
        const OverlapCount t = count_unpack_overlap(tp4_chunk.ops, tp4.model_dims(costs), k_exp);
        const OverlapCount b = count_unpack_overlap(base, ep4.model_dims(costs), k_exp);
        CHECK(e.ok && t.ok && b.ok, "the model must run all three chains");
        CHECK(b.overlapped == 0u, "the engine's chain unpacks the next expert only after the w13 MME");
        CHECK(e.per_expert < b.per_expert && t.per_expert < b.per_expert, "the double buffer must shorten the model");
        if (costs.unpack_w13 < costs.mme) {
            CHECK(e.overlapped == k_exp / 2u, "shared w2: unpack(k+1) overlaps the w13 MME of every even expert");
            CHECK(t.overlapped == k_exp - 1u, "own w2 banks: unpack(k+1) overlaps the w13 MME of every expert");
        }
        std::printf("  model (unpack %.0f, MME %.0f, SwiGLU+w2 %.0f; unmeasured units) per expert: engine %.1f, EP4 "
                    "double-buffer %.1f (%u/%u overlaps), TP4 double-buffer %.1f (%u/%u overlaps)\n",
                    costs.unpack_w13, costs.mme, costs.swiglu_w2, b.per_expert, e.per_expert, e.overlapped,
                    k_exp - 1u, t.per_expert, t.overlapped, k_exp - 1u);
    }
}

void test_4op_host_ecb_patch_zero_diff() {
    const MoeFixture f = MoeFixture::make(false, kDirectDecodeCapSmall);
    for (bool final_bf16 : {true, false}) {
        Dd4OpChunk  sent{}, direct{};
        std::string err;
        const Dd4OpLayerVas real = real_layer_vas();
        CHECK(f.emit(16u, final_bf16, Dd4OpLayerVas::sentinels(), sent, err), err);
        CHECK(f.emit(16u, final_bf16, real, direct, err), err);
        CHECK(direct.patch_sites.empty() && !sent.patch_sites.empty(), "sites are listed for sentinel chains only");
        for (const Dd4OpPatchSite& s : sent.patch_sites) {
            const auto& op = sent.ops[s.op_index];
            CHECK(op.engine_group == ::ge::kScalGroupTpc && s.tensor_index < op.tpc.tensors.size() &&
                  dd_tensor_va(op.tpc.tensors[s.tensor_index]) == make_ecb_sentinel_va(s.tag),
                  "every listed site must hold the sentinel of its tag");
        }
        ::ge::CompiledChainImages img_sent{}, img_ref{};
        CHECK(detail_ecb::build_synthetic_chain_ecb(sent.ops, img_sent, &err), err);
        CHECK(detail_ecb::build_synthetic_chain_ecb(direct.ops, img_ref, &err), err);
        EcbPatchTable table{};
        CHECK(detail_ecb::scan_ecb_image_for_patches(img_sent.tpc_img, img_sent.tpc_stat_chunks, 0u, 24u, true, false,
                                                     table.tpc_sites, &err), err);
        CHECK(detail_ecb::scan_ecb_image_for_patches(img_sent.mme_img, img_sent.mme_stat_chunks, 0u, 2u, true, true,
                                                     table.mme_sites, &err), err);
        CHECK(table.tpc_sites.size() == sent.patch_sites.size() && table.mme_sites.empty(),
              "the engine's scanner must find exactly the listed sites");
        EcbPatchValues vals{};
        vals.set_va(EcbPatchTag::kFp4Pk13Addr, real.pk13);
        vals.set_va(EcbPatchTag::kFp4St13Addr, real.st13);
        vals.set_va(EcbPatchTag::kFp4Cc13Addr, real.cc13);
        vals.set_va(EcbPatchTag::kFp4Cs13Addr, real.cs13);
        vals.set_va(EcbPatchTag::kFp4Pk2Addr, real.pk2);
        vals.set_va(EcbPatchTag::kFp4St2Addr, real.st2);
        vals.set_va(EcbPatchTag::kFp4Cc2Addr, real.cc2);
        vals.set_va(EcbPatchTag::kFp4Cs2Addr, real.cs2);
        vals.set_va(EcbPatchTag::kSharedDownScaleAddr, real.shared_down_scale);
        vals.set_va(EcbPatchTag::kRmwMetaAddr, real.meta);
        vals.set_va(EcbPatchTag::kRmwWeightAddr, real.tok_w);
        vals.set_va(EcbPatchTag::kFinDstAddr, real.fin_dst);
        size_t patched = 0u;
        CHECK(table.apply(img_sent.tpc_img.data(), img_sent.tpc_img.size(), nullptr, 0u, vals, &patched), "patch failed");
        CHECK(patched == table.tpc_sites.size(), "every site must be patched");
        CHECK(img_sent.tpc_img == img_ref.tpc_img, "patched TPC image must equal the directly built one");
        CHECK(img_sent.mme_img == img_ref.mme_img, "MME image must equal the directly built one");
    }
}

void test_4op_fails_closed() {
    const MoeFixture f = MoeFixture::make(false, kDirectDecodeCapSmall);
    const Dd4OpLayerVas va = Dd4OpLayerVas::sentinels();
    Dd4OpChunk  chunk{};
    std::string why;
    auto blocked = [&](const Dd4OpChunkRequest& rq, const Dd4OpGeometry& g, const Dd4OpSramLayout& S,
                       const DirectDecodeKernelEntry& k, const ::ge::MmeDescriptorTemplate* w13,
                       const ::ge::MmeDescriptorTemplate* w2, const Dd4OpKernelCaps& caps, bool per_expert) {
        why.clear();
        const bool ok = Dd4OpDoubleBufMoe::emit_double_buf_rmw_chunk(rq, g, S, k, w13, w2, f.ws, va, chunk, &why, caps,
                                                                     per_expert);
        return !ok && chunk.ops.empty() && chunk.steps.empty() && !why.empty();
    };
    const Dd4OpChunkRequest good = f.request(4u, true);
    CHECK(!blocked(good, f.geom, f.sram, f.kernel, &f.w13, &f.w2, f.caps, false), "the good request must build");

    Dd4OpChunkRequest rq = good;
    rq.rows = 8u;
    CHECK(blocked(rq, f.geom, f.sram, f.kernel, &f.w13, &f.w2, f.caps, false), "rows below 24 are refused");
    rq = good;
    rq.k_exp = 0u;
    CHECK(blocked(rq, f.geom, f.sram, f.kernel, &f.w13, &f.w2, f.caps, false), "an empty chunk is refused");
    rq = good;
    rq.start_slot = 94u;
    CHECK(blocked(rq, f.geom, f.sram, f.kernel, &f.w13, &f.w2, f.caps, false), "slots past the route table");
    rq = good;
    rq.cap = kDirectDecodeCapLarge;
    CHECK(blocked(rq, f.geom, f.sram, f.kernel, &f.w13, &f.w2, f.caps, false), "cap beyond the SRAM tiles");
    CHECK(blocked(good, f.geom, f.sram, f.kernel, &f.w13, &f.w2, f.caps, true), "a non-contiguous pack is refused");
    CHECK(why.find("repack") != std::string::npos, "the reason names the repacker");
    CHECK(blocked(good, f.geom, f.sram, DirectDecodeKernelEntry{}, &f.w13, &f.w2, f.caps, false), "missing kernel");
    CHECK(blocked(good, f.geom, f.sram, f.kernel, nullptr, &f.w2, f.caps, false), "missing w13 MME shape");
    CHECK(blocked(good, f.geom, f.sram, f.kernel, &f.w13, &f.w13, f.caps, false), "wrong w2 MME shape");
    CHECK(blocked(good, f.geom, Dd4OpSramLayout{}, f.kernel, &f.w13, &f.w2, f.caps, false), "missing SRAM layout");

    // TP4 with the ELF built from today's source: Mode 1 cannot take an intermediate of 576.
    const MoeFixture tp4 = MoeFixture::make(true, kDirectDecodeCapSmall);
    CHECK(blocked(tp4.request(4u, true), tp4.geom, tp4.sram, tp4.kernel, &tp4.w13, &tp4.w2, Dd4OpKernelCaps{}, false),
          "TP4 needs the 64-wide tail ELF");
    CHECK(why.find("tail") != std::string::npos, "the reason names the kernel limit");
    Dd4OpKernelCaps tail_only{};
    tail_only.mode1_inter_tail64 = true;
    CHECK(blocked(tp4.request(4u, true), tp4.geom, tp4.sram, tp4.kernel, &tp4.w13, &tp4.w2, tail_only, false),
          "TP4 also needs channel tables built for sharded experts");
    CHECK(why.find("channel") != std::string::npos, "the reason names the missing tables");
    CHECK(!blocked(tp4.request(4u, true), tp4.geom, tp4.sram, tp4.kernel, &tp4.w13, &tp4.w2, tp4.caps, false),
          "with both vouched for the TP4 chain builds");
}

void test_4op_drop_in_returns_nothing_when_blocked() {
    const MoeFixture f = MoeFixture::make(false, kDirectDecodeCapSmall);
    DirectDecodeRmwSramLayout engine{};
    DirectDecodeKernelBank    kb{};
    std::string               err;
    kb.rmw_2op_f8 = f.kernel;
    CHECK(DirectDecodeRmwSramLayout::build(kSramBase, kDirectDecodeG2TotalSramBytes, f.cap, f.dims, engine, &err), err);
    CHECK(emit_double_buf_rmw_chunk(4u, f.cap, 96u, 0u, 8u, true, f.dims, engine, kb, &f.w13, &f.w2, f.ws).empty(),
          "the drop-in returns no launches when blocked");
    CHECK(!emit_double_buf_rmw_chunk(4u, f.cap, 96u, 0u, 24u, true, f.dims, engine, kb, &f.w13, &f.w2, f.ws).empty(),
          "the drop-in builds at 24 rows");
    CHECK(!dd_4op_moe_on() && !dd_mme_attn_on(), "both paths are off unless their flag is set");
}

void test_sob_planner_refuses_what_it_cannot_prove() {
    using L = DdSobWaitPlanner::Launch;
    DdSobWaitPlanner::Slots s{};
    std::string             why;
    {   // Two TPC launches write one buffer in different splits with nothing between them.
        DdSobWaitPlanner p(DdSobWaitPlanner::slot_range(0u, 16u), DdSobWaitPlanner::slot_range(0u, 8u));
        CHECK(p.add(L{false, 0ULL, 1ULL, 0ULL, 0u, -1}, true, s, &why), why);
        CHECK(!p.add(L{false, 0ULL, 1ULL, 0ULL, 0u, -1}, true, s, &why), "unproven same-group conflict must be refused");
    }
    {   // The same pair is fine when both are lane-local, or when an MME launch in between orders them.
        DdSobWaitPlanner p(DdSobWaitPlanner::slot_range(0u, 16u), DdSobWaitPlanner::slot_range(0u, 8u));
        CHECK(p.add(L{false, 0ULL, 1ULL, 1ULL, 0u, -1}, true, s, &why), why);
        CHECK(p.add(L{false, 0ULL, 1ULL, 1ULL, 0u, -1}, true, s, &why), why);
        CHECK(p.add(L{true, 1ULL, 2ULL, 0ULL, 0u, -1}, true, s, &why) && s.wait_mask == detail_dag::tpc_sob_bit(1u), why);
        CHECK(p.add(L{false, 2ULL, 1ULL, 0ULL, 0u, -1}, true, s, &why), why);
        CHECK(s.wait_mask == detail_dag::mme_sob_bit(0u) && p.done_before(1u, 3u) && p.done_before(2u, 3u),
              "the reader of the MME output waits for it and so for the TPC launch ahead of it");
        CHECK(!p.done_before(0u, 1u), "two lane-local launches are ordered per engine only");
    }
    {   // A wait whose slot has been reused in between is refused, never silently widened.
        DdSobWaitPlanner p(DdSobWaitPlanner::slot_range(0u, 16u), DdSobWaitPlanner::slot_range(0u, 2u));
        CHECK(p.add(L{true, 0ULL, 1ULL, 1ULL, 0u, -1}, true, s, &why), why);
        CHECK(p.add(L{true, 0ULL, 2ULL, 2ULL, 0u, -1}, true, s, &why), why);
        CHECK(p.add(L{true, 0ULL, 4ULL, 4ULL, 0u, -1}, true, s, &why), why);
        CHECK(!p.add(L{false, 1ULL, 0ULL, 0ULL, 0u, -1}, true, s, &why), "slot reused since the launch it waits for");
    }
}

// ---------------------------------------------------------------------------------------------------------------
// Batched MME attention
// ---------------------------------------------------------------------------------------------------------------

struct AttnFixture {
    DirectDecodeDims            dims{};
    DirectDecodeAttnSramLayout  attn{};
    DdMmeAttnPlan               plan{};
    DdMmeAttnBindings           bind{};
    ::ge::MmeDescriptorTemplate qk{};
    ::ge::MmeDescriptorTemplate pv{};
    std::string                 err;
    bool                        ok = false;

    static AttnFixture make(uint32_t rows, uint32_t keys, uint64_t free_cap = ~0ULL,
                            uint32_t max_groups = kDdMmeAttnDefaultMaxGroups) {
        AttnFixture f{};
        if (!DirectDecodeAttnSramLayout::build(kSramBase, kDirectDecodeG2TotalSramBytes, rows, f.dims, f.attn, &f.err)) {
            return f;
        }
        const uint64_t free_bytes = std::min(free_cap, DdMmeAttnSramLayout::free_after(f.attn));
        if (!DdMmeAttnShape::plan(rows, keys, free_bytes, f.plan.shape, &f.err, max_groups)) return f;
        if (!DdMmeAttnSramLayout::build_after(f.attn, f.plan.shape, f.plan.sram, &f.err)) return f;
        f.plan.kernels.gather  = kernel_at(0x0000100020100000ULL);
        f.plan.kernels.softmax = kernel_at(0x0000100020110000ULL);
        f.plan.kernels.merge   = kernel_at(0x0000100020120000ULL);
        f.qk                   = mme_tmpl(f.plan.shape.qk_key(), 4096LL);
        f.pv                   = mme_tmpl(f.plan.shape.pv_key(), 8192LL);
        f.plan.gather_pb_va    = 0x0000100400000000ULL;
        f.plan.gather_sl_va    = 0x0000100410000000ULL;
        f.plan.mask_va         = 0x0000100420000000ULL;
        f.bind.k_cache   = dd_make_tpc_tensor_4d(0x0000100500000000ULL, ::ge::kTpcDtBf16, 512u, 128u, 1u, 64u);
        f.bind.win_cache = dd_make_tpc_tensor_4d(0x0000100600000000ULL, ::ge::kTpcDtBf16, 512u, 128u, 1u, 96u);
        f.bind.attn_sink = dd_make_tpc_tensor_1d(0x0000100700000000ULL, ::ge::kTpcDtFp32, 16u);
        f.bind.out       = dd_make_tpc_tensor_3d(f.attn.mla_pv, ::ge::kTpcDtBf16, 512u, 16u, rows);
        f.bind.q_va         = f.attn.q_all;
        f.bind.gather_pb_va = f.plan.gather_pb_va;
        f.bind.gather_sl_va = f.plan.gather_sl_va;
        f.bind.mask_va      = f.plan.mask_va;
        const float sl2e = f.dims.softmax_scale * kDdMmeAttnLog2e;
        std::memcpy(&f.bind.scale_log2e_bits, &sl2e, sizeof(sl2e));
        f.ok = true;
        return f;
    }

    // Template pointers are bound here, after the fixture has reached its final address.
    bool emit(DdMmeAttnChain& chain, std::string& why, bool split = false) {
        plan.qk_tmpl = &qk;
        plan.pv_tmpl = &pv;
        return DdBatchedMmeAttn::emit_batched_mme_attn(plan, bind, DdMmeAttnChainSlots::paged(split), chain, &why);
    }
};

// One (rows, keys) bucket: planned, laid out behind the engine's scratch, under the cap, nothing overlapping.
void check_attn_sram(uint32_t rows, uint32_t keys, uint32_t max_groups) {
    AttnFixture f = AttnFixture::make(rows, keys, ~0ULL, max_groups);
    CHECK(f.ok, "rows=" + std::to_string(rows) + " keys=" + std::to_string(keys) + ": " + f.err);
    const DdMmeAttnShape& sh = f.plan.shape;
    CHECK(sh.valid() && sh.groups() * sh.group_rows == rows && sh.groups() <= max_groups, "groups must tile the bucket");
    CHECK(f.plan.sram.combined_bytes() <= kDirectDecodeMaxSramBytes, "attention scratch + tiles over 47 MiB");
    std::vector<SramRegion> all = f.attn.regions;
    all.insert(all.end(), f.plan.sram.regions.begin(), f.plan.sram.regions.end());
    CHECK(regions_disjoint_under_cap(all, f.attn.base), "tiles overlap the attention scratch or leave the cap");
    CHECK(sh.banks * DdMmeAttnShape::bank_bytes(sh.group_rows, keys) == f.plan.sram.total_bytes,
          "planned and laid out bytes must agree");
    std::printf("  SRAM rows=%-2u keys=%-4u  %2u group(s) of %-2u rows, %u bank(s): scratch %.2f + tiles %.2f = "
                "%.2f MiB\n", rows, keys, sh.groups(), sh.group_rows, sh.banks,
                static_cast<double>(f.attn.total_bytes) / kMiB, static_cast<double>(f.plan.sram.total_bytes) / kMiB,
                static_cast<double>(f.plan.sram.combined_bytes()) / kMiB);
}

void test_attn_sram_fits_47_mib_for_every_bucket() {
    for (uint32_t rows : kDdMmeAttnBuckets) check_attn_sram(rows, 640u, kDdMmeAttnDefaultMaxGroups);
    // 2048 keys a row: 2.25 MiB of tiles a row. 24 and 48 rows fit in at most eight groups; 72 and 96 rows need
    // 12 and 32 groups, and 64 rows has no split at all (its groups of 4 or 8 rows leave TPC cores without a box
    // and 16 rows a bank do not fit), so those stay on the TPC attention launch unless the caller raises the cap.
    DdMmeAttnShape none{};
    std::string    err;
    check_attn_sram(24u, 2048u, kDdMmeAttnDefaultMaxGroups);
    check_attn_sram(48u, 2048u, kDdMmeAttnDefaultMaxGroups);
    check_attn_sram(72u, 2048u, 12u);
    check_attn_sram(96u, 2048u, 32u);
    for (uint32_t rows : {64u, 72u, 96u}) {
        AttnFixture f = AttnFixture::make(rows, 2048u);
        CHECK(!f.ok && !f.err.empty(), "2048 keys at 64, 72 and 96 rows must be refused at the default group cap");
    }
    CHECK(!AttnFixture::make(64u, 2048u, ~0ULL, 64u).ok, "64 rows of 2048 keys have no valid split");
    CHECK(!DdMmeAttnShape::group_covers_all_cores(4u, 2048u) && !DdMmeAttnShape::group_covers_all_cores(8u, 2048u) &&
          DdMmeAttnShape::group_covers_all_cores(16u, 640u) && DdMmeAttnShape::group_covers_all_cores(6u, 2048u),
          "64 and 128 query rows leave TPC cores without a box");
    CHECK(!DdMmeAttnShape::plan(48u, 640u, 1024u * 1024u, none, &err) && !err.empty(), "1 MiB cannot hold a group");
    CHECK(!DdMmeAttnShape::plan(40u, 640u, ~0ULL, none, &err), "40 rows is not a Direct Decode bucket");
    CHECK(!DdMmeAttnShape::plan(48u, 600u, ~0ULL, none, &err), "keys must be a multiple of 128");
}

// One launch of the attention block as buffer touches; the row group of a gather or merge comes from its own
// descriptor (list offset, first query row), the other launches inherit it from what they read.
SimOp model_attn_launch(const AttnFixture& f, const ::ge::ChainOpSpec& op) {
    const DdMmeAttnShape& sh = f.plan.shape;
    const uint64_t q = sh.query_rows(), keys = sh.keys_per_row, g = sh.group_rows;
    const uint64_t k_bytes = g * keys * 512u * 2u, q_bytes = q * 512u * 2u;
    const auto     va = [&op](size_t i) { return dd_tensor_va(op.tpc.tensors[i]); };
    SimOp          s  = sim_op_from(op);
    if (s.is_mme && op.mme_tmpl == &f.qk) {
        s.role = 'Q';
        s.cost = 10.0;
        s.reads  = {{op.mme_addr_b, k_bytes, 0, kTagK, kInherit}, {op.mme_addr_a, q_bytes, 0, kTagQ, kInherit}};
        s.writes = {{op.mme_addr_c, q * keys * 4u, 4, kTagS, kInherit}};
    } else if (s.is_mme) {
        s.role = 'P';
        s.cost = 10.0;
        s.reads  = {{op.mme_addr_a, q * keys * 2u, 0, kTagP, kInherit}, {op.mme_addr_b, k_bytes, 0, kTagK, kInherit}};
        s.writes = {{op.mme_addr_c, q * 512u * 4u, 5, kTagO, kInherit}};
    } else if (op.tpc.kernel_text_hbm_va == f.plan.kernels.gather.hbm_va) {
        s.role = 'G';
        s.cost = 12.0;
        s.unit = static_cast<int>((va(2) - f.bind.gather_pb_va) / (g * keys * 4u));
        s.writes = {{va(4), k_bytes, 1, kTagK, s.unit}};
    } else if (op.tpc.kernel_text_hbm_va == f.plan.kernels.softmax.hbm_va) {
        s.role = 'X';
        s.cost = 8.0;
        s.reads  = {{va(0), q * keys * 4u, 2, kTagS, kInherit}};
        s.writes = {{va(2), q * keys * 2u, 2, kTagP, kInherit}, {va(3), q * 16u, 2, kTagMl, kInherit}};
    } else {
        s.role = 'M';
        s.cost = 6.0;
        s.unit = static_cast<int>(op.tpc.srfs[5] / g);
        s.reads  = {{va(0), q * 512u * 4u, 2, kTagO, s.unit}, {va(1), q * 16u, 2, kTagMl, s.unit}};
        s.writes = {{va(2), q * 512u * 4u, 2, kTagAcc, s.unit}, {va(3), q * 8u, 2, kTagAcc, s.unit},
                    {va(4) + uint64_t(s.unit) * q_bytes, q_bytes, 6, kTagRows, s.unit}};
    }
    return s;
}

// The block between a stand-in for the glue launch (writes q, signals TPC slot 2) and one for the launch after it
// (reads the whole output, waits on TPC slot 3), as `build_paged_attn_chain_ops` places the TPC attention launch.
std::vector<SimOp> model_attn(const AttnFixture& f, const DdMmeAttnChain& chain, bool split) {
    const uint32_t groups  = f.plan.shape.groups();
    const uint64_t q_bytes = uint64_t(f.plan.shape.query_rows()) * 512u * 2u;
    SimOp glue{}, after{};
    glue.role = 'q';
    glue.cost = 5.0;
    if (!split) glue.signal_slot = 2;
    after.role      = 'o';
    after.cost      = 5.0;
    after.wait_mask = detail_dag::tpc_sob_bit(3u);
    for (uint32_t i = 0u; i < groups; ++i) {
        glue.writes.push_back({f.bind.q_va + i * q_bytes, q_bytes, 0, kTagQ, static_cast<int>(i)});
        after.reads.push_back({f.attn.mla_pv + i * q_bytes, q_bytes, 0, kTagRows, static_cast<int>(i)});
    }
    std::vector<SimOp> ops = {glue};
    for (const ::ge::ChainOpSpec& op : chain.ops) ops.push_back(model_attn_launch(f, op));
    ops.push_back(after);
    return ops;
}

void check_attn_chain(uint32_t rows, uint32_t keys, uint64_t free_cap, bool split,
                      uint32_t max_groups = kDdMmeAttnDefaultMaxGroups) {
    AttnFixture f = AttnFixture::make(rows, keys, free_cap, max_groups);
    CHECK(f.ok, f.err);
    DdMmeAttnChain chain{};
    std::string    why;
    CHECK(f.emit(chain, why, split), why);
    const DdMmeAttnShape& sh = f.plan.shape;
    const std::string label = "rows=" + std::to_string(rows) + " keys=" + std::to_string(keys) + " groups=" +
                              std::to_string(sh.groups()) + ": ";
    CHECK(chain.ops.size() == 5u * sh.groups() && chain.steps.size() == chain.ops.size(), label + "five launches a group");
    const DdMmeAttnChainSlots slots = DdMmeAttnChainSlots::paged(split);
    for (size_t i = 0u; i < chain.ops.size(); ++i) {
        const auto& op   = chain.ops[i];
        const bool  last = (i + 1u == chain.ops.size());
        const bool  mme  = (op.engine_group == ::ge::kScalGroupMme);
        CHECK((op.flags & ::ge::kChainOpExplicitSobSlots) != 0u && op.signal_after, label + "explicit SOB on every launch");
        const auto& pool = mme ? slots.mme_slots : slots.tpc_slots;
        CHECK(last ? (!mme && op.signal_sob_slot == 3u)
                   : std::find(pool.begin(), pool.end(), op.signal_sob_slot) != pool.end(),
              label + "signals stay in the block's slots and the last launch ends on TPC slot 3");
        const bool is_qk = (chain.steps[i].kind == DdMmeAttnStepKind::kMmeQk);
        CHECK(!is_qk || split || (op.wait_sob_mask & detail_dag::tpc_sob_bit(2u)) != 0u, label + "QK waits for q");
    }
    CHECK(every_tpc_launch_fills_24_cores(chain.ops), label + "every TPC launch must run on all 24 cores");
    const std::vector<SimOp> ops = model_attn(f, chain, split);
    const SimResult r = run_trials(ops, 24u, 0xA77EULL + rows * 17u + keys);
    CHECK(r.ok, label + r.err);
    for (uint32_t g = 0u; g < sh.groups(); ++g) {
        for (char role : {'G', 'Q', 'X', 'P', 'M'}) {
            int count = 0;
            for (size_t i = 0u; i < ops.size(); ++i) count += (ops[i].role == role && r.unit[i] == static_cast<int>(g));
            CHECK(count == 1, label + "group " + std::to_string(g) + " must run each stage once");
        }
    }
    if (sh.groups() >= 2u) {
        const int q0 = find_op(ops, r, 'Q', 0), g1 = find_op(ops, r, 'G', 1);
        const int x0 = find_op(ops, r, 'X', 0), q1 = find_op(ops, r, 'Q', 1);
        CHECK(r.start[static_cast<size_t>(g1)] < r.finish[static_cast<size_t>(q0)], label + "gather(1) overlaps QK(0)");
        CHECK(r.start[static_cast<size_t>(x0)] < r.finish[static_cast<size_t>(q1)], label + "softmax(0) overlaps QK(1)");
    }
}

void test_attn_chains_are_hazard_free() {
    for (uint32_t rows : kDdMmeAttnBuckets) {
        check_attn_chain(rows, 640u, ~0ULL, false);
        check_attn_chain(rows, 640u, ~0ULL, true);
    }
    check_attn_chain(24u, 2048u, ~0ULL, false);
    check_attn_chain(48u, 2048u, ~0ULL, true);
    // Tight SRAM forces many groups of three rows, far past one period of the three MME slots.
    check_attn_chain(96u, 640u, 5ULL * 1024ULL * 1024ULL, false, 32u);
    check_attn_chain(72u, 128u, 3ULL * 512ULL * 1024ULL, false, 32u);
    check_attn_chain(96u, 2048u, ~0ULL, false, 32u);
}

void test_attn_launch_abi() {
    AttnFixture f = AttnFixture::make(96u, 640u);
    CHECK(f.ok, f.err);
    DdMmeAttnChain chain{};
    std::string    why;
    CHECK(f.emit(chain, why), why);
    const DdMmeAttnShape& sh = f.plan.shape;
    CHECK(sh.groups() >= 2u, "96 rows of 640 keys need more than one group behind the 96-row scratch");
    const uint32_t q = sh.query_rows(), count = sh.group_keys();
    for (size_t i = 0u; i < chain.ops.size(); ++i) {
        const auto& op = chain.ops[i];
        const auto& st = chain.steps[i];
        const uint32_t b = st.group & 1u;
        const uint32_t row0 = st.group * sh.group_rows;
        if (st.kind == DdMmeAttnStepKind::kGather) {
            CHECK(op.tpc.tensors.size() == 5u && op.tpc.srfs == std::vector<uint32_t>({count, 0u}),
                  "gather: 5T, {count, mode 0}");
            CHECK(dd_tensor_va(op.tpc.tensors[2]) == f.bind.gather_pb_va + uint64_t(row0) * 640u * 4u &&
                  dd_tensor_va(op.tpc.tensors[3]) == f.bind.gather_sl_va + uint64_t(row0) * 640u * 4u &&
                  op.tpc.tensors[4].dim_0_size == 512u && op.tpc.tensors[4].dim_1_size == count &&
                  dd_tensor_va(op.tpc.tensors[4]) == f.plan.sram.k_tile[b], "gather: lists of its rows into its bank");
        } else if (st.kind == DdMmeAttnStepKind::kMmeQk) {
            CHECK(op.mme_tmpl == &f.qk && op.mme_addr_a == f.bind.q_va + uint64_t(row0) * 16u * 512u * 2u &&
                  op.mme_addr_b == f.plan.sram.k_tile[b] && op.mme_addr_c == f.plan.sram.s_tile[b], "QK operands");
        } else if (st.kind == DdMmeAttnStepKind::kSoftmax) {
            const std::vector<uint32_t> want = {640u, 0u, 0u, sh.group_rows, 640u, 0u, 16u, 0u, f.bind.scale_log2e_bits};
            CHECK(op.tpc.tensors.size() == 4u && op.tpc.srfs == want, "softmax: 4T and its nine scalars");
            CHECK(op.tpc.tensors[0].dim_0_size == 640u && op.tpc.tensors[0].dim_1_size == q &&
                  op.tpc.tensors[1].dim_0_size == 20u && op.tpc.tensors[1].dim_1_size == sh.group_rows &&
                  dd_tensor_va(op.tpc.tensors[1]) == f.bind.mask_va + uint64_t(row0) * 20u * 4u &&
                  op.tpc.tensors[3].dim_0_size == 4u, "softmax tensors");
        } else if (st.kind == DdMmeAttnStepKind::kMmePv) {
            CHECK(op.mme_tmpl == &f.pv && op.mme_addr_a == f.plan.sram.p_tile[b] &&
                  op.mme_addr_b == f.plan.sram.k_tile[b] && op.mme_addr_c == f.plan.sram.o_tile[b], "PV operands");
        } else {
            const uint32_t flags = (1u << 10u) | (1u << 11u) | (1u << 16u);
            const std::vector<uint32_t> want = {3u, flags, 0u, 0u, 16u, row0, 0u, 96u, 0u, 0u, 0u, 0u, 0u};
            CHECK(op.tpc.tensors.size() == 8u && op.tpc.srfs == want, "merge: 8T, Mode 3 reset + finalize + sink");
            CHECK(dd_tensor_va(op.tpc.tensors[4]) == f.attn.mla_pv &&
                  dd_tensor_va(op.tpc.tensors[6]) == dd_tensor_va(f.bind.attn_sink),
                  "merge writes the output with the sink");
        }
    }
    CHECK(sh.qk_key().batch == sh.group_rows && sh.qk_key().trans_b == 1u && sh.qk_key().n == 640u &&
          sh.pv_key().k == 640u && sh.pv_key().n == 512u && sh.pv_key().out_dtype == ::ge::MmeDType::FP32,
          "BGEMM shape keys: one batch a row, FP32 out");
}

// A site's launch holds its binding's base plus the site's offset, so a host that re-points a list, the mask or q
// can keep each launch on its own row group.
void test_attn_patch_sites_carry_group_offsets() {
    AttnFixture f = AttnFixture::make(96u, 640u);
    CHECK(f.ok, f.err);
    DdMmeAttnChain chain{};
    std::string    why;
    CHECK(f.emit(chain, why), why);
    using R = DdMmeAttnPatchRole;
    const std::map<R, uint64_t> base = {
        {R::kKCache, dd_tensor_va(f.bind.k_cache)}, {R::kWinCache, dd_tensor_va(f.bind.win_cache)},
        {R::kGatherPb, f.bind.gather_pb_va},        {R::kGatherSl, f.bind.gather_sl_va},
        {R::kMask, f.bind.mask_va},                 {R::kQuery, f.bind.q_va},
        {R::kOut, dd_tensor_va(f.bind.out)},        {R::kSink, dd_tensor_va(f.bind.attn_sink)}};
    size_t moved = 0u;
    for (const DdMmeAttnPatchSite& s : chain.patch_sites) {
        const auto&    op   = chain.ops[s.op_index];
        const uint64_t held = (op.engine_group == ::ge::kScalGroupMme) ? op.mme_addr_a
                                                                       : dd_tensor_va(op.tpc.tensors[s.index]);
        CHECK(held == base.at(s.role) + s.offset, "a patch site must describe the address its launch holds");
        moved += (s.offset != 0ULL) ? 1u : 0u;
    }
    const uint32_t groups = f.plan.shape.groups();
    CHECK(chain.patch_sites.size() == 8u * groups && moved == 4u * (groups - 1u),
          "eight sites a group; lists, mask and q of every group but the first sit at an offset");
}

void test_attn_host_ecb_patch_zero_diff() {
    AttnFixture sent = AttnFixture::make(48u, 640u);
    AttnFixture real = AttnFixture::make(48u, 640u);
    CHECK(sent.ok && real.ok, sent.err + real.err);
    const uint64_t win_real = dd_tensor_va(real.bind.win_cache), comp_real = dd_tensor_va(real.bind.k_cache);
    auto rebase = [](::ge::BlockTpcTensor& t, uint64_t va) {
        t.base_addr_low  = static_cast<uint32_t>(va & 0xFFFFFFFFULL);
        t.base_addr_high = static_cast<uint32_t>(va >> 32u);
    };
    rebase(sent.bind.win_cache, make_ecb_sentinel_va(EcbPatchTag::kWinKvAddr));
    rebase(sent.bind.k_cache, make_ecb_sentinel_va(EcbPatchTag::kCompKvAddr));
    DdMmeAttnChain a{}, b{};
    std::string    err;
    CHECK(sent.emit(a, err), err);
    CHECK(real.emit(b, err), err);
    // The two fixtures own different template objects with the same contents.
    ::ge::CompiledChainImages img_a{}, img_b{};
    CHECK(detail_ecb::build_synthetic_chain_ecb(a.ops, img_a, &err), err);
    CHECK(detail_ecb::build_synthetic_chain_ecb(b.ops, img_b, &err), err);
    EcbPatchTable table{};
    CHECK(detail_ecb::scan_ecb_image_for_patches(img_a.tpc_img, img_a.tpc_stat_chunks, 0u, 24u, true, false,
                                                 table.tpc_sites, &err), err);
    size_t tagged = 0u;
    for (const DdMmeAttnPatchSite& s : a.patch_sites) tagged += (s.tag != EcbPatchTag::kNone) ? 1u : 0u;
    CHECK(tagged == 2u * sent.plan.shape.groups() && table.tpc_sites.size() == tagged,
          "the scanner finds the KV pool and window ring of every gather, and nothing else");
    EcbPatchValues vals{};
    vals.set_va(EcbPatchTag::kWinKvAddr, win_real);
    vals.set_va(EcbPatchTag::kCompKvAddr, comp_real);
    size_t patched = 0u;
    CHECK(table.apply(img_a.tpc_img.data(), img_a.tpc_img.size(), nullptr, 0u, vals, &patched) && patched == tagged,
          "patch failed");
    CHECK(img_a.tpc_img == img_b.tpc_img && img_a.mme_img == img_b.mme_img, "patched image must equal the direct one");
}

void test_attn_fails_closed() {
    AttnFixture f = AttnFixture::make(48u, 640u);
    CHECK(f.ok, f.err);
    DdMmeAttnChain chain{};
    std::string    why;
    CHECK(f.emit(chain, why) && !chain.ops.empty(), why);
    auto blocked = [&](const DdMmeAttnPlan& plan, const DdMmeAttnBindings& bind) {
        why.clear();
        const bool ok = DdBatchedMmeAttn::emit_batched_mme_attn(plan, bind, DdMmeAttnChainSlots::paged(false), chain, &why);
        return !ok && chain.ops.empty() && !why.empty();
    };
    DdMmeAttnPlan p = f.plan;
    p.qk_tmpl = nullptr;
    CHECK(blocked(p, f.bind) && why.find("QK") != std::string::npos, "missing QK MME shape");
    ::ge::MmeDescriptorTemplate other = f.pv;
    other.key.batch = f.plan.shape.group_rows + 1u;
    p = f.plan;
    p.pv_tmpl = &other;
    CHECK(blocked(p, f.bind) && why.find("PV") != std::string::npos, "PV shape of another batch size");
    ::ge::MmeDescriptorTemplate empty{};
    empty.key = f.plan.shape.qk_key();
    p = f.plan;
    p.qk_tmpl = &empty;
    CHECK(blocked(p, f.bind), "a template with no descriptor words is not in the cache");
    p = f.plan;
    p.kernels.softmax = DirectDecodeKernelEntry{};
    CHECK(blocked(p, f.bind) && why.find("ELF") != std::string::npos, "missing softmax ELF");
    p = f.plan;
    p.sram = DdMmeAttnSramLayout{};
    CHECK(blocked(p, f.bind), "missing SRAM tiles");
    p = f.plan;
    p.sram.attn_bytes = kDirectDecodeMaxSramBytes;
    CHECK(blocked(p, f.bind) && why.find("47 MiB") != std::string::npos, "over the SRAM cap");
    DdMmeAttnBindings nb = f.bind;
    nb.mask_va = 0ULL;
    CHECK(blocked(f.plan, nb), "missing mask buffer");
    p = f.plan;
    p.shape.rows = 16u;
    CHECK(blocked(p, f.bind), "rows below 24");
    DdMmeAttnChainSlots no_slots = DdMmeAttnChainSlots::paged(false);
    no_slots.mme_slots = {7u};
    CHECK(!DdBatchedMmeAttn::emit_batched_mme_attn(f.plan, f.bind, no_slots, chain, &why) && chain.ops.empty(),
          "one MME slot is not enough");
}

// Bindings from the engine's paged attention launch: only sparse 16-head 512-wide MLA is taken.
void test_attn_bindings_come_from_the_paged_launch() {
    AttnFixture f = AttnFixture::make(48u, 640u);
    CHECK(f.ok, f.err);
    DdMmeAttnChain chain{};
    std::string    why;
    ::ge::TpcLaunchParams mla{};
    mla.tensors.assign(11u, dd_make_tpc_tensor_1d(0x0000100800000000ULL, ::ge::kTpcDtBf16, 4u));
    mla.tensors[0] = dd_make_tpc_tensor_3d(0x0000100810000000ULL, ::ge::kTpcDtBf16, 512u, 16u, 48u);
    mla.tensors[6] = dd_make_tpc_tensor_3d(0x0000100820000000ULL, ::ge::kTpcDtBf16, 512u, 16u, 48u);
    mla.srfs = {dd_f32_bits(f.dims.softmax_scale), 3u, 128u, 0u, 1u, 0u, 0u, 0u};
    DdMmeAttnBindings from{};
    CHECK(DdMmeAttnBindings::from_paged_attn(mla, f.attn.q_all, f.attn.mla_pv, from, &why), why);
    CHECK(from.scale_log2e_bits == f.bind.scale_log2e_bits && dd_tensor_va(from.out) == f.attn.mla_pv &&
          from.out.dim_1_size == 16u && from.q_va == f.attn.q_all, "scale, q and out come from the bound launch");
    CHECK(f.emit(chain, why), why);
    CHECK(DdBatchedMmeAttn::emit_batched_mme_attn(f.plan, mla, f.attn.q_all, f.attn.mla_pv,
                                                  DdMmeAttnChainSlots::paged(false), chain, &why), why);
    mla.srfs[1] = 0u;
    CHECK(!DdMmeAttnBindings::from_paged_attn(mla, f.attn.q_all, f.attn.mla_pv, from, &why), "causal mask mode is refused");
    CHECK(!DdBatchedMmeAttn::emit_batched_mme_attn(f.plan, mla, f.attn.q_all, f.attn.mla_pv,
                                                   DdMmeAttnChainSlots::paged(false), chain, &why) && chain.ops.empty(),
          "a refused binding emits nothing");
}

void test_attn_key_lists_follow_the_gather_abi() {
    const uint32_t rows = 3u, keys = 128u;
    std::vector<int32_t>  pb(rows * keys, 7), sl(rows * keys, 7);
    std::vector<uint32_t> mask(rows * keys / 32u, 0xFFFFFFFFu);
    const DdMmeAttnKeyLists lists{rows, keys, pb.data(), sl.data(), mask.data()};
    const int32_t blocks[5] = {DdMmeAttnKeyLists::ring_block(9u), DdMmeAttnKeyLists::ring_block(9u), 4, 4, 11};
    const int32_t slots[5]  = {30, 31, 0, -1, 127};
    CHECK(lists.set_row(1u, blocks, slots, 5u), "five keys fit");
    CHECK(pb[keys] == -10 && sl[keys] == 30 && pb[keys + 2u] == 4 && sl[keys + 4u] == 127, "pairs land in order");
    CHECK(sl[keys + 3u] == -1 && sl[keys + 5u] == -1 && sl[2u * keys - 1u] == -1, "dead and unused entries read zero rows");
    CHECK(mask[4] == 0x17u && mask[5] == 0u && mask[7] == 0u, "one mask bit per live key");
    CHECK(pb[0] == 7 && mask[0] == 0xFFFFFFFFu && mask[8] == 0xFFFFFFFFu, "other rows are untouched");
    CHECK(!lists.set_row(3u, blocks, slots, 5u) && !lists.set_row(0u, blocks, slots, keys + 1u), "bounds are refused");
}

// The model has to be able to fail. Chains broken on purpose: all waits dropped, the wait of each MME launch
// dropped in turn, and a w13 MME pointed at the other bank.
void test_card_model_catches_broken_chains() {
    const MoeFixture f = MoeFixture::make(false, kDirectDecodeCapSmall);
    Dd4OpChunk  chunk{};
    std::string err;
    CHECK(f.emit(6u, true, Dd4OpLayerVas::sentinels(), chunk, err), err);
    auto passes = [&f](const std::vector<::ge::ChainOpSpec>& ops) {
        return run_trials(model_moe(ops, f.model_dims(), 0), 64u, 0xBADULL).ok;
    };
    CHECK(passes(chunk.ops), "the unbroken chain is the control");
    auto broken = chunk.ops;
    for (auto& op : broken) op.wait_sob_mask = 0u;
    CHECK(!passes(broken), "a chain with no waits must fail");
    size_t mme_launches = 0u;
    for (size_t i = 0u; i < chunk.ops.size(); ++i) {
        if (chunk.ops[i].engine_group != ::ge::kScalGroupMme) continue;
        broken = chunk.ops;
        broken[i].wait_sob_mask = 0u;
        CHECK(!passes(broken), "MME launch " + std::to_string(i) + " without its wait must fail");
        ++mme_launches;
    }
    CHECK(mme_launches == 12u, "six experts are twelve MME launches");
    broken = chunk.ops;
    for (auto& op : broken) {
        if (op.mme_tmpl == &f.w13 && op.mme_addr_b == f.sram.w13_bank[1]) op.mme_addr_b = f.sram.w13_bank[0];
    }
    CHECK(!passes(broken), "a w13 MME reading the other bank must fail");

    AttnFixture a = AttnFixture::make(96u, 640u);
    CHECK(a.ok, a.err);
    DdMmeAttnChain chain{};
    CHECK(a.emit(chain, err), err);
    auto attn_passes = [&a](const DdMmeAttnChain& c) { return run_trials(model_attn(a, c, false), 64u, 0xBADULL).ok; };
    CHECK(attn_passes(chain), "the unbroken attention block is the control");
    DdMmeAttnChain bad = chain;
    for (auto& op : bad.ops) op.wait_sob_mask = 0u;
    CHECK(!attn_passes(bad), "an attention block with no waits must fail");
    bad = chain;
    for (auto& op : bad.ops) {
        if (op.mme_tmpl == &a.pv && op.mme_addr_b == a.plan.sram.k_tile[1]) op.mme_addr_b = a.plan.sram.k_tile[0];
    }
    CHECK(!attn_passes(bad), "a PV MME reading the other bank's keys must fail");
    bad = chain;
    bad.ops.back().signal_sob_slot = 9u;
    CHECK(!attn_passes(bad), "an exit signal on the wrong slot must fail (the next launch would not wait)");
}

struct Parity {
    double cosine   = 0.0;
    double max_diff = 0.0;
};

Parity compare(const std::vector<float>& a, const std::vector<float>& b) {
    double dot = 0.0, na = 0.0, nb = 0.0, md = 0.0;
    for (size_t i = 0u; i < a.size(); ++i) {
        dot += double(a[i]) * b[i];
        na  += double(a[i]) * a[i];
        nb  += double(b[i]) * b[i];
        md   = std::max(md, std::fabs(double(a[i]) - b[i]));
    }
    return Parity{dot / std::sqrt(std::max(na * nb, 1e-300)), md};
}

struct AttnData {
    std::vector<float>    q, k, sink;
    std::vector<uint32_t> mask;
    DdMmeAttnRefInput     in{};

    // Each row sees a window run plus a sparse scatter of keys; row 1 sees a single key and row 2 none.
    static AttnData make(uint32_t rows, uint32_t keys, uint64_t seed) {
        AttnData   d{};
        SplitMix64 rng(seed);
        d.q.resize(size_t(rows) * 16u * 512u);
        d.k.resize(size_t(rows) * keys * 512u);
        d.sink.resize(16u);
        d.mask.assign(size_t(rows) * keys / 32u, 0u);
        for (float& v : d.q) v = rng.bf16(3.0f);
        for (float& v : d.k) v = rng.bf16(2.0f);
        for (float& v : d.sink) v = static_cast<float>(rng.unit() * 4.0 - 2.0);
        for (uint32_t r = 0u; r < rows; ++r) {
            for (uint32_t j = 0u; j < keys; ++j) {
                const bool live = (r == 2u) ? false : (r == 1u) ? (j == 77u) : (j < keys / 5u || rng.unit() < 0.6);
                if (live) d.mask[size_t(r) * (keys / 32u) + j / 32u] |= 1u << (j % 32u);
            }
        }
        d.in = DdMmeAttnRefInput{rows, keys, d.q.data(), d.k.data(), d.mask.data(), d.sink.data(), 0.044194173824159216f};
        return d;
    }
};

void test_attn_math_matches_the_paged_kernel() {
    for (uint32_t rows : kDdMmeAttnBuckets) {
        const uint32_t keys = (rows == 24u) ? 640u : 128u;
        const AttnData d = AttnData::make(rows, keys, 0x5EEDULL + rows);
        // One group at 24 rows, several on the larger buckets (the math must not care how rows are grouped).
        const uint32_t       group = (rows == 24u) ? 24u : (rows == 64u) ? 16u : 6u;
        const DdMmeAttnShape shape{rows, keys, group, rows == group ? 1u : 2u};
        CHECK(shape.valid(), "the test's own grouping must be a valid shape");
        std::vector<float> ref_f32, ref_bf16, got_f32, got_bf16, got_poly, one_group;
        dd_mme_attn_reference_direct(d.in, false, ref_f32);
        dd_mme_attn_reference_direct(d.in, true, ref_bf16);
        dd_mme_attn_reference_batched(d.in, shape, DdMmeAttnRefOptions{false, false}, got_f32);
        dd_mme_attn_reference_batched(d.in, shape, DdMmeAttnRefOptions{true, false}, got_bf16);
        dd_mme_attn_reference_batched(d.in, shape, DdMmeAttnRefOptions{true, true}, got_poly);
        const Parity f32 = compare(ref_f32, got_f32), bf16 = compare(ref_bf16, got_bf16);
        const Parity poly = compare(ref_bf16, got_poly);
        CHECK(f32.cosine >= 0.99999 && bf16.cosine >= 0.99999, "FP32 and BF16 cosine must reach 0.99999");
        CHECK(f32.max_diff < 1e-3 && bf16.max_diff < 1e-2, "exact-exp max difference");
        CHECK(poly.cosine >= 0.99995 && poly.max_diff < 1e-2, "with the softmax ELF's exp2: cos >= 0.99995, diff < 1e-2");
        // Row 2 has no live key: both models write zeros. Row 1 has one key and a sink: a scaled copy of that key.
        for (size_t i = 2u * 16u * 512u; i < 3u * 16u * 512u; ++i) {
            CHECK(ref_bf16[i] == 0.0f && got_bf16[i] == 0.0f, "a row with no visible key outputs zeros");
        }
        // Grouping is only a schedule: one group of all rows gives the same bits.
        const DdMmeAttnShape whole{rows, keys, rows, 1u};
        dd_mme_attn_reference_batched(d.in, whole, DdMmeAttnRefOptions{true, false}, one_group);
        CHECK(one_group == got_bf16, "the output must not depend on how rows are grouped");
        std::printf("  parity rows=%-2u keys=%-3u groups=%-2u  FP32 cos %.9f diff %.2e | BF16 cos %.9f diff %.2e | "
                    "exp2 poly cos %.9f diff %.2e\n", rows, keys, shape.groups(), f32.cosine, f32.max_diff, bf16.cosine,
                    bf16.max_diff, poly.cosine, poly.max_diff);
    }
}

} // namespace

int main() {
    RUN_TEST(test_4op_sram_layouts_fit_47_mib);
    RUN_TEST(test_4op_single_expert_matches_engine_launches);
    RUN_TEST(test_sob_planner_refuses_what_it_cannot_prove);
    RUN_TEST(test_engine_single_buffer_chain_passes_the_model);
    RUN_TEST(test_4op_ep4_chunks_are_hazard_free);
    RUN_TEST(test_4op_tp4_chunks_are_hazard_free);
    RUN_TEST(test_4op_unpack_overlaps_the_w13_mme);
    RUN_TEST(test_4op_host_ecb_patch_zero_diff);
    RUN_TEST(test_4op_fails_closed);
    RUN_TEST(test_4op_drop_in_returns_nothing_when_blocked);
    RUN_TEST(test_attn_sram_fits_47_mib_for_every_bucket);
    RUN_TEST(test_attn_launch_abi);
    RUN_TEST(test_attn_chains_are_hazard_free);
    RUN_TEST(test_attn_patch_sites_carry_group_offsets);
    RUN_TEST(test_attn_host_ecb_patch_zero_diff);
    RUN_TEST(test_attn_fails_closed);
    RUN_TEST(test_attn_bindings_come_from_the_paged_launch);
    RUN_TEST(test_attn_key_lists_follow_the_gather_abi);
    RUN_TEST(test_card_model_catches_broken_chains);
    RUN_TEST(test_attn_math_matches_the_paged_kernel);
    std::printf("\n%d passed, %d failed\n", g_passed, g_failed);
    return g_failed == 0 ? 0 : 1;
}
