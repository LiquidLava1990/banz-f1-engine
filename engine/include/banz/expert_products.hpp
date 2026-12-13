// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "banz/hw_direct_scal.hpp"
#include "banz/native_mme_desc.hpp"
#include "banz/expert_route_plan.hpp"
#include <map>
#include <span>

namespace ge {

// One routed FP8 matrix product per contiguous group of activation rows.
// Weight addresses need not be adjacent. The caller owns all live buffers.
// This produces unscaled FP32 MME dots, not a replacement for panel scaling.
struct ExpertProduct {
    uint32_t rows;
    uint64_t input, weight, output;
};

enum class ExpertWeightLayout { KxN, NxK };

// Both MME engine pairs participate. A dependent TPC tail may follow the
// final signal only. The caller owns all buffer layouts and TPC bindings.
// Descriptor templates are owned by this call. Consume the operations
// synchronously, including any composition with another independent stage.
template<class Compile>
inline bool with_expert_products(Compile compile, uint32_t k, uint32_t n,
                                    std::span<const ExpertProduct> groups,
                                    PreparedChain& out, std::string* error = nullptr,
                                    ExpertWeightLayout layout = ExpertWeightLayout::KxN,
                                    std::span<const ChainOpSpec> tail = {},
                                    const ChainOpSpec* producer = nullptr) {
    auto fail = [&](const char* reason) {
        if (error) *error = reason;
        return false;
    };
    if (out.valid() || groups.empty() || groups.size() > 256 ||
        !k || k > 4096 || k % 128 || !n || n > 4096 || n % 1024)
        return fail("Invalid or unsupported expert product shape or destination");

    const bool transpose_supported = (k == 512 && n == 4096) || (k == 4096 && n == 1024);
    if (layout != ExpertWeightLayout::KxN &&
        (layout != ExpertWeightLayout::NxK || !transpose_supported))
        return fail("Unsupported expert weight layout or transpose shape");
    const uint8_t trans_b = layout == ExpertWeightLayout::NxK;
    using Range = ChainOpSpec::MmeVaRange;
    auto overlaps = [](Range a, Range b) { return a.lo < b.hi && b.lo < a.hi; };
    auto valid = [](Range r) { return r.lo && r.lo % 128 == 0 && r.hi > r.lo; };
    std::vector<ChainOpSpec> ops;
    ops.reserve(groups.size());
    std::map<uint32_t, MmeDescriptorTemplate> descriptors;
    for (const auto& g : groups) {
        if (!g.rows || g.rows > 32) return fail("Invalid expert row count");
        const Range a{g.input, g.input + uint64_t(g.rows) * k};
        const Range b{g.weight, g.weight + uint64_t(k) * n};
        const Range c{g.output, g.output + 4ULL * g.rows * n};
        if (!valid(a) || !valid(b) || !valid(c) || overlaps(a,c) || overlaps(b,c))
            return fail("Invalid expert address or in-place product");
        for (const auto& prior : ops) {
            const auto w = prior.mme_b2b_writes[0];
            if (overlaps(w,a) || overlaps(w,b) || overlaps(w,c) ||
                overlaps(prior.mme_b2b_reads[0],c) || overlaps(prior.mme_b2b_reads[1],c))
                return fail("Expert products are not independent");
        }
        auto [it, fresh] = descriptors.try_emplace(g.rows);
        if (fresh) {
            auto desc = synthesize_gaudi2_mme_template(
                {g.rows,k,n,MmeDType::FP8_143,0,trans_b,MmeDType::FP32,1});
            if (!desc) return fail("Unable to synthesize expert product");
            if (!validate_gaudi2_mme_desc(*desc,error)) return false;
            unsigned engines = 0;
            for (const auto& d : desc->descs) engines |= 1u << d.engine_id;
            if (engines != 3) return fail("Expert product needs both engine pairs");
            it->second = std::move(*desc);
        }
        auto& op = ops.emplace_back();
        op.engine_group = kScalGroupMme;
        op.mme_tmpl = &it->second;
        op.mme_addr_a = g.input;
        op.mme_addr_b = g.weight;
        op.mme_addr_c = g.output;
        op.mme_b2b_reads[0] = a;
        op.mme_b2b_reads[1] = b;
        op.mme_b2b_writes[0] = c;
        op.mme_b2b_read_count = 2;
        op.mme_b2b_write_count = 1;
        op.mme_b2b_footprint_valid = true;
        op.signal_after = false;
    }
    ops.back().signal_after = true;
    // Insert only after the independent MME footprint checks. The producer
    // must finish writing all packed rows before any matrix engine reads.
    auto synchronized_tpc=[](const ChainOpSpec& op){
        return op.engine_group==kScalGroupTpc && op.signal_after &&
               op.wait_before==ChainBarrierMode::kWaitAll &&
               op.kind==ChainOpKind::kNormal && op.flags==0;
    };
    if (producer) {
        if (!synchronized_tpc(*producer))
            return fail("Expert producer must be a fully synchronized TPC operation");
        // All products were checked for RAW, WAR and WAW above. Wait on
        // the producer from both MME queues. Waiting on other products as
        // well would turn the first automatic reset signal into a chain
        // of per-expert waits. The final product still signals both pairs.
        for (auto& product : ops) product.wait_before=ChainBarrierMode::kWaitTpc;
        ops.insert(ops.begin(),*producer);
    }
    for (const auto& consumer : tail) {
        if (!synchronized_tpc(consumer))
            return fail("Expert consumer must be a fully synchronized TPC operation");
        ops.push_back(consumer);
    }
    ChainBuildOptions opts;
    opts.enable_mme_hw_autosignal = true;
    opts.enable_qman_compaction = true;
    opts.enable_mme_b2b_no_eb = true;
    return compile(ops,out,opts,error);
}

inline bool prepare_expert_products(DirectScalCard& card, uint32_t k, uint32_t n,
                                    std::span<const ExpertProduct> groups,
                                    PreparedChain& out, std::string* error = nullptr,
                                    ExpertWeightLayout layout = ExpertWeightLayout::KxN,
                                    std::span<const ChainOpSpec> tail = {},
                                    const ChainOpSpec* producer = nullptr) {
    return with_expert_products([&](auto& ops,auto& chain,auto& opts,auto* why){
        return card.prepare_chain(ops,chain,opts,why);
    },k,n,groups,out,error,layout,tail,producer);
}
// Prepacked down projection. The first two kernels (selection and repair)
// must process disjoint token-major ranges using absolute task coordinates.
// The final merge reads all tokens. Keep it behind both repair waves.
template<unsigned Experts,unsigned Routes>
inline bool prepare_token_repair(DirectScalCard& card,uint32_t k,uint32_t n,
        const ExpertRoutePlan<Experts,Routes>& plan,std::span<const ExpertProduct> groups,
        unsigned tokens,std::span<const ChainOpSpec,3> tail,PreparedChain& out,
        std::string* error,ExpertWeightLayout layout) {
    typename ExpertRoutePlan<Experts,Routes>::TokenSchedule order;
    if(groups.size()!=plan.count || !plan.schedule_tokens(tokens,order))return false;
    const auto batch=plan.rows/plan.top_k;
    std::vector<ExpertProduct> sorted;
    sorted.reserve(groups.size());
    for(unsigned i=0;i<groups.size();++i){
        const auto& g=groups[i];
        if(g.rows!=plan.groups[i].rows ||
           g.input!=groups.front().input+uint64_t(plan.groups[i].first)*k ||
           g.output!=groups.front().output+uint64_t(plan.groups[i].first)*n*4)return false;
        sorted.push_back(groups[order.product[i]]);
    }
    auto compose=[&](auto& ops,auto& chain,auto& opts,auto* why){
        ops[order.prefix-1].signal_after=true;
        for(unsigned j=order.prefix;j<groups.size();++j)
            ops[j].wait_before=ChainBarrierMode::kNone;
        std::array<ChainOpSpec,2> early{tail[0],tail[1]};
        for(unsigned j=0;j<early.size();++j){
            auto& head=early[j].tpc;
            auto& rest=ops[groups.size()+j].tpc;
            const auto tasks=head.grid_size[0];
            if(head.base_cord[0] || !tasks || tasks%batch)return false;
            const unsigned cut=tasks/batch*tokens;
            head.grid_size[0]=cut;
            head.box_size[0]=(cut+23)/24;
            rest.base_cord[0]=cut;
            rest.grid_size[0]=tasks-cut;
            rest.box_size[0]=(tasks-cut+23)/24;
        }
        ops.insert(ops.begin()+order.prefix,early.begin(),early.end());
        return card.prepare_chain(ops,chain,opts,why);
    };
    return with_expert_products(compose,k,n,sorted,out,error,layout,tail);
}
} // namespace ge
