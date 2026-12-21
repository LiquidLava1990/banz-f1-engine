// SPDX-License-Identifier: Apache-2.0
// Host-only test. Invalid producers and consumers must fail before card preparation.
#include "banz/expert_products.hpp"
#include <array>
#include <cstdio>

int main() {
    ge::DirectScalCard card;
    ge::PreparedChain chain;
    const std::array<ge::ExpertProduct,1> group{{{1,0x100000,0x200000,0x600000}}};
    for (unsigned bad=0;bad<5;++bad) {
        std::array<ge::ChainOpSpec,2> consumers{};
        auto& op=consumers.back();
        switch (bad) {
            case 0: op.engine_group=ge::kScalGroupMme; break;
            case 1: op.signal_after=false; break;
            case 2: op.wait_before=ge::ChainBarrierMode::kNone; break;
            case 3: op.flags=ge::kChainOpExplicitSobSlots; break;
            case 4: op.kind=ge::ChainOpKind::kWaveMmeOp9; break;
        }
        std::string error;
        if (ge::prepare_expert_products(card,512,4096,group,chain,&error,
                                        ge::ExpertWeightLayout::KxN,{},&op) ||
            chain.valid() || error!="Expert producer must be a fully synchronized TPC operation") {
            std::fprintf(stderr,"Unexpected producer validation result %u %s\n",bad,error.c_str());
            return 2;
        }
        error.clear();
        if (ge::prepare_expert_products(card,512,4096,group,chain,&error,
                                        ge::ExpertWeightLayout::NxK,consumers) ||
            chain.valid() || error!="Expert consumer must be a fully synchronized TPC operation") {
            std::fprintf(stderr,"Unexpected validation result %u %s\n",bad,error.c_str());
            return 1;
        }
    }
    std::puts("PASS rejected 5 unsafe producers and 5 unsafe consumers before card preparation");
}
