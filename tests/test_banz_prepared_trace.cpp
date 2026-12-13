#include "banz_prepared_trace.hpp"
#include <filesystem>
#include <unistd.h>

int main() {
    using namespace banz;
    const auto path = "prepared_" + std::to_string(getpid()) + ".csv";
    std::vector<ge::ChainOpSpec> ops(3);
    ops[0].engine_group = ge::kScalGroupTpc;
    for (int i = 0; i < 5; ++i) ops[0].tpc.grid_size[i] = 1;
    ops[0].tpc.grid_size[0] = 7;
    ops[0].tpc.box_size[0] = 2;
    ops[1].engine_group = ge::kScalGroupMme;
    ops[1].flags = ge::kChainOpExplicitSobSlots;
    ops[1].wait_sob_mask = 1;
    ops[2].kind = ge::ChainOpKind::kWaveMmeOp9;
    unsetenv("BANZ_CHAIN_TRACE");
    chaintrace::trace_prepared_segment(ops);
    if (std::filesystem::exists(path)) return 1;
    if (setenv("BANZ_CHAIN_TRACE", path.c_str(), 1)) return 2;
    chaintrace::trace_prepared_segment(ops);
    chaintrace::trace_prepared_segment(ops);
    hbmsched::ModelTrace t{};
    uint32_t bad = 0;
    const bool ok = chaintrace::load_chain_csv_file(path, t, &bad);
    std::filesystem::remove(path);
    if (!ok || bad || t.ops.size() != 6 || t.ops[0].tpc_boxes != 4 ||
        !t.ops[1].barrier_before || t.ops[2].engine != hbmsched::Engine::kOp9) return 3;
    auto counts = hbmsched::analyze_chain(t).total;
    if (counts.tpc_ops != 2 || counts.mme_ops != 4) return 4;
    std::istringstream input("0,0,EDMA,copy,-1,1,0,0,0,0,0,0\n"
                             "0,1,TPC,bad,-1,4x,0,0,1,0,0,0\n"
                             "0,2,TPC,bad,-1,4294967296,0,0,1,0,0,0\n");
    hbmsched::ModelTrace parsed{};
    if (!chaintrace::load_chain_csv(input, parsed, &bad) || bad != 2 || parsed.ops.size() != 1) return 5;
    return 0;
}
