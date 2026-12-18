// Engine compile report: the body of `banz_unified_runner --engine-compile-json`. Loads one model spec, runs the
// engine compile front (ModelGraphSpec::load_file, LayerGraph::compile with CPU dry-run options) and returns one
// JSON document with the compile verdict, errors, spec keys the engine does not read, kernels, MME shapes, the HBM
// and SRAM budgets and the op mix. CPU only; never touches a card.
#pragma once

#include <cstdint>
#include <string>

namespace banz {

struct CompileReportRequest {
    std::string spec_path;
    uint32_t    tp          = 0u;    // 0: the spec's default TP
    uint32_t    rank        = 0u;
    uint32_t    batch_rows  = 32u;
    uint32_t    context_len = 4096u;
    bool        strict_spec = false; // true: a spec key the engine does not read fails the compile
};

struct CompileReportResult {
    int         exit_code = 2; // 0 compile passed, 1 compile gate failed, 2 spec unreadable
    std::string json;
};

CompileReportResult build_compile_report(const CompileReportRequest& req);

} // namespace banz
