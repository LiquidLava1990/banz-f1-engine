// SPDX-License-Identifier: Apache-2.0
// Run once with BANZ_TRACE_WARM_ONLY=1 and once with the flag unset.
#include "banz/decode_trace.hpp"
#include <cassert>
#include <string_view>

static void capture() {
    BANZ_TRACE_STEP(1, 1, 0, banz_trace::WarmWindow::enabled());
}

int main(int argc, char** argv) {
#ifdef BANZ_DECODE_TRACE
    assert(argc == 2);
    const bool warm_only = std::string_view(argv[1]) == "warm";
    using namespace banz_trace;
    assert(state.dir && *state.dir);
    // Simulate the startup prompt and a cold pass with the same batch.
    for (int i = 0; i < 31 + 64; ++i) capture();
    assert(state.calls[1][1] == (warm_only ? 0u : 95u));
    {
        WarmWindow measured;
        { WarmWindow nested; assert(WarmWindow::enabled()); }
        assert(WarmWindow::enabled());
        for (int i = 0; i < 8; ++i) capture();
    }
    capture();
    assert(state.calls[1][1] == (warm_only ? 8u : 104u));
    assert(!state.active && !WarmWindow::active);
#else
    (void)argc;
    (void)argv;
    capture();
#endif
}
