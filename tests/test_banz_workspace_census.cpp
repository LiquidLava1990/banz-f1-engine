// G03 workspace census (V111_GPU_GAP_SWEEP.md): first-use arenas are reserved at load, and one census line names each
// arena's bytes, so growth after boot (what took free HBM under the server's floor in window 11) is visible.
#include "banz/workspace_census.hpp"

#include <cstdio>
#include <string>

namespace wc = banz::workspace;

static int g_failures = 0;

static void check(bool ok, const char* what) {
    if (!ok) {
        ++g_failures;
        std::printf("FAIL: %s\n", what);
    }
}

static void test_totals_and_growth() {
    wc::Census boot;
    boot.add("dsa_ul", 70254592u);
    boot.add("dsa_mask", 13107200u);
    boot.add("topk64", 0u);
    check(boot.total() == 70254592u + 13107200u, "the census total is the sum of the arenas");
    check(boot.bytes("dsa_mask") == 13107200u && boot.bytes("missing") == 0u, "arena bytes by name");
    wc::Census now = boot;
    now.add("dsa_mask", 13107200u);
    check(now.bytes("dsa_mask") == 13107200u && now.size() == 3u, "adding a known arena again replaces its bytes");
    now.add("topk64", 262144u);
    now.add("dsa_ul", 70254592u);
    check(now.grown_since(boot) == 262144u, "growth since boot counts only arenas that grew");
    now.add("dsa_ul", 0u);
    check(now.grown_since(boot) == 262144u, "an arena freed since boot is not negative growth");
}

static void test_line() {
    wc::Census c;
    c.add("dsa_ul", 3u << 20);
    c.add("sp", 0u);
    check(c.line("boot") == "[HBM-CENSUS] at=boot total_mib=3.0 dsa_ul=3.0 sp=0.0",
          "one census line: where, total and every arena in MiB, in registration order");
}

int main() {
    test_totals_and_growth();
    test_line();
    if (g_failures != 0) {
        std::printf("FAIL test_banz_workspace_census (%d failures)\n", g_failures);
        return 1;
    }
    std::printf("PASS test_banz_workspace_census\n");
    return 0;
}
