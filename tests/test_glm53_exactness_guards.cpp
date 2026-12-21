// SPDX-License-Identifier: Apache-2.0
#include "banz_glm53_p3_helpers.hpp"

int main() {
    using banz_glm53_p3::diagnostic_exact;
    if (!diagnostic_exact(64,64,0,-1,-1,-1,63,0,true)) return 3;
    if (diagnostic_exact(64,64,0,1,2,-1,63,50,true) ||
        diagnostic_exact(64,64,0,-1,2,-1,63,8,true) ||
        diagnostic_exact(64,64,0,8,8,-1,63,4,true) ||
        diagnostic_exact(64,64,0,-1,-1,-1,63,1,true) ||
        diagnostic_exact(64,64,0,-1,17,-1,63,0,true) ||
        diagnostic_exact(64,64,0,-1,-1,-1,62,0,true) ||
        diagnostic_exact(64,64,0,-1,-1,-1,63,0,false) ||
        diagnostic_exact(64,63,0,-1,-1,-1,63,0,true) ||
        diagnostic_exact(1,1,0,-1,-1,-1,0,0,true)) return 4;
    uint32_t passed = 0u;
    if (!banz_glm53_p3::run_w24_opus_glm_cpu_selftests(passed)) return 1;
    if (passed != 9u) return 2;
    std::printf("GLM_R2_EXACTNESS_GUARDS_PASS checks=%u\n", passed);
    return 0;
}
