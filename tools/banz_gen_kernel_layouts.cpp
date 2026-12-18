// Regenerates engine/src/kernel_arg_layouts.inc from the kernel sources (kernels/src, tpc_kernels) and the
// CMake banz_decode_variant lines, so every kernel with a source gets an argument layout.
// Use: banz_gen_kernel_layouts <tree root> [out.inc]   (no out: print to stdout)
// Exit: 0 written, 1 a source failed to parse (listed, nothing written), 2 usage.
#include "banz/kernel_binders.hpp"

#include <cstdio>
#include <fstream>
#include <string>
#include <vector>

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "use: banz_gen_kernel_layouts <tree root> [out.inc]\n");
        return 2;
    }
    std::vector<banz::binders::KernelArgLayout> layouts;
    std::vector<std::string> problems;
    const bool ok = banz::binders::scan_kernel_tree(argv[1], layouts, &problems);
    for (const auto& p : problems) std::fprintf(stderr, "problem: %s\n", p.c_str());
    if (!ok || !problems.empty()) return 1;
    const std::string text = banz::binders::render_layout_table(layouts);
    if (argc < 3) {
        std::fputs(text.c_str(), stdout);
        return 0;
    }
    std::ofstream out(argv[2], std::ios::binary | std::ios::trunc);
    out << text;
    if (!out) {
        std::fprintf(stderr, "cannot write %s\n", argv[2]);
        return 1;
    }
    std::fprintf(stderr, "wrote %zu kernel layouts to %s\n", layouts.size(), argv[2]);
    return 0;
}
