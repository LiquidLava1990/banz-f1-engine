// SPDX-License-Identifier: Apache-2.0
// Banz F1 Engine: Offline TP{W} -> DP{W}-Attention + EP{W}-MoE `.bnzw` v2 Pack Repacker CLI.
//
// Converts a TP4 GLM-5.3 pack (`glm53_flash_tp4_c2` or `glm53_flash_tp4_allfp8_c2`) into
// a DP4-Attention + EP4-MoE pack (`72` full `I=2048` experts/rank + replicated global non-MoE
// weights, CRC32-verified, 0 `exp==15` IEEE FP8_143 NaN bytes).
//
// Usage:
//   banz_repack_ep4_bnzw --input <tp_pack_dir> --output <ep_pack_dir>
//                        [--world 4] [--dry-run] [--verify] [--skip-src-crc] [--quiet]

#include "banz_ep4_pack_format.hpp"

#include <cstdio>
#include <cstdlib>
#include <string>

namespace {

void print_usage(const char* prog) {
    std::fprintf(
        stderr,
        "Usage: %s --input <tp_pack_dir> --output <ep_pack_dir> [options]\n"
        "\n"
        "Options:\n"
        "  --input <dir>    Input TP-sharded pack directory containing rank0..rank{W-1}.bnzw\n"
        "  --output <dir>   Output DP-Attn + EP-MoE pack directory (never mutates input)\n"
        "  --world <W>      World size: 2, 4 (default), or 8\n"
        "  --dry-run        Inspect layout and print exact per-rank HBM footprint without writing\n"
        "  --verify         Run full CPU CRC32 verification on every output shard before publish\n"
        "  --skip-src-crc   Skip source shard CRC32 check (faster on trusted local packs)\n"
        "  --quiet          Suppress progress output\n",
        prog);
}

} // namespace

int main(int argc, char** argv) {
    banz_ep4_pack::EpRepackOptions opt{};
    for (int i = 1; i < argc; ++i) {
        const std::string a(argv[i]);
        if (a == "-h" || a == "--help") {
            print_usage(argv[0]);
            return 0;
        } else if (a == "--input" && i + 1 < argc) {
            opt.input_dir = argv[++i];
        } else if (a == "--output" && i + 1 < argc) {
            opt.output_dir = argv[++i];
        } else if (a == "--world" && i + 1 < argc) {
            opt.world_size = static_cast<uint32_t>(std::strtoul(argv[++i], nullptr, 10));
        } else if (a == "--dry-run") {
            opt.dry_run = true;
        } else if (a == "--verify") {
            opt.verify = true;
        } else if (a == "--skip-src-crc") {
            opt.verify_src = false;
        } else if (a == "--quiet") {
            opt.quiet = true;
        } else {
            std::fprintf(stderr, "[ERROR] Unknown argument: %s\n", a.c_str());
            print_usage(argv[0]);
            return 2;
        }
    }
    if (opt.input_dir.empty() || opt.output_dir.empty()) {
        print_usage(argv[0]);
        return 2;
    }

    banz_ep4_pack::EpRepackReport rep{};
    std::string err;
    if (!banz_ep4_pack::repack_tp_dir_to_dp_ep(opt, rep, &err)) {
        std::fprintf(stderr, "[ERROR] EP repack failed: %s\n", err.c_str());
        return 1;
    }
    if (!opt.quiet) {
        std::printf("[EP-REPACK] %s W=%u layers=%u E=%u (%u/rank) H=%u I=%u->%u fused_gu=%d\n",
                    opt.dry_run ? "DRY-RUN" : "DONE",
                    rep.world_size, rep.num_moe_layers, rep.global_experts,
                    rep.experts_per_rank, rep.hidden, rep.tp_inter, rep.full_inter,
                    rep.fused_gate_up ? 1 : 0);
        for (const auto& rr : rep.ranks) {
            std::printf("  rank%u: experts=%u tensors=%llu non_moe=%.3f GiB moe=%.3f GiB total=%.3f GiB%s\n",
                        rr.rank, rr.experts_owned, static_cast<unsigned long long>(rr.out_tensors),
                        double(rr.non_moe_bytes) / double(1ull << 30),
                        double(rr.moe_expert_bytes) / double(1ull << 30),
                        double(rr.out_data_bytes) / double(1ull << 30),
                        rr.verified_ok ? " [CRC32 VERIFIED]" : "");
        }
    }
    return 0;
}
