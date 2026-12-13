// SPDX-License-Identifier: Apache-2.0
// Banz F1 Engine: Offline `per_nblk128` (c2, splitk=0) `.bnzw` Pack Repacker CLI.
//
// Streams GLM-5.3 (TP4/TP2/TP1 fused gate_up + down) and Qwen4 (TP1/TP2/TP4 n_fastest
// gate_up + down) `.bnzw` shards into C2 pre-packed `.bnzw` v2 files with valid per-tensor
// and TOC IEEE CRC-32 checksums, low RAM footprint (~200 MiB even for 76 GiB shards),
// atomic temp-file publish, and optional bit-exact round-trip verification.
//
// NEVER mutates input files or directories in place!
//
// Usage:
//   banz_repack_c2_bnzw --input <file_or_dir> --output <file_or_dir>
//                       [--model auto|glm53|qwen4] [--threads N] [--batch E]
//                       [--dry-run] [--verify] [--no-siblings] [--quiet]

#include "banz_c2_pack_format.hpp"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <string>
#include <thread>
#include <vector>

namespace {

namespace fs = std::filesystem;

void print_usage(const char* prog) {
    std::fprintf(
        stderr,
        "Usage: %s --input <bnzw_file_or_pack_dir> --output <out_file_or_dir> [options]\n"
        "       %s <bnzw_file_or_pack_dir> <out_file_or_dir> [options]\n"
        "\n"
        "Options:\n"
        "  --input <path>        Input .bnzw file or pack directory (read-only, never mutated)\n"
        "  --output <path>       Output .bnzw file or pack directory (atomic temp+rename)\n"
        "  --model <kind>        Model layout: auto (default) | glm53 | qwen4\n"
        "  --threads <N>         Worker threads for LUT repack & CRC32 (default: min(16, hw))\n"
        "  --batch <E>           Experts per streaming batch (default: 16)\n"
        "  --dry-run             Inspect & plan without writing any output files\n"
        "  --verify              Full CPU CRC32 + 0-bit-diff round-trip verification before rename\n"
        "  --no-siblings         In directory mode, do not copy/symlink sibling non-.bnzw files\n"
        "  --quiet               Suppress per-shard progress output\n"
        "  -h, --help            Show this help message\n",
        prog, prog);
}

bool parse_model_kind(const std::string& s, banz_c2_pack::C2ModelKind& out) {
    if (s == "auto")  { out = banz_c2_pack::C2ModelKind::Auto;  return true; }
    if (s == "glm53") { out = banz_c2_pack::C2ModelKind::Glm53; return true; }
    if (s == "qwen4") { out = banz_c2_pack::C2ModelKind::Qwen4; return true; }
    return false;
}

bool parse_u32_arg(const char* s, uint32_t& out) {
    if (!s || !*s) return false;
    char* end = nullptr;
    const unsigned long long v = std::strtoull(s, &end, 10);
    if (!end || *end != '\0' || v == 0ull || v > 1024ull) return false;
    out = static_cast<uint32_t>(v);
    return true;
}

bool sync_sibling_file(const fs::path& src, const fs::path& dst, bool quiet, std::string& err) {
    std::error_code ec;
    const std::string fname = src.filename().string();
    // Large read-only host tables (e.g. 19 GiB engram_host_table.bin) are symlinked to save NVMe space.
    const bool prefer_symlink =
        (fname == "engram_host_table.bin") || fs::is_symlink(src, ec);
    if (fs::exists(dst, ec) || fs::is_symlink(dst, ec)) {
        fs::remove(dst, ec);
    }
    if (prefer_symlink) {
        const fs::path target = fs::canonical(src, ec);
        const fs::path link_tgt = ec ? fs::absolute(src) : target;
        ec.clear();
        fs::create_symlink(link_tgt, dst, ec);
        if (!ec) {
            if (!quiet) {
                std::printf("  [SIBLING] symlink %s -> %s\n", dst.string().c_str(), link_tgt.string().c_str());
            }
            return true;
        }
        // Fallback to copy if symlink is unsupported by filesystem.
    }
    fs::copy_file(src, dst, fs::copy_options::overwrite_existing, ec);
    if (ec) {
        err = "failed to copy sibling file " + src.string() + " -> " + dst.string() + ": " + ec.message();
        return false;
    }
    if (!quiet) {
        std::printf("  [SIBLING] copied %s\n", fname.c_str());
    }
    return true;
}

} // namespace

int main(int argc, char** argv) {
    std::string input_path;
    std::string output_path;
    banz_c2_pack::C2ModelKind model = banz_c2_pack::C2ModelKind::Auto;
    const uint32_t hw = std::thread::hardware_concurrency();
    uint32_t threads  = std::clamp<uint32_t>(hw == 0u ? 8u : hw, 1u, 16u);
    uint32_t batch_e  = 16u;
    bool dry_run      = false;
    bool verify       = false;
    bool copy_sibs    = true;
    bool quiet        = false;

    std::vector<std::string> pos;
    for (int i = 1; i < argc; ++i) {
        const std::string arg(argv[i]);
        if (arg == "-h" || arg == "--help") {
            print_usage(argv[0]);
            return 0;
        } else if (arg == "--input" && i + 1 < argc) {
            input_path = argv[++i];
        } else if (arg == "--output" && i + 1 < argc) {
            output_path = argv[++i];
        } else if (arg == "--model" && i + 1 < argc) {
            if (!parse_model_kind(argv[++i], model)) {
                std::fprintf(stderr, "[ERROR] Invalid --model (expected auto|glm53|qwen4)\n");
                return 2;
            }
        } else if (arg == "--threads" && i + 1 < argc) {
            if (!parse_u32_arg(argv[++i], threads)) {
                std::fprintf(stderr, "[ERROR] Invalid --threads value\n");
                return 2;
            }
        } else if (arg == "--batch" && i + 1 < argc) {
            if (!parse_u32_arg(argv[++i], batch_e)) {
                std::fprintf(stderr, "[ERROR] Invalid --batch value\n");
                return 2;
            }
        } else if (arg == "--dry-run") {
            dry_run = true;
        } else if (arg == "--verify") {
            verify = true;
        } else if (arg == "--no-siblings") {
            copy_sibs = false;
        } else if (arg == "--quiet") {
            quiet = true;
        } else if (!arg.empty() && arg[0] == '-') {
            std::fprintf(stderr, "[ERROR] Unknown option: %s\n", arg.c_str());
            print_usage(argv[0]);
            return 2;
        } else {
            pos.push_back(arg);
        }
    }

    if (input_path.empty() && !pos.empty()) input_path = pos[0];
    if (output_path.empty() && pos.size() >= 2u) output_path = pos[1];

    if (input_path.empty() || (!dry_run && output_path.empty())) {
        std::fprintf(stderr, "[ERROR] Missing required --input and/or --output\n");
        print_usage(argv[0]);
        return 2;
    }

    std::error_code ec;
    const fs::path in_fs(input_path);
    if (!fs::exists(in_fs, ec)) {
        std::fprintf(stderr, "[ERROR] Input path does not exist: %s\n", input_path.c_str());
        return 1;
    }

    struct ShardJob {
        fs::path src;
        fs::path dst;
    };
    std::vector<ShardJob> jobs;
    std::vector<fs::path> siblings;

    const bool is_dir = fs::is_directory(in_fs, ec);
    if (is_dir) {
        const fs::path out_fs = output_path.empty() ? fs::path("<dry-run>") : fs::path(output_path);
        if (!dry_run) {
            std::error_code ec1, ec2;
            const auto ic = fs::weakly_canonical(in_fs, ec1);
            const auto oc = fs::weakly_canonical(out_fs, ec2);
            if (!ec1 && !ec2 && ic == oc) {
                std::fprintf(stderr, "[ERROR] Refusing to write output into input directory: %s\n",
                             input_path.c_str());
                return 1;
            }
        }
        std::error_code it_ec;
        fs::directory_iterator dit(in_fs, it_ec);
        if (it_ec) {
            std::fprintf(stderr, "[ERROR] Failed to open input directory %s: %s\n",
                         input_path.c_str(), it_ec.message().c_str());
            return 1;
        }
        for (fs::directory_iterator end; !it_ec && dit != end; dit.increment(it_ec)) {
            const auto& ent = *dit;
            const fs::path p = ent.path();
            const std::string ext = p.extension().string();
            if (ext == ".bnzw") {
                jobs.push_back({p, out_fs / p.filename()});
            } else if (copy_sibs) {
                std::error_code st_ec;
                const bool is_reg = ent.is_regular_file(st_ec);
                const bool is_sym = !st_ec && ent.is_symlink(st_ec);
                if (st_ec) {
                    std::fprintf(stderr, "[ERROR] Failed to stat directory entry %s: %s\n",
                                 p.string().c_str(), st_ec.message().c_str());
                    return 1;
                }
                if (is_reg || is_sym) siblings.push_back(p);
            }
        }
        if (it_ec) {
            std::fprintf(stderr, "[ERROR] Directory scan failed in %s: %s\n",
                         input_path.c_str(), it_ec.message().c_str());
            return 1;
        }
        std::sort(jobs.begin(), jobs.end(), [](const ShardJob& a, const ShardJob& b) {
            return a.src.filename().string() < b.src.filename().string();
        });
        std::sort(siblings.begin(), siblings.end());
        if (jobs.empty()) {
            std::fprintf(stderr, "[ERROR] No .bnzw shards found in %s\n", input_path.c_str());
            return 1;
        }
        if (!dry_run) {
            fs::create_directories(out_fs, ec);
            if (ec) {
                std::fprintf(stderr, "[ERROR] Failed to create output directory %s: %s\n",
                             out_fs.string().c_str(), ec.message().c_str());
                return 1;
            }
        }
    } else {
        jobs.push_back({in_fs, output_path.empty() ? fs::path("<dry-run>") : fs::path(output_path)});
    }

    const auto t_total0 = std::chrono::steady_clock::now();
    uint64_t total_in_bytes  = 0ull;
    uint64_t total_out_bytes = 0ull;

    for (size_t i = 0u; i < jobs.size(); ++i) {
        const auto& job = jobs[i];
        const auto t0 = std::chrono::steady_clock::now();
        banz_c2_pack::RepackOptions opt{};
        opt.input_path   = job.src.string();
        opt.output_path  = dry_run ? "" : job.dst.string();
        opt.model        = model;
        opt.threads      = threads;
        opt.expert_batch = batch_e;
        opt.dry_run      = dry_run;
        opt.verify       = verify;
        opt.verbose      = !quiet;

        banz_c2_pack::RepackReport rep{};
        std::string err;
        if (!banz_c2_pack::repack_bnzw_file_to_c2(opt, rep, &err)) {
            std::fprintf(stderr, "[FAIL] Shard %zu/%zu (%s): %s\n",
                         i + 1u, jobs.size(), job.src.string().c_str(), err.c_str());
            return 1;
        }
        const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        total_in_bytes  += rep.in_file_bytes;
        total_out_bytes += rep.out_file_bytes;

        if (!quiet) {
            std::printf(
                "[%s] (%zu/%zu) %s -> %s | model=%s fused_gu=%d | %uL x %uE (H=%u, I=%u) | "
                "tensors=%llu->%llu (repack=%llu, verbatim=%llu, +c2=%llu) | "
                "%.2f GiB -> %.2f GiB | toc_crc=0x%08x | verify=%s | %.2f s\n",
                dry_run ? "DRY-RUN" : "OK",
                i + 1u, jobs.size(),
                job.src.filename().string().c_str(),
                dry_run ? "<none>" : job.dst.string().c_str(),
                banz_c2_pack::model_kind_name(rep.resolved_model),
                int(rep.fused_gate_up),
                rep.moe_layers, rep.num_experts, rep.hidden, rep.moe_inter,
                static_cast<unsigned long long>(rep.in_tensors),
                static_cast<unsigned long long>(rep.out_tensors),
                static_cast<unsigned long long>(rep.repacked_tensors),
                static_cast<unsigned long long>(rep.verbatim_tensors),
                static_cast<unsigned long long>(rep.added_c2_tensors),
                double(rep.in_file_bytes) / (1024.0 * 1024.0 * 1024.0),
                double(rep.out_file_bytes) / (1024.0 * 1024.0 * 1024.0),
                rep.out_toc_crc32,
                rep.verified_bit_exact ? "PASS(crc+0bit)" : (dry_run ? "dry-run" : "off"),
                sec);
            std::fflush(stdout);
        }
    }

    if (is_dir && copy_sibs && !dry_run) {
        const fs::path out_fs(output_path);
        for (const auto& sib : siblings) {
            std::string serr;
            if (!sync_sibling_file(sib, out_fs / sib.filename(), quiet, serr)) {
                std::fprintf(stderr, "[FAIL] %s\n", serr.c_str());
                return 1;
            }
        }
    }

    const double tot_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_total0).count();
    if (!quiet) {
        std::printf("[DONE] %zu shard(s) %s | total %.2f GiB -> %.2f GiB in %.2f s (threads=%u, batch=%u)\n",
                    jobs.size(),
                    dry_run ? "inspected (dry-run)" : "offline-packed to c2 per_nblk128",
                    double(total_in_bytes) / (1024.0 * 1024.0 * 1024.0),
                    double(total_out_bytes) / (1024.0 * 1024.0 * 1024.0),
                    tot_sec, threads, batch_e);
    }
    return 0;
}
