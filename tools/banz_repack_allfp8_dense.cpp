// SPDX-License-Identifier: Apache-2.0
// Banz F1 Engine: Offline All-FP8 Dense Projection + Fused-Projection `.bnzw` Repacker CLI.
//
// Takes an existing `.bnzw` v2 pack (including C2-prepacked `qwen4_tp1_g2fp8_nfast_c2` and
// `glm53_flash_tp4_c2`!) and produces a new sibling pack with:
//   - `kBnzwFlagDensePerNblk128Fp8 = 1u << 5` (preserving `kBnzwFlagC2PerNblk128`,
//     `kBnzwFlagC2FusedGateUp`, `kBnzwFlagHasEngram`, and `kBnzwFlagHasDiffusion`).
//   - All eligible BF16 dense projections quantized to Gaudi 2 IEEE FP8_143 (`per_nblk128`
//     or `per_channel`, `splitk=0` compatible) with separate 1D F32 `.dense_fp8_scale` tensors
//     appended strictly AFTER all weight tensors (ZERO scale interleaving!).
//   - Optional `--fuse-proj` (`kBnzwFlagDenseFusedProj = 1u << 6`) contiguously grouping
//     multi-projection GEMMs (`q+k+v`, `ple key+val`, KDA `q+k+v` / `fa+ga` / `fb+gb`) + fused scales.
//   - Strict source CRC32 verification, NaN/Inf rejection, zero exp==15 guarantee, per-tensor FP64
//     cosine gate (`>= --min-cosine`, default 0.999), atomic temp+fsync+rename, and `--verify`.
//
// NEVER mutates input files or directories in place!
//
// Usage:
//   banz_repack_allfp8_dense --input <file_or_dir> --output <file_or_dir>
//                            [--model auto|glm53|qwen4]
//                            [--granularity per_nblk128|per_channel]
//                            [--threads N] [--min-cosine 0.999]
//                            [--fuse-proj] [--quant-lm-head] [--quant-kda-gates]
//                            [--dry-run] [--verify] [--no-siblings] [--quiet]

#include "banz_dense_fp8_format.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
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
        "  --granularity <mode>  Scale granularity: per_nblk128 (default) | per_channel\n"
        "  --threads <N>         Worker threads for FP8 quant & CRC32 (default: min(16, hw))\n"
        "  --min-cosine <val>    Fail-closed per-tensor FP64 cosine floor (default: 0.999)\n"
        "  --fuse-proj           Reorder multi-proj groups contiguously + emit fused scales\n"
        "  --quant-lm-head       Also quantize lm_head.weight BF16 -> FP8_143 (default: keep BF16)\n"
        "  --quant-kda-gates     GLM-5.3 only: also quantize KDA f_a_proj/g_a_proj (default: keep BF16)\n"
        "  --dry-run             Inspect & plan without writing any output files\n"
        "  --verify              Full CPU CRC32 + cosine + 0-bit-diff round-trip verification\n"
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

bool parse_granularity(const std::string& s, banz_dense_fp8::DenseScaleGranularity& out) {
    if (s == "per_nblk128" || s == "nblk128") {
        out = banz_dense_fp8::DenseScaleGranularity::PerNblk128;
        return true;
    }
    if (s == "per_channel" || s == "channel") {
        out = banz_dense_fp8::DenseScaleGranularity::PerChannel;
        return true;
    }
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

bool parse_double_arg(const char* s, double& out) {
    if (!s || !*s) return false;
    char* end = nullptr;
    const double v = std::strtod(s, &end);
    if (!end || *end != '\0' || !std::isfinite(v) || v < 0.0 || v > 1.0) return false;
    out = v;
    return true;
}

bool sync_sibling_file(const fs::path& src, const fs::path& dst, bool quiet, std::string& err) {
    std::error_code ec;
    const std::string fname = src.filename().string();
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
    banz_dense_fp8::DenseScaleGranularity gran = banz_dense_fp8::DenseScaleGranularity::PerNblk128;
    const uint32_t hw = std::thread::hardware_concurrency();
    uint32_t threads  = std::clamp<uint32_t>(hw == 0u ? 8u : hw, 1u, 16u);
    double min_cosine = banz_dense_fp8::kDefaultMinCosine;
    bool fuse_proj       = false;
    bool quant_lm_head   = false;
    bool quant_kda_gates = false;
    bool dry_run         = false;
    bool verify          = false;
    bool copy_sibs       = true;
    bool quiet           = false;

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
        } else if (arg == "--granularity" && i + 1 < argc) {
            if (!parse_granularity(argv[++i], gran)) {
                std::fprintf(stderr, "[ERROR] Invalid --granularity (expected per_nblk128|per_channel)\n");
                return 2;
            }
        } else if (arg == "--threads" && i + 1 < argc) {
            if (!parse_u32_arg(argv[++i], threads)) {
                std::fprintf(stderr, "[ERROR] Invalid --threads value\n");
                return 2;
            }
        } else if (arg == "--min-cosine" && i + 1 < argc) {
            if (!parse_double_arg(argv[++i], min_cosine)) {
                std::fprintf(stderr, "[ERROR] Invalid --min-cosine (expected [0.0, 1.0])\n");
                return 2;
            }
        } else if (arg == "--fuse-proj") {
            fuse_proj = true;
        } else if (arg == "--quant-lm-head") {
            quant_lm_head = true;
        } else if (arg == "--quant-kda-gates") {
            quant_kda_gates = true;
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
            if (p.extension().string() == ".bnzw") {
                jobs.push_back({p, out_fs / p.filename()});
            } else if (copy_sibs) {
                std::error_code st_ec;
                const bool is_reg = ent.is_regular_file(st_ec);
                const bool is_sym = !st_ec && ent.is_symlink(st_ec);
                if (st_ec) {
                    std::fprintf(stderr, "[ERROR] Failed to stat entry %s: %s\n",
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
    uint64_t total_in_bytes    = 0ull;
    uint64_t total_out_bytes   = 0ull;
    uint64_t total_bf16_before = 0ull;
    uint64_t total_fp8_after   = 0ull;
    uint64_t total_saved       = 0ull;

    for (size_t i = 0u; i < jobs.size(); ++i) {
        const auto& job = jobs[i];
        const auto t0 = std::chrono::steady_clock::now();

        banz_dense_fp8::DenseRepackOptions opt{};
        opt.input_path      = job.src.string();
        opt.output_path     = dry_run ? "" : job.dst.string();
        opt.model           = model;
        opt.granularity     = gran;
        opt.threads         = threads;
        opt.min_cosine      = min_cosine;
        opt.fuse_proj       = fuse_proj;
        opt.quant_lm_head   = quant_lm_head;
        opt.quant_kda_gates = quant_kda_gates;
        opt.dry_run         = dry_run;
        opt.verify          = verify;
        opt.verbose         = !quiet;

        banz_dense_fp8::DenseRepackReport rep{};
        std::string err;
        if (!banz_dense_fp8::repack_bnzw_file_to_dense_fp8(opt, rep, &err)) {
            std::fprintf(stderr, "[FAIL] Shard %zu/%zu (%s): %s\n",
                         i + 1u, jobs.size(), job.src.string().c_str(), err.c_str());
            return 1;
        }
        const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        total_in_bytes    += rep.in_file_bytes;
        total_out_bytes   += rep.out_file_bytes;
        total_bf16_before += rep.bf16_bytes_before;
        total_fp8_after   += rep.fp8_bytes_after;
        total_saved       += rep.net_bytes_saved;

        if (!quiet) {
            std::printf(
                "[%s] (%zu/%zu) %s -> %s | model=%s gran=%s c2=%d(fused=%d) fuse_proj=%d | "
                "tensors=%llu->%llu (quant=%llu, verbatim=%llu, +sc=%llu, +fused_sc=%llu) | "
                "dense %.3f GB -> %.3f GB (saved %.3f GB / %.3f GiB) | "
                "file %.2f GiB -> %.2f GiB | min_cos=%.6f | toc_crc=0x%08x | verify=%s | %.2f s\n",
                dry_run ? "DRY-RUN" : "OK",
                i + 1u, jobs.size(),
                job.src.filename().string().c_str(),
                dry_run ? "<none>" : job.dst.string().c_str(),
                banz_c2_pack::model_kind_name(rep.resolved_model),
                banz_dense_fp8::granularity_name(rep.granularity),
                int(rep.preserved_c2), int(rep.preserved_c2_fused), int(rep.fused_proj),
                static_cast<unsigned long long>(rep.in_tensors),
                static_cast<unsigned long long>(rep.out_tensors),
                static_cast<unsigned long long>(rep.quantized_tensors),
                static_cast<unsigned long long>(rep.verbatim_tensors),
                static_cast<unsigned long long>(rep.added_scale_tensors),
                static_cast<unsigned long long>(rep.added_fused_scales),
                double(rep.bf16_bytes_before) / 1e9,
                double(rep.fp8_bytes_after) / 1e9,
                double(rep.net_bytes_saved) / 1e9,
                double(rep.net_bytes_saved) / (1024.0 * 1024.0 * 1024.0),
                double(rep.in_file_bytes) / (1024.0 * 1024.0 * 1024.0),
                double(rep.out_file_bytes) / (1024.0 * 1024.0 * 1024.0),
                rep.min_tensor_cosine,
                rep.out_toc_crc32,
                rep.verified_cosine ? "PASS(crc+cos+0bit)" : (dry_run ? "dry-run" : "off"),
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
        std::printf(
            "[DONE] %zu shard(s) %s | dense %.3f GB -> %.3f GB (saved %.3f GB / %.3f GiB) | "
            "total file %.2f GiB -> %.2f GiB in %.2f s (threads=%u)\n",
            jobs.size(),
            dry_run ? "inspected (dry-run)" : "packed to All-FP8 dense",
            double(total_bf16_before) / 1e9,
            double(total_fp8_after) / 1e9,
            double(total_saved) / 1e9,
            double(total_saved) / (1024.0 * 1024.0 * 1024.0),
            double(total_in_bytes) / (1024.0 * 1024.0 * 1024.0),
            double(total_out_bytes) / (1024.0 * 1024.0 * 1024.0),
            tot_sec, threads);
    }
    return 0;
}
