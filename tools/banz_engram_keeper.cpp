// Standalone Persistent Engram RAM Residency Keeper Daemon.
//
// Maps read-only Engram host table shard(s), applies 2 MiB coarse-grained mlock()
// while enforcing a strict host MemAvailable reserve-GiB budget, runs an optional
// low-priority mincore() rewarm watchdog, and stays resident until SIGTERM/SIGINT.
//
// Usage:
//   banz_engram_keeper --engram-dir <dir> [--reserve-gib 32] [--watchdog-secs 30] [--pid-file <path>]

#include "banz_engram_residency.hpp"

#include <atomic>
#include <chrono>
#include <csignal>
#if defined(__linux__)
#include <signal.h>
#endif
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>
#include <string_view>
#include <system_error>
#include <thread>
#include <vector>

namespace {

volatile std::sig_atomic_t g_stop_signal = 0;

void handle_signal(int sig) noexcept {
    g_stop_signal = sig;
}

void install_signal_handlers() noexcept {
#if defined(__linux__)
    struct sigaction sa{};
    sa.sa_handler = handle_signal;
    sigemptyset(&sa.sa_mask);
    sa.sa_flags = 0;
    (void)::sigaction(SIGTERM, &sa, nullptr);
    (void)::sigaction(SIGINT, &sa, nullptr);
#else
    (void)std::signal(SIGTERM, handle_signal);
    (void)std::signal(SIGINT, handle_signal);
#endif
}

struct CliArgs {
    std::string              engram_dir;
    std::vector<std::string> explicit_files;
    uint64_t                 reserve_gib      = banz::engram::kDefaultReserveGiB;
    bool                     reserve_explicit = false;
    uint32_t                 watchdog_secs    = banz::engram::kDefaultWatchdogSecs;
    std::string              pid_file;
    bool                     once             = false;
    bool                     help             = false;
};

void print_usage(const char* argv0) {
    std::fprintf(stderr,
                 "Usage: %s --engram-dir <dir> [options]\n"
                 "Options:\n"
                 "  --engram-dir <dir>     Directory containing Engram shard file(s) (required unless --file)\n"
                 "  --file <path>          Explicit Engram shard file (repeatable)\n"
                 "  --reserve-gib <N>      Minimum host MemAvailable reserve in GiB (default: %llu or %s)\n"
                 "  --watchdog-secs <N>    mincore() audit/rewarm period in seconds, 0=off (default: %u)\n"
                 "  --pid-file <path>      Optional PID file written on ready and removed on exit\n"
                 "  --once                 Lock/audit once, print readiness line, and exit immediately\n"
                 "  -h, --help             Show this help message\n",
                 argv0, static_cast<unsigned long long>(banz::engram::kDefaultReserveGiB),
                 banz::engram::kEnvReserveGiB, banz::engram::kDefaultWatchdogSecs);
}

bool parse_args(int argc, char** argv, CliArgs& out, std::string& err) {
    for (int i = 1; i < argc; ++i) {
        const std::string_view arg(argv[i]);
        auto                   need_val = [&](std::string_view& val) -> bool {
            if (i + 1 >= argc) {
                err = "missing value for " + std::string(arg);
                return false;
            }
            val = argv[++i];
            return true;
        };

        if (arg == "-h" || arg == "--help") {
            out.help = true;
            return true;
        } else if (arg == "--engram-dir") {
            std::string_view v;
            if (!need_val(v)) return false;
            out.engram_dir = std::string(v);
        } else if (arg == "--file") {
            std::string_view v;
            if (!need_val(v)) return false;
            out.explicit_files.emplace_back(v);
        } else if (arg == "--reserve-gib") {
            std::string_view v;
            if (!need_val(v)) return false;
            if (!banz::engram::parse_reserve_gib(v, out.reserve_gib)) {
                err = "invalid --reserve-gib value: " + std::string(v);
                return false;
            }
            out.reserve_explicit = true;
        } else if (arg == "--watchdog-secs") {
            std::string_view v;
            if (!need_val(v)) return false;
            uint64_t parsed = 0ull;
            if (!banz::engram::parse_reserve_gib(v, parsed) || parsed > 86400ull) {
                err = "invalid --watchdog-secs value: " + std::string(v);
                return false;
            }
            out.watchdog_secs = static_cast<uint32_t>(parsed);
        } else if (arg == "--pid-file") {
            std::string_view v;
            if (!need_val(v)) return false;
            out.pid_file = std::string(v);
        } else if (arg == "--once") {
            out.once = true;
        } else {
            err = "unknown argument: " + std::string(arg);
            return false;
        }
    }

    if (!out.help && out.engram_dir.empty() && out.explicit_files.empty()) {
        err = "missing required --engram-dir <dir> (or --file <path>)";
        return false;
    }
    return true;
}

class PidFileGuard {
public:
    PidFileGuard() = default;
    ~PidFileGuard() { cleanup(); }

    PidFileGuard(const PidFileGuard&)            = delete;
    PidFileGuard& operator=(const PidFileGuard&) = delete;

    bool write(const std::string& path, std::string& err) {
        if (path.empty()) return true;
        std::ofstream out(path, std::ios::out | std::ios::trunc);
        if (!out.is_open()) {
            err = "failed to write pid file: " + path;
            return false;
        }
        out << banz::engram::detail::current_pid() << "\n";
        out.flush();
        if (!out.good()) {
            err = "failed to flush pid file: " + path;
            return false;
        }
        path_ = path;
        return true;
    }

    void cleanup() noexcept {
        if (path_.empty()) return;
        std::error_code ec;
        std::filesystem::remove(path_, ec);
        path_.clear();
    }

private:
    std::string path_;
};

}  // namespace

int main(int argc, char** argv) {
    CliArgs     args{};
    std::string err;
    if (!parse_args(argc, argv, args, err)) {
        std::fprintf(stderr, "[ERROR] banz_engram_keeper: %s\n", err.c_str());
        print_usage(argc > 0 ? argv[0] : "banz_engram_keeper");
        return 2;
    }
    if (args.help) {
        print_usage(argc > 0 ? argv[0] : "banz_engram_keeper");
        return 0;
    }

    install_signal_handlers();

    banz::engram::ResidencyConfig cfg = banz::engram::config_from_env();
    cfg.mode                          = banz::engram::ResidencyMode::Mlock;
    cfg.force_local_lock              = true;
    cfg.watchdog_secs                 = args.watchdog_secs;
    if (args.reserve_explicit) {
        cfg.reserve_gib = args.reserve_gib;
    }

    banz::engram::HostTableResidency residency(cfg);
    const bool opened = !args.explicit_files.empty()
                            ? residency.open_files(args.explicit_files, &err)
                            : residency.open_directory(args.engram_dir, &err);
    if (!opened) {
        std::fprintf(stderr, "[ERROR] banz_engram_keeper: %s\n", err.c_str());
        return 1;
    }

    banz::engram::AttachReport report{};
    if (!residency.apply_policy(report, &err)) {
        std::fprintf(stderr, "[ERROR] banz_engram_keeper: %s\n", err.c_str());
        return 1;
    }

    banz::engram::MincoreAudit audit{};
    if (!residency.audit_mincore(audit, &err)) {
        std::fprintf(stderr, "[WARN] banz_engram_keeper: mincore audit failed: %s\n", err.c_str());
    }

    PidFileGuard pid_guard;
    if (!pid_guard.write(args.pid_file, err)) {
        std::fprintf(stderr, "[ERROR] banz_engram_keeper: %s\n", err.c_str());
        return 1;
    }

    const double locked_gib = static_cast<double>(report.locked_bytes) / static_cast<double>(banz::engram::kGiB);
    const double total_gib  = static_cast<double>(report.total_bytes) / static_cast<double>(banz::engram::kGiB);
    if (report.locked_bytes == report.total_bytes) {
        std::printf("[INFO] banz_engram_keeper: locked %.2f GiB (resident=%.1f%%)\n", locked_gib, audit.resident_pct);
    } else {
        std::printf("[INFO] banz_engram_keeper: locked %.2f / %.2f GiB (resident=%.1f%%)\n", locked_gib, total_gib,
                    audit.resident_pct);
    }
    std::fflush(stdout);

    if (report.budget_capped && !report.note.empty()) {
        std::fprintf(stderr, "[WARN] banz_engram_keeper: %s\n", report.note.c_str());
        std::fflush(stderr);
    }

    if (args.once) {
        pid_guard.cleanup();
        residency.close();
        return 0;
    }

    banz::engram::ResidencyWatchdog watchdog(residency, /*keeper_attached=*/false);
    if (cfg.watchdog_secs > 0u) {
        (void)watchdog.start_seconds(cfg.watchdog_secs);
    }

    while (g_stop_signal == 0) {
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
    }

    const int sig = static_cast<int>(g_stop_signal);
    watchdog.stop();
    pid_guard.cleanup();
    residency.close();
    std::fprintf(stderr, "[INFO] banz_engram_keeper: stopped cleanly on signal %d\n", sig);
    std::fflush(stderr);
    return 0;
}
