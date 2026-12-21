#pragma once
// Persistent Host-RAM Engram Residency Keeper & mincore() Watchdog.
//
// Keeps read-only Engram host tables resident in host RAM across inference worker
// restarts via 2 MiB coarse-grained mlock() with strict MemAvailable reserve-GiB
// OOM protection, /proc/<pid>/maps keeper discovery for zero-second warm attach,
// and an optional low-priority background mincore() audit & rewarm watchdog.

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <limits>
#include <mutex>
#include <sstream>
#include <string>
#include <string_view>
#include <system_error>
#include <thread>
#include <utility>
#include <vector>

#if defined(__linux__)
#include <fcntl.h>
#include <pthread.h>
#include <sched.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#elif defined(_WIN32)
#include <process.h>
#else
#include <unistd.h>
#endif

namespace banz::engram {

inline constexpr uint64_t    kKiB                 = 1024ull;
inline constexpr uint64_t    kMiB                 = 1024ull * 1024ull;
inline constexpr uint64_t    kGiB                 = 1024ull * 1024ull * 1024ull;
inline constexpr size_t      kChunkBytes          = 2u * 1024u * 1024u;  // 2 MiB coarse-grained lock/rewarm span
inline constexpr size_t      kDefaultPageBytes    = 4096u;
inline constexpr uint64_t    kDefaultReserveGiB   = 32ull;
inline constexpr uint32_t    kDefaultWatchdogSecs = 30u;
inline constexpr const char* kKeeperProcessName   = "banz_engram_keeper";
inline constexpr const char* kEnvResidencyMode    = "BANZ_ENGRAM_RESIDENCY";
inline constexpr const char* kEnvReserveGiB       = "BANZ_ENGRAM_RESERVE_GIB";

enum class ResidencyMode : uint8_t {
    Off     = 0,
    Prewarm = 1,
    Mlock   = 2,
    Keeper  = 3,
};

enum class Advice : uint8_t {
    Hugepage     = 0,
    WillNeed     = 1,
    Sequential   = 2,
    PopulateRead = 3,
};

inline const char* mode_name(ResidencyMode m) noexcept {
    switch (m) {
        case ResidencyMode::Off:     return "off";
        case ResidencyMode::Prewarm: return "prewarm";
        case ResidencyMode::Mlock:   return "mlock";
        case ResidencyMode::Keeper:  return "keeper";
    }
    return "off";
}

namespace detail {

inline std::string_view trim_view(std::string_view s) noexcept {
    while (!s.empty() && std::isspace(static_cast<unsigned char>(s.front()))) s.remove_prefix(1);
    while (!s.empty() && std::isspace(static_cast<unsigned char>(s.back()))) s.remove_suffix(1);
    return s;
}

inline std::string to_lower_ascii(std::string_view s) {
    std::string out;
    out.reserve(s.size());
    for (char c : s) out.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(c))));
    return out;
}

inline std::string normalize_path_slashes(std::string_view p) {
    std::string out(p);
    for (char& c : out) {
        if (c == '\\') c = '/';
    }
    while (out.size() > 1u && out.back() == '/') out.pop_back();
    return out;
}

inline int64_t current_pid() noexcept {
#if defined(_WIN32)
    return static_cast<int64_t>(::_getpid());
#else
    return static_cast<int64_t>(::getpid());
#endif
}

inline bool set_err(std::string* err, const std::string& msg) {
    if (err != nullptr) *err = msg;
    return false;
}

inline bool read_small_text_file(const std::string& path, std::string& out) {
    std::ifstream in(path, std::ios::in | std::ios::binary);
    if (!in.is_open()) return false;
    std::ostringstream ss;
    ss << in.rdbuf();
    out = ss.str();
    return true;
}

inline bool is_all_digits(std::string_view s) noexcept {
    if (s.empty()) return false;
    for (char c : s) {
        if (c < '0' || c > '9') return false;
    }
    return true;
}

}  // namespace detail

inline bool parse_residency_mode(std::string_view raw, ResidencyMode& out) noexcept {
    const std::string low = detail::to_lower_ascii(detail::trim_view(raw));
    if (low.empty() || low == "off" || low == "0" || low == "false" || low == "none") {
        out = ResidencyMode::Off;
        return true;
    }
    if (low == "prewarm" || low == "warm") {
        out = ResidencyMode::Prewarm;
        return true;
    }
    if (low == "mlock" || low == "lock") {
        out = ResidencyMode::Mlock;
        return true;
    }
    if (low == "keeper" || low == "attach") {
        out = ResidencyMode::Keeper;
        return true;
    }
    return false;
}

inline bool parse_reserve_gib(std::string_view raw, uint64_t& out_gib) noexcept {
    const std::string_view trimmed = detail::trim_view(raw);
    if (trimmed.empty()) return false;
    uint64_t val = 0u;
    for (char c : trimmed) {
        if (c < '0' || c > '9') return false;
        const uint64_t digit = static_cast<uint64_t>(c - '0');
        if (val > (std::numeric_limits<uint64_t>::max() - digit) / 10ull) return false;
        val = val * 10ull + digit;
    }
    out_gib = val;
    return true;
}

struct ResidencyConfig {
    ResidencyMode mode             = ResidencyMode::Off;
    uint64_t      reserve_gib      = kDefaultReserveGiB;
    size_t        chunk_bytes      = kChunkBytes;
    uint32_t      watchdog_secs    = kDefaultWatchdogSecs;
    bool          force_local_lock = false;  // Set true by banz_engram_keeper daemon itself
    std::string   proc_root        = "/proc";
    std::string   meminfo_path     = "/proc/meminfo";
    std::string   keeper_comm      = kKeeperProcessName;
};

inline ResidencyConfig config_from_env(
    const std::function<const char*(const char*)>& getenv_fn = nullptr,
    std::string*                                   warn      = nullptr) {
    ResidencyConfig cfg{};
    auto            lookup = [&](const char* key) -> const char* {
        if (getenv_fn) return getenv_fn(key);
        return std::getenv(key);
    };

    if (const char* raw_mode = lookup(kEnvResidencyMode)) {
        ResidencyMode parsed = ResidencyMode::Off;
        if (parse_residency_mode(raw_mode, parsed)) {
            cfg.mode = parsed;
        } else if (warn != nullptr) {
            *warn = std::string("invalid ") + kEnvResidencyMode + "='" + raw_mode + "', defaulting to off";
        }
    }

    if (const char* raw_res = lookup(kEnvReserveGiB)) {
        uint64_t parsed_gib = kDefaultReserveGiB;
        if (parse_reserve_gib(raw_res, parsed_gib)) {
            cfg.reserve_gib = parsed_gib;
        } else if (warn != nullptr) {
            if (!warn->empty()) *warn += "; ";
            *warn += std::string("invalid ") + kEnvReserveGiB + "='" + raw_res + "', defaulting to " +
                     std::to_string(kDefaultReserveGiB);
        }
    }

    return cfg;
}

// Parses `MemAvailable:` from Linux /proc/meminfo text into bytes.
// Fails closed (returns false) if MemAvailable is absent or malformed.
inline bool parse_mem_available_bytes(std::string_view meminfo_text, uint64_t& out_bytes) noexcept {
    size_t pos = 0u;
    while (pos < meminfo_text.size()) {
        const size_t           nl   = meminfo_text.find('\n', pos);
        const std::string_view line = meminfo_text.substr(pos, nl == std::string_view::npos ? meminfo_text.size() - pos : nl - pos);
        pos                         = (nl == std::string_view::npos) ? meminfo_text.size() : nl + 1u;

        constexpr std::string_view kKey = "MemAvailable:";
        if (line.size() < kKey.size() || line.substr(0, kKey.size()) != kKey) continue;

        std::string_view rest = detail::trim_view(line.substr(kKey.size()));
        size_t           num_end = 0u;
        while (num_end < rest.size() && rest[num_end] >= '0' && rest[num_end] <= '9') ++num_end;
        if (num_end == 0u) return false;

        uint64_t value = 0u;
        if (!parse_reserve_gib(rest.substr(0, num_end), value)) return false;

        const std::string unit = detail::to_lower_ascii(detail::trim_view(rest.substr(num_end)));
        uint64_t          mult = kKiB;
        if (unit.empty() || unit == "kb") {
            mult = kKiB;
        } else if (unit == "b") {
            mult = 1ull;
        } else if (unit == "mb") {
            mult = kMiB;
        } else if (unit == "gb") {
            mult = kGiB;
        } else {
            return false;
        }
        if (value > std::numeric_limits<uint64_t>::max() / mult) return false;
        out_bytes = value * mult;
        return true;
    }
    return false;
}

inline bool read_mem_available_bytes(const std::string& meminfo_path, uint64_t& out_bytes, std::string* err = nullptr) {
    std::string text;
    if (!detail::read_small_text_file(meminfo_path, text)) {
        return detail::set_err(err, "failed to read meminfo: " + meminfo_path);
    }
    if (!parse_mem_available_bytes(text, out_bytes)) {
        return detail::set_err(err, "MemAvailable entry missing or malformed in " + meminfo_path);
    }
    return true;
}

inline uint64_t compute_lockable_bytes(uint64_t mem_available_bytes, uint64_t reserve_gib) noexcept {
    if (reserve_gib > std::numeric_limits<uint64_t>::max() / kGiB) return 0ull;
    const uint64_t reserve_bytes = reserve_gib * kGiB;
    if (mem_available_bytes <= reserve_bytes) return 0ull;
    return mem_available_bytes - reserve_bytes;
}

struct ChunkSpan {
    size_t file_index = 0u;
    size_t offset     = 0u;
    size_t length     = 0u;
};

struct LockPlan {
    std::vector<ChunkSpan> chunks;
    uint64_t               planned_bytes = 0ull;
    uint64_t               total_bytes   = 0ull;
    bool                   partial       = false;
};

// Plans 2 MiB coarse-grained mlock spans without ever exceeding (MemAvailable - reserve_gib).
inline LockPlan plan_chunked_mlock(uint64_t file_bytes, uint64_t mem_available_bytes, uint64_t reserve_gib,
                                   size_t chunk_bytes = kChunkBytes, size_t file_index = 0u) {
    LockPlan plan{};
    plan.total_bytes = file_bytes;
    if (file_bytes == 0ull || chunk_bytes == 0u) return plan;

    const uint64_t budget    = compute_lockable_bytes(mem_available_bytes, reserve_gib);
    uint64_t       remaining = budget;
    uint64_t       offset    = 0ull;

    while (offset < file_bytes) {
        const size_t len = static_cast<size_t>(std::min<uint64_t>(chunk_bytes, file_bytes - offset));
        if (remaining < static_cast<uint64_t>(len)) {
            plan.partial = true;
            break;
        }
        plan.chunks.push_back(ChunkSpan{file_index, static_cast<size_t>(offset), len});
        plan.planned_bytes += static_cast<uint64_t>(len);
        remaining -= static_cast<uint64_t>(len);
        offset += static_cast<uint64_t>(len);
    }
    if (plan.planned_bytes < file_bytes) plan.partial = true;
    return plan;
}

// Linux truncates /proc/<pid>/comm to TASK_COMM_LEN - 1 = 15 characters.
inline bool comm_matches_keeper(std::string_view comm, std::string_view expected_comm = kKeeperProcessName) noexcept {
    const std::string_view clean = detail::trim_view(comm);
    if (clean.empty() || expected_comm.empty()) return false;
    if (clean == expected_comm) return true;
    constexpr size_t kLinuxCommMax = 15u;
    if (expected_comm.size() > kLinuxCommMax && clean == expected_comm.substr(0, kLinuxCommMax)) {
        return true;
    }
    return false;
}

// Extracts the mapped file path from a single /proc/<pid>/maps line.
// Rejects deleted mappings (" (deleted)") so stale unlinked tables never trigger a false hit.
inline bool extract_maps_line_path(std::string_view line, std::string& out_path) {
    size_t pos = 0u;
    auto   skip_ws = [&]() {
        while (pos < line.size() && (line[pos] == ' ' || line[pos] == '\t')) ++pos;
    };
    auto skip_tok = [&]() -> bool {
        skip_ws();
        const size_t start = pos;
        while (pos < line.size() && line[pos] != ' ' && line[pos] != '\t' && line[pos] != '\r' && line[pos] != '\n') {
            ++pos;
        }
        return pos > start;
    };

    // Standard /proc/<pid>/maps format: addr perms offset dev inode [pathname]
    for (int col = 0; col < 5; ++col) {
        if (!skip_tok()) return false;
    }
    skip_ws();
    if (pos >= line.size()) return false;

    std::string_view raw_path = line.substr(pos);
    while (!raw_path.empty() && (raw_path.back() == '\r' || raw_path.back() == '\n' || raw_path.back() == ' ')) {
        raw_path.remove_suffix(1);
    }
    if (raw_path.empty() || raw_path.front() == '[') return false;

    constexpr std::string_view kDeleted = " (deleted)";
    if (raw_path.size() >= kDeleted.size() &&
        raw_path.substr(raw_path.size() - kDeleted.size()) == kDeleted) {
        return false;
    }
    out_path = detail::normalize_path_slashes(raw_path);
    return true;
}

inline bool maps_contains_all_paths(std::string_view maps_text, const std::vector<std::string>& target_paths,
                                    std::string* first_matched_path = nullptr) {
    if (target_paths.empty()) return false;
    std::vector<std::string> targets;
    targets.reserve(target_paths.size());
    for (const auto& p : target_paths) targets.push_back(detail::normalize_path_slashes(p));
    std::vector<uint8_t> matched(targets.size(), 0u);
    size_t               remaining = targets.size();

    size_t pos = 0u;
    while (pos < maps_text.size() && remaining > 0u) {
        const size_t           nl   = maps_text.find('\n', pos);
        const std::string_view line = maps_text.substr(pos, nl == std::string_view::npos ? maps_text.size() - pos : nl - pos);
        pos                         = (nl == std::string_view::npos) ? maps_text.size() : nl + 1u;

        std::string mapped;
        if (!extract_maps_line_path(line, mapped)) continue;
        for (size_t i = 0u; i < targets.size(); ++i) {
            if (!matched[i] && mapped == targets[i]) {
                matched[i] = 1u;
                --remaining;
                if (first_matched_path != nullptr && first_matched_path->empty()) {
                    *first_matched_path = mapped;
                }
            }
        }
    }
    return remaining == 0u;
}

struct KeeperMatch {
    bool        found = false;
    int64_t     pid   = 0;
    std::string comm;
    std::string matched_path;
};

// Scans <proc_root>/<pid>/comm and <proc_root>/<pid>/maps to locate a running
// banz_engram_keeper holding every path in `target_paths` mapped in RAM.
inline KeeperMatch detect_running_keeper(const std::vector<std::string>& target_paths,
                                         const std::string&              proc_root     = "/proc",
                                         const std::string&              expected_comm = kKeeperProcessName,
                                         int64_t                         self_pid      = -1) {
    KeeperMatch result{};
    if (target_paths.empty()) return result;

    const int64_t   ignore_pid = (self_pid >= 0) ? self_pid : detail::current_pid();
    std::error_code ec;
    const auto      root = std::filesystem::path(proc_root);
    if (!std::filesystem::exists(root, ec) || !std::filesystem::is_directory(root, ec)) {
        return result;
    }

    // Collect and sort numeric PIDs deterministically.
    std::vector<std::pair<int64_t, std::filesystem::path>> pids;
    for (const auto& entry : std::filesystem::directory_iterator(root, ec)) {
        if (ec) break;
        const std::string name = entry.path().filename().string();
        if (!detail::is_all_digits(name)) continue;
        uint64_t parsed_pid = 0u;
        if (!parse_reserve_gib(name, parsed_pid)) continue;
        const int64_t pid = static_cast<int64_t>(parsed_pid);
        if (pid == ignore_pid) continue;
        pids.emplace_back(pid, entry.path());
    }
    std::sort(pids.begin(), pids.end(), [](const auto& a, const auto& b) { return a.first < b.first; });

    for (const auto& [pid, pid_dir] : pids) {
        std::string comm;
        if (!detail::read_small_text_file((pid_dir / "comm").string(), comm)) continue;
        if (!comm_matches_keeper(comm, expected_comm)) continue;

        std::string maps;
        if (!detail::read_small_text_file((pid_dir / "maps").string(), maps)) continue;

        std::string matched_path;
        if (maps_contains_all_paths(maps, target_paths, &matched_path)) {
            result.found        = true;
            result.pid          = pid;
            result.comm         = std::string(detail::trim_view(comm));
            result.matched_path = std::move(matched_path);
            return result;
        }
    }
    return result;
}

inline KeeperMatch detect_running_keeper(const std::string& target_path,
                                         const std::string& proc_root     = "/proc",
                                         const std::string& expected_comm = kKeeperProcessName,
                                         int64_t            self_pid      = -1) {
    return detect_running_keeper(std::vector<std::string>{target_path}, proc_root, expected_comm, self_pid);
}

// Discovers Engram table shard files in `dir_path` in deterministic sorted order.
// Prefers files matching `engram*.bin` or `*.engram`; if none exist, falls back to `*.bin`.
inline bool discover_engram_files(const std::string& dir_path, std::vector<std::string>& out_paths,
                                  std::string* err = nullptr) {
    out_paths.clear();
    std::error_code ec;
    const auto      dir = std::filesystem::path(dir_path);
    if (!std::filesystem::exists(dir, ec) || !std::filesystem::is_directory(dir, ec)) {
        return detail::set_err(err, "engram directory does not exist: " + dir_path);
    }

    std::vector<std::string> preferred;
    std::vector<std::string> fallback_bin;
    for (const auto& entry : std::filesystem::directory_iterator(dir, ec)) {
        if (ec) return detail::set_err(err, "failed to scan engram directory: " + dir_path);
        std::error_code st_ec;
        if (!entry.is_regular_file(st_ec) || st_ec) continue;
        const std::string fname = entry.path().filename().string();
        const std::string low   = detail::to_lower_ascii(fname);

        std::error_code canon_ec;
        const auto      resolved = std::filesystem::canonical(entry.path(), canon_ec);
        const std::string full   = detail::normalize_path_slashes(canon_ec ? entry.path().string() : resolved.string());

        const bool ends_bin    = low.size() >= 4u && low.substr(low.size() - 4u) == ".bin";
        const bool ends_engram = low.size() >= 7u && low.substr(low.size() - 7u) == ".engram";
        const bool has_engram  = low.find("engram") != std::string::npos;

        if ((has_engram && ends_bin) || ends_engram) {
            preferred.push_back(full);
        } else if (ends_bin) {
            fallback_bin.push_back(full);
        }
    }

    out_paths = !preferred.empty() ? std::move(preferred) : std::move(fallback_bin);
    std::sort(out_paths.begin(), out_paths.end());
    if (out_paths.empty()) {
        return detail::set_err(err, "no engram shard files found in " + dir_path);
    }
    return true;
}

// Pluggable OS virtual-memory operations (real Linux syscalls under __linux__,
// injectable mocks for deterministic cross-platform unit tests).
struct SystemOps {
    size_t page_size = kDefaultPageBytes;

    std::function<bool(uint64_t& out_bytes, std::string* err)>                              query_mem_available;
    std::function<bool(const std::string& path, void*& base, size_t& bytes, int& fd, std::string* err)> map_file;
    std::function<void(void* base, size_t bytes, int fd)>                                   unmap_file;
    std::function<bool(void* addr, size_t len, Advice advice, std::string* err)>            advise_range;
    std::function<bool(const void* addr, size_t len, std::string* err)>                     lock_range;
    std::function<void(const void* addr, size_t len)>                                       unlock_range;
    std::function<bool(const void* addr, size_t len, std::vector<uint8_t>& vec, std::string* err)> query_mincore;
    std::function<bool(const void* addr, size_t len, std::string* err)>                     touch_range;
};

inline SystemOps make_default_system_ops(const std::string& meminfo_path = "/proc/meminfo") {
    SystemOps ops{};

#if defined(__linux__)
    const long ps = ::sysconf(_SC_PAGESIZE);
    ops.page_size = (ps > 0) ? static_cast<size_t>(ps) : kDefaultPageBytes;

    ops.query_mem_available = [meminfo_path](uint64_t& out_bytes, std::string* err) -> bool {
        return read_mem_available_bytes(meminfo_path, out_bytes, err);
    };

    ops.map_file = [](const std::string& path, void*& base, size_t& bytes, int& fd, std::string* err) -> bool {
        base  = nullptr;
        bytes = 0u;
        fd    = ::open(path.c_str(), O_RDONLY);
        if (fd < 0) {
            return detail::set_err(err, "open(" + path + ") failed: " + std::strerror(errno));
        }
        struct stat st{};
        if (::fstat(fd, &st) != 0) {
            const int e = errno;
            ::close(fd);
            fd = -1;
            return detail::set_err(err, "fstat(" + path + ") failed: " + std::strerror(e));
        }
        if (st.st_size <= 0) {
            bytes = 0u;
            base  = nullptr;
            return true;
        }
        bytes     = static_cast<size_t>(st.st_size);
        void* ptr = ::mmap(nullptr, bytes, PROT_READ, MAP_SHARED, fd, 0);
        if (ptr == MAP_FAILED) {
            const int e = errno;
            ::close(fd);
            fd    = -1;
            bytes = 0u;
            return detail::set_err(err, "mmap(" + path + ") failed: " + std::strerror(e));
        }
        base = ptr;
        return true;
    };

    ops.unmap_file = [](void* base, size_t bytes, int fd) {
        if (base != nullptr && bytes > 0u) ::munmap(base, bytes);
        if (fd >= 0) ::close(fd);
    };

    ops.advise_range = [](void* addr, size_t len, Advice advice, std::string* err) -> bool {
        if (addr == nullptr || len == 0u) return true;
        int flag = MADV_WILLNEED;
        switch (advice) {
            case Advice::Hugepage:
#ifdef MADV_HUGEPAGE
                flag = MADV_HUGEPAGE;
#else
                return true;
#endif
                break;
            case Advice::WillNeed:
                flag = MADV_WILLNEED;
                break;
            case Advice::Sequential:
                flag = MADV_SEQUENTIAL;
                break;
            case Advice::PopulateRead:
                flag = 22;  // MADV_POPULATE_READ (Linux 5.14+)
                break;
        }
        if (::madvise(addr, len, flag) != 0) {
            if (advice == Advice::Hugepage || advice == Advice::PopulateRead) {
                return true;  // Best-effort advisory on older kernels or THP=never
            }
            return detail::set_err(err, std::string("madvise failed: ") + std::strerror(errno));
        }
        return true;
    };

    ops.lock_range = [](const void* addr, size_t len, std::string* err) -> bool {
        if (addr == nullptr || len == 0u) return true;
        if (::mlock(addr, len) != 0) {
            return detail::set_err(err, std::string("mlock failed: ") + std::strerror(errno));
        }
        return true;
    };

    ops.unlock_range = [](const void* addr, size_t len) {
        if (addr != nullptr && len > 0u) (void)::munlock(addr, len);
    };

    ops.query_mincore = [page_size = ops.page_size](const void* addr, size_t len, std::vector<uint8_t>& vec,
                                                    std::string* err) -> bool {
        if (addr == nullptr || len == 0u) {
            vec.clear();
            return true;
        }
        const size_t pages = (len + page_size - 1u) / page_size;
        vec.assign(pages, 0u);
        if (::mincore(const_cast<void*>(addr), len, vec.data()) != 0) {
            return detail::set_err(err, std::string("mincore failed: ") + std::strerror(errno));
        }
        return true;
    };

    ops.touch_range = [page_size = ops.page_size](const void* addr, size_t len, std::string* err) -> bool {
        (void)err;
        if (addr == nullptr || len == 0u) return true;
        const auto*           bytes = static_cast<const volatile uint8_t*>(addr);
        volatile uint8_t      sink  = 0u;
        for (size_t off = 0u; off < len; off += page_size) {
            sink = static_cast<uint8_t>(sink ^ bytes[off]);
        }
        sink = static_cast<uint8_t>(sink ^ bytes[len - 1u]);
        (void)sink;
        return true;
    };
#else
    ops.page_size = kDefaultPageBytes;

    ops.query_mem_available = [meminfo_path](uint64_t& out_bytes, std::string* err) -> bool {
        return read_mem_available_bytes(meminfo_path, out_bytes, err);
    };

    ops.map_file = [](const std::string& path, void*& base, size_t& bytes, int& fd, std::string* err) -> bool {
        base = nullptr;
        bytes = 0u;
        fd = -1;
        std::error_code ec;
        if (!std::filesystem::exists(path, ec) || ec) {
            return detail::set_err(err, "file does not exist: " + path);
        }
        const auto sz = std::filesystem::file_size(path, ec);
        if (ec) return detail::set_err(err, "file_size failed: " + path);
        bytes = static_cast<size_t>(sz);
        if (bytes == 0u) return true;
        auto* buf = new (std::nothrow) uint8_t[bytes];
        if (buf == nullptr) return detail::set_err(err, "allocation failed for fallback map: " + path);
        std::ifstream in(path, std::ios::binary);
        if (!in.is_open() || !in.read(reinterpret_cast<char*>(buf), static_cast<std::streamsize>(bytes))) {
            delete[] buf;
            bytes = 0u;
            return detail::set_err(err, "failed to read file: " + path);
        }
        base = buf;
        return true;
    };

    ops.unmap_file = [](void* base, size_t /*bytes*/, int /*fd*/) {
        delete[] static_cast<uint8_t*>(base);
    };

    ops.advise_range = [](void* /*addr*/, size_t /*len*/, Advice /*advice*/, std::string* /*err*/) -> bool {
        return true;
    };

    ops.lock_range = [](const void* /*addr*/, size_t /*len*/, std::string* err) -> bool {
        return detail::set_err(err, "mlock is only supported on Linux hosts");
    };

    ops.unlock_range = [](const void* /*addr*/, size_t /*len*/) {};

    ops.query_mincore = [page_size = ops.page_size](const void* addr, size_t len, std::vector<uint8_t>& vec,
                                                    std::string* /*err*/) -> bool {
        if (addr == nullptr || len == 0u) {
            vec.clear();
            return true;
        }
        const size_t pages = (len + page_size - 1u) / page_size;
        vec.assign(pages, 1u);
        return true;
    };

    ops.touch_range = [page_size = ops.page_size](const void* addr, size_t len, std::string* /*err*/) -> bool {
        if (addr == nullptr || len == 0u) return true;
        const auto*      bytes = static_cast<const volatile uint8_t*>(addr);
        volatile uint8_t sink  = 0u;
        for (size_t off = 0u; off < len; off += page_size) {
            sink = static_cast<uint8_t>(sink ^ bytes[off]);
        }
        sink = static_cast<uint8_t>(sink ^ bytes[len - 1u]);
        (void)sink;
        return true;
    };
#endif

    return ops;
}

struct MincoreAudit {
    uint64_t               resident_pages = 0ull;
    uint64_t               total_pages    = 0ull;
    uint64_t               resident_bytes = 0ull;
    uint64_t               total_bytes    = 0ull;
    double                 resident_pct   = 100.0;
    std::vector<ChunkSpan> evicted_chunks;
};

struct AttachReport {
    ResidencyMode effective_mode      = ResidencyMode::Off;
    bool          keeper_attached     = false;
    int64_t       keeper_pid          = 0;
    uint64_t      total_bytes         = 0ull;
    uint64_t      locked_bytes        = 0ull;
    uint64_t      prewarmed_bytes     = 0ull;
    uint64_t      mem_available_start = 0ull;
    uint64_t      mem_available_end   = 0ull;
    bool          budget_capped       = false;
    double        resident_pct        = 0.0;
    std::string   note;
};

struct MappedFile {
    std::string            path;
    void*                  base         = nullptr;
    size_t                 bytes        = 0u;
    int                    fd           = -1;
    uint64_t               locked_bytes = 0ull;
    std::vector<ChunkSpan> locked_chunks;
};

class HostTableResidency {
public:
    explicit HostTableResidency(ResidencyConfig cfg = {}, SystemOps ops = {})
        : cfg_(std::move(cfg)), ops_(std::move(ops)) {
        const SystemOps defaults = make_default_system_ops(cfg_.meminfo_path);
        if (ops_.page_size == 0u) ops_.page_size = defaults.page_size;
        if (cfg_.chunk_bytes == 0u) cfg_.chunk_bytes = kChunkBytes;
        if (ops_.page_size > 0u && (cfg_.chunk_bytes % ops_.page_size) != 0u) {
            cfg_.chunk_bytes = ((cfg_.chunk_bytes + ops_.page_size - 1u) / ops_.page_size) * ops_.page_size;
        }
        if (!ops_.query_mem_available) ops_.query_mem_available = defaults.query_mem_available;
        if (!ops_.map_file) ops_.map_file = defaults.map_file;
        if (!ops_.unmap_file) ops_.unmap_file = defaults.unmap_file;
        if (!ops_.advise_range) ops_.advise_range = defaults.advise_range;
        if (!ops_.lock_range) ops_.lock_range = defaults.lock_range;
        if (!ops_.unlock_range) ops_.unlock_range = defaults.unlock_range;
        if (!ops_.query_mincore) ops_.query_mincore = defaults.query_mincore;
        if (!ops_.touch_range) ops_.touch_range = defaults.touch_range;
    }

    ~HostTableResidency() { close(); }

    HostTableResidency(const HostTableResidency&)            = delete;
    HostTableResidency& operator=(const HostTableResidency&) = delete;

    const ResidencyConfig&        config() const noexcept { return cfg_; }
    const std::vector<MappedFile>& files() const noexcept { return files_; }

    uint64_t total_bytes() const noexcept {
        uint64_t sum = 0ull;
        for (const auto& f : files_) sum += static_cast<uint64_t>(f.bytes);
        return sum;
    }

    uint64_t locked_bytes() const noexcept {
        uint64_t sum = 0ull;
        for (const auto& f : files_) sum += f.locked_bytes;
        return sum;
    }

    bool open_files(const std::vector<std::string>& paths, std::string* err = nullptr) {
        close();
        if (paths.empty()) return detail::set_err(err, "no engram files provided");
        files_.reserve(paths.size());
        for (const auto& p : paths) {
            MappedFile mf{};
            mf.path = detail::normalize_path_slashes(p);
            if (!ops_.map_file(p, mf.base, mf.bytes, mf.fd, err)) {
                close();
                return false;
            }
            if (mf.base != nullptr && mf.bytes > 0u) {
                (void)ops_.advise_range(mf.base, mf.bytes, Advice::Hugepage, nullptr);
                (void)ops_.advise_range(mf.base, mf.bytes, Advice::WillNeed, nullptr);
            }
            files_.push_back(std::move(mf));
        }
        return true;
    }

    bool open_file(const std::string& path, std::string* err = nullptr) {
        return open_files(std::vector<std::string>{path}, err);
    }

    bool open_directory(const std::string& dir_path, std::string* err = nullptr) {
        std::vector<std::string> found;
        if (!discover_engram_files(dir_path, found, err)) return false;
        return open_files(found, err);
    }

    void close() noexcept {
        for (auto& mf : files_) {
            if (mf.base != nullptr) {
                for (const auto& chunk : mf.locked_chunks) {
                    const auto* ptr = static_cast<const uint8_t*>(mf.base) + chunk.offset;
                    ops_.unlock_range(ptr, chunk.length);
                }
            }
            ops_.unmap_file(mf.base, mf.bytes, mf.fd);
            mf.base         = nullptr;
            mf.bytes        = 0u;
            mf.fd           = -1;
            mf.locked_bytes = 0ull;
            mf.locked_chunks.clear();
        }
        files_.clear();
    }

    // Applies the configured residency mode (`off`, `prewarm`, `mlock`, `keeper`).
    // Workers automatically attach to an already-running banz_engram_keeper when
    // present, skipping redundant mlock/rewarm for 0-second warm startup.
    bool apply_policy(AttachReport& report, std::string* err = nullptr) {
        report                = AttachReport{};
        report.effective_mode = cfg_.mode;
        report.total_bytes    = total_bytes();

        if (files_.empty()) {
            return detail::set_err(err, "no engram tables mapped");
        }
        if (cfg_.mode == ResidencyMode::Off) {
            return true;
        }

        if (!cfg_.force_local_lock) {
            std::vector<std::string> paths;
            paths.reserve(files_.size());
            for (const auto& f : files_) paths.push_back(f.path);
            const KeeperMatch km = detect_running_keeper(paths, cfg_.proc_root, cfg_.keeper_comm);
            if (km.found) {
                report.keeper_attached = true;
                report.keeper_pid      = km.pid;
                report.note            = "attached to running " + km.comm + " (pid=" + std::to_string(km.pid) + ")";
                MincoreAudit audit{};
                if (audit_mincore(audit, nullptr)) report.resident_pct = audit.resident_pct;
                return true;
            }
        }

        if (cfg_.mode == ResidencyMode::Prewarm) {
            if (!prewarm_all(report.prewarmed_bytes, err)) return false;
            MincoreAudit audit{};
            if (audit_mincore(audit, nullptr)) report.resident_pct = audit.resident_pct;
            return true;
        }

        if (cfg_.mode == ResidencyMode::Keeper) {
            // Keeper requested but not running: fall back cleanly to sequential prewarm
            // without requiring CAP_IPC_LOCK on worker processes.
            report.effective_mode = ResidencyMode::Prewarm;
            report.note           = "keeper not running; fell back to sequential prewarm";
            if (!prewarm_all(report.prewarmed_bytes, err)) return false;
            MincoreAudit audit{};
            if (audit_mincore(audit, nullptr)) report.resident_pct = audit.resident_pct;
            return true;
        }

        // ResidencyMode::Mlock: chunked 2 MiB mlock with live MemAvailable check before EVERY chunk.
        uint64_t avail_start = 0ull;
        if (ops_.query_mem_available(avail_start, nullptr)) {
            report.mem_available_start = avail_start;
        }
        std::string lock_note;
        if (!lock_chunks(report.locked_bytes, report.budget_capped, &lock_note)) {
            return detail::set_err(err, lock_note);
        }
        if (!lock_note.empty()) report.note = std::move(lock_note);
        uint64_t avail_end = 0ull;
        if (ops_.query_mem_available(avail_end, nullptr)) {
            report.mem_available_end = avail_end;
        }
        MincoreAudit audit{};
        if (audit_mincore(audit, nullptr)) report.resident_pct = audit.resident_pct;
        return true;
    }

    // Locks mapped Engram files in 2 MiB coarse-grained chunks, checking MemAvailable
    // before EVERY single chunk so host RAM can never dip below `reserve_gib`.
    // Gracefully caps on budget exhaustion or mlock RLIMIT without failing startup.
    bool lock_chunks(uint64_t& out_locked_bytes, bool& out_budget_capped, std::string* note_or_err = nullptr) {
        out_locked_bytes  = locked_bytes();
        out_budget_capped = false;

        for (size_t fi = 0u; fi < files_.size(); ++fi) {
            auto& mf = files_[fi];
            if (mf.base == nullptr || mf.bytes == 0u) continue;
            size_t offset = 0u;
            while (offset < mf.bytes) {
                const size_t len = std::min<size_t>(cfg_.chunk_bytes, mf.bytes - offset);

                uint64_t    mem_avail = 0ull;
                std::string mem_err;
                if (!ops_.query_mem_available(mem_avail, &mem_err)) {
                    out_budget_capped = true;
                    if (note_or_err != nullptr) *note_or_err = "stopped mlock (meminfo unavailable): " + mem_err;
                    return true;
                }
                const uint64_t lockable = compute_lockable_bytes(mem_avail, cfg_.reserve_gib);
                if (lockable < static_cast<uint64_t>(len)) {
                    out_budget_capped = true;
                    if (note_or_err != nullptr) {
                        *note_or_err = "mlock gracefully capped by reserve_gib=" + std::to_string(cfg_.reserve_gib) +
                                       " GiB (MemAvailable=" + std::to_string(mem_avail / kMiB) + " MiB)";
                    }
                    return true;
                }

                auto* ptr = static_cast<uint8_t*>(mf.base) + offset;
                (void)ops_.advise_range(ptr, len, Advice::Hugepage, nullptr);
                (void)ops_.advise_range(ptr, len, Advice::WillNeed, nullptr);

                std::string lock_err;
                if (!ops_.lock_range(ptr, len, &lock_err)) {
                    out_budget_capped = true;
                    if (note_or_err != nullptr) *note_or_err = "mlock gracefully capped: " + lock_err;
                    return true;
                }

                mf.locked_chunks.push_back(ChunkSpan{fi, offset, len});
                mf.locked_bytes += static_cast<uint64_t>(len);
                out_locked_bytes += static_cast<uint64_t>(len);
                offset += len;
            }
        }
        return true;
    }

    bool prewarm_all(uint64_t& out_prewarmed_bytes, std::string* err = nullptr) {
        out_prewarmed_bytes = 0ull;
        for (auto& mf : files_) {
            if (mf.base == nullptr || mf.bytes == 0u) continue;
            size_t offset = 0u;
            while (offset < mf.bytes) {
                const size_t len = std::min<size_t>(cfg_.chunk_bytes, mf.bytes - offset);
                auto*        ptr = static_cast<uint8_t*>(mf.base) + offset;
                (void)ops_.advise_range(ptr, len, Advice::Sequential, nullptr);
                (void)ops_.advise_range(ptr, len, Advice::WillNeed, nullptr);
                if (!ops_.touch_range(ptr, len, err)) return false;
                out_prewarmed_bytes += static_cast<uint64_t>(len);
                offset += len;
            }
        }
        return true;
    }

    // Audits page residency via mincore() in 2 MiB chunks (bounded O(512 B) scratch buffer
    // even for 200+ GiB Engram tables) and identifies exact evicted 2 MiB spans.
    bool audit_mincore(MincoreAudit& out, std::string* err = nullptr) const {
        out = MincoreAudit{};
        std::vector<uint8_t> vec;
        const size_t         ps = ops_.page_size;

        for (size_t fi = 0u; fi < files_.size(); ++fi) {
            const auto& mf = files_[fi];
            if (mf.base == nullptr || mf.bytes == 0u) continue;
            out.total_bytes += static_cast<uint64_t>(mf.bytes);

            size_t offset = 0u;
            while (offset < mf.bytes) {
                const size_t len = std::min<size_t>(cfg_.chunk_bytes, mf.bytes - offset);
                const auto*  ptr = static_cast<const uint8_t*>(mf.base) + offset;
                if (!ops_.query_mincore(ptr, len, vec, err)) return false;

                const size_t expected_pages = (len + ps - 1u) / ps;
                const size_t count          = std::min<size_t>(vec.size(), expected_pages);
                uint64_t     chunk_res      = 0ull;
                for (size_t i = 0u; i < count; ++i) {
                    if ((vec[i] & 1u) != 0u) ++chunk_res;
                }
                out.total_pages += static_cast<uint64_t>(expected_pages);
                out.resident_pages += chunk_res;
                if (chunk_res < static_cast<uint64_t>(expected_pages)) {
                    out.evicted_chunks.push_back(ChunkSpan{fi, offset, len});
                }
                offset += len;
            }
        }

        if (out.total_pages == 0ull) {
            out.resident_bytes = 0ull;
            out.resident_pct   = 100.0;
        } else {
            const uint64_t approx_bytes = out.resident_pages * static_cast<uint64_t>(ps);
            out.resident_bytes          = std::min<uint64_t>(approx_bytes, out.total_bytes);
            out.resident_pct            = 100.0 * static_cast<double>(out.resident_pages) /
                                          static_cast<double>(out.total_pages);
        }
        return true;
    }

    // Sequentially rewarms only the evicted 2 MiB spans reported by audit_mincore().
    uint64_t rewarm_evicted(const MincoreAudit& audit, std::string* err = nullptr) {
        uint64_t rewarmed = 0ull;
        for (const auto& span : audit.evicted_chunks) {
            if (span.file_index >= files_.size()) continue;
            auto& mf = files_[span.file_index];
            if (mf.base == nullptr || span.offset >= mf.bytes) continue;
            const size_t len = std::min<size_t>(span.length, mf.bytes - span.offset);
            auto*        ptr = static_cast<uint8_t*>(mf.base) + span.offset;
            (void)ops_.advise_range(ptr, len, Advice::Sequential, nullptr);
            (void)ops_.advise_range(ptr, len, Advice::WillNeed, nullptr);
            if (!ops_.touch_range(ptr, len, err)) break;
            ++rewarmed;
        }
        return rewarmed;
    }

private:
    ResidencyConfig         cfg_;
    SystemOps               ops_;
    std::vector<MappedFile> files_;
};

struct ResidencyTelemetry {
    uint64_t resident_bytes  = 0ull;
    uint64_t total_bytes     = 0ull;
    uint64_t locked_bytes    = 0ull;
    uint64_t rewarm_events   = 0ull;
    uint64_t rewarmed_chunks = 0ull;
    uint64_t audit_cycles    = 0ull;
    bool     keeper_attached = false;

    double resident_pct() const noexcept {
        if (total_bytes == 0ull) return 100.0;
        return 100.0 * static_cast<double>(resident_bytes) / static_cast<double>(total_bytes);
    }

    std::string format_json() const {
        char buf[384];
        std::snprintf(buf, sizeof(buf),
                      "{\"resident_bytes\":%llu,\"total_bytes\":%llu,\"locked_bytes\":%llu,"
                      "\"resident_pct\":%.2f,\"rewarm_events\":%llu,\"rewarmed_chunks\":%llu,"
                      "\"audit_cycles\":%llu,\"keeper_attached\":%s}",
                      static_cast<unsigned long long>(resident_bytes),
                      static_cast<unsigned long long>(total_bytes),
                      static_cast<unsigned long long>(locked_bytes),
                      resident_pct(),
                      static_cast<unsigned long long>(rewarm_events),
                      static_cast<unsigned long long>(rewarmed_chunks),
                      static_cast<unsigned long long>(audit_cycles),
                      keeper_attached ? "true" : "false");
        return std::string(buf);
    }

    std::string format_prometheus() const {
        std::ostringstream os;
        os << "banz_engram_resident_bytes " << resident_bytes << "\n"
           << "banz_engram_total_bytes " << total_bytes << "\n"
           << "banz_engram_locked_bytes " << locked_bytes << "\n"
           << "banz_engram_rewarm_events_total " << rewarm_events << "\n"
           << "banz_engram_rewarmed_chunks_total " << rewarmed_chunks << "\n"
           << "banz_engram_keeper_attached " << (keeper_attached ? 1 : 0) << "\n";
        return os.str();
    }
};

// Optional low-priority background thread that periodically polls mincore(),
// auto-rewarms any evicted 2 MiB spans, and publishes lock-free atomic telemetry.
class ResidencyWatchdog {
public:
    explicit ResidencyWatchdog(HostTableResidency& residency, bool keeper_attached = false) noexcept
        : residency_(residency) {
        total_bytes_.store(residency_.total_bytes(), std::memory_order_relaxed);
        locked_bytes_.store(residency_.locked_bytes(), std::memory_order_relaxed);
        keeper_attached_.store(keeper_attached, std::memory_order_relaxed);
    }

    ~ResidencyWatchdog() { stop(); }

    ResidencyWatchdog(const ResidencyWatchdog&)            = delete;
    ResidencyWatchdog& operator=(const ResidencyWatchdog&) = delete;

    void set_keeper_attached(bool attached) noexcept {
        keeper_attached_.store(attached, std::memory_order_release);
    }

    bool running() const noexcept { return running_.load(std::memory_order_acquire); }

    bool start(std::chrono::milliseconds interval) {
        if (interval.count() <= 0) return false;
        std::lock_guard<std::mutex> lock(mu_);
        if (thread_.joinable()) return false;
        stop_requested_ = false;
        interval_       = interval;
        running_.store(true, std::memory_order_release);
        thread_ = std::thread([this]() { run_loop(); });
        return true;
    }

    bool start_seconds(uint32_t interval_secs = kDefaultWatchdogSecs) {
        if (interval_secs == 0u) return false;
        return start(std::chrono::milliseconds(static_cast<int64_t>(interval_secs) * 1000ll));
    }

    void stop() noexcept {
        {
            std::lock_guard<std::mutex> lock(mu_);
            stop_requested_ = true;
        }
        cv_.notify_all();
        if (thread_.joinable()) thread_.join();
        running_.store(false, std::memory_order_release);
    }

    // Executes one mincore() audit + targeted 2 MiB rewarm cycle and updates atomic telemetry.
    void poll_once() {
        MincoreAudit audit{};
        if (!residency_.audit_mincore(audit, nullptr)) return;

        total_bytes_.store(audit.total_bytes, std::memory_order_relaxed);
        locked_bytes_.store(residency_.locked_bytes(), std::memory_order_relaxed);
        resident_bytes_.store(audit.resident_bytes, std::memory_order_release);

        if (!audit.evicted_chunks.empty()) {
            const uint64_t count = residency_.rewarm_evicted(audit, nullptr);
            if (count > 0ull) {
                rewarm_events_.fetch_add(1ull, std::memory_order_relaxed);
                rewarmed_chunks_.fetch_add(count, std::memory_order_relaxed);
                MincoreAudit post{};
                if (residency_.audit_mincore(post, nullptr)) {
                    resident_bytes_.store(post.resident_bytes, std::memory_order_release);
                    total_bytes_.store(post.total_bytes, std::memory_order_relaxed);
                }
            }
        }
        audit_cycles_.fetch_add(1ull, std::memory_order_release);
    }

    ResidencyTelemetry snapshot() const noexcept {
        ResidencyTelemetry t{};
        t.audit_cycles    = audit_cycles_.load(std::memory_order_acquire);
        t.resident_bytes  = resident_bytes_.load(std::memory_order_acquire);
        t.total_bytes     = total_bytes_.load(std::memory_order_relaxed);
        t.locked_bytes    = locked_bytes_.load(std::memory_order_relaxed);
        t.rewarm_events   = rewarm_events_.load(std::memory_order_relaxed);
        t.rewarmed_chunks = rewarmed_chunks_.load(std::memory_order_relaxed);
        t.keeper_attached = keeper_attached_.load(std::memory_order_acquire);
        return t;
    }

private:
    void lower_thread_priority() noexcept {
#if defined(__linux__) && defined(SCHED_BATCH)
        struct sched_param sp{};
        sp.sched_priority = 0;
        (void)::pthread_setschedparam(::pthread_self(), SCHED_BATCH, &sp);
#endif
    }

    void run_loop() {
        lower_thread_priority();
        poll_once();
        std::unique_lock<std::mutex> lock(mu_);
        while (!stop_requested_) {
            cv_.wait_for(lock, interval_, [this]() { return stop_requested_; });
            if (stop_requested_) break;
            lock.unlock();
            poll_once();
            lock.lock();
        }
        running_.store(false, std::memory_order_release);
    }

    HostTableResidency&       residency_;
    std::mutex                mu_;
    std::condition_variable   cv_;
    bool                      stop_requested_ = false;
    std::chrono::milliseconds interval_{30000};
    std::thread               thread_;

    std::atomic<bool>     running_{false};
    std::atomic<uint64_t> resident_bytes_{0ull};
    std::atomic<uint64_t> total_bytes_{0ull};
    std::atomic<uint64_t> locked_bytes_{0ull};
    std::atomic<uint64_t> rewarm_events_{0ull};
    std::atomic<uint64_t> rewarmed_chunks_{0ull};
    std::atomic<uint64_t> audit_cycles_{0ull};
    std::atomic<bool>     keeper_attached_{false};
};

}  // namespace banz::engram
