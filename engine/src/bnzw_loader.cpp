// SPDX-License-Identifier: Apache-2.0
// Clean-room C++20 streaming `.bnzw` weight loader implementation for Banz F1 Engine.
// 64 MiB double-buffered host staging + 4-thread `pread` pool -> Direct-SCAL async PDMA H2D
// into ONE contiguous HBM arena (zero Synapse runtime, zero extra weight copies).
#include "banz/bnzw_loader.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <fstream>
#include <iomanip>
#include <map>
#include <memory>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <thread>
#include <utility>
#include <variant>

#if defined(_WIN32)
#include <io.h>
#include <fcntl.h>
#include <sys/stat.h>
#else
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace ge {

namespace {

inline uint64_t align_up_u64(uint64_t v, uint64_t align) noexcept {
    return (v + align - 1ull) & ~(align - 1ull);
}

inline uint64_t fnv1a_update(uint64_t h, const uint8_t* p, size_t n) noexcept {
    for (size_t i = 0; i < n; ++i) {
        h ^= static_cast<uint64_t>(p[i]);
        h *= 0x100000001B3ull;
    }
    return h;
}

// Standard IEEE 802.3 CRC-32 (reflected polynomial 0xEDB88320, slice-by-8), byte-exact with zlib.crc32.
struct Crc32Tables {
    uint32_t t[8][256]{};
    Crc32Tables() noexcept {
        for (uint32_t i = 0u; i < 256u; ++i) {
            uint32_t c = i;
            for (int k = 0; k < 8; ++k) {
                c = (c & 1u) ? (0xEDB88320u ^ (c >> 1u)) : (c >> 1u);
            }
            t[0][i] = c;
        }
        for (size_t s = 1u; s < 8u; ++s) {
            for (uint32_t i = 0u; i < 256u; ++i) {
                const uint32_t prev = t[s - 1u][i];
                t[s][i] = (prev >> 8u) ^ t[0][prev & 0xFFu];
            }
        }
    }
};

const Crc32Tables& crc32_tables() noexcept {
    static const Crc32Tables kTables{};
    return kTables;
}

std::string format_hex_u32(uint32_t v) {
    char buf[16];
    std::snprintf(buf, sizeof(buf), "0x%08x", v);
    return std::string(buf);
}

inline void set_err(std::string* err_msg, const std::string& msg) {
    if (err_msg) *err_msg = msg;
}

inline bool env_flag_enabled(const char* name) noexcept {
    const char* v = std::getenv(name);
    if (!v || !*v) return false;
    return std::strcmp(v, "1") == 0 ||
           std::strcmp(v, "true") == 0 ||
           std::strcmp(v, "TRUE") == 0 ||
           std::strcmp(v, "yes") == 0 ||
           std::strcmp(v, "YES") == 0;
}

// 32x32 GF(2) matrix-vector product for reflected IEEE CRC-32 linear zero-extension operator.
inline uint32_t gf2_mat_vec(const std::array<uint32_t, 32>& mat, uint32_t vec) noexcept {
    uint32_t sum = 0u;
    size_t row = 0u;
    while (vec != 0u) {
        if ((vec & 1u) != 0u) sum ^= mat[row];
        vec >>= 1u;
        ++row;
    }
    return sum;
}

inline void gf2_mat_square(std::array<uint32_t, 32>& dst,
                           const std::array<uint32_t, 32>& src) noexcept {
    for (size_t i = 0u; i < 32u; ++i) {
        dst[i] = gf2_mat_vec(src, src[i]);
    }
}

struct CrcSliceTask {
    size_t   item_idx    = 0u;
    uint64_t rel_off     = 0ull;
    size_t   len         = 0u;
    uint32_t partial_crc = 0u;
};

std::string parent_directory(const std::string& p) {
    const size_t pos = p.find_last_of("/\\");
    if (pos == std::string::npos) return ".";
    return p.substr(0, pos);
}

// -----------------------------------------------------------------------------
// Page-aligned host staging buffer RAII helper
// -----------------------------------------------------------------------------

struct AlignedHostBuf {
    uint8_t* ptr   = nullptr;
    uint64_t bytes = 0ull;

    AlignedHostBuf() = default;
    ~AlignedHostBuf() { free_buf(); }
    AlignedHostBuf(const AlignedHostBuf&) = delete;
    AlignedHostBuf& operator=(const AlignedHostBuf&) = delete;

    bool alloc(uint64_t nbytes, uint64_t alignment = 4096ull) {
        free_buf();
        if (nbytes == 0) return false;
        const uint64_t sz = align_up_u64(nbytes, alignment);
#if defined(_WIN32)
        ptr = static_cast<uint8_t*>(_aligned_malloc(static_cast<size_t>(sz), static_cast<size_t>(alignment)));
        if (!ptr) return false;
#else
        void* raw = nullptr;
        if (posix_memalign(&raw, static_cast<size_t>(alignment), static_cast<size_t>(sz)) != 0 || !raw) {
            return false;
        }
        ptr = static_cast<uint8_t*>(raw);
#endif
        bytes = sz;
        return true;
    }

    void free_buf() noexcept {
        if (!ptr) return;
#if defined(_WIN32)
        _aligned_free(ptr);
#else
        std::free(ptr);
#endif
        ptr = nullptr;
        bytes = 0ull;
    }
};

// -----------------------------------------------------------------------------
// Persistent 4-thread POSIX `pread` pool (zero mmap page-fault overhead!)
// -----------------------------------------------------------------------------

bool pread_exact_loop(int fd, uint8_t* dst, uint64_t len, uint64_t offset, std::mutex* win_mu) {
    uint64_t done = 0;
    while (done < len) {
#if defined(_WIN32)
        std::lock_guard<std::mutex> lk(*win_mu);
        if (_lseeki64(fd, static_cast<__int64>(offset + done), SEEK_SET) < 0) return false;
        const unsigned int chunk = static_cast<unsigned int>(std::min<uint64_t>(len - done, 16ull << 20));
        const int r = _read(fd, dst + done, chunk);
        if (r <= 0) return false;
        done += static_cast<uint64_t>(r);
#else
        (void)win_mu;
        const ssize_t r = ::pread(fd, dst + done, static_cast<size_t>(len - done),
                                  static_cast<off_t>(offset + done));
        if (r < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (r == 0) return false;
        done += static_cast<uint64_t>(r);
#endif
    }
    return true;
}

class PreadPool {
public:
    explicit PreadPool(size_t num_threads)
        : nthreads_(std::clamp<size_t>(num_threads, 1u, kBnzwMaxPreadJobs)) {
        workers_.reserve(nthreads_);
        for (size_t i = 0; i < nthreads_; ++i) {
            workers_.emplace_back([this, i]() { worker_loop(i); });
        }
    }

    ~PreadPool() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            stop_ = true;
        }
        cv_work_.notify_all();
        for (auto& t : workers_) {
            if (t.joinable()) t.join();
        }
    }

    PreadPool(const PreadPool&) = delete;
    PreadPool& operator=(const PreadPool&) = delete;

    size_t num_threads() const noexcept { return nthreads_; }

    bool read_parallel(int fd, uint8_t* dst, uint64_t len, uint64_t file_offset) {
        if (len == 0) return true;
        // For tiny transfers (< 256 KiB) or single thread, read inline to avoid wakeup jitter
        if (nthreads_ == 1 || len < (256ull << 10)) {
            return pread_exact_loop(fd, dst, len, file_offset, &win_io_mu_);
        }

        {
            std::lock_guard<std::mutex> lk(mu_);
            mode_       = Mode::Pread;
            cur_fd_     = fd;
            cur_dst_    = dst;
            cur_len_    = len;
            cur_offset_ = file_offset;
            cur_ok_.store(true, std::memory_order_relaxed);
            remaining_ = nthreads_;
            ++epoch_;
        }
        cv_work_.notify_all();

        std::unique_lock<std::mutex> lk(mu_);
        cv_done_.wait(lk, [this]() { return remaining_ == 0; });
        return cur_ok_.load(std::memory_order_acquire);
    }

    void run_crc_tasks(const uint8_t* data, std::vector<CrcSliceTask>& tasks) {
        if (tasks.empty()) return;
        if (nthreads_ == 1 || tasks.size() == 1u) {
            for (auto& t : tasks) {
                t.partial_crc = bnzw_crc32_update(0u, data + t.rel_off, t.len);
            }
            return;
        }
        {
            std::lock_guard<std::mutex> lk(mu_);
            mode_          = Mode::Crc;
            cur_crc_data_  = data;
            cur_crc_tasks_ = tasks.data();
            cur_crc_count_ = tasks.size();
            next_crc_task_.store(0u, std::memory_order_relaxed);
            remaining_ = nthreads_;
            ++epoch_;
        }
        cv_work_.notify_all();

        std::unique_lock<std::mutex> lk(mu_);
        cv_done_.wait(lk, [this]() { return remaining_ == 0; });
    }

    uint32_t crc32_chunk_parallel(uint32_t seed, const uint8_t* data, size_t len) {
        if (!data || len == 0u) return seed;
        if (nthreads_ == 1u || len < (256ull << 10)) {
            return bnzw_crc32_update(seed, data, len);
        }
        const size_t parts = std::min<size_t>(nthreads_ * 2u, (len + (128u << 10) - 1u) / (128u << 10));
        const size_t step  = (len + parts - 1u) / parts;
        std::vector<CrcSliceTask> tasks;
        tasks.reserve(parts);
        for (size_t off = 0u; off < len; off += step) {
            const size_t n = std::min(step, len - off);
            tasks.push_back(CrcSliceTask{0u, static_cast<uint64_t>(off), n, 0u});
        }
        run_crc_tasks(data, tasks);
        uint32_t acc = seed;
        for (const auto& t : tasks) {
            acc = bnzw_crc32_combine(acc, t.partial_crc, static_cast<uint64_t>(t.len));
        }
        return acc;
    }

private:
    enum class Mode : uint8_t { Pread = 0, Crc = 1 };

    void worker_loop(size_t tid) {
        uint64_t seen_epoch = 0;
        for (;;) {
            Mode           mode      = Mode::Pread;
            int            fd        = -1;
            uint8_t*       dst       = nullptr;
            uint64_t       len       = 0;
            uint64_t       off       = 0;
            const uint8_t* crc_data  = nullptr;
            CrcSliceTask*  crc_tasks = nullptr;
            size_t         crc_count = 0u;
            {
                std::unique_lock<std::mutex> lk(mu_);
                cv_work_.wait(lk, [this, seen_epoch]() { return stop_ || epoch_ != seen_epoch; });
                if (stop_) return;
                seen_epoch = epoch_;
                mode       = mode_;
                fd         = cur_fd_;
                dst        = cur_dst_;
                len        = cur_len_;
                off        = cur_offset_;
                crc_data   = cur_crc_data_;
                crc_tasks  = cur_crc_tasks_;
                crc_count  = cur_crc_count_;
            }

            if (mode == Mode::Pread) {
                const uint64_t slice = align_up_u64((len + nthreads_ - 1u) / nthreads_, 4096ull);
                const uint64_t beg   = static_cast<uint64_t>(tid) * slice;
                if (beg < len) {
                    const uint64_t n = std::min(slice, len - beg);
                    if (!pread_exact_loop(fd, dst + beg, n, off + beg, &win_io_mu_)) {
                        cur_ok_.store(false, std::memory_order_release);
                    }
                }
            } else {
                for (;;) {
                    const size_t idx = next_crc_task_.fetch_add(1u, std::memory_order_relaxed);
                    if (idx >= crc_count) break;
                    CrcSliceTask& t = crc_tasks[idx];
                    t.partial_crc = bnzw_crc32_update(0u, crc_data + t.rel_off, t.len);
                }
            }

            std::lock_guard<std::mutex> lk(mu_);
            if (--remaining_ == 0) {
                cv_done_.notify_one();
            }
        }
    }

    size_t                   nthreads_ = kBnzwDefaultPreadJobs;
    std::vector<std::thread> workers_;
    std::mutex               mu_;
    std::mutex               win_io_mu_;
    std::condition_variable  cv_work_;
    std::condition_variable  cv_done_;
    bool                     stop_          = false;
    uint64_t                 epoch_         = 0;
    size_t                   remaining_     = 0;
    Mode                     mode_          = Mode::Pread;
    int                      cur_fd_        = -1;
    uint8_t*                 cur_dst_       = nullptr;
    uint64_t                 cur_len_       = 0;
    uint64_t                 cur_offset_    = 0;
    const uint8_t*           cur_crc_data_  = nullptr;
    CrcSliceTask*            cur_crc_tasks_ = nullptr;
    size_t                   cur_crc_count_ = 0u;
    std::atomic<size_t>      next_crc_task_{0u};
    std::atomic<bool>        cur_ok_{true};
};

// Optional O_DIRECT reader with 4 KiB alignment shifting & automatic buffered fallback.
class OptionalDirectFd {
public:
    OptionalDirectFd(const std::string& path, bool request_odirect) noexcept {
#if !defined(_WIN32) && defined(O_DIRECT)
        if (request_odirect) {
            direct_fd_ = ::open(path.c_str(), O_RDONLY | O_DIRECT | O_CLOEXEC);
        }
#else
        (void)path;
        (void)request_odirect;
#endif
    }

    ~OptionalDirectFd() noexcept { close_direct(); }
    OptionalDirectFd(const OptionalDirectFd&) = delete;
    OptionalDirectFd& operator=(const OptionalDirectFd&) = delete;

    bool active() const noexcept { return direct_fd_ >= 0; }
    bool ever_used() const noexcept { return used_direct_; }
    uint64_t extra_stage_bytes() const noexcept { return (direct_fd_ >= 0) ? 8192ull : 0ull; }

    bool read(PreadPool& pool,
              int buffered_fd,
              uint64_t file_size,
              uint8_t* stage_ptr,
              uint64_t stage_cap,
              uint64_t len,
              uint64_t file_offset,
              uint64_t& out_shift) {
        out_shift = 0ull;
#if !defined(_WIN32) && defined(O_DIRECT)
        if (direct_fd_ >= 0 && len > 0ull &&
            (reinterpret_cast<uintptr_t>(stage_ptr) & 4095u) == 0u) {
            const uint64_t shift       = file_offset & 4095ull;
            const uint64_t aligned_off = file_offset - shift;
            const uint64_t aligned_len = align_up_u64(shift + len, 4096ull);
            if (aligned_len <= stage_cap &&
                aligned_off <= file_size &&
                aligned_len <= file_size - aligned_off) {
                if (pool.read_parallel(direct_fd_, stage_ptr, aligned_len, aligned_off)) {
                    out_shift    = shift;
                    used_direct_ = true;
                    return true;
                }
                // Filesystem/alignment rejected O_DIRECT (e.g. tmpfs/EINVAL): degrade cleanly to buffered.
                close_direct();
            }
        }
#else
        (void)file_size;
        (void)stage_cap;
#endif
        return pool.read_parallel(buffered_fd, stage_ptr, len, file_offset);
    }

private:
    void close_direct() noexcept {
#if !defined(_WIN32)
        if (direct_fd_ >= 0) {
            ::close(direct_fd_);
            direct_fd_ = -1;
        }
#endif
    }

    int  direct_fd_   = -1;
    bool used_direct_ = false;
};

// -----------------------------------------------------------------------------
// Zero-dependency recursive-descent JSON parser for `.bnzw` embedded TOC
// -----------------------------------------------------------------------------

struct JsonVal {
    using Array  = std::vector<JsonVal>;
    using Object = std::map<std::string, JsonVal>;
    std::variant<std::nullptr_t, bool, int64_t, double, std::string, Array, Object> v = nullptr;

    bool is_bool() const noexcept { return std::holds_alternative<bool>(v); }
    bool is_int() const noexcept { return std::holds_alternative<int64_t>(v); }
    bool is_string() const noexcept { return std::holds_alternative<std::string>(v); }
    bool is_array() const noexcept { return std::holds_alternative<Array>(v); }
    bool is_object() const noexcept { return std::holds_alternative<Object>(v); }

    bool as_bool(bool def = false) const noexcept {
        if (auto* p = std::get_if<bool>(&v)) return *p;
        return def;
    }
    int64_t as_i64(int64_t def = 0) const noexcept {
        if (auto* p = std::get_if<int64_t>(&v)) return *p;
        if (auto* d = std::get_if<double>(&v)) return static_cast<int64_t>(*d);
        return def;
    }
    uint64_t as_u64(uint64_t def = 0) const noexcept {
        const int64_t x = as_i64(-1);
        return x >= 0 ? static_cast<uint64_t>(x) : def;
    }
    uint64_t as_u64_strict(const char* field) const {
        const auto* p = std::get_if<int64_t>(&v);
        if (!p) {
            throw std::runtime_error(std::string("bnzw_loader: field '") + field + "' must be a non-negative integer");
        }
        if (*p < 0) {
            throw std::runtime_error(std::string("bnzw_loader: field '") + field + "' must not be negative");
        }
        return static_cast<uint64_t>(*p);
    }
    double as_f64(double def = 0.0) const noexcept {
        if (auto* d = std::get_if<double>(&v)) return *d;
        if (auto* p = std::get_if<int64_t>(&v)) return static_cast<double>(*p);
        return def;
    }
    std::string as_str(const std::string& def = "") const {
        if (auto* s = std::get_if<std::string>(&v)) return *s;
        return def;
    }
    const Array& as_arr() const { return std::get<Array>(v); }
    const Object& as_obj() const { return std::get<Object>(v); }

    const JsonVal* get(const std::string& key) const noexcept {
        if (!is_object()) return nullptr;
        const auto& obj = as_obj();
        auto it = obj.find(key);
        return it == obj.end() ? nullptr : &it->second;
    }
};

class JsonParser {
public:
    JsonParser(const char* data, size_t len) : p_(data), end_(data + len) {}

    JsonVal parse() {
        skip_ws();
        JsonVal val = parse_value();
        skip_ws();
        if (p_ != end_) {
            throw std::runtime_error("bnzw_loader: trailing bytes after JSON TOC");
        }
        return val;
    }

private:
    const char* p_;
    const char* end_;
    size_t      depth_ = 0u;

    struct DepthGuard {
        size_t& d;
        explicit DepthGuard(size_t& depth) : d(depth) {
            if (++d > kBnzwMaxJsonDepth) {
                throw std::runtime_error("bnzw_loader: JSON TOC recursion depth exceeds limit (32)");
            }
        }
        ~DepthGuard() { --d; }
    };

    void skip_ws() noexcept {
        while (p_ < end_ && (*p_ == ' ' || *p_ == '\t' || *p_ == '\n' || *p_ == '\r')) ++p_;
    }

    char peek() const {
        if (p_ >= end_) throw std::runtime_error("bnzw_loader: unexpected EOF in JSON TOC");
        return *p_;
    }

    char take() {
        char c = peek();
        ++p_;
        return c;
    }

    JsonVal parse_value() {
        skip_ws();
        const char c = peek();
        if (c == '{') return parse_object();
        if (c == '[') return parse_array();
        if (c == '"') return JsonVal{parse_string()};
        if (c == 't' || c == 'f') return parse_bool();
        if (c == 'n') return parse_null();
        if (c == '-' || (c >= '0' && c <= '9')) return parse_number();
        throw std::runtime_error(std::string("bnzw_loader: unexpected JSON char '") + c + "'");
    }

    JsonVal parse_object() {
        DepthGuard guard(depth_);
        take();  // '{'
        JsonVal::Object obj;
        skip_ws();
        if (peek() == '}') {
            take();
            return JsonVal{std::move(obj)};
        }
        for (;;) {
            skip_ws();
            std::string key = parse_string();
            skip_ws();
            if (take() != ':') throw std::runtime_error("bnzw_loader: expected ':' in JSON object");
            JsonVal val = parse_value();
            if (!obj.emplace(std::move(key), std::move(val)).second) {
                throw std::runtime_error("bnzw_loader: duplicate key in JSON TOC object");
            }
            skip_ws();
            const char c = take();
            if (c == '}') break;
            if (c != ',') throw std::runtime_error("bnzw_loader: expected ',' or '}' in JSON object");
        }
        return JsonVal{std::move(obj)};
    }

    JsonVal parse_array() {
        DepthGuard guard(depth_);
        take();  // '['
        JsonVal::Array arr;
        skip_ws();
        if (peek() == ']') {
            take();
            return JsonVal{std::move(arr)};
        }
        for (;;) {
            arr.push_back(parse_value());
            skip_ws();
            const char c = take();
            if (c == ']') break;
            if (c != ',') throw std::runtime_error("bnzw_loader: expected ',' or ']' in JSON array");
        }
        return JsonVal{std::move(arr)};
    }

    std::string parse_string() {
        if (take() != '"') throw std::runtime_error("bnzw_loader: expected '\"' in JSON string");
        std::string out;
        while (p_ < end_) {
            const char c = take();
            if (c == '"') return out;
            if (c == '\\') {
                const char e = take();
                switch (e) {
                    case '"':  out.push_back('"');  break;
                    case '\\': out.push_back('\\'); break;
                    case '/':  out.push_back('/');  break;
                    case 'b':  out.push_back('\b'); break;
                    case 'f':  out.push_back('\f'); break;
                    case 'n':  out.push_back('\n'); break;
                    case 'r':  out.push_back('\r'); break;
                    case 't':  out.push_back('\t'); break;
                    case 'u': {
                        if (end_ - p_ < 4) throw std::runtime_error("bnzw_loader: truncated \\u escape");
                        unsigned code = 0;
                        for (int i = 0; i < 4; ++i) {
                            const char h = take();
                            code <<= 4;
                            if (h >= '0' && h <= '9') code |= static_cast<unsigned>(h - '0');
                            else if (h >= 'a' && h <= 'f') code |= static_cast<unsigned>(10 + h - 'a');
                            else if (h >= 'A' && h <= 'F') code |= static_cast<unsigned>(10 + h - 'A');
                            else throw std::runtime_error("bnzw_loader: bad hex in \\u escape");
                        }
                        if (code < 0x80u) out.push_back(static_cast<char>(code));
                        else out.push_back('?');
                        break;
                    }
                    default:
                        throw std::runtime_error("bnzw_loader: invalid JSON escape");
                }
            } else {
                out.push_back(c);
            }
        }
        throw std::runtime_error("bnzw_loader: unterminated JSON string");
    }

    JsonVal parse_bool() {
        if (end_ - p_ >= 4 && std::memcmp(p_, "true", 4) == 0) {
            p_ += 4;
            return JsonVal{true};
        }
        if (end_ - p_ >= 5 && std::memcmp(p_, "false", 5) == 0) {
            p_ += 5;
            return JsonVal{false};
        }
        throw std::runtime_error("bnzw_loader: invalid JSON boolean");
    }

    JsonVal parse_null() {
        if (end_ - p_ >= 4 && std::memcmp(p_, "null", 4) == 0) {
            p_ += 4;
            return JsonVal{nullptr};
        }
        throw std::runtime_error("bnzw_loader: invalid JSON null");
    }

    JsonVal parse_number() {
        const char* start = p_;
        bool is_float = false;
        if (*p_ == '-') ++p_;
        while (p_ < end_ && *p_ >= '0' && *p_ <= '9') ++p_;
        if (p_ < end_ && *p_ == '.') {
            is_float = true;
            ++p_;
            while (p_ < end_ && *p_ >= '0' && *p_ <= '9') ++p_;
        }
        if (p_ < end_ && (*p_ == 'e' || *p_ == 'E')) {
            is_float = true;
            ++p_;
            if (p_ < end_ && (*p_ == '+' || *p_ == '-')) ++p_;
            while (p_ < end_ && *p_ >= '0' && *p_ <= '9') ++p_;
        }
        const std::string token(start, static_cast<size_t>(p_ - start));
        if (is_float) {
            return JsonVal{std::stod(token)};
        }
        return JsonVal{static_cast<int64_t>(std::stoll(token))};
    }
};

std::vector<int64_t> parse_shape_arr_strict(const JsonVal* arr, const char* field, bool required) {
    std::vector<int64_t> shape;
    if (!arr) {
        if (required) {
            throw std::runtime_error(std::string("bnzw_loader: missing required '") + field + "' array");
        }
        return shape;
    }
    if (!arr->is_array()) {
        throw std::runtime_error(std::string("bnzw_loader: '") + field + "' must be an array");
    }
    shape.reserve(arr->as_arr().size());
    for (const auto& elem : arr->as_arr()) {
        const uint64_t d = elem.as_u64_strict(field);
        if (d > static_cast<uint64_t>(std::numeric_limits<int64_t>::max())) {
            throw std::runtime_error(std::string("bnzw_loader: '") + field + "' dimension overflow");
        }
        shape.push_back(static_cast<int64_t>(d));
    }
    return shape;
}

void parse_optional_crc32(const JsonVal* v, bool& has_crc, uint32_t& out_crc) {
    has_crc = false;
    out_crc = 0u;
    if (!v) return;
    if (v->is_int()) {
        const int64_t x = v->as_i64(-1);
        if (x < 0 || x > 0xFFFFFFFFLL) {
            throw std::runtime_error("bnzw_loader: invalid integer crc32 in TOC");
        }
        has_crc = true;
        out_crc = static_cast<uint32_t>(x);
        return;
    }
    if (v->is_string()) {
        const std::string s = v->as_str();
        size_t pos = 0u;
        if (s.size() >= 2u && s[0] == '0' && (s[1] == 'x' || s[1] == 'X')) {
            pos = 2u;
        }
        if (pos >= s.size() || (s.size() - pos) > 8u) {
            throw std::runtime_error("bnzw_loader: malformed hex crc32 string '" + s + "'");
        }
        uint32_t acc = 0u;
        for (size_t i = pos; i < s.size(); ++i) {
            const char c = s[i];
            acc <<= 4u;
            if (c >= '0' && c <= '9') acc |= static_cast<uint32_t>(c - '0');
            else if (c >= 'a' && c <= 'f') acc |= static_cast<uint32_t>(10 + (c - 'a'));
            else if (c >= 'A' && c <= 'F') acc |= static_cast<uint32_t>(10 + (c - 'A'));
            else throw std::runtime_error("bnzw_loader: invalid hex char in crc32 '" + s + "'");
        }
        has_crc = true;
        out_crc = acc;
        return;
    }
    throw std::runtime_error("bnzw_loader: 'crc32' field must be hex string or uint32");
}

uint64_t require_u64_field(const JsonVal& obj, const char* key) {
    const JsonVal* v = obj.get(key);
    if (!v) {
        throw std::runtime_error(std::string("bnzw_loader: missing required integer field '") + key + "'");
    }
    return v->as_u64_strict(key);
}

// Parallel streaming per-tensor IEEE CRC-32 verifier used during full-arena AND subset HBM loads.
// Splits overlapping tensor slices dynamically across `PreadPool` workers and combines partial
// CRCs via exact GF(2) matrix-squaring (`bnzw_crc32_combine`) so both 64K-tensor chunks and
// single multi-hundred-MiB tensors scale across all `pread_threads`.
struct StreamingCrcVerifier {
    struct Item {
        uint64_t    offset       = 0ull;
        uint64_t    end          = 0ull;
        uint32_t    expected_crc = 0u;
        uint32_t    running_crc  = 0u;
        bool        started      = false;
        const char* name         = nullptr;
    };
    std::vector<Item>         items;
    std::vector<CrcSliceTask> tasks;
    size_t                    cursor = 0u;
    bool                      active = false;

    void init(const std::vector<BnzwTensorEntry>& tensors) {
        items.clear();
        cursor = 0u;
        active = false;
        items.reserve(tensors.size());
        for (const auto& e : tensors) {
            if (!e.has_crc32) continue;
            items.push_back(Item{e.offset, e.offset + e.nbytes, e.crc32, 0u, false, e.name.c_str()});
        }
        finalize_init();
    }

    void init_subset(const std::vector<const BnzwTensorEntry*>& subset) {
        items.clear();
        cursor = 0u;
        active = false;
        items.reserve(subset.size());
        for (const BnzwTensorEntry* ep : subset) {
            if (!ep || !ep->has_crc32) continue;
            items.push_back(Item{ep->offset, ep->offset + ep->nbytes, ep->crc32, 0u, false, ep->name.c_str()});
        }
        finalize_init();
    }

    void finalize_init() {
        if (items.empty()) return;
        std::sort(items.begin(), items.end(), [](const Item& a, const Item& b) {
            return a.offset < b.offset;
        });
        active = true;
    }

    bool check_zero_byte(Item& it, std::string* err_msg) const {
        if (it.running_crc != it.expected_crc) {
            set_err(err_msg, std::string("bnzw_loader: CRC32 mismatch for ") + it.name +
                                 " (got " + format_hex_u32(it.running_crc) +
                                 ", expected " + format_hex_u32(it.expected_crc) + ")");
            return false;
        }
        return true;
    }

    bool consume(uint64_t chunk_off,
                 const uint8_t* data,
                 uint64_t len,
                 PreadPool* pool,
                 std::string* err_msg) {
        if (!active) return true;
        const uint64_t chunk_end = chunk_off + len;

        // First flush any leading zero-byte tensors positioned at or before chunk_end.
        while (cursor < items.size() && items[cursor].offset == items[cursor].end &&
               items[cursor].offset <= chunk_end) {
            if (!check_zero_byte(items[cursor], err_msg)) return false;
            ++cursor;
        }

        // Identify contiguous overlapping span [cursor, scan_end) and measure total bytes.
        size_t scan_end = cursor;
        uint64_t overlap_bytes = 0ull;
        while (scan_end < items.size()) {
            const Item& it = items[scan_end];
            if (it.offset == it.end) {
                if (it.offset > chunk_end) break;
                ++scan_end;
                continue;
            }
            if (it.offset >= chunk_end) break;
            if (it.end > chunk_off) {
                const uint64_t lo = std::max(chunk_off, it.offset);
                const uint64_t hi = std::min(chunk_end, it.end);
                overlap_bytes += (hi - lo);
            }
            ++scan_end;
        }

        const bool use_parallel = (pool != nullptr) &&
                                  (pool->num_threads() > 1u) &&
                                  (overlap_bytes >= (128ull << 10));

        if (!use_parallel) {
            while (cursor < scan_end) {
                Item& it = items[cursor];
                if (it.offset == it.end) {
                    if (!check_zero_byte(it, err_msg)) return false;
                    ++cursor;
                    continue;
                }
                if (it.end <= chunk_off) {
                    // Should not happen when runs cover all initialized tensors; fail closed on skipped item.
                    set_err(err_msg, std::string("bnzw_loader: skipped unverified tensor ") + it.name);
                    return false;
                }
                const uint64_t lo = std::max(chunk_off, it.offset);
                const uint64_t hi = std::min(chunk_end, it.end);
                it.running_crc = bnzw_crc32_update(
                    it.running_crc, data + (lo - chunk_off), static_cast<size_t>(hi - lo));
                it.started = true;
                if (hi == it.end) {
                    if (it.running_crc != it.expected_crc) {
                        set_err(err_msg, std::string("bnzw_loader: CRC32 mismatch for ") + it.name +
                                             " (got " + format_hex_u32(it.running_crc) +
                                             ", expected " + format_hex_u32(it.expected_crc) + ")");
                        return false;
                    }
                    ++cursor;
                } else {
                    break; // Spans into next staged chunk
                }
            }
            return true;
        }

        // Parallel sub-slice decomposition across PreadPool workers + GF(2) crc32_combine.
        tasks.clear();
        const uint64_t nworkers = static_cast<uint64_t>(pool->num_threads());
        const uint64_t target   = std::max<uint64_t>(
            64ull << 10, (overlap_bytes + (nworkers * 2ull) - 1ull) / (nworkers * 2ull));

        for (size_t i = cursor; i < scan_end; ++i) {
            const Item& it = items[i];
            if (it.offset == it.end) continue;
            if (it.end <= chunk_off) {
                set_err(err_msg, std::string("bnzw_loader: skipped unverified tensor ") + it.name);
                return false;
            }
            const uint64_t lo = std::max(chunk_off, it.offset);
            const uint64_t hi = std::min(chunk_end, it.end);
            for (uint64_t p = lo; p < hi; p += target) {
                const uint64_t seg = std::min(target, hi - p);
                tasks.push_back(CrcSliceTask{i, p - chunk_off, static_cast<size_t>(seg), 0u});
            }
        }

        pool->run_crc_tasks(data, tasks);

        for (const CrcSliceTask& t : tasks) {
            Item& it = items[t.item_idx];
            if (!it.started) {
                it.running_crc = t.partial_crc;
                it.started     = true;
            } else {
                it.running_crc = bnzw_crc32_combine(
                    it.running_crc, t.partial_crc, static_cast<uint64_t>(t.len));
            }
        }

        while (cursor < scan_end) {
            Item& it = items[cursor];
            if (it.offset == it.end) {
                if (!check_zero_byte(it, err_msg)) return false;
                ++cursor;
                continue;
            }
            if (chunk_end >= it.end) {
                if (it.running_crc != it.expected_crc) {
                    set_err(err_msg, std::string("bnzw_loader: CRC32 mismatch for ") + it.name +
                                         " (got " + format_hex_u32(it.running_crc) +
                                         ", expected " + format_hex_u32(it.expected_crc) + ")");
                    return false;
                }
                ++cursor;
            } else {
                break; // Spans into next staged chunk
            }
        }
        return true;
    }

    bool finish(std::string* err_msg) {
        if (!active) return true;
        while (cursor < items.size() && items[cursor].offset == items[cursor].end) {
            if (!check_zero_byte(items[cursor], err_msg)) return false;
            ++cursor;
        }
        if (cursor < items.size()) {
            set_err(err_msg, std::string("bnzw_loader: incomplete CRC32 stream; unverified tensor ") +
                                 items[cursor].name);
            return false;
        }
        return true;
    }
};

}  // namespace

// -----------------------------------------------------------------------------
// DType helpers
// -----------------------------------------------------------------------------

uint32_t bnzw_crc32_update(uint32_t crc, const uint8_t* data, size_t len) noexcept {
    if (!data || len == 0u) return crc;
    const auto& t = crc32_tables().t;
    uint32_t c = ~crc;
    while (len >= 8u) {
        const uint32_t lo = static_cast<uint32_t>(data[0]) |
                            (static_cast<uint32_t>(data[1]) << 8u) |
                            (static_cast<uint32_t>(data[2]) << 16u) |
                            (static_cast<uint32_t>(data[3]) << 24u);
        const uint32_t hi = static_cast<uint32_t>(data[4]) |
                            (static_cast<uint32_t>(data[5]) << 8u) |
                            (static_cast<uint32_t>(data[6]) << 16u) |
                            (static_cast<uint32_t>(data[7]) << 24u);
        c ^= lo;
        c = t[7][c & 0xFFu] ^
            t[6][(c >> 8u) & 0xFFu] ^
            t[5][(c >> 16u) & 0xFFu] ^
            t[4][(c >> 24u) & 0xFFu] ^
            t[3][hi & 0xFFu] ^
            t[2][(hi >> 8u) & 0xFFu] ^
            t[1][(hi >> 16u) & 0xFFu] ^
            t[0][(hi >> 24u) & 0xFFu];
        data += 8u;
        len -= 8u;
    }
    while (len > 0u) {
        c = t[0][(c ^ *data++) & 0xFFu] ^ (c >> 8u);
        --len;
    }
    return ~c;
}

uint32_t bnzw_crc32_combine(uint32_t crc1, uint32_t crc2, uint64_t len2) noexcept {
    if (len2 == 0ull) return crc1;
    if (crc1 == 0u) return crc2;

    // Reflected IEEE 802.3 CRC-32 polynomial (0xEDB88320): odd[i] = M^1(1 << i).
    std::array<uint32_t, 32> odd{};
    std::array<uint32_t, 32> even{};
    odd[0] = 0xEDB88320u;
    for (size_t i = 1u; i < 32u; ++i) {
        odd[i] = 1u << static_cast<uint32_t>(i - 1u);
    }
    gf2_mat_square(even, odd); // M^2 (2 zero bits)
    gf2_mat_square(odd, even); // M^4 (4 zero bits)

    // Binary exponentiation starting at M^8 (1 zero byte).
    while (len2 != 0ull) {
        gf2_mat_square(even, odd); // M^(8 * 2^(2k))
        if ((len2 & 1ull) != 0ull) {
            crc1 = gf2_mat_vec(even, crc1);
        }
        len2 >>= 1u;
        if (len2 == 0ull) break;

        gf2_mat_square(odd, even); // M^(8 * 2^(2k+1))
        if ((len2 & 1ull) != 0ull) {
            crc1 = gf2_mat_vec(odd, crc1);
        }
        len2 >>= 1u;
    }
    return crc1 ^ crc2;
}

uint32_t bnzw_crc32_parallel(uint32_t crc,
                             const uint8_t* data,
                             size_t len,
                             size_t num_threads) noexcept {
    if (!data || len == 0u) return crc;
    const size_t nthreads = std::clamp<size_t>(num_threads, 1u, kBnzwMaxPreadJobs);
    if (nthreads == 1u || len < (256u << 10)) {
        return bnzw_crc32_update(crc, data, len);
    }
    try {
        std::array<uint32_t, kBnzwMaxPreadJobs> partials{};
        std::array<size_t, kBnzwMaxPreadJobs>   lens{};
        std::vector<std::thread>                workers;
        workers.reserve(nthreads - 1u);

        const size_t step = (len + nthreads - 1u) / nthreads;
        size_t active_parts = 0u;
        for (size_t t = 0u; t < nthreads; ++t) {
            const size_t beg = t * step;
            if (beg >= len) break;
            const size_t n = std::min(step, len - beg);
            lens[t] = n;
            ++active_parts;
            if (t > 0u) {
                workers.emplace_back([data, beg, n, &partials, t]() noexcept {
                    partials[t] = bnzw_crc32_update(0u, data + beg, n);
                });
            }
        }
        partials[0] = bnzw_crc32_update(crc, data, lens[0]);
        for (auto& w : workers) {
            if (w.joinable()) w.join();
        }
        uint32_t acc = partials[0];
        for (size_t t = 1u; t < active_parts; ++t) {
            acc = bnzw_crc32_combine(acc, partials[t], static_cast<uint64_t>(lens[t]));
        }
        return acc;
    } catch (const std::exception&) {
        return bnzw_crc32_update(crc, data, len);
    }
}

uint32_t bnzw_dtype_bytes(BnzwDType dt) noexcept {
    switch (dt) {
        case BnzwDType::U8:
        case BnzwDType::I8:
        case BnzwDType::BOOL:
        case BnzwDType::F8_E4M3:
        case BnzwDType::F8_E4M3FNUZ:
        case BnzwDType::F8_E5M2:
        case BnzwDType::F8_E8M0:
            return 1u;
        case BnzwDType::I16:
        case BnzwDType::U16:
        case BnzwDType::F16:
        case BnzwDType::BF16:
            return 2u;
        case BnzwDType::I32:
        case BnzwDType::U32:
        case BnzwDType::F32:
            return 4u;
        case BnzwDType::I64:
        case BnzwDType::U64:
        case BnzwDType::F64:
            return 8u;
    }
    return 1u;
}

BnzwDType bnzw_parse_dtype(const std::string& s) {
    if (s == "U8")      return BnzwDType::U8;
    if (s == "I8")      return BnzwDType::I8;
    if (s == "BOOL")    return BnzwDType::BOOL;
    if (s == "F8_E4M3")     return BnzwDType::F8_E4M3;
    if (s == "F8_E4M3FNUZ") return BnzwDType::F8_E4M3FNUZ;
    if (s == "F8_E5M2")     return BnzwDType::F8_E5M2;
    if (s == "F8_E8M0")     return BnzwDType::F8_E8M0;
    if (s == "I16")     return BnzwDType::I16;
    if (s == "U16")     return BnzwDType::U16;
    if (s == "F16")     return BnzwDType::F16;
    if (s == "BF16")    return BnzwDType::BF16;
    if (s == "I32")     return BnzwDType::I32;
    if (s == "U32")     return BnzwDType::U32;
    if (s == "F32")     return BnzwDType::F32;
    if (s == "I64")     return BnzwDType::I64;
    if (s == "U64")     return BnzwDType::U64;
    if (s == "F64")     return BnzwDType::F64;
    throw std::runtime_error("bnzw_loader: unsupported dtype '" + s + "'");
}

const char* bnzw_dtype_name(BnzwDType dt) noexcept {
    switch (dt) {
        case BnzwDType::U8:      return "U8";
        case BnzwDType::I8:      return "I8";
        case BnzwDType::BOOL:    return "BOOL";
        case BnzwDType::F8_E4M3:     return "F8_E4M3";
        case BnzwDType::F8_E4M3FNUZ: return "F8_E4M3FNUZ";
        case BnzwDType::F8_E5M2:     return "F8_E5M2";
        case BnzwDType::F8_E8M0:     return "F8_E8M0";
        case BnzwDType::I16:     return "I16";
        case BnzwDType::U16:     return "U16";
        case BnzwDType::F16:     return "F16";
        case BnzwDType::BF16:    return "BF16";
        case BnzwDType::I32:     return "I32";
        case BnzwDType::U32:     return "U32";
        case BnzwDType::F32:     return "F32";
        case BnzwDType::I64:     return "I64";
        case BnzwDType::U64:     return "U64";
        case BnzwDType::F64:     return "F64";
    }
    return "U8";
}

// -----------------------------------------------------------------------------
// BnzwHbmResident RAII
// -----------------------------------------------------------------------------

BnzwHbmResident::~BnzwHbmResident() { release(); }

BnzwHbmResident::BnzwHbmResident(BnzwHbmResident&& other) noexcept
    : card(other.card),
      hbm_arena(other.hbm_arena),
      weights(std::move(other.weights)),
      stats(std::move(other.stats)) {
    other.card = nullptr;
    other.hbm_arena = HbmAlloc{};
}

BnzwHbmResident& BnzwHbmResident::operator=(BnzwHbmResident&& other) noexcept {
    if (this != &other) {
        release();
        card = other.card;
        hbm_arena = other.hbm_arena;
        weights = std::move(other.weights);
        stats = std::move(other.stats);
        other.card = nullptr;
        other.hbm_arena = HbmAlloc{};
    }
    return *this;
}

void BnzwHbmResident::release() noexcept {
    if (card && hbm_arena.valid()) {
        card->free_hbm(hbm_arena);
    }
    card = nullptr;
    hbm_arena = HbmAlloc{};
    weights.by_name.clear();
}

// -----------------------------------------------------------------------------
// BnzwHostTableMmap (Host-RAM Engram N-gram table reader)
// -----------------------------------------------------------------------------

BnzwHostTableMmap::~BnzwHostTableMmap() { close(); }

BnzwHostTableMmap::BnzwHostTableMmap(BnzwHostTableMmap&& other) noexcept
    : path_(std::move(other.path_)),
      fd_(other.fd_),
      base_(other.base_),
      size_(other.size_),
      fallback_buf_(std::move(other.fallback_buf_)) {
    other.fd_ = -1;
    other.base_ = nullptr;
    other.size_ = 0ull;
}

BnzwHostTableMmap& BnzwHostTableMmap::operator=(BnzwHostTableMmap&& other) noexcept {
    if (this != &other) {
        close();
        path_ = std::move(other.path_);
        fd_ = other.fd_;
        base_ = other.base_;
        size_ = other.size_;
        fallback_buf_ = std::move(other.fallback_buf_);
        other.fd_ = -1;
        other.base_ = nullptr;
        other.size_ = 0ull;
    }
    return *this;
}

bool BnzwHostTableMmap::open(const std::string& path, bool prefault_willneed, std::string* err_msg) {
    close();
    path_ = path;
#if defined(_WIN32)
    (void)prefault_willneed;
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs) {
        set_err(err_msg, "bnzw_loader: failed to open engram host table: " + path);
        return false;
    }
    const std::streamoff sz = ifs.tellg();
    if (sz <= 0) {
        set_err(err_msg, "bnzw_loader: empty engram host table: " + path);
        return false;
    }
    ifs.seekg(0, std::ios::beg);
    fallback_buf_.resize(static_cast<size_t>(sz));
    if (!ifs.read(reinterpret_cast<char*>(fallback_buf_.data()), sz)) {
        fallback_buf_.clear();
        set_err(err_msg, "bnzw_loader: failed to read engram host table: " + path);
        return false;
    }
    base_ = fallback_buf_.data();
    size_ = static_cast<uint64_t>(sz);
    return true;
#else
    fd_ = ::open(path.c_str(), O_RDONLY);
    if (fd_ < 0) {
        set_err(err_msg, "bnzw_loader: open(" + path + ") failed: " + std::strerror(errno));
        return false;
    }
    struct stat st{};
    if (::fstat(fd_, &st) != 0 || st.st_size <= 0) {
        set_err(err_msg, "bnzw_loader: fstat(" + path + ") failed or empty");
        close();
        return false;
    }
    size_ = static_cast<uint64_t>(st.st_size);
    void* mapped = ::mmap(nullptr, static_cast<size_t>(size_), PROT_READ, MAP_PRIVATE, fd_, 0);
    if (mapped == MAP_FAILED) {
        set_err(err_msg, "bnzw_loader: mmap(" + path + ") failed: " + std::strerror(errno));
        close();
        return false;
    }
    ::madvise(mapped, static_cast<size_t>(size_), prefault_willneed ? MADV_WILLNEED : MADV_RANDOM);
    base_ = static_cast<const uint8_t*>(mapped);
    return true;
#endif
}

void BnzwHostTableMmap::close() noexcept {
#if !defined(_WIN32)
    if (base_ && size_ > 0) {
        ::munmap(const_cast<uint8_t*>(base_), static_cast<size_t>(size_));
    }
    if (fd_ >= 0) {
        ::close(fd_);
        fd_ = -1;
    }
#endif
    fallback_buf_.clear();
    base_ = nullptr;
    size_ = 0ull;
    path_.clear();
}

// -----------------------------------------------------------------------------
// BnzwLoader
// -----------------------------------------------------------------------------

BnzwLoader::BnzwLoader(const std::string& path, bool sequential_hint) {
    std::string err;
    if (!open(path, sequential_hint, &err)) {
        throw std::runtime_error(err);
    }
}

BnzwLoader::~BnzwLoader() { close(); }

void BnzwLoader::close() noexcept {
    if (fd_ >= 0) {
#if defined(_WIN32)
        ::_close(fd_);
#else
        ::close(fd_);
#endif
        fd_ = -1;
    }
    is_open_ = false;
    file_size_ = 0ull;
    header_ = BnzwHeader{};
    manifest_ = BnzwManifest{};
    index_.clear();
    path_.clear();
}

bool BnzwLoader::read_exact_at(void* dst, uint64_t len, uint64_t file_offset, std::string* err_msg) const {
    if (fd_ < 0 || file_offset > file_size_ || len > file_size_ - file_offset) {
        set_err(err_msg, "bnzw_loader: read_exact_at out of bounds");
        return false;
    }
    std::mutex local_mu;
    if (!pread_exact_loop(fd_, static_cast<uint8_t*>(dst), len, file_offset, &local_mu)) {
        set_err(err_msg, "bnzw_loader: pread failed at offset " + std::to_string(file_offset));
        return false;
    }
    return true;
}

bool BnzwLoader::open(const std::string& path, bool sequential_hint, std::string* err_msg) {
    close();
    path_ = path;

#if defined(_WIN32)
    (void)sequential_hint;
    fd_ = ::_open(path.c_str(), _O_RDONLY | _O_BINARY);
    if (fd_ < 0) {
        set_err(err_msg, "bnzw_loader: failed to open " + path);
        return false;
    }
    struct __stat64 st{};
    if (::_fstat64(fd_, &st) != 0 || st.st_size < static_cast<__int64>(kBnzwHeaderSize)) {
        set_err(err_msg, "bnzw_loader: stat failed or truncated file: " + path);
        close();
        return false;
    }
    file_size_ = static_cast<uint64_t>(st.st_size);
#else
    fd_ = ::open(path.c_str(), O_RDONLY);
    if (fd_ < 0) {
        set_err(err_msg, "bnzw_loader: open(" + path + ") failed: " + std::strerror(errno));
        return false;
    }
    struct stat st{};
    if (::fstat(fd_, &st) != 0 || st.st_size < static_cast<off_t>(kBnzwHeaderSize)) {
        set_err(err_msg, "bnzw_loader: fstat failed or truncated file: " + path);
        close();
        return false;
    }
    file_size_ = static_cast<uint64_t>(st.st_size);
    if (sequential_hint) {
        (void)::posix_fadvise(fd_, 0, 0, POSIX_FADV_SEQUENTIAL);
    }
#endif

    if (!read_exact_at(&header_, kBnzwHeaderSize, 0ull, err_msg)) {
        close();
        return false;
    }

    if (std::memcmp(header_.magic, kBnzwMagic, 8) != 0) {
        set_err(err_msg, "bnzw_loader: invalid magic in " + path);
        close();
        return false;
    }
    if (header_.version != kBnzwVersionV1 && header_.version != kBnzwVersionV2) {
        set_err(err_msg, "bnzw_loader: unsupported version " + std::to_string(header_.version) +
                             " (supported: 1, 2)");
        close();
        return false;
    }
    if (header_.align_bytes != kBnzwAlign) {
        set_err(err_msg, "bnzw_loader: unsupported alignment " + std::to_string(header_.align_bytes));
        close();
        return false;
    }
    if (header_.world_size != 1u && header_.world_size != 2u &&
        header_.world_size != 4u && header_.world_size != 8u) {
        set_err(err_msg, "bnzw_loader: invalid world_size " + std::to_string(header_.world_size));
        close();
        return false;
    }
    if (header_.rank >= header_.world_size) {
        set_err(err_msg, "bnzw_loader: invalid rank " + std::to_string(header_.rank));
        close();
        return false;
    }
    const uint64_t min_toc_off =
        (header_.version == kBnzwVersionV2) ? (kBnzwHeaderSize + kBnzwHeaderV2ExtSize) : kBnzwHeaderSize;
    if (header_.toc_offset < min_toc_off ||
        header_.toc_offset > file_size_ ||
        header_.toc_len == 0ull ||
        header_.toc_len > kBnzwMaxTocBytes ||
        header_.toc_len > file_size_ - header_.toc_offset ||
        header_.data_offset > file_size_ ||
        header_.data_offset < header_.toc_offset + header_.toc_len ||
        (header_.data_offset % kBnzwAlign) != 0ull ||
        (header_.data_bytes % kBnzwAlign) != 0ull ||
        header_.data_bytes > file_size_ - header_.data_offset) {
        set_err(err_msg, "bnzw_loader: corrupted header offsets/alignment in " + path);
        close();
        return false;
    }

    BnzwHeaderV2Ext v2_ext{};
    bool has_v2_ext = false;
    if (header_.version == kBnzwVersionV2) {
        if (!read_exact_at(&v2_ext, kBnzwHeaderV2ExtSize, kBnzwHeaderSize, err_msg)) {
            close();
            return false;
        }
        has_v2_ext = true;
    }

    std::string toc_text(static_cast<size_t>(header_.toc_len), '\0');
    if (!read_exact_at(toc_text.data(), header_.toc_len, header_.toc_offset, err_msg)) {
        close();
        return false;
    }

    if (has_v2_ext) {
        const uint32_t actual_toc_crc = bnzw_crc32_update(
            0u, reinterpret_cast<const uint8_t*>(toc_text.data()), toc_text.size());
        if (actual_toc_crc != v2_ext.toc_crc32) {
            set_err(err_msg, "bnzw_loader: v2 TOC CRC32 mismatch in " + path +
                                 " (got " + format_hex_u32(actual_toc_crc) +
                                 ", expected " + format_hex_u32(v2_ext.toc_crc32) + ")");
            close();
            return false;
        }
    }

    try {
        JsonParser parser(toc_text.data(), toc_text.size());
        const JsonVal root = parser.parse();
        if (!root.is_object()) {
            throw std::runtime_error("bnzw_loader: TOC root must be JSON object");
        }

        manifest_.format        = root.get("format") ? root.get("format")->as_str("bnzw") : "bnzw";
        manifest_.version       = static_cast<uint32_t>(
            root.get("version") ? root.get("version")->as_u64_strict("version") : header_.version);
        manifest_.model_id      = root.get("model_id") ? root.get("model_id")->as_str() : "";
        manifest_.model_spec    = root.get("model_spec") ? root.get("model_spec")->as_str() : "";
        manifest_.rank          = header_.rank;
        manifest_.world_size    = header_.world_size;
        manifest_.ep            = root.get("ep") ? root.get("ep")->as_bool(false) : false;
        manifest_.moe_layout    = root.get("moe_layout") ? root.get("moe_layout")->as_str() : "";
        manifest_.align_bytes   = header_.align_bytes;
        manifest_.data_offset   = header_.data_offset;
        manifest_.data_bytes    = header_.data_bytes;
        manifest_.has_toc_crc32 = has_v2_ext;
        manifest_.toc_crc32     = v2_ext.toc_crc32;

        if (const JsonVal* eng = root.get("engram"); eng && eng->is_object()) {
            manifest_.engram.enabled = eng->get("enabled") && eng->get("enabled")->as_bool(false);
            if (const auto* f = eng->get("host_table_file")) manifest_.engram.host_table_file = f->as_str();
            if (const auto* a = eng->get("align_bytes")) manifest_.engram.align_bytes = a->as_u64_strict("engram.align_bytes");
            if (const auto* tb = eng->get("total_bytes")) manifest_.engram.total_bytes = tb->as_u64_strict("engram.total_bytes");
            if (const auto* mn = eng->get("max_ngram")) manifest_.engram.max_ngram = static_cast<uint32_t>(mn->as_u64_strict("engram.max_ngram"));
            if (const auto* nh = eng->get("num_heads")) manifest_.engram.num_heads = static_cast<uint32_t>(nh->as_u64_strict("engram.num_heads"));
            if (const auto* hd = eng->get("head_dim")) manifest_.engram.head_dim = static_cast<uint32_t>(hd->as_u64_strict("engram.head_dim"));
            if (const auto* hc = eng->get("hash_cols")) manifest_.engram.hash_cols = static_cast<uint32_t>(hc->as_u64_strict("engram.hash_cols"));
            if (const auto* sp = eng->get("split_ngram_parts")) manifest_.engram.split_ngram_parts = static_cast<uint32_t>(sp->as_u64_strict("engram.split_ngram_parts"));
            if (const auto* rps = eng->get("rows_per_shard")) manifest_.engram.rows_per_shard = rps->as_u64_strict("engram.rows_per_shard");
            if (const auto* tnr = eng->get("total_ngram_rows")) manifest_.engram.total_ngram_rows = tnr->as_u64_strict("engram.total_ngram_rows");
            if (const auto* prb = eng->get("packed_row_bytes")) manifest_.engram.packed_row_bytes = static_cast<uint32_t>(prb->as_u64_strict("engram.packed_row_bytes"));
            if (const auto* sd = eng->get("storage_dtype")) manifest_.engram.storage_dtype = sd->as_str();
            if (const auto* ws = eng->get("weight_scale_bf16_f32")) manifest_.engram.weight_scale_bf16_f32 = ws->as_f64(1.0);
            if (const auto* po = eng->get("prefetch_overlap_layers")) {
                manifest_.engram.prefetch_overlap_layers = static_cast<uint32_t>(po->as_u64_strict("engram.prefetch_overlap_layers"));
            }
            if (const auto* fk = eng->get("fuse_kernel")) manifest_.engram.fuse_kernel = fk->as_str("engram_gate_fuse_bf16");
            if (const JsonVal* tbls = eng->get("tables"); tbls && tbls->is_array()) {
                for (const auto& t : tbls->as_arr()) {
                    if (!t.is_object()) {
                        throw std::runtime_error("bnzw_loader: engram table entry is not an object");
                    }
                    BnzwEngramTableEntry te;
                    te.name              = t.get("name") ? t.get("name")->as_str() : "";
                    te.layer_id          = static_cast<int32_t>(t.get("layer_id") ? t.get("layer_id")->as_i64(-1) : -1);
                    te.offset            = require_u64_field(t, "offset");
                    te.nbytes            = require_u64_field(t, "nbytes");
                    te.global_row_offset = t.get("global_row_offset") ? t.get("global_row_offset")->as_i64(-1) : -1;
                    parse_optional_crc32(t.get("crc32"), te.has_crc32, te.crc32);
                    te.dtype_str         = t.get("dtype") ? t.get("dtype")->as_str("U8") : "U8";
                    te.dtype             = bnzw_parse_dtype(te.dtype_str);
                    te.shape             = parse_shape_arr_strict(t.get("shape"), "engram.table.shape", true);
                    manifest_.engram.tables.push_back(std::move(te));
                }
            }
        }

        if (const JsonVal* diff = root.get("diffusion"); diff && diff->is_object()) {
            manifest_.diffusion.enabled = diff->get("enabled") && diff->get("enabled")->as_bool(false);
            if (const auto* bs = diff->get("block_size")) manifest_.diffusion.block_size = static_cast<uint32_t>(bs->as_u64(32));
            if (const auto* mt = diff->get("mask_token_id")) manifest_.diffusion.mask_token_id = static_cast<int32_t>(mt->as_i64(0));
            if (const auto* md = diff->get("max_denoise_steps_per_block")) {
                manifest_.diffusion.max_denoise_steps_per_block = static_cast<uint32_t>(md->as_u64(16));
            }
            if (const auto* ct = diff->get("confidence_threshold")) {
                manifest_.diffusion.confidence_threshold = static_cast<float>(ct->as_f64(0.90));
            }
            if (const auto* rt = diff->get("remask_threshold")) {
                manifest_.diffusion.remask_threshold = static_cast<float>(rt->as_f64(0.0));
            }
            if (const auto* mu = diff->get("min_unmask_per_step")) {
                manifest_.diffusion.min_unmask_per_step = static_cast<uint32_t>(mu->as_u64(1));
            }
            if (const auto* sc = diff->get("schedule")) manifest_.diffusion.schedule = sc->as_str("confidence_threshold");
            if (const auto* uk = diff->get("unmask_kernel")) manifest_.diffusion.unmask_kernel = uk->as_str("diffusion_unmask_step");
            if (const auto* ck = diff->get("commit_kv_on_block_converge")) {
                manifest_.diffusion.commit_kv_on_block_converge = ck->as_bool(true);
            }
        }

        const JsonVal* tensors = root.get("tensors");
        if (!tensors || !tensors->is_array()) {
            throw std::runtime_error("bnzw_loader: missing 'tensors' array in TOC");
        }
        const auto& arr = tensors->as_arr();
        if (arr.size() != header_.tensor_count) {
            throw std::runtime_error("bnzw_loader: header tensor_count mismatch");
        }
        manifest_.tensors.reserve(arr.size());
        index_.reserve(arr.size() * 2u + 1u);

        std::vector<std::pair<uint64_t, uint64_t>> spans;
        spans.reserve(arr.size());

        for (size_t i = 0; i < arr.size(); ++i) {
            const JsonVal& tj = arr[i];
            if (!tj.is_object()) throw std::runtime_error("bnzw_loader: tensor entry is not object");
            const JsonVal* name_v = tj.get("name");
            const JsonVal* dt_v   = tj.get("dtype");
            if (!name_v || !name_v->is_string() || name_v->as_str().empty()) {
                throw std::runtime_error("bnzw_loader: missing or empty tensor name in TOC");
            }
            if (!dt_v || !dt_v->is_string()) {
                throw std::runtime_error("bnzw_loader: missing tensor dtype for " + name_v->as_str());
            }

            BnzwTensorEntry e;
            e.name        = name_v->as_str();
            e.dtype_str   = dt_v->as_str();
            e.dtype       = bnzw_parse_dtype(e.dtype_str);
            e.shape       = parse_shape_arr_strict(tj.get("shape"), "shape", true);
            if (const JsonVal* gsv = tj.get("global_shape")) {
                e.global_shape = parse_shape_arr_strict(gsv, "global_shape", false);
            } else {
                e.global_shape = e.shape;
            }
            e.offset      = require_u64_field(tj, "offset");
            e.nbytes      = require_u64_field(tj, "nbytes");
            e.shard_mode  = tj.get("shard_mode") ? tj.get("shard_mode")->as_str("rep") : "rep";
            e.shard_axis  = static_cast<int32_t>(tj.get("shard_axis") ? tj.get("shard_axis")->as_i64(-1) : -1);
            if (const JsonVal* siv = tj.get("shard_index")) {
                const uint64_t si = siv->as_u64_strict("shard_index");
                if (si > 0xFFFFFFFFull) {
                    throw std::runtime_error("bnzw_loader: shard_index overflow for " + e.name);
                }
                e.shard_index = static_cast<uint32_t>(si);
            }
            parse_optional_crc32(tj.get("crc32"), e.has_crc32, e.crc32);

            // P1-2: Fail-closed TOC validation inside open() before any view construction or PDMA!
            if ((e.offset % kBnzwAlign) != 0ull) {
                throw std::runtime_error("bnzw_loader: unaligned tensor offset for " + e.name);
            }
            uint64_t elem_count = 0ull;
            const uint64_t elem_bytes = static_cast<uint64_t>(bnzw_dtype_bytes(e.dtype));
            if (!e.checked_numel(elem_count) ||
                elem_count > (std::numeric_limits<uint64_t>::max() / elem_bytes)) {
                throw std::runtime_error("bnzw_loader: shape*dtype overflow for " + e.name);
            }
            const uint64_t expected_bytes = elem_count * elem_bytes;
            if (expected_bytes != e.nbytes) {
                throw std::runtime_error("bnzw_loader: shape*dtype mismatch for " + e.name +
                                         " (expected " + std::to_string(expected_bytes) +
                                         ", got " + std::to_string(e.nbytes) + ")");
            }
            if (e.offset > header_.data_bytes || e.nbytes > header_.data_bytes - e.offset) {
                throw std::runtime_error("bnzw_loader: tensor exceeds payload bounds: " + e.name);
            }
            // P1-3: Reject duplicate tensor names (never silently overwrite).
            if (!index_.emplace(e.name, i).second) {
                throw std::runtime_error("bnzw_loader: duplicate tensor name in TOC: " + e.name);
            }
            spans.emplace_back(e.offset, e.offset + e.nbytes);
            manifest_.tensors.push_back(std::move(e));
        }

        // P1-2: Reject overlapping tensor spans inside open().
        std::sort(spans.begin(), spans.end());
        for (size_t i = 1u; i < spans.size(); ++i) {
            if (spans[i].first < spans[i - 1u].second) {
                throw std::runtime_error("bnzw_loader: overlapping tensor spans detected in TOC");
            }
        }
    } catch (const std::exception& ex) {
        set_err(err_msg, ex.what());
        close();
        return false;
    }

    is_open_ = true;
    return true;
}

bool BnzwLoader::has(const std::string& name) const noexcept {
    return index_.find(name) != index_.end();
}

const BnzwTensorEntry* BnzwLoader::find_entry(const std::string& name) const noexcept {
    auto it = index_.find(name);
    if (it == index_.end()) return nullptr;
    return &manifest_.tensors[it->second];
}

BnzwVerifyReport BnzwLoader::verify_cpu(bool sample_payload_checksum) const {
    BnzwVerifyReport rep{};
    rep.file_size    = file_size_;
    rep.data_bytes   = header_.data_bytes;
    rep.tensor_count = manifest_.tensors.size();
    if (!is_open_) {
        rep.summary = "BNZW FAIL: loader not open";
        return rep;
    }

    std::vector<std::pair<uint64_t, uint64_t>> spans;
    spans.reserve(manifest_.tensors.size());
    uint64_t h = 0xCBF29CE484222325ull;
    uint8_t  buf[64];
    std::vector<uint8_t> crc_buf;
    std::unique_ptr<PreadPool> crc_pool;
    size_t crc_checked = 0u;
    rep.toc_crc32 = manifest_.toc_crc32;

    for (const auto& e : manifest_.tensors) {
        if ((e.offset % kBnzwAlign) != 0ull) {
            rep.summary = "BNZW FAIL: unaligned tensor offset for " + e.name;
            return rep;
        }
        uint64_t elem_count = 0ull;
        const uint64_t elem_bytes = static_cast<uint64_t>(bnzw_dtype_bytes(e.dtype));
        if (!e.checked_numel(elem_count) || elem_count > (std::numeric_limits<uint64_t>::max() / elem_bytes)) {
            rep.summary = "BNZW FAIL: shape*dtype overflow for " + e.name;
            return rep;
        }
        const uint64_t expected = elem_count * elem_bytes;
        if (expected != e.nbytes) {
            rep.summary = "BNZW FAIL: shape*dtype mismatch for " + e.name;
            return rep;
        }
        if (e.offset > header_.data_bytes || e.nbytes > header_.data_bytes - e.offset) {
            rep.summary = "BNZW FAIL: tensor exceeds payload bounds: " + e.name;
            return rep;
        }
        spans.emplace_back(e.offset, e.offset + e.nbytes);

        if (sample_payload_checksum) {
            if (e.has_crc32) {
                // P1-1: Full-tensor parallel slice-by-8 IEEE CRC-32 verification (exact match with zlib.crc32).
                constexpr uint64_t kCrcChunk = 4ull << 20;
                if (e.nbytes > 0ull) {
                    const size_t want = static_cast<size_t>(
                        std::min<uint64_t>(kCrcChunk, std::max<uint64_t>(e.nbytes, 65536ull)));
                    if (crc_buf.size() < want) crc_buf.resize(want);
                }
                if (!crc_pool && e.nbytes >= (512ull << 10)) {
                    crc_pool = std::make_unique<PreadPool>(kBnzwDefaultPreadJobs);
                }
                uint32_t actual_crc = 0u;
                uint64_t done = 0ull;
                while (done < e.nbytes) {
                    const uint64_t chunk = std::min<uint64_t>(e.nbytes - done, crc_buf.size());
                    if (!read_exact_at(crc_buf.data(), chunk, header_.data_offset + e.offset + done, nullptr)) {
                        rep.summary = "BNZW FAIL: pread failed during CRC32 for " + e.name;
                        return rep;
                    }
                    actual_crc = crc_pool
                                     ? crc_pool->crc32_chunk_parallel(actual_crc, crc_buf.data(), static_cast<size_t>(chunk))
                                     : bnzw_crc32_update(actual_crc, crc_buf.data(), static_cast<size_t>(chunk));
                    if (done == 0ull) {
                        const uint64_t head_n = std::min<uint64_t>(64ull, chunk);
                        h = fnv1a_update(h, crc_buf.data(), static_cast<size_t>(head_n));
                    }
                    if (e.nbytes > 64ull && done + chunk == e.nbytes) {
                        const uint64_t tail_n = std::min<uint64_t>(64ull, e.nbytes - 64ull);
                        if (chunk >= tail_n) {
                            h = fnv1a_update(h, crc_buf.data() + (chunk - tail_n), static_cast<size_t>(tail_n));
                        } else {
                            if (!read_exact_at(buf, tail_n, header_.data_offset + e.offset + e.nbytes - tail_n, nullptr)) {
                                rep.summary = "BNZW FAIL: pread tail failed for " + e.name;
                                return rep;
                            }
                            h = fnv1a_update(h, buf, static_cast<size_t>(tail_n));
                        }
                    }
                    done += chunk;
                }
                if (actual_crc != e.crc32) {
                    rep.summary = "BNZW FAIL: CRC32 mismatch for " + e.name +
                                  " (got " + format_hex_u32(actual_crc) +
                                  ", expected " + format_hex_u32(e.crc32) + ")";
                    return rep;
                }
                ++crc_checked;
            } else if (e.nbytes > 0) {
                const uint64_t head_n = std::min<uint64_t>(64ull, e.nbytes);
                if (!read_exact_at(buf, head_n, header_.data_offset + e.offset, nullptr)) {
                    rep.summary = "BNZW FAIL: pread head failed for " + e.name;
                    return rep;
                }
                h = fnv1a_update(h, buf, static_cast<size_t>(head_n));
                if (e.nbytes > 64ull) {
                    const uint64_t tail_n = std::min<uint64_t>(64ull, e.nbytes - head_n);
                    if (!read_exact_at(buf, tail_n, header_.data_offset + e.offset + e.nbytes - tail_n, nullptr)) {
                        rep.summary = "BNZW FAIL: pread tail failed for " + e.name;
                        return rep;
                    }
                    h = fnv1a_update(h, buf, static_cast<size_t>(tail_n));
                }
            }
        }
    }

    std::sort(spans.begin(), spans.end());
    for (size_t i = 1; i < spans.size(); ++i) {
        if (spans[i].first < spans[i - 1].second) {
            rep.summary = "BNZW FAIL: overlapping tensor spans detected";
            return rep;
        }
    }

    rep.sample_fnv1a   = h;
    rep.crc32_verified = sample_payload_checksum && (crc_checked == manifest_.tensors.size()) &&
                         (manifest_.has_toc_crc32 || crc_checked > 0u);
    rep.ok             = true;

    std::ostringstream oss;
    oss << std::fixed << std::setprecision(3)
        << "BNZW OK v" << header_.version << " [" << path_ << "] r" << manifest_.rank << "/" << manifest_.world_size
        << " payload=" << (static_cast<double>(header_.data_bytes) / static_cast<double>(1ull << 30)) << " GiB"
        << " tensors=" << rep.tensor_count
        << " engram=" << (manifest_.engram.enabled ? "yes" : "no")
        << " diffusion=" << (manifest_.diffusion.enabled ? "yes" : "no")
        << " crc32=" << (rep.crc32_verified ? "FULL_OK" : "v1_none")
        << " fnv1a=0x" << std::hex << rep.sample_fnv1a;
    rep.summary = oss.str();
    return rep;
}

BnzwWeightMap BnzwLoader::build_weight_views(uint64_t arena_base) const {
    BnzwWeightMap wm;
    wm.rank = manifest_.rank;
    wm.world_size = manifest_.world_size;
    wm.by_name.reserve(manifest_.tensors.size() * 2u + 1u);
    for (const auto& e : manifest_.tensors) {
        BnzwTensorView tv;
        tv.addr   = arena_base + e.offset;
        tv.nbytes = e.nbytes;
        tv.dtype  = e.dtype;
        tv.shape  = e.shape;
        wm.by_name.emplace(e.name, std::move(tv));
    }
    return wm;
}

BnzwWeightMap BnzwLoader::build_weight_views_from_map(
    const std::unordered_map<std::string, uint64_t>& addrs) const {
    BnzwWeightMap wm;
    wm.rank = manifest_.rank;
    wm.world_size = manifest_.world_size;
    wm.by_name.reserve(addrs.size() * 2u + 1u);
    for (const auto& [name, addr] : addrs) {
        const BnzwTensorEntry* e = find_entry(name);
        if (!e) continue;
        BnzwTensorView tv;
        tv.addr   = addr;
        tv.nbytes = e->nbytes;
        tv.dtype  = e->dtype;
        tv.shape  = e->shape;
        wm.by_name.emplace(name, std::move(tv));
    }
    return wm;
}

bool BnzwLoader::open_engram_host_table(BnzwHostTableMmap& out_table,
                                        bool prefault_willneed,
                                        std::string* err_msg) const {
    if (!is_open_ || !manifest_.engram.enabled || manifest_.engram.host_table_file.empty()) {
        set_err(err_msg, "bnzw_loader: model has no engram host table");
        return false;
    }
    const std::string tbl_path = parent_directory(path_) + "/" + manifest_.engram.host_table_file;
    return out_table.open(tbl_path, prefault_willneed, err_msg);
}

bool BnzwLoader::stream_payload_to_sink(const ChunkSink& sink,
                                        size_t staging_chunk_mib,
                                        size_t pread_threads,
                                        BnzwLoadStats* out_stats,
                                        std::string* err_msg,
                                        bool verify_crc) const {
    if (!is_open_) {
        set_err(err_msg, "bnzw_loader: loader not open");
        return false;
    }
    const auto t0 = std::chrono::steady_clock::now();
    const uint64_t total_bytes = header_.data_bytes;
    if (total_bytes == 0) {
        set_err(err_msg, "bnzw_loader: empty payload");
        return false;
    }

    const size_t clamped_threads = std::clamp<size_t>(pread_threads, 1u, kBnzwMaxPreadJobs);
    const uint64_t chunk_bytes = std::max<uint64_t>(1ull << 20, static_cast<uint64_t>(staging_chunk_mib) << 20);
    const uint64_t stage_sz = std::min(chunk_bytes, align_up_u64(total_bytes, 4096ull));
    const bool do_verify_crc = verify_crc && !env_flag_enabled("BANZ_SKIP_CRC");
    OptionalDirectFd direct_io(path_, env_flag_enabled("BANZ_LOAD_ODIRECT"));
    const uint64_t alloc_sz = stage_sz + direct_io.extra_stage_bytes();

    AlignedHostBuf stage[2];
    if (!stage[0].alloc(alloc_sz, 4096ull) || !stage[1].alloc(alloc_sz, 4096ull)) {
        set_err(err_msg, "bnzw_loader: failed to allocate double-buffered staging");
        return false;
    }

    PreadPool pool(clamped_threads);
    StreamingCrcVerifier crc_verifier;
    if (do_verify_crc) {
        crc_verifier.init(manifest_.tensors);
    }

    int buf = 0;
    for (uint64_t off = 0; off < total_bytes; off += stage_sz) {
        const uint64_t len = std::min(stage_sz, total_bytes - off);
        uint64_t shift = 0ull;
        if (!direct_io.read(pool, fd_, file_size_, stage[buf].ptr, stage[buf].bytes,
                            len, header_.data_offset + off, shift)) {
            set_err(err_msg, "bnzw_loader: parallel pread failed at payload offset " + std::to_string(off));
            return false;
        }
        const uint8_t* chunk_ptr = stage[buf].ptr + shift;
        if (!crc_verifier.consume(off, chunk_ptr, len, &pool, err_msg)) {
            return false;
        }
        if (!sink(chunk_ptr, off, len, err_msg)) {
            return false;
        }
        buf ^= 1;
    }
    if (!crc_verifier.finish(err_msg)) {
        return false;
    }

    if (out_stats) {
        const double elapsed = std::max(
            1e-6, std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
        out_stats->path           = path_;
        out_stats->rank           = manifest_.rank;
        out_stats->world_size     = manifest_.world_size;
        out_stats->total_bytes    = total_bytes;
        out_stats->total_gib      = static_cast<double>(total_bytes) / static_cast<double>(1ull << 30);
        out_stats->elapsed_s      = elapsed;
        out_stats->effective_gbps = (static_cast<double>(total_bytes) / 1e9) / elapsed;
        out_stats->tensors_loaded = manifest_.tensors.size();
        out_stats->stage_mib      = staging_chunk_mib;
        out_stats->pread_threads  = clamped_threads;
        out_stats->crc_verified   = crc_verifier.active;
        out_stats->used_odirect   = direct_io.ever_used();
    }
    return true;
}

bool BnzwLoader::stream_runs_to_hbm(DirectScalCard& card,
                                    const std::vector<CopyRun>& runs,
                                    uint64_t total_bytes,
                                    const std::unordered_map<std::string, uint64_t>* custom_rel_offs,
                                    const std::vector<const BnzwTensorEntry*>* subset_tensors,
                                    size_t loaded_tensors,
                                    size_t staging_chunk_mib,
                                    size_t pread_threads,
                                    bool verbose,
                                    bool verify_crc,
                                    BnzwHbmResident& out_resident,
                                    std::string* err_msg) const {
    out_resident.release();
    if (!is_open_) {
        set_err(err_msg, "bnzw_loader: loader not open");
        return false;
    }
    if (!card.is_open()) {
        set_err(err_msg, "bnzw_loader: DirectScalCard is not open");
        return false;
    }
    if (total_bytes == 0 || runs.empty()) {
        set_err(err_msg, "bnzw_loader: empty HBM copy plan");
        return false;
    }

    const auto t0 = std::chrono::steady_clock::now();
    const size_t clamped_threads = std::clamp<size_t>(pread_threads, 1u, kBnzwMaxPreadJobs);
    const uint64_t chunk_bytes = std::max<uint64_t>(4ull << 20, static_cast<uint64_t>(staging_chunk_mib) << 20);
    const uint64_t stage_sz = std::min(chunk_bytes, align_up_u64(total_bytes, 4096ull));
    const bool do_verify_crc = verify_crc && !env_flag_enabled("BANZ_SKIP_CRC");
    OptionalDirectFd direct_io(path_, env_flag_enabled("BANZ_LOAD_ODIRECT"));
    const uint64_t alloc_sz = stage_sz + direct_io.extra_stage_bytes();

    // Allocate ONE single contiguous HBM arena for all rank tensors (zero extra copies!)
    HbmAlloc arena = card.alloc_hbm(total_bytes, err_msg);
    if (!arena.valid()) {
        return false;
    }

    // Allocate & PMMU-map 2x double-buffered 4 KiB-aligned host staging windows for pread <-> PDMA overlap
    AlignedHostBuf stage[2];
    uint64_t stage_dev_va[2] = {0ull, 0ull};
    auto cleanup_staging = [&]() {
        for (int i = 0; i < 2; ++i) {
            if (stage_dev_va[i] != 0ull) {
                card.unmap_host(stage_dev_va[i]);
                stage_dev_va[i] = 0ull;
            }
            stage[i].free_buf();
        }
    };

    for (int i = 0; i < 2; ++i) {
        if (!stage[i].alloc(alloc_sz, 4096ull)) {
            cleanup_staging();
            card.free_hbm(arena);
            set_err(err_msg, "bnzw_loader: failed to allocate host staging buffer");
            return false;
        }
        stage_dev_va[i] = card.map_host(stage[i].ptr, stage[i].bytes, err_msg);
        if (stage_dev_va[i] == 0ull) {
            cleanup_staging();
            card.free_hbm(arena);
            return false;
        }
    }

    PreadPool pread_pool(clamped_threads);
    StreamingCrcVerifier crc_verifier;
    if (do_verify_crc) {
        if (subset_tensors) {
            crc_verifier.init_subset(*subset_tensors);
        } else if (!custom_rel_offs && runs.size() == 1u &&
                   runs[0].src_off == 0ull && runs[0].len == header_.data_bytes) {
            crc_verifier.init(manifest_.tensors);
        }
    }
    const double pdma_timeout_ms =
        std::max(kBnzwPdmaTimeoutBaseMs,
                 kBnzwPdmaTimeoutBaseMs * (static_cast<double>(stage_sz) / static_cast<double>(kBnzwDefaultStageMiB << 20)));
    uint64_t pending_target[2] = {0ull, 0ull};
    bool     has_pending[2]    = {false, false};
    int      buf               = 0;

    auto drain_all_pending = [&]() {
        for (int i = 0; i < 2; ++i) {
            if (has_pending[i]) {
                (void)card.wait_pdma_cg(kPdmaHost2Dev, pending_target[i], pdma_timeout_ms, nullptr);
                has_pending[i] = false;
            }
        }
    };

    for (const auto& run : runs) {
        for (uint64_t off = 0; off < run.len; off += stage_sz) {
            const uint64_t len = std::min(stage_sz, run.len - off);

            // Wait only for THIS buffer's previous async PDMA H2D to finish before refilling it
            if (has_pending[buf]) {
                const bool wait_ok = card.wait_pdma_cg(kPdmaHost2Dev, pending_target[buf], pdma_timeout_ms, err_msg);
                has_pending[buf] = false;
                if (!wait_ok) {
                    // Drain alternate in-flight PDMA before unmapping staging / freeing HBM!
                    drain_all_pending();
                    cleanup_staging();
                    card.free_hbm(arena);
                    return false;
                }
            }

            // Parallel pread (buffered or aligned O_DIRECT w/ buffered fallback) while stage[buf^1] runs PDMA!
            uint64_t shift = 0ull;
            if (!direct_io.read(pread_pool, fd_, file_size_, stage[buf].ptr, stage[buf].bytes,
                                len, header_.data_offset + run.src_off + off, shift)) {
                drain_all_pending();
                cleanup_staging();
                card.free_hbm(arena);
                set_err(err_msg, "bnzw_loader: parallel pread failed during HBM load");
                return false;
            }

            // Gate E: Parallel chunk CRC-32 via PreadPool + exact GF(2) crc32_combine (skip with verify_crc=false or BANZ_SKIP_CRC=1).
            if (!crc_verifier.consume(run.src_off + off, stage[buf].ptr + shift, len, &pread_pool, err_msg)) {
                drain_all_pending();
                cleanup_staging();
                card.free_hbm(arena);
                return false;
            }

            // Submit non-blocking Direct-SCAL PDMA H2D (stage_dev_va[buf] + shift stays 256B aligned!) -> HBM arena
            uint64_t target = 0ull;
            if (!card.submit_pdma_async(kPdmaHost2Dev,
                                        arena.dev_va + run.dst_off + off,
                                        stage_dev_va[buf] + shift,
                                        len,
                                        &target,
                                        err_msg)) {
                drain_all_pending();
                cleanup_staging();
                card.free_hbm(arena);
                return false;
            }
            pending_target[buf] = target;
            has_pending[buf]    = true;
            buf ^= 1;
        }
    }

    // Drain ALL remaining in-flight H2D PDMA transfers before unmapping host staging / freeing HBM
    bool drain_ok = true;
    for (int i = 0; i < 2; ++i) {
        if (has_pending[i]) {
            if (!card.wait_pdma_cg(kPdmaHost2Dev, pending_target[i], pdma_timeout_ms, drain_ok ? err_msg : nullptr)) {
                drain_ok = false;
            }
            has_pending[i] = false;
        }
    }
    if (!drain_ok || !crc_verifier.finish(err_msg)) {
        cleanup_staging();
        card.free_hbm(arena);
        return false;
    }

    cleanup_staging();

    out_resident.card      = &card;
    out_resident.hbm_arena = arena;
    if (!custom_rel_offs) {
        out_resident.weights = build_weight_views(arena.dev_va);
    } else {
        std::unordered_map<std::string, uint64_t> addrs;
        addrs.reserve(custom_rel_offs->size() * 2u + 1u);
        for (const auto& [name, roff] : *custom_rel_offs) {
            addrs.emplace(name, arena.dev_va + roff);
        }
        out_resident.weights = build_weight_views_from_map(addrs);
    }

    const double elapsed = std::max(
        1e-6, std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
    out_resident.stats.path           = path_;
    out_resident.stats.rank           = manifest_.rank;
    out_resident.stats.world_size     = manifest_.world_size;
    out_resident.stats.total_bytes    = total_bytes;
    out_resident.stats.total_gib      = static_cast<double>(total_bytes) / static_cast<double>(1ull << 30);
    out_resident.stats.elapsed_s      = elapsed;
    out_resident.stats.effective_gbps = (static_cast<double>(total_bytes) / 1e9) / elapsed;
    out_resident.stats.tensors_loaded = loaded_tensors;
    out_resident.stats.stage_mib      = staging_chunk_mib;
    out_resident.stats.pread_threads  = clamped_threads;
    out_resident.stats.crc_verified   = crc_verifier.active;
    out_resident.stats.used_odirect   = direct_io.ever_used();

    if (verbose) {
        std::printf("[bnzw_loader] r%u/%u loaded %.3f GiB (%zu tensors) into 1 HBM arena in %.2f s (%.2f GB/s, %zuT pread, %zu MiB x2, crc=%s, io=%s)\n",
                    out_resident.stats.rank,
                    out_resident.stats.world_size,
                    out_resident.stats.total_gib,
                    out_resident.stats.tensors_loaded,
                    out_resident.stats.elapsed_s,
                    out_resident.stats.effective_gbps,
                    out_resident.stats.pread_threads,
                    out_resident.stats.stage_mib,
                    out_resident.stats.crc_verified ? "parallel" : "skip",
                    out_resident.stats.used_odirect ? "odirect" : "buffered");
        std::fflush(stdout);
    }
    return true;
}

bool BnzwLoader::load_to_hbm(DirectScalCard& card,
                             BnzwHbmResident& out_resident,
                             size_t staging_chunk_mib,
                             size_t pread_threads,
                             bool verbose,
                             std::string* err_msg,
                             bool verify_crc) const {
    const std::vector<CopyRun> runs = {{0ull, 0ull, header_.data_bytes}};
    return stream_runs_to_hbm(card,
                              runs,
                              header_.data_bytes,
                              nullptr,
                              nullptr,
                              manifest_.tensors.size(),
                              staging_chunk_mib,
                              pread_threads,
                              verbose,
                              verify_crc,
                              out_resident,
                              err_msg);
}

bool BnzwLoader::load_subset_to_hbm(DirectScalCard& card,
                                    const std::vector<std::string>& prefixes,
                                    BnzwHbmResident& out_resident,
                                    size_t staging_chunk_mib,
                                    size_t pread_threads,
                                    bool verbose,
                                    std::string* err_msg,
                                    bool verify_crc) const {
    std::vector<const BnzwTensorEntry*> kept;
    kept.reserve(manifest_.tensors.size());
    for (const auto& e : manifest_.tensors) {
        bool match = prefixes.empty();
        for (const auto& pre : prefixes) {
            if (e.name.rfind(pre, 0) == 0) {
                match = true;
                break;
            }
        }
        if (match) kept.push_back(&e);
    }
    if (kept.empty()) {
        set_err(err_msg, "bnzw_loader: load_subset_to_hbm matched 0 tensors");
        return false;
    }

    std::sort(kept.begin(), kept.end(), [](const BnzwTensorEntry* a, const BnzwTensorEntry* b) {
        return a->offset < b->offset;
    });

    std::vector<CopyRun> runs;
    std::unordered_map<std::string, uint64_t> rel_offs;
    rel_offs.reserve(kept.size() * 2u + 1u);
    uint64_t dst_cursor = 0ull;

    for (const BnzwTensorEntry* ep : kept) {
        const uint64_t e_end = align_up_u64(ep->offset + ep->nbytes, kBnzwAlign);
        if (!runs.empty()) {
            auto& back = runs.back();
            const uint64_t back_src_end = back.src_off + back.len;
            if (ep->offset >= back.src_off && ep->offset <= back_src_end + kBnzwAlign) {
                const uint64_t new_end = std::max(back_src_end, e_end);
                const uint64_t added   = new_end - back_src_end;
                back.len   += added;
                dst_cursor += added;
                rel_offs[ep->name] = back.dst_off + (ep->offset - back.src_off);
                continue;
            }
        }
        dst_cursor = align_up_u64(dst_cursor, kBnzwAlign);
        const uint64_t run_len = e_end - ep->offset;
        runs.push_back({ep->offset, dst_cursor, run_len});
        rel_offs[ep->name] = dst_cursor;
        dst_cursor += run_len;
    }
    const uint64_t total_bytes = align_up_u64(dst_cursor, kBnzwAlign);

    return stream_runs_to_hbm(card,
                              runs,
                              total_bytes,
                              &rel_offs,
                              &kept,
                              kept.size(),
                              staging_chunk_mib,
                              pread_threads,
                              verbose,
                              verify_crc,
                              out_resident,
                              err_msg);
}

bool BnzwLoader::write_synthetic_bnzw(const std::string& out_path,
                                      uint32_t rank,
                                      uint32_t world_size,
                                      bool include_engram_meta,
                                      bool include_diffusion_meta,
                                      std::string* err_msg) {
    if (world_size != 1u && world_size != 2u && world_size != 4u && world_size != 8u) {
        set_err(err_msg, "bnzw_loader: synthetic world_size must be 1/2/4/8");
        return false;
    }

    const uint64_t t0_off = 0ull;
    const uint64_t t0_len = 512ull;  // BF16 [16, 16]
    const uint64_t t1_off = align_up_u64(t0_off + t0_len, kBnzwAlign);
    const uint64_t t1_len = 256ull;  // F32  [64]
    const uint64_t data_bytes = align_up_u64(t1_off + t1_len, kBnzwAlign);

    std::vector<uint8_t> payload(static_cast<size_t>(data_bytes), 0u);
    for (uint64_t i = 0; i < t0_len; ++i) payload[t0_off + i] = static_cast<uint8_t>((i + rank * 17u) & 0xFFu);
    for (uint64_t i = 0; i < t1_len; ++i) payload[t1_off + i] = static_cast<uint8_t>((i * 3u + 5u) & 0xFFu);

    const uint32_t t0_crc = bnzw_crc32_update(0u, payload.data() + t0_off, static_cast<size_t>(t0_len));
    const uint32_t t1_crc = bnzw_crc32_update(0u, payload.data() + t1_off, static_cast<size_t>(t1_len));

    const uint64_t toc_offset = kBnzwHeaderSize + kBnzwHeaderV2ExtSize;
    std::ostringstream toc;
    toc << "{\"format\":\"bnzw\",\"version\":" << kBnzwVersionV2 << ",\"model_id\":\"synthetic-banz\","
        << "\"rank\":" << rank << ",\"world_size\":" << world_size
        << ",\"ep\":false,\"align_bytes\":256,\"data_bytes\":" << data_bytes
        << ",\"engram\":{\"enabled\":" << (include_engram_meta ? "true" : "false")
        << ",\"host_table_file\":\"engram_host_table.bin\",\"tables\":[]}"
        << ",\"diffusion\":{\"enabled\":" << (include_diffusion_meta ? "true" : "false")
        << ",\"block_size\":32,\"mask_token_id\":262143,\"max_denoise_steps_per_block\":16,"
        << "\"confidence_threshold\":0.9,\"remask_threshold\":0.35}"
        << ",\"tensors\":["
        << "{\"name\":\"model.layers.0.self_attn.q_proj.weight\",\"offset\":" << t0_off
        << ",\"nbytes\":" << t0_len << ",\"dtype\":\"BF16\",\"shape\":[16,16]"
        << ",\"global_shape\":[" << (16u * world_size) << ",16],\"shard_mode\":\"shard\",\"shard_axis\":0"
        << ",\"shard_index\":" << rank << ",\"crc32\":\"" << format_hex_u32(t0_crc) << "\"},"
        << "{\"name\":\"model.layers.0.input_layernorm.weight\",\"offset\":" << t1_off
        << ",\"nbytes\":" << t1_len << ",\"dtype\":\"F32\",\"shape\":[64]"
        << ",\"global_shape\":[64],\"shard_mode\":\"rep\",\"shard_axis\":-1"
        << ",\"shard_index\":0,\"crc32\":\"" << format_hex_u32(t1_crc) << "\"}"
        << "]}";
    const std::string toc_str = toc.str();
    const uint64_t data_offset = align_up_u64(toc_offset + toc_str.size(), kBnzwAlign);

    BnzwHeader hdr{};
    std::memcpy(hdr.magic, kBnzwMagic, 8);
    hdr.version      = kBnzwVersionV2;
    hdr.flags        = kBnzwFlagHasCrc32 |
                       (include_engram_meta ? kBnzwFlagHasEngram : 0u) |
                       (include_diffusion_meta ? kBnzwFlagHasDiffusion : 0u);
    hdr.rank         = rank;
    hdr.world_size   = world_size;
    hdr.align_bytes  = static_cast<uint32_t>(kBnzwAlign);
    hdr.tensor_count = 2u;
    hdr.toc_offset   = toc_offset;
    hdr.toc_len      = toc_str.size();
    hdr.data_offset  = data_offset;
    hdr.data_bytes   = data_bytes;

    BnzwHeaderV2Ext v2_ext{};
    v2_ext.toc_crc32 = bnzw_crc32_update(
        0u, reinterpret_cast<const uint8_t*>(toc_str.data()), toc_str.size());
    v2_ext.reserved  = 0u;

    std::ofstream ofs(out_path, std::ios::binary | std::ios::trunc);
    if (!ofs) {
        set_err(err_msg, "bnzw_loader: failed to create " + out_path);
        return false;
    }
    ofs.write(reinterpret_cast<const char*>(&hdr), sizeof(hdr));
    ofs.write(reinterpret_cast<const char*>(&v2_ext), sizeof(v2_ext));
    ofs.write(toc_str.data(), static_cast<std::streamsize>(toc_str.size()));

    const uint64_t hdr_pad = data_offset - (toc_offset + toc_str.size());
    std::vector<uint8_t> zeros(static_cast<size_t>(hdr_pad), 0u);
    if (!zeros.empty()) ofs.write(reinterpret_cast<const char*>(zeros.data()), static_cast<std::streamsize>(zeros.size()));

    ofs.write(reinterpret_cast<const char*>(payload.data()), static_cast<std::streamsize>(payload.size()));
    return static_cast<bool>(ofs);
}

}  // namespace ge
