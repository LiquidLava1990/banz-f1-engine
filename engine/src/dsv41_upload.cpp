// The DeepSeek V4.1 1214 card upload (see banz/dsv41_upload.hpp): the own rank file's window and the shared expert
// pieces of every rank, merged into one name map. TP generic: the world and rank come from the request.
#include "banz/dsv41_upload.hpp"

#include "banz/dsv41_weights.hpp"

#include <algorithm>
#include <filesystem>

#ifdef __linux__
#include <cctype>
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <limits>
#include <unistd.h>
#endif

namespace banz::dsv41 {
namespace {

// The 6 tensors of one shared expert piece, under "layers.L.ffn.shared_experts.".
constexpr const char* kPieceTensors[] = {"w1.weight", "w1.scale", "w2.weight", "w2.scale", "w3.weight", "w3.scale"};

bool fail(std::string* err, const std::string& why) {
    if (err != nullptr) *err = "dsv41 upload: " + why;
    return false;
}

std::string shared_prefix(int32_t layer) { return "layers." + std::to_string(layer) + ".ffn.shared_experts."; }

bool has_prefix(const std::string& name, const std::vector<std::string>& prefixes) {
    return std::any_of(prefixes.begin(), prefixes.end(), [&](const std::string& p) { return name.rfind(p, 0) == 0; });
}

#ifdef __linux__
constexpr uint64_t kDefaultFadviseMinFreeGib = 16ull;
constexpr uint64_t kKibPerGib                = 1024ull * 1024ull;

enum class FadviseMode : uint8_t { Auto, Always, Off };

FadviseMode parse_fadvise_mode(const char* raw) {
    if (raw == nullptr || *raw == '\0') return FadviseMode::Auto;
    std::string s(raw);
    for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    if (s == "always") return FadviseMode::Always;
    if (s == "off") return FadviseMode::Off;
    return FadviseMode::Auto;
}

uint64_t parse_min_free_gib(const char* raw) {
    if (raw == nullptr || !std::isdigit(static_cast<unsigned char>(raw[0]))) return kDefaultFadviseMinFreeGib;
    char*                    end = nullptr;
    errno                        = 0;
    const unsigned long long val = std::strtoull(raw, &end, 10);
    constexpr uint64_t       kMaxGib = std::numeric_limits<uint64_t>::max() / kKibPerGib;
    if (errno == ERANGE || end == raw || *end != '\0' || val > kMaxGib) return kDefaultFadviseMinFreeGib;
    return static_cast<uint64_t>(val);
}

bool parse_meminfo_line_kib(const std::string& line, const char* key, uint64_t& kib_out) {
    const size_t key_len = std::strlen(key);
    if (line.size() <= key_len || line.compare(0u, key_len, key) != 0) return false;
    size_t pos = key_len;
    while (pos < line.size() && (line[pos] == ' ' || line[pos] == '\t')) ++pos;
    if (pos >= line.size() || !std::isdigit(static_cast<unsigned char>(line[pos]))) return false;
    char*                    end = nullptr;
    errno                        = 0;
    const unsigned long long val = std::strtoull(line.c_str() + pos, &end, 10);
    if (errno == ERANGE || end == line.c_str() + pos) return false;
    kib_out = static_cast<uint64_t>(val);
    return true;
}

bool parse_meminfo_free_kib(const std::string& text, uint64_t& kib_out) {
    bool     has_free = false;
    uint64_t free_kib = 0u;
    size_t   start    = 0u;
    while (start < text.size()) {
        const size_t      nl   = text.find('\n', start);
        const std::string line = (nl == std::string::npos) ? text.substr(start) : text.substr(start, nl - start);
        if (parse_meminfo_line_kib(line, "MemAvailable:", kib_out)) return true;
        if (!has_free && parse_meminfo_line_kib(line, "MemFree:", free_kib)) has_free = true;
        if (nl == std::string::npos) break;
        start = nl + 1u;
    }
    if (!has_free) return false;
    kib_out = free_kib;
    return true;
}

bool read_proc_meminfo_free_kib(uint64_t& kib_out) {
    const int fd = ::open("/proc/meminfo", O_RDONLY | O_CLOEXEC);
    if (fd < 0) return false;
    std::string text;
    char        buf[4096];
    while (text.size() < 65536u) {
        const ssize_t n = ::read(fd, buf, sizeof(buf));
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) break;
        text.append(buf, static_cast<size_t>(n));
    }
    (void)::close(fd);
    return parse_meminfo_free_kib(text, kib_out);
}

bool should_drop_pack_cache(uint32_t rank) {
    const FadviseMode mode = parse_fadvise_mode(std::getenv("BANZ_DSV41_FADVISE_MODE"));
    if (mode == FadviseMode::Always) {
        if (rank == 0u) std::fprintf(stderr, "[INFO] rank %u fadvise=always: dropping page cache\n", rank);
        return true;
    }
    if (mode == FadviseMode::Off) {
        if (rank == 0u) std::fprintf(stderr, "[INFO] rank %u fadvise=off: keeping page cache\n", rank);
        return false;
    }
    const uint64_t min_gib  = parse_min_free_gib(std::getenv("BANZ_DSV41_FADVISE_MIN_FREE_GIB"));
    uint64_t       free_kib = 0u;
    if (!read_proc_meminfo_free_kib(free_kib)) {
        if (rank == 0u) {
            std::fprintf(stderr, "[INFO] rank %u fadvise=auto: /proc/meminfo unreadable, dropping page cache\n", rank);
        }
        return true;
    }
    const bool drop = free_kib < min_gib * kKibPerGib;
    if (rank == 0u || drop) {
        std::fprintf(stderr, "[INFO] rank %u fadvise=auto: %s page cache (free=%.1f GiB, min=%llu GiB)\n", rank,
                     drop ? "dropping" : "keeping", static_cast<double>(free_kib) / static_cast<double>(kKibPerGib),
                     static_cast<unsigned long long>(min_gib));
    }
    return drop;
}

void drop_file_cache(const std::filesystem::path& path) {
    const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) return;
    (void)::posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
    (void)::close(fd);
}

void drop_pack_cache(const CardUpload& up) {
    if (!should_drop_pack_cache(up.rank)) return;
    weights::PackManifest manifest;
    std::string           ignored;
    if (!weights::read_pack_manifest(up.pack, manifest, &ignored)) {
        drop_file_cache(up.pack);
        return;
    }
    for (uint32_t rank = 0; rank < up.world; ++rank) {
        const weights::PackRankFile* shard = manifest.rank_entry(rank);
        if (shard != nullptr) drop_file_cache(std::filesystem::path(manifest.dir) / shard->file);
    }
}
#else
void drop_pack_cache(const CardUpload&) {}
#endif

weights::PlanRequest request_for(const CardUpload& up, uint32_t rank, std::vector<std::string> prefixes) {
    weights::PlanRequest req;
    req.pack                      = up.pack;
    req.only_prefixes             = std::move(prefixes);
    req.sharding.world_size       = up.world;
    req.sharding.rank             = rank;
    req.sharding.ep_mode          = up.ep_mode;
    req.sharding.n_routed_experts = up.n_routed_experts;
    req.budget                    = up.budget;
    return req;
}

// A piece report's tensors as piece_name(name, rank); refuses one outside the shared prefixes.
bool add_pieces(const ge::BnzwWeightMap& w, uint32_t rank, const std::vector<std::string>& shared,
                ge::BnzwWeightMap& out, std::string* err) {
    for (const auto& [name, view] : w.by_name) {
        if (!has_prefix(name, shared)) {
            return fail(err, "the rank " + std::to_string(rank) + " piece upload holds " + name +
                                 ", which is not a shared expert tensor of the window");
        }
        out.by_name[piece_name(name, rank)] = view;
    }
    return true;
}

// Every rank's 6 piece tensors of every shared prefix (window layers, plus mtp.0..2 when enabled) are in the map.
bool check_pieces(const CardUpload& up, const std::vector<std::string>& shared, const ge::BnzwWeightMap& out,
                  std::string* err) {
    std::vector<std::string> names;
    for (const std::string& prefix : shared) {
        for (const char* t : kPieceTensors) names.push_back(prefix + t);
    }
    for (uint32_t r = 0; r < up.world; ++r) {
        for (const std::string& n : names) {
            if (out.find(piece_name(n, r)) == nullptr) return fail(err, "missing shared expert piece " + piece_name(n, r));
        }
    }
    return true;
}

}  // namespace

std::vector<std::string> own_prefixes(const std::vector<int32_t>& layers) {
    std::vector<std::string> out;
    for (int32_t layer : layers) out.push_back("layers." + std::to_string(layer) + ".");
    out.insert(out.end(), {"embed.weight", "norm.weight", "head.weight"});
    if (mtp_upload_enabled()) {
        const std::vector<std::string> mtp = mtp_layer_prefixes(kDefaultMtpLayers);
        out.insert(out.end(), mtp.begin(), mtp.end());
    }
    return out;
}

std::vector<std::string> shared_prefixes(const std::vector<int32_t>& layers) {
    std::vector<std::string> out;
    for (int32_t layer : layers) out.push_back(shared_prefix(layer));
    if (mtp_upload_enabled()) {
        const std::vector<std::string> mtp = mtp_shared_prefixes(kDefaultMtpLayers);
        out.insert(out.end(), mtp.begin(), mtp.end());
    }
    return out;
}

std::vector<uint32_t> piece_ranks(const CardUpload& up) {
    std::vector<uint32_t> out;
    for (uint32_t r = 0; r < up.world; ++r) {
        if (r != up.rank) out.push_back(r);
    }
    return out;
}

std::vector<weights::PlanRequest> card_requests(const CardUpload& up) {
    std::vector<weights::PlanRequest> out;
    out.push_back(request_for(up, up.rank, own_prefixes(up.layers)));
    for (uint32_t r : piece_ranks(up)) out.push_back(request_for(up, r, shared_prefixes(up.layers)));
    return out;
}

std::string piece_name(const std::string& name, uint32_t rank) { return name + "@r" + std::to_string(rank); }

bool merge_card_weights(const CardUpload& up, const std::vector<weights::UploadReport>& reports,
                        ge::BnzwWeightMap& out, std::string* err) {
    out = ge::BnzwWeightMap{};
    if (up.world == 0u || up.rank >= up.world || reports.size() != up.world) {
        return fail(err, std::to_string(reports.size()) + " upload reports for TP" + std::to_string(up.world) +
                             " rank " + std::to_string(up.rank) + " (card_requests gives one per rank file)");
    }
    drop_pack_cache(up);
    const std::vector<std::string> shared = shared_prefixes(up.layers);
    const std::vector<uint32_t>    ranks  = piece_ranks(up);
    ge::BnzwWeightMap              merged;
    merged.rank       = up.rank;
    merged.world_size = up.world;
    merged.by_name    = reports[0].weights.by_name;
    for (const auto& [name, view] : reports[0].weights.by_name) {
        if (has_prefix(name, shared)) merged.by_name[piece_name(name, up.rank)] = view;
    }
    for (size_t i = 1; i < reports.size(); ++i) {
        if (!add_pieces(reports[i].weights, ranks[i - 1], shared, merged, err)) return false;
    }
    if (!check_pieces(up, shared, merged, err)) return false;
    out = std::move(merged);
    return true;
}

}  // namespace banz::dsv41
