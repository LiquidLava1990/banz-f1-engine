// Qwen4 vision hooks for banz_qwen4_runner: request images, prefix-cache key ids, M-RoPE rope rows per slot and
// the ViT row splice map. Inert unless BANZ_VISION=1: with the lever off every rope row equals its position, the
// rope table keeps max_seq rows and key ids equal the prompt ids.
//
// Rope rows: the runner's table is FP32 [table_rows, 128] (cos, cos, sin, sin over 32 frequencies, rotary 64,
// theta 1e7). Rows [0, max_seq) are 1D positions. With the lever on, each slot owns rows_per_slot more rows past
// max_seq; admit() writes one M-RoPE row per image token there (interleaved sections 11, 11, 10). A prompt token
// uses its planned row; a later token at slot position p uses p + delta (Qwen3-VL get_rope_index).
#pragma once

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace banz::qvis {

constexpr double kRopeTheta = 10000000.0;
constexpr int kFreqs = 32;
constexpr int kRowFloats = 128;
constexpr uint32_t kMerge = 2;
constexpr uint32_t kDefaultRowsPerSlot = 8192;

inline bool lever_on() {
    static const bool on = [] {
        const char* v = std::getenv("BANZ_VISION");
        return v != nullptr && std::strcmp(v, "1") == 0;
    }();
    return on;
}

// Extra fields of the runner's ready line. Once the ViT tower is loaded it holds ",\"vision\":true", which turns
// image input on in the server; so the lever (BANZ_VISION=1) lives only in the runner's environment.
inline std::string& ready_fields() {
    static std::string fields;
    return fields;
}
inline void mark_tower_ready() { ready_fields() = ",\"vision\":true"; }

// BANZ_VISION_ROWS: image rows reserved per slot (512 B each); must cover the server's max image tokens per request.
inline uint32_t rows_per_slot_env() {
    const char* v = std::getenv("BANZ_VISION_ROWS");
    const long n = v ? std::strtol(v, nullptr, 10) : long(kDefaultRowsPerSlot);
    return uint32_t(std::clamp(n, 256L, 65536L));
}

struct Image {
    std::string digest;                                   // 64 lowercase hex (server image_digest)
    uint32_t start = 0, len = 0, grid_h = 0, grid_w = 0;  // prompt span; patch grid (merge 2)
    std::string pixels_path;  // "" (rows cached on the card) or <dir>/banz_qimg_<digest>.f32|.bf16 (pixels_path_ok)
    uint32_t llm_h() const { return grid_h / kMerge; }
    uint32_t llm_w() const { return grid_w / kMerge; }
};

// Where the server stages patch rows (shm first, then its disk spill dir); nothing else is ever read.
inline constexpr const char* kPixelDirs[] = {"/dev/shm", "/tmp/banz_qimg"};
inline bool pixels_path_ok(const std::string& path, const std::string& digest) {
    if (path.empty()) return true;  // the server sends no file for a digest this card already holds
    for (const char* dir : kPixelDirs) {
        const std::string stem = std::string(dir) + "/banz_qimg_" + digest;
        if (path == stem + ".f32" || path == stem + ".bf16") return true;
    }
    return false;
}

// "" when valid, else an actionable message.
inline std::string validate(const std::vector<Image>& imgs, size_t n_prompt) {
    uint64_t end = 0;
    for (const Image& im : imgs) {
        if (im.digest.size() != 64 || im.digest.find_first_not_of("0123456789abcdef") != std::string::npos)
            return "images: digest must be 64 lowercase hex chars";
        if (im.grid_h == 0 || im.grid_w == 0 || im.grid_h % kMerge != 0 || im.grid_w % kMerge != 0)
            return "images: grid_h and grid_w must be positive and even";
        if (uint64_t(im.llm_h()) * im.llm_w() != im.len) return "images: len must equal (grid_h/2)*(grid_w/2)";
        if (im.start < end || uint64_t(im.start) + im.len > n_prompt)
            return "images: spans must be ascending, disjoint and inside prompt_ids";
        if (!pixels_path_ok(im.pixels_path, im.digest))
            return "images: pixels_path must be empty or /dev/shm or /tmp/banz_qimg + /banz_qimg_<digest>.f32|.bf16";
        end = uint64_t(im.start) + im.len;
    }
    return {};
}

// Parses root["images"] (runner JsonVal: kind, arr, get, as_str, as_u64). No field means text-only.
template <class J>
std::string parse_images(const J& root, size_t n_prompt, std::vector<Image>& out) {
    out.clear();
    const J* arr = root.get("images");
    if (arr == nullptr || arr->kind == J::Kind::Null) return {};
    if (arr->kind != J::Kind::Array) return "images: must be an array";
    for (const J& e : arr->arr) {
        Image im;
        const auto num = [&](const char* k, uint32_t& dst) {
            const J* v = e.get(k);
            const auto u = v ? v->as_u64() : decltype(v->as_u64()){};
            if (!u || *u > 0xffffffffULL) return false;
            dst = uint32_t(*u);
            return true;
        };
        const J* d = e.get("digest");
        const J* p = e.get("pixels_path");
        if (!d || !p || !d->as_str() || !p->as_str()) return "images: digest and pixels_path must be strings";
        im.digest = *d->as_str();
        im.pixels_path = *p->as_str();
        if (!num("start", im.start) || !num("len", im.len) || !num("grid_h", im.grid_h) || !num("grid_w", im.grid_w))
            return "images: start, len, grid_h and grid_w must be unsigned integers";
        out.push_back(std::move(im));
    }
    std::string err = validate(out, n_prompt);
    if (!err.empty()) out.clear();
    return err;
}

// Prefix-cache key (checkpoint save, restore and match): the prompt ids for text, the ids before the first image
// otherwise. A cached prefix never reaches an image row: those ids are all <|image_pad|>, so no cache could tell
// two images apart (B6C, Sol review blocker 8; the server cuts its keys the same way). Saves at a deeper position
// are refused (save_prefix_checkpoint needs the key to cover its position). Embeddings and PLE keep the real ids.
inline std::vector<int32_t> key_ids(const std::vector<int32_t>& ids, const std::vector<Image>& imgs) {
    const size_t cut = imgs.empty() ? ids.size() : std::min<size_t>(imgs.front().start, ids.size());
    return std::vector<int32_t>(ids.begin(), ids.begin() + std::ptrdiff_t(cut));
}

// The runner's read ack for a staged rows file: delete it. True when the file is gone (deleted now or before);
// a failed delete is logged and returns false, and the server keeps counting the file until it deletes it itself
// (qwen_vision_stage.rs, Sol review blocker 9). An empty path (the card held the digest) needs no ack.
inline bool ack_pixels(const std::string& path) {
    if (path.empty() || std::remove(path.c_str()) == 0 || errno == ENOENT) return true;
    std::fprintf(stderr, "[WARN] qwen vision: could not delete %s after reading it (%s); the server deletes it when the request ends\n",
                 path.c_str(), std::strerror(errno));
    return false;
}


inline int axis_of(int i) {
    if (i % 3 == 1 && i < 33) return 1;
    if (i % 3 == 2 && i < 30) return 2;
    return 0;
}

// One table row for M-RoPE position (t, h, w); (p, p, p) gives the runner's 1D row bit for bit.
inline void fill_row(float* row, int32_t t, int32_t h, int32_t w) {
    const int32_t pos[3] = {t, h, w};
    for (int i = 0; i < kFreqs; ++i) {
        const double inv = 1.0 / std::pow(kRopeTheta, double(2 * i) / double(64u));
        const double ang = double(pos[axis_of(i)]) * inv;
        const float c = float(std::cos(ang)), s = float(std::sin(ang));
        row[i] = c; row[32 + i] = c; row[64 + i] = s; row[96 + i] = s;
    }
}

class RopeSlots {
public:
    void init(uint32_t max_seq, uint32_t slots, uint32_t rows_per_slot, bool on) {
        max_seq_ = max_seq;
        on_ = on;
        rows_per_slot_ = on ? rows_per_slot : 0u;
        plans_.assign(on ? slots : 0u, Plan{});
    }
    bool on() const { return on_; }
    uint32_t table_rows() const { return max_seq_ + uint32_t(plans_.size()) * rows_per_slot_; }

    // Plans a request in a slot (call for every request, text-only included). rows gets the image rows to
    // upload at table row first_row (128 floats each). Throws std::invalid_argument; the slot is then text-only.
    void admit(uint32_t slot, uint32_t n_prompt, const std::vector<Image>& imgs, std::vector<float>& rows, uint32_t& first_row) {
        rows.clear();
        first_row = max_seq_ + slot * rows_per_slot_;
        if (!on_) return;
        if (slot >= plans_.size()) throw std::invalid_argument("qwen vision: slot " + std::to_string(slot) + " out of range");
        plans_[slot] = Plan{};
        if (imgs.empty()) return;
        uint64_t total = 0;
        for (const Image& im : imgs) total += im.len;
        if (total > rows_per_slot_)
            throw std::invalid_argument("qwen vision: " + std::to_string(total) + " image rows > " + std::to_string(rows_per_slot_) +
                                        " per slot; raise BANZ_VISION_ROWS or lower the server max_pixels");
        const std::string err = validate(imgs, n_prompt);
        if (!err.empty()) throw std::invalid_argument("qwen vision: " + err);
        plans_[slot] = build(n_prompt, imgs, first_row, rows);
    }
    void release(uint32_t slot) {
        if (slot < plans_.size()) plans_[slot] = Plan{};
    }
    // Rope table row for the token at KV position pos of a slot.
    int32_t row(uint32_t slot, uint32_t pos) const {
        if (slot >= plans_.size() || plans_[slot].n_prompt == 0) return int32_t(pos);
        const Plan& p = plans_[slot];
        return pos < p.n_prompt ? p.rope_idx[pos] : int32_t(int64_t(pos) + p.delta);
    }
    void rows_for_batch(const uint32_t* slots, const int32_t* pos, uint32_t n, int32_t* out) const {
        for (uint32_t i = 0; i < n; ++i) out[i] = pos[i] < 0 ? pos[i] : row(slots[i], uint32_t(pos[i]));
    }

private:
    struct Plan {
        uint32_t n_prompt = 0;
        int64_t delta = 0;
        std::vector<int32_t> rope_idx;
    };
    static Plan build(uint32_t n, const std::vector<Image>& imgs, uint32_t first_row, std::vector<float>& rows) {
        Plan p;
        p.n_prompt = n;
        p.rope_idx.resize(n);
        int64_t cur = 0;
        uint32_t i = 0, k_row = 0;
        for (const Image& im : imgs) {
            for (; i < im.start; ++i, ++cur) p.rope_idx[i] = int32_t(cur);
            rows.resize(size_t(k_row + im.len) * kRowFloats);
            for (uint32_t k = 0; k < im.len; ++k, ++i, ++k_row) {
                p.rope_idx[i] = int32_t(first_row + k_row);
                fill_row(rows.data() + size_t(k_row) * kRowFloats, int32_t(cur), int32_t(cur + k / im.llm_w()), int32_t(cur + k % im.llm_w()));
            }
            cur += std::max(im.llm_h(), im.llm_w());
        }
        for (; i < n; ++i, ++cur) p.rope_idx[i] = int32_t(cur);
        p.delta = cur - int64_t(n);
        return p;
    }
    uint32_t max_seq_ = 0, rows_per_slot_ = 0;
    bool on_ = false;
    std::vector<Plan> plans_;
};

// Rows of a prefill chunk [p0, p0 + T) that take ViT rows: chunk_row, image index, row in that image, count.
struct SpliceRun {
    uint32_t chunk_row = 0, image = 0, image_row = 0, count = 0;
};
inline std::vector<SpliceRun> splice_runs(const std::vector<Image>& imgs, uint32_t p0, uint32_t T) {
    std::vector<SpliceRun> out;
    for (uint32_t i = 0; i < imgs.size(); ++i) {
        const uint64_t a = std::max<uint64_t>(imgs[i].start, p0);
        const uint64_t b = std::min<uint64_t>(uint64_t(imgs[i].start) + imgs[i].len, uint64_t(p0) + T);
        if (a < b) out.push_back({uint32_t(a - p0), i, uint32_t(a - imgs[i].start), uint32_t(b - a)});
    }
    return out;
}

}  // namespace banz::qvis
