// DeepSeek V4.1 1214 vision tower on the host CPU for banz_dsv41_runner (flag BANZ_DSV41_VISION=1, off by default).
//
// The server (server/src/dsv41_vision.rs) expands every image placeholder into START + (IMAGE * w + NEWLINE) * h + END
// positions that all carry token 129264, and hands the runner a DSV41VL1 stage file: one type per position and the
// BF16 patches of each image. This module turns that file into the embedding rows the text model reads at those
// positions and the mask its MoE gate routes with (ffn.gate.bias_vl), without card memory and without an MME bake:
//   parse_stage_file    the hand-off file; check_stage_layout holds every span against its image grid
//   Dsv41VisionTower    vit.cfg + manifest.tsv + weights.bf16 of the pack's vision/ sidecar (mapped once, BF16 as
//                       shipped), the 32 block tower, the 3 x 3 unfold aligner, the span splice and a digest cache
//   OverrideRows        sparse (position -> BF16 row) table, the image mask, the per chunk splice helpers and
//                       match_ids (image aware ids for KV prefix reuse: the bare ids are 129264 at every span position)
//   stage_path_from_request   the "vision_stage" path of one request line of the server's JSONL
//
// Use (one tower on the host, its rows go to every rank's embedding stream):
//   vision_cpu::Dsv41VisionTower tower;
//   if (!tower.init(vision_dir, &err)) return false;                                   // once at start
//   vision_cpu::OverrideRows rows;
//   std::vector<int8_t> types;
//   if (!tower.encode_stage_file(stage_path, &rows, &types, &err)) return false;       // once a request with images
//   rows.find(position)                 // the BF16 row that replaces the token embedding there, nullptr on text
//   rows.image_mask[position]           // 1: the MoE gate takes bias_vl and the engram is off (step.is_image)
//
// Math (the checkpoint's inference/vision.py; engine/include/banz/vit_engine.hpp plans the same ops for a card):
//   x = patches[N, 3 * 14 * 14] . patch.w^T + patch.b
//   each block: q, k, v = split3(rms(x, n1) . qkv.w^T + qkv.b), each [N, heads, head_dim]
//               2D rope on q and k: the halves (a, b) of a head turn to (a cos - b sin, b cos + a sin); the first
//               head_dim / 4 lanes turn by row * f_j, the next head_dim / 4 by col * f_j, f_j = theta^(-4j / head_dim)
//               x += softmax(q k^T / sqrt(head_dim)) v . o.w^T + o.b          (every patch attends to every patch)
//               gate, up = split2(rms(x, n2) . fc1.w^T);  x += (silu(gate) * up) . fc2.w^T
//   f = rms(x, post); each 3 x 3 window (zero padded right and bottom) is one row [dim * 9], channel major
//   rows = gelu_erf(window . proj1.w^T + proj1.b) . proj2.w^T + proj2.b      [ceil(h / 3) * ceil(w / 3), lm_dim]
// Weights and patches are BF16 as shipped, the arithmetic is FP32 and only the finished rows are rounded to BF16.
//
// Speed: a bounded worker pool (BANZ_DSV41_VISION_THREADS, default 16; BANZ_DSV41_VISION_CPUS=96-111 keeps the
// workers on the named Linux cores) and AVX-512 kernels picked at run time, with portable kernels as the fallback
// (BANZ_DSV41_VISION_SIMD=0 forces them). Weight rows are widened to FP32 four at a time beside the rows that read
// them, so the pack stays one read only mapping. BANZ_DSV41_VISION_CACHE_MB (default 1024) bounds the digest cache
// and BANZ_DSV41_VISION_MAX_PATCHES (default 16384) the largest image.
#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <fstream>
#include <limits>
#include <list>
#include <memory>
#include <mutex>
#include <random>
#include <sstream>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

#if defined(__linux__) || defined(__unix__) || defined(__APPLE__)
#define BANZ_DSV41_VISION_POSIX 1
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif
#if defined(__linux__)
#include <pthread.h>
#include <sched.h>
#endif
// -DBANZ_DSV41_VISION_PORTABLE_ONLY builds without the AVX-512 kernels.
#if (defined(__x86_64__) || defined(_M_X64)) && (defined(__GNUC__) || defined(__clang__)) && \
    !defined(BANZ_DSV41_VISION_PORTABLE_ONLY)
#define BANZ_DSV41_VISION_AVX512 1
#include <immintrin.h>
#endif

namespace banz::dsv41::vision_cpu {

static_assert(std::endian::native == std::endian::little, "the stage file and weights.bf16 are little endian");

inline constexpr char     kStageMagic[8]   = {'D', 'S', 'V', '4', '1', 'V', 'L', '1'};
inline constexpr int32_t  kImageTokenId    = 129264;
inline constexpr int8_t   kText            = -1;
inline constexpr int8_t   kImageStart      = 0;
inline constexpr int8_t   kImage           = 1;
inline constexpr int8_t   kImageNewLine    = 2;
inline constexpr int8_t   kImageEnd        = 3;
inline constexpr uint32_t kStagePatchElems = 3u * 14u * 14u;  // BF16 values of one patch in the stage file
inline constexpr uint32_t kStageMerge      = 3u;              // the server's DOWNSAMPLE
inline constexpr uint64_t kMaxStagePatches = 1u << 20;        // refuses a corrupt grid before it sizes a buffer
inline constexpr uint32_t kMaxHeadDim      = 256u;
inline constexpr size_t   kMaxThreads      = 64u;

namespace detail {

inline bool fail(std::string* err, const std::string& what) {
    if (err != nullptr) *err = "dsv41 vision: " + what;
    return false;
}

inline std::string trimmed(const std::string& s) {
    const char*  blank = " \t\r\n";
    const size_t first = s.find_first_not_of(blank);
    if (first == std::string::npos) return {};
    return s.substr(first, s.find_last_not_of(blank) - first + 1u);
}

inline std::vector<std::string> split(const std::string& s, char sep) {
    std::vector<std::string> parts;
    size_t                   from = 0u;
    for (size_t at = s.find(sep); at != std::string::npos; at = s.find(sep, from)) {
        parts.push_back(s.substr(from, at - from));
        from = at + 1u;
    }
    parts.push_back(s.substr(from));
    return parts;
}

inline bool parse_u64(const std::string& text, uint64_t* out) {
    if (text.empty() || text[0] < '0' || text[0] > '9') return false;  // strtoull would take a sign or a blank
    char* end = nullptr;
    errno     = 0;
    const unsigned long long v = std::strtoull(text.c_str(), &end, 10);
    if (errno != 0 || end == nullptr || *end != '\0') return false;
    *out = v;
    return true;
}

inline bool parse_f32(const std::string& text, float* out) {
    char*       end = nullptr;
    const float v   = std::strtof(text.c_str(), &end);
    if (text.empty() || end == text.c_str() || *end != '\0' || !std::isfinite(v)) return false;
    *out = v;
    return true;
}

inline bool read_file(const std::string& path, std::string* out) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;
    std::ostringstream ss;
    ss << f.rdbuf();
    *out = ss.str();
    return true;
}

}  // namespace detail

// True when the runner was started with BANZ_DSV41_VISION=1 (the flag the server reads too).
inline bool enabled() {
    const char* v = std::getenv("BANZ_DSV41_VISION");
    return v != nullptr && detail::trimmed(v) == "1";
}

inline float bf16_to_f32(uint16_t b) noexcept {
    const uint32_t u = uint32_t(b) << 16;
    float          f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

inline uint16_t f32_to_bf16(float f) noexcept {  // round to nearest even, NaN stays a quiet NaN
    uint32_t u = 0u;
    std::memcpy(&u, &f, sizeof(u));
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return uint16_t((u >> 16) | 0x0040u);
    return uint16_t((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}

inline bool bf16_finite(uint16_t b) noexcept { return (b & 0x7F80u) != 0x7F80u; }

// ======================= the DSV41VL1 stage file =======================
// Little endian: magic[8], n_tokens u32, n_images u32, token_types i8 x n_tokens, then for each image
// start u32, n_vit_h u32, n_vit_w u32 and the BF16 patches [n_vit_h * n_vit_w, 3, 14, 14].
struct StageImage {
    uint32_t              start = 0u, n_vit_h = 0u, n_vit_w = 0u;
    std::vector<uint16_t> patches;
    bool operator==(const StageImage&) const = default;
};

struct Stage {
    std::vector<int8_t>     token_types;  // one per prompt position
    std::vector<StageImage> images;       // in prompt order
    bool operator==(const Stage&) const = default;
};

inline uint32_t llm_side(uint32_t n_vit, uint32_t merge = kStageMerge) { return (n_vit + merge - 1u) / merge; }

// Positions an image takes in the prompt: START, then per LLM row its tokens and a NEWLINE, then END.
inline uint64_t span_tokens(const StageImage& im, uint32_t merge = kStageMerge) {
    return uint64_t(llm_side(im.n_vit_h, merge)) * (uint64_t(llm_side(im.n_vit_w, merge)) + 1u) + 2u;
}

namespace detail {

inline constexpr uint64_t kImageHeaderBytes = 12u;  // start, n_vit_h, n_vit_w

struct ByteReader {
    const uint8_t* at   = nullptr;
    size_t         left = 0u;
    bool take(uint64_t n, const uint8_t** out) {
        if (n > left) return false;
        *out = at;
        at += n;
        left -= size_t(n);
        return true;
    }
    bool u32(uint32_t* v) {
        const uint8_t* p = nullptr;
        if (!take(4u, &p)) return false;
        *v = uint32_t(p[0]) | uint32_t(p[1]) << 8 | uint32_t(p[2]) << 16 | uint32_t(p[3]) << 24;
        return true;
    }
};

inline bool read_types(ByteReader& r, uint32_t n_tokens, std::vector<int8_t>* types, std::string* err) {
    const uint8_t* raw = nullptr;
    if (!r.take(n_tokens, &raw)) {
        return fail(err, "stage file ends inside its " + std::to_string(n_tokens) + " token types");
    }
    types->resize(n_tokens);
    for (uint32_t i = 0; i < n_tokens; ++i) {
        const int8_t t = int8_t(raw[i]);
        if (t < kText || t > kImageEnd) {
            return fail(err, "stage file position " + std::to_string(i) + " has type " + std::to_string(int(t)) +
                                 ", want -1 (text) to 3 (image end)");
        }
        (*types)[i] = t;
    }
    return true;
}

inline bool read_image(ByteReader& r, uint32_t patch_elems, size_t index, StageImage* im, std::string* err) {
    const std::string which = "image " + std::to_string(index);
    if (!r.u32(&im->start) || !r.u32(&im->n_vit_h) || !r.u32(&im->n_vit_w)) {
        return fail(err, "stage file ends inside the header of " + which);
    }
    const uint64_t patches = uint64_t(im->n_vit_h) * im->n_vit_w;
    if (patches == 0u || patches > kMaxStagePatches) {
        return fail(err, which + " has a grid of " + std::to_string(im->n_vit_h) + " x " +
                             std::to_string(im->n_vit_w) + " patches (corrupt stage file?)");
    }
    const uint64_t values = patches * patch_elems;
    const uint8_t* raw    = nullptr;
    if (!r.take(values * 2u, &raw)) {
        return fail(err, "stage file ends inside the patches of " + which + " (want " + std::to_string(values * 2u) +
                             " bytes, " + std::to_string(r.left) + " left)");
    }
    im->patches.resize(size_t(values));
    std::memcpy(im->patches.data(), raw, size_t(values) * 2u);
    return true;
}

inline int8_t span_type(uint64_t offset, uint64_t llm_w, uint64_t len) {
    if (offset == 0u) return kImageStart;
    if (offset + 1u == len) return kImageEnd;
    return (offset - 1u) % (llm_w + 1u) == llm_w ? kImageNewLine : kImage;
}

inline bool all_text(const Stage& st, uint64_t from, uint64_t to, std::string* err) {
    for (uint64_t p = from; p < to; ++p) {
        if (st.token_types[size_t(p)] == kText) continue;
        return fail(err, "position " + std::to_string(p) + " has image type " +
                             std::to_string(int(st.token_types[size_t(p)])) + " outside every image span");
    }
    return true;
}

inline bool span_matches(const Stage& st, const StageImage& im, size_t index, uint32_t merge, std::string* err) {
    const uint64_t len = span_tokens(im, merge), llm_w = llm_side(im.n_vit_w, merge);
    for (uint64_t off = 0u; off < len; ++off) {
        const int8_t want = span_type(off, llm_w, len), got = st.token_types[size_t(im.start + off)];
        if (got == want) continue;
        return fail(err, "image " + std::to_string(index) + " span position " + std::to_string(im.start + off) +
                             " has type " + std::to_string(int(got)) + ", its " + std::to_string(im.n_vit_h) + " x " +
                             std::to_string(im.n_vit_w) + " grid wants " + std::to_string(int(want)));
    }
    return true;
}

}  // namespace detail

inline bool parse_stage_bytes(const uint8_t* data, size_t size, Stage* out, std::string* err,
                              uint32_t patch_elems = kStagePatchElems) {
    if (data == nullptr || out == nullptr || patch_elems == 0u) {
        return detail::fail(err, "parse_stage_bytes needs the bytes, an output and a patch size");
    }
    detail::ByteReader r{data, size};
    const uint8_t*     magic    = nullptr;
    uint32_t           n_tokens = 0u, n_images = 0u;
    if (!r.take(sizeof(kStageMagic), &magic) || std::memcmp(magic, kStageMagic, sizeof(kStageMagic)) != 0) {
        return detail::fail(err, "stage file does not start with DSV41VL1 (not a dsv41_vision::stage_bytes file)");
    }
    if (!r.u32(&n_tokens) || !r.u32(&n_images)) return detail::fail(err, "stage file ends inside its header");
    if (n_images > n_tokens) {
        return detail::fail(err, "stage file lists " + std::to_string(n_images) + " images for " +
                                     std::to_string(n_tokens) + " tokens");
    }
    Stage st;
    if (!detail::read_types(r, n_tokens, &st.token_types, err)) return false;
    if (uint64_t(n_images) * detail::kImageHeaderBytes > r.left) {  // before any image is sized
        return detail::fail(err, "stage file lists " + std::to_string(n_images) + " images but only " +
                                     std::to_string(r.left) + " bytes follow its token types");
    }
    st.images.resize(n_images);
    for (size_t i = 0; i < st.images.size(); ++i) {
        if (!detail::read_image(r, patch_elems, i, &st.images[i], err)) return false;
    }
    if (r.left != 0u) {
        return detail::fail(err, "stage file has " + std::to_string(r.left) + " bytes after its last image");
    }
    *out = std::move(st);
    return true;
}

// Every image span sits inside the prompt, in order, typed START + (IMAGE * w + NEWLINE) * h + END for its grid,
// and every other position is text.
inline bool check_stage_layout(const Stage& st, std::string* err, uint32_t merge = kStageMerge) {
    if (merge == 0u) return detail::fail(err, "check_stage_layout needs a merge of at least 1");
    uint64_t cursor = 0u;
    for (size_t i = 0; i < st.images.size(); ++i) {
        const StageImage& im  = st.images[i];
        const uint64_t    end = im.start + span_tokens(im, merge);
        if (im.start < cursor || end > st.token_types.size()) {
            return detail::fail(err, "image " + std::to_string(i) + " span [" + std::to_string(im.start) + ", " +
                                         std::to_string(end) + ") does not fit after position " +
                                         std::to_string(cursor) + " of a " +
                                         std::to_string(st.token_types.size()) + " token prompt");
        }
        if (!detail::all_text(st, cursor, im.start, err) || !detail::span_matches(st, im, i, merge, err)) return false;
        cursor = end;
    }
    return detail::all_text(st, cursor, st.token_types.size(), err);
}

// The bytes server/src/dsv41_vision.rs::stage_bytes writes for the same input.
inline std::vector<uint8_t> stage_bytes(const Stage& st) {
    std::vector<uint8_t> out(std::begin(kStageMagic), std::end(kStageMagic));
    const auto           put_u32 = [&out](uint64_t v) {
        for (uint32_t shift = 0u; shift < 32u; shift += 8u) out.push_back(uint8_t(v >> shift));
    };
    put_u32(st.token_types.size());
    put_u32(st.images.size());
    for (const int8_t t : st.token_types) out.push_back(uint8_t(t));
    for (const StageImage& im : st.images) {
        for (const uint32_t v : {im.start, im.n_vit_h, im.n_vit_w}) put_u32(v);
        const uint8_t* raw = reinterpret_cast<const uint8_t*>(im.patches.data());
        out.insert(out.end(), raw, raw + im.patches.size() * 2u);
    }
    return out;
}

inline bool parse_stage_file(const std::string& path, Stage* out, std::string* err,
                             uint32_t patch_elems = kStagePatchElems) {
    std::string bytes;
    if (!detail::read_file(path, &bytes)) {
        return detail::fail(err, "cannot read the stage file " + path + " (the server writes one per image request)");
    }
    return parse_stage_bytes(reinterpret_cast<const uint8_t*>(bytes.data()), bytes.size(), out, err, patch_elems);
}

namespace detail {

// line[*at] opens a JSON string: moves *at to its closing quote. False when the line ends inside it.
inline bool skip_json_string(std::string_view line, size_t* at) {
    for (size_t i = *at + 1u; i < line.size(); ++i) {
        if (line[i] == '\\') ++i;
        else if (line[i] == '"') return (*at = i, true);
    }
    return false;
}

inline size_t skip_blanks(std::string_view line, size_t at) {
    while (at < line.size() && (line[at] == ' ' || line[at] == '\t')) ++at;
    return at;
}

}  // namespace detail

// The "vision_stage" path of one request line of the server's JSONL (server/src/runner_bridge.rs sends it only
// with images): *path stays empty when the request has none. Only a top level key counts, so text inside the
// request cannot name a file. False on a torn line or a path that needs JSON escapes.
inline bool stage_path_from_request(std::string_view line, std::string* path, std::string* err) {
    path->clear();
    int depth = 0;
    for (size_t i = 0u; i < line.size(); ++i) {
        const char c = line[i];
        depth += (c == '{' || c == '[') ? 1 : ((c == '}' || c == ']') ? -1 : 0);
        if (c != '"') continue;
        const size_t name = i + 1u;
        if (!detail::skip_json_string(line, &i)) return detail::fail(err, "request line ends inside a string");
        size_t value = detail::skip_blanks(line, i + 1u);
        if (depth != 1 || line.substr(name, i - name) != "vision_stage" || value >= line.size() || line[value] != ':') {
            continue;
        }
        value = i = detail::skip_blanks(line, value + 1u);
        const bool quoted = value < line.size() && line[value] == '"';
        if (!quoted) return detail::fail(err, "request vision_stage is not a string");
        if (!detail::skip_json_string(line, &i)) return detail::fail(err, "request line ends inside a string");
        path->assign(line.substr(value + 1u, i - value - 1u));
        if (path->empty() || path->find('\\') != std::string::npos) {
            return detail::fail(err, "request vision_stage must be a plain path, got '" + *path + "'");
        }
        return true;
    }
    return true;
}

// ======================= vit.cfg =======================
struct Config {
    uint32_t layers = 0u, dim = 0u, heads = 0u, inter = 0u, patch = 0u, channels = 3u, merge = 0u, lm_dim = 0u;
    float    rope_theta = 10000.0f, eps = 1e-6f;
    uint32_t head_dim() const { return heads > 0u ? dim / heads : 0u; }
    uint32_t patch_in() const { return channels * patch * patch; }
    uint32_t proj_in() const { return dim * merge * merge; }
};

namespace detail {

inline bool set_config_field(Config& c, const std::string& key, const std::string& value, std::string* err) {
    struct Count {  // the limits keep patch_in() and proj_in() far inside 32 bits
        const char* name;
        uint32_t*   field;
        uint64_t    most;
    };
    const Count counts[] = {{"layers", &c.layers, 1024u}, {"dim", &c.dim, 65536u},      {"heads", &c.heads, 1024u},
                            {"inter", &c.inter, 65536u},  {"patch", &c.patch, 64u},     {"channels", &c.channels, 16u},
                            {"merge", &c.merge, 16u},     {"lm_dim", &c.lm_dim, 65536u}};
    for (const Count& count : counts) {
        if (key != count.name) continue;
        uint64_t   v     = 0u;
        const bool sized = parse_u64(value, &v) && v <= count.most;
        if (!sized) {
            return fail(err, "vit.cfg " + key + "=" + value + " is not a size up to " + std::to_string(count.most));
        }
        *count.field = uint32_t(v);
        return true;
    }
    if (key == "rope_theta" || key == "eps") {
        return parse_f32(value, key == "eps" ? &c.eps : &c.rope_theta) ||
               fail(err, "vit.cfg " + key + "=" + value + " is not a number");
    }
    const std::pair<const char*, const char*> fixed[] = {{"norm", "rms"},     {"mlp", "swiglu"}, {"order", "raster"},
                                                         {"proj", "unfold"}, {"temporal", "1"}, {"pos_grid", "0"}};
    for (const auto& [name, want] : fixed) {
        if (key != name) continue;
        return value == want || fail(err, "vit.cfg " + key + "=" + value + ", this tower runs " + key + "=" + want);
    }
    if (key == "head_pad") return true;  // the card's flash padding, nothing for the host
    return fail(err, "vit.cfg has the unknown key '" + key + "'");
}

inline bool check_config(const Config& c, std::string* err) {
    const std::pair<uint32_t, const char*> positive[] = {{c.layers, "layers"}, {c.dim, "dim"},     {c.heads, "heads"},
                                                         {c.inter, "inter"},   {c.patch, "patch"}, {c.merge, "merge"},
                                                         {c.lm_dim, "lm_dim"}, {c.channels, "channels"}};
    for (const auto& [value, name] : positive) {
        if (value == 0u) return fail(err, std::string("vit.cfg needs ") + name + " above 0");
    }
    if (c.dim % c.heads != 0u || c.head_dim() % 4u != 0u || c.head_dim() > kMaxHeadDim) {
        return fail(err, "vit.cfg dim / heads must be a head size that divides by 4 (2D rope halves), at most " +
                             std::to_string(kMaxHeadDim));
    }
    if (!(c.rope_theta > 0.0f) || !(c.eps > 0.0f)) return fail(err, "vit.cfg rope_theta and eps must be above 0");
    return true;
}

}  // namespace detail

inline bool parse_config(const std::string& text, Config* out, std::string* err) {
    Config c;
    for (const std::string& raw : detail::split(text, '\n')) {
        const std::string line = detail::trimmed(raw);
        const size_t      eq   = line.find('=');
        if (line.empty() || line[0] == '#' || eq == std::string::npos) continue;
        if (!detail::set_config_field(c, line.substr(0u, eq), line.substr(eq + 1u), err)) return false;
    }
    if (!detail::check_config(c, err)) return false;
    *out = c;
    return true;
}

inline bool load_config(const std::string& path, Config* out, std::string* err) {
    std::string text;
    if (!detail::read_file(path, &text)) {
        return detail::fail(err, "cannot read " + path + " (is --vision-dir the pack's vision/ folder?)");
    }
    return parse_config(text, out, err);
}

namespace detail {

// ======================= weights.bf16 =======================
// Read only view of the file: mapped where the host can map, else one copy in memory. Update a pack by replacing
// its folder: a mapped file that is cut or rewritten in place faults the process that reads it.
class MappedFile {
public:
    MappedFile() = default;
    MappedFile(const MappedFile&)            = delete;
    MappedFile& operator=(const MappedFile&) = delete;
    ~MappedFile() { reset(); }

    bool open(const std::string& path, std::string* err);
    const uint16_t* words() const { return words_; }
    uint64_t        n_words() const { return n_words_; }
    bool            mapped() const { return map_ != nullptr; }

private:
    void reset();
    const uint16_t*       words_   = nullptr;
    uint64_t              n_words_ = 0u;
    void*                 map_     = nullptr;
    size_t                map_len_ = 0u;
    std::vector<uint16_t> copy_;
};

inline void MappedFile::reset() {
#if defined(BANZ_DSV41_VISION_POSIX)
    if (map_ != nullptr) ::munmap(map_, map_len_);
#endif
    map_     = nullptr;
    map_len_ = 0u;
    words_   = nullptr;
    n_words_ = 0u;
    copy_.clear();
}

#if defined(BANZ_DSV41_VISION_POSIX)
inline bool MappedFile::open(const std::string& path, std::string* err) {
    reset();
    const int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) return fail(err, "cannot open " + path);
    struct stat info {};
    const bool  sized = ::fstat(fd, &info) == 0 && info.st_size >= 2;
    void*       map   = sized ? ::mmap(nullptr, size_t(info.st_size), PROT_READ, MAP_PRIVATE, fd, 0) : MAP_FAILED;
    ::close(fd);
    if (map == MAP_FAILED) return fail(err, "cannot map " + path + " (empty file or no address room)");
    map_     = map;
    map_len_ = size_t(info.st_size);
    words_   = static_cast<const uint16_t*>(map);
    n_words_ = uint64_t(info.st_size) / 2u;
    (void)::madvise(map, map_len_, MADV_WILLNEED);
    return true;
}
#else
inline bool MappedFile::open(const std::string& path, std::string* err) {
    reset();
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) return fail(err, "cannot open " + path);
    const uint64_t bytes = uint64_t(f.tellg());
    copy_.resize(size_t(bytes / 2u));
    f.seekg(0);
    if (copy_.empty() || !f.read(reinterpret_cast<char*>(copy_.data()), std::streamsize(copy_.size() * 2u))) {
        return fail(err, "cannot read " + path + " (empty file?)");
    }
    words_   = copy_.data();
    n_words_ = copy_.size();
    return true;
}
#endif

// manifest.tsv: name<TAB>offset in BF16 values<TAB>count<TAB>d0,d1,...
struct ManifestRow {
    uint64_t              offset = 0u, numel = 0u;
    std::vector<uint64_t> shape;
};
using Manifest = std::unordered_map<std::string, ManifestRow>;

inline bool parse_manifest_row(const std::string& line, std::string* name, ManifestRow* row) {
    const std::vector<std::string> fields = split(line, '\t');
    if (fields.size() != 4u || !parse_u64(fields[1], &row->offset) || !parse_u64(fields[2], &row->numel)) return false;
    uint64_t product = 1u;
    for (const std::string& dim : split(fields[3], ',')) {
        uint64_t d = 0u;
        if (!parse_u64(dim, &d) || (d != 0u && product > std::numeric_limits<uint64_t>::max() / d)) return false;
        row->shape.push_back(d);
        product *= d;
    }
    *name = fields[0];
    return product == row->numel;
}

inline bool load_manifest(const std::string& path, Manifest* out, std::string* err) {
    std::string text;
    if (!read_file(path, &text)) return fail(err, "cannot read " + path);
    size_t line_no = 0u;
    for (const std::string& raw : split(text, '\n')) {
        ++line_no;
        const std::string line = trimmed(raw);
        if (line.empty()) continue;
        std::string name;
        ManifestRow row;
        if (!parse_manifest_row(line, &name, &row)) {
            return fail(err, path + " line " + std::to_string(line_no) +
                                 " is not name, offset, count and a shape that multiplies to the count");
        }
        (*out)[name] = std::move(row);
    }
    return !out->empty() || fail(err, path + " lists no tensors");
}

struct Matrix {  // BF16 [rows, cols] inside the mapping, as the checkpoint stores a Linear weight
    const uint16_t* w    = nullptr;
    size_t          rows = 0u, cols = 0u;
};

struct BlockWeights {
    Matrix             qkv, o, fc1, fc2;
    std::vector<float> n1, n2, qkv_b, o_b;
};

struct Weights {
    MappedFile                blob;
    Matrix                    patch, proj1, proj2;
    std::vector<float>        patch_b, post, proj1_b, proj2_b;
    std::vector<uint16_t>     img_start, img_end, img_newline;  // BF16 [lm_dim] as shipped
    std::vector<BlockWeights> blocks;
    bool load(const std::string& dir, const Config& c, std::string* err);
};

// Finds a tensor, holds it against the shape vit.cfg implies and returns its values.
struct Binder {
    const Manifest&   man;
    const MappedFile& blob;
    std::string*      err;

    const uint16_t* locate(const std::string& name, uint64_t rows, uint64_t cols) const {
        const auto it = man.find(name);
        if (it == man.end()) {
            fail(err, "manifest.tsv lacks " + name + " (repack the vision/ sidecar)");
            return nullptr;
        }
        const ManifestRow& m      = it->second;
        const bool         shaped = m.numel == rows * cols && (cols == 1u || m.shape.front() == rows);
        const bool         inside = m.offset <= blob.n_words() && m.numel <= blob.n_words() - m.offset;  // no wrap
        if (!shaped || !inside) {
            fail(err, name + " holds " + std::to_string(m.numel) + " values at " + std::to_string(m.offset) +
                          ", vit.cfg wants [" + std::to_string(rows) + ", " + std::to_string(cols) + "] inside " +
                          std::to_string(blob.n_words()) + " values of weights.bf16");
            return nullptr;
        }
        return blob.words() + m.offset;
    }
    bool matrix(const std::string& name, size_t rows, size_t cols, Matrix* out) const {
        *out = Matrix{locate(name, rows, cols), rows, cols};
        return out->w != nullptr;
    }
    bool bf16(const std::string& name, size_t n, std::vector<uint16_t>* out) const {
        const uint16_t* src = locate(name, n, 1u);
        if (src != nullptr) out->assign(src, src + n);
        return src != nullptr;
    }
    bool f32(const std::string& name, size_t n, std::vector<float>* out) const {
        std::vector<uint16_t> raw;
        if (!bf16(name, n, &raw)) return false;
        out->resize(n);
        std::transform(raw.begin(), raw.end(), out->begin(), bf16_to_f32);
        return true;
    }
};

inline bool bind_block(const Binder& b, const Config& c, uint32_t layer, BlockWeights* bw) {
    const std::string p = "blk." + std::to_string(layer) + ".";
    const size_t      d = c.dim, inter = c.inter;
    return b.f32(p + "n1.w", d, &bw->n1) && b.f32(p + "n2.w", d, &bw->n2) &&
           b.matrix(p + "qkv.w", 3u * d, d, &bw->qkv) && b.f32(p + "qkv.b", 3u * d, &bw->qkv_b) &&
           b.matrix(p + "o.w", d, d, &bw->o) && b.f32(p + "o.b", d, &bw->o_b) &&
           b.matrix(p + "fc1.w", 2u * inter, d, &bw->fc1) && b.matrix(p + "fc2.w", d, inter, &bw->fc2);
}

inline bool Weights::load(const std::string& dir, const Config& c, std::string* err) {
    Manifest man;
    if (!load_manifest(dir + "/manifest.tsv", &man, err) || !blob.open(dir + "/weights.bf16", err)) return false;
    const Binder b{man, blob, err};
    const size_t d = c.dim, lm = c.lm_dim;
    bool ok = b.matrix("patch.w", d, c.patch_in(), &patch) && b.f32("patch.b", d, &patch_b) &&
              b.f32("post.w", d, &post) && b.matrix("proj1.w", lm, c.proj_in(), &proj1) &&
              b.f32("proj1.b", lm, &proj1_b) && b.matrix("proj2.w", lm, lm, &proj2) && b.f32("proj2.b", lm, &proj2_b) &&
              b.bf16("img.start", lm, &img_start) && b.bf16("img.end", lm, &img_end) &&
              b.bf16("img.newline", lm, &img_newline);
    blocks.resize(c.layers);
    for (uint32_t l = 0u; ok && l < c.layers; ++l) ok = bind_block(b, c, l, &blocks[l]);
    return ok;
}

// ======================= worker pool =======================
inline constexpr uint64_t kMaxCpus = 1024u;  // what a Linux cpu_set_t holds

// "96-111,120" to the cores it names; false on anything else, a core the affinity mask cannot hold included.
inline bool parse_cpu_list(const std::string& text, std::vector<int>* cpus) {
    for (const std::string& part : split(text, ',')) {
        const std::vector<std::string> ends = split(trimmed(part), '-');
        uint64_t                       lo = 0u, hi = 0u;
        if (ends.size() > 2u || !parse_u64(ends.front(), &lo) || !parse_u64(ends.back(), &hi)) return false;
        if (lo > hi || hi >= kMaxCpus) return false;
        for (uint64_t c = lo; c <= hi; ++c) cpus->push_back(int(c));
    }
    return true;
}

inline void pin_this_thread(const std::vector<int>& cpus) {
#if defined(__linux__)
    if (cpus.empty()) return;
    cpu_set_t set;
    CPU_ZERO(&set);
    for (const int c : cpus) {
        if (c >= 0 && c < CPU_SETSIZE) CPU_SET(c, &set);
    }
    (void)pthread_setaffinity_np(pthread_self(), sizeof(set), &set);
#else
    (void)cpus;
#endif
}

// A fixed set of threads: run() hands out task numbers to the workers and to the caller and returns when every
// task is done. Tasks must not throw.
class WorkerPool {
public:
    WorkerPool(size_t threads, const std::vector<int>& cpus) {
        try {
            for (size_t id = 1u; id < threads; ++id) {
                workers_.emplace_back([this, id, cpus] {
                    pin_this_thread(cpus);
                    loop(id);
                });
            }
        } catch (...) {  // a thread the host refused: the ones already running must end before this object goes
            shutdown();
            throw;
        }
    }
    WorkerPool(const WorkerPool&)            = delete;
    WorkerPool& operator=(const WorkerPool&) = delete;
    ~WorkerPool() { shutdown(); }

    size_t threads() const { return workers_.size() + 1u; }

    // fn(task, worker) for every task in [0, tasks); worker is below threads() and the caller is worker 0.
    template <class Fn>
    void run(size_t tasks, const Fn& fn) {
        if (workers_.empty() || tasks <= 1u) {
            for (size_t t = 0u; t < tasks; ++t) fn(t, size_t(0u));
            return;
        }
        {
            const std::lock_guard<std::mutex> lock(mu_);
            ctx_   = &fn;
            thunk_ = [](const void* ctx, size_t task, size_t worker) { (*static_cast<const Fn*>(ctx))(task, worker); };
            tasks_ = tasks;
            next_.store(0u);
            pending_ = workers_.size();
            ++epoch_;
        }
        wake_.notify_all();
        drain(0u);
        std::unique_lock<std::mutex> lock(mu_);
        done_.wait(lock, [this] { return pending_ == 0u; });
    }

private:
    using Thunk = void (*)(const void*, size_t, size_t);

    void shutdown() {
        {
            const std::lock_guard<std::mutex> lock(mu_);
            stop_ = true;
        }
        wake_.notify_all();
        for (std::thread& t : workers_) t.join();
        workers_.clear();
    }

    void drain(size_t worker) {
        for (size_t t = next_.fetch_add(1u); t < tasks_; t = next_.fetch_add(1u)) thunk_(ctx_, t, worker);
    }

    void loop(size_t worker) {
        uint64_t                     seen = 0u;
        std::unique_lock<std::mutex> lock(mu_);
        while (true) {
            wake_.wait(lock, [&] { return stop_ || epoch_ != seen; });
            if (stop_) return;
            seen = epoch_;
            lock.unlock();
            drain(worker);
            lock.lock();
            if (--pending_ == 0u) done_.notify_one();
        }
    }

    std::mutex               mu_;
    std::condition_variable  wake_, done_;
    const void*              ctx_   = nullptr;
    Thunk                    thunk_ = nullptr;
    size_t                   tasks_ = 0u, pending_ = 0u;
    uint64_t                 epoch_ = 0u;
    std::atomic<size_t>      next_{0u};
    bool                     stop_ = false;
    std::vector<std::thread> workers_;
};

// ======================= kernels =======================
// out[i][0 .. 16) += sum over n < len of a[i][n] * b[n * b_stride + 0 .. 16), for eight rows i.
struct AxpyArgs {
    float*       out[8];
    const float* a[8];
    const float* b;
    size_t       b_stride, len;
};

// sums[i * 4 + j] = x[i][0 .. len) . w[j * w_stride + 0 .. len): four input rows against four weight rows.
struct DotArgs {
    const float* x[4];
    const float* w;
    size_t       w_stride, len;
};

struct Kernels {
    const char* name;
    void (*widen)(const uint16_t* src, float* dst, size_t n);  // BF16 to FP32
    void (*dot4x4)(const DotArgs& g, float* sums);
    void (*axpy8)(const AxpyArgs& g);
    void (*exp)(float* x, size_t n);      // in place
    void (*softmax)(float* x, size_t n);  // in place, n >= 1
};

inline void widen_portable(const uint16_t* src, float* dst, size_t n) {
    for (size_t i = 0u; i < n; ++i) dst[i] = bf16_to_f32(src[i]);
}

inline void dot4x4_portable(const DotArgs& g, float* sums) {
    float acc[16] = {};
    for (size_t k = 0u; k < g.len; ++k) {
        for (size_t i = 0u; i < 4u; ++i) {
            const float xv = g.x[i][k];
            for (size_t j = 0u; j < 4u; ++j) acc[i * 4u + j] += xv * g.w[j * g.w_stride + k];
        }
    }
    std::memcpy(sums, acc, sizeof(acc));
}

inline void axpy8_portable(const AxpyArgs& g) {
    for (size_t i = 0u; i < 8u; ++i) {
        float acc[16];
        std::memcpy(acc, g.out[i], sizeof(acc));
        for (size_t n = 0u; n < g.len; ++n) {
            const float  s = g.a[i][n];
            const float* v = g.b + n * g.b_stride;
            for (size_t c = 0u; c < 16u; ++c) acc[c] += s * v[c];
        }
        std::memcpy(g.out[i], acc, sizeof(acc));
    }
}

// Both exp kernels hold x to [-87.3, 88] so the result stays a finite float (a NaN stays a NaN).
inline void exp_portable(float* x, size_t n) {
    for (size_t i = 0u; i < n; ++i) x[i] = std::exp(std::clamp(x[i], -87.3f, 88.0f));
}

// Weights under e^-70 of the largest become exact zeros: FP32 sums lose them anyway, and left in they would scale
// to subnormals that stall every multiply that reads them.
inline constexpr float kSoftmaxFloor = 3.9e-31f;

inline void softmax_portable(float* x, size_t n) {
    const float top = *std::max_element(x, x + n);
    double      sum = 0.0;
    for (size_t i = 0u; i < n; ++i) {
        x[i] = std::exp(x[i] - top);
        sum += double(x[i]);
    }
    const float inv = float(1.0 / sum);
    for (size_t i = 0u; i < n; ++i) x[i] = x[i] >= kSoftmaxFloor ? x[i] * inv : 0.0f;
}

#if defined(BANZ_DSV41_VISION_AVX512)
#define BANZ_DSV41_V512 __attribute__((target("avx512f")))

inline uint16_t lane_mask(size_t left) { return left >= 16u ? uint16_t(0xFFFFu) : uint16_t((1u << left) - 1u); }

BANZ_DSV41_V512 inline void widen_avx512(const uint16_t* src, float* dst, size_t n) {
    size_t i = 0u;
    for (; i + 16u <= n; i += 16u) {
        const __m256i half = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i));
        _mm512_storeu_ps(dst + i, _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(half), 16)));
    }
    for (; i < n; ++i) dst[i] = bf16_to_f32(src[i]);
}

// Sixteen running sums stay in registers: eight loads feed sixteen multiply adds a step.
BANZ_DSV41_V512 inline void dot4x4_avx512(const DotArgs& g, float* sums) {
    const float *w0 = g.w, *w1 = w0 + g.w_stride, *w2 = w1 + g.w_stride, *w3 = w2 + g.w_stride;
    __m512 a0 = _mm512_setzero_ps(), a1 = a0, a2 = a0, a3 = a0, b0 = a0, b1 = a0, b2 = a0, b3 = a0;
    __m512 c0 = a0, c1 = a0, c2 = a0, c3 = a0, d0 = a0, d1 = a0, d2 = a0, d3 = a0;
    for (size_t k = 0u; k < g.len; k += 16u) {
        const __mmask16 m  = lane_mask(g.len - k);
        const __m512    v0 = _mm512_maskz_loadu_ps(m, w0 + k), v1 = _mm512_maskz_loadu_ps(m, w1 + k);
        const __m512    v2 = _mm512_maskz_loadu_ps(m, w2 + k), v3 = _mm512_maskz_loadu_ps(m, w3 + k);
        const __m512    p = _mm512_maskz_loadu_ps(m, g.x[0] + k), q = _mm512_maskz_loadu_ps(m, g.x[1] + k);
        const __m512    r = _mm512_maskz_loadu_ps(m, g.x[2] + k), s = _mm512_maskz_loadu_ps(m, g.x[3] + k);
        a0 = _mm512_fmadd_ps(p, v0, a0), a1 = _mm512_fmadd_ps(p, v1, a1);
        a2 = _mm512_fmadd_ps(p, v2, a2), a3 = _mm512_fmadd_ps(p, v3, a3);
        b0 = _mm512_fmadd_ps(q, v0, b0), b1 = _mm512_fmadd_ps(q, v1, b1);
        b2 = _mm512_fmadd_ps(q, v2, b2), b3 = _mm512_fmadd_ps(q, v3, b3);
        c0 = _mm512_fmadd_ps(r, v0, c0), c1 = _mm512_fmadd_ps(r, v1, c1);
        c2 = _mm512_fmadd_ps(r, v2, c2), c3 = _mm512_fmadd_ps(r, v3, c3);
        d0 = _mm512_fmadd_ps(s, v0, d0), d1 = _mm512_fmadd_ps(s, v1, d1);
        d2 = _mm512_fmadd_ps(s, v2, d2), d3 = _mm512_fmadd_ps(s, v3, d3);
    }
    const __m512 acc[16] = {a0, a1, a2, a3, b0, b1, b2, b3, c0, c1, c2, c3, d0, d1, d2, d3};
    for (size_t i = 0u; i < 16u; ++i) sums[i] = _mm512_reduce_add_ps(acc[i]);
}

BANZ_DSV41_V512 inline void axpy8_avx512(const AxpyArgs& g) {
    __m512 r0 = _mm512_loadu_ps(g.out[0]), r1 = _mm512_loadu_ps(g.out[1]), r2 = _mm512_loadu_ps(g.out[2]);
    __m512 r3 = _mm512_loadu_ps(g.out[3]), r4 = _mm512_loadu_ps(g.out[4]), r5 = _mm512_loadu_ps(g.out[5]);
    __m512 r6 = _mm512_loadu_ps(g.out[6]), r7 = _mm512_loadu_ps(g.out[7]);
    const float* v = g.b;
    for (size_t n = 0u; n < g.len; ++n, v += g.b_stride) {
        const __m512 bv = _mm512_loadu_ps(v);
        r0 = _mm512_fmadd_ps(_mm512_set1_ps(g.a[0][n]), bv, r0);
        r1 = _mm512_fmadd_ps(_mm512_set1_ps(g.a[1][n]), bv, r1);
        r2 = _mm512_fmadd_ps(_mm512_set1_ps(g.a[2][n]), bv, r2);
        r3 = _mm512_fmadd_ps(_mm512_set1_ps(g.a[3][n]), bv, r3);
        r4 = _mm512_fmadd_ps(_mm512_set1_ps(g.a[4][n]), bv, r4);
        r5 = _mm512_fmadd_ps(_mm512_set1_ps(g.a[5][n]), bv, r5);
        r6 = _mm512_fmadd_ps(_mm512_set1_ps(g.a[6][n]), bv, r6);
        r7 = _mm512_fmadd_ps(_mm512_set1_ps(g.a[7][n]), bv, r7);
    }
    _mm512_storeu_ps(g.out[0], r0);
    _mm512_storeu_ps(g.out[1], r1);
    _mm512_storeu_ps(g.out[2], r2);
    _mm512_storeu_ps(g.out[3], r3);
    _mm512_storeu_ps(g.out[4], r4);
    _mm512_storeu_ps(g.out[5], r5);
    _mm512_storeu_ps(g.out[6], r6);
    _mm512_storeu_ps(g.out[7], r7);
}

// exp(x) = 2^k * e^r with k = round(x / ln 2) and a degree 5 polynomial on |r| <= ln 2 / 2.
BANZ_DSV41_V512 inline void exp_avx512(float* x, size_t n) {
    const __m512 lo = _mm512_set1_ps(-87.3f), hi = _mm512_set1_ps(88.0f), one = _mm512_set1_ps(1.0f);
    const __m512 log2e = _mm512_set1_ps(1.44269504088896341f);
    const __m512 ln2_hi = _mm512_set1_ps(0.693359375f), ln2_lo = _mm512_set1_ps(-2.12194440e-4f);
    const int    nearest = _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC;
    for (size_t i = 0u; i < n; i += 16u) {
        const __mmask16 m = lane_mask(n - i);
        const __m512    v = _mm512_min_ps(hi, _mm512_max_ps(lo, _mm512_maskz_loadu_ps(m, x + i)));
        const __m512    k = _mm512_roundscale_ps(_mm512_mul_ps(v, log2e), nearest);
        const __m512    r = _mm512_fnmadd_ps(k, ln2_lo, _mm512_fnmadd_ps(k, ln2_hi, v));
        __m512          p = _mm512_set1_ps(1.9875691500e-4f);
        p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.3981999507e-3f));
        p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(8.3334519073e-3f));
        p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(4.1665795894e-2f));
        p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.6666665459e-1f));
        p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(5.0000001201e-1f));
        const __m512 e = _mm512_add_ps(_mm512_fmadd_ps(p, _mm512_mul_ps(r, r), r), one);
        _mm512_mask_storeu_ps(x + i, m, _mm512_scalef_ps(e, k));
    }
}

BANZ_DSV41_V512 inline void softmax_avx512(float* x, size_t n) {
    __m512 top = _mm512_set1_ps(-std::numeric_limits<float>::infinity());
    for (size_t i = 0u; i < n; i += 16u) top = _mm512_max_ps(top, _mm512_mask_loadu_ps(top, lane_mask(n - i), x + i));
    const __m512 peak = _mm512_set1_ps(_mm512_reduce_max_ps(top));
    for (size_t i = 0u; i < n; i += 16u) {
        const __mmask16 m = lane_mask(n - i);
        _mm512_mask_storeu_ps(x + i, m, _mm512_sub_ps(_mm512_maskz_loadu_ps(m, x + i), peak));
    }
    exp_avx512(x, n);
    __m512 sum = _mm512_setzero_ps();
    for (size_t i = 0u; i < n; i += 16u) sum = _mm512_add_ps(sum, _mm512_maskz_loadu_ps(lane_mask(n - i), x + i));
    const __m512 inv = _mm512_set1_ps(1.0f / _mm512_reduce_add_ps(sum)), floor = _mm512_set1_ps(kSoftmaxFloor);
    for (size_t i = 0u; i < n; i += 16u) {
        const __mmask16 m    = lane_mask(n - i);
        const __m512    e    = _mm512_maskz_loadu_ps(m, x + i);
        const __mmask16 keep = _mm512_cmp_ps_mask(e, floor, _CMP_GE_OQ);
        _mm512_mask_storeu_ps(x + i, m, _mm512_maskz_mul_ps(keep, e, inv));
    }
}

#undef BANZ_DSV41_V512
#endif  // BANZ_DSV41_VISION_AVX512

inline Kernels portable_kernels() {
    return Kernels{"portable", widen_portable, dot4x4_portable, axpy8_portable, exp_portable, softmax_portable};
}

// The AVX-512 set when the host runs it and `simd` allows it, else the portable set.
inline Kernels pick_kernels(bool simd) {
#if defined(BANZ_DSV41_VISION_AVX512)
    __builtin_cpu_init();
    if (simd && __builtin_cpu_supports("avx512f")) {
        return Kernels{"avx512", widen_avx512, dot4x4_avx512, axpy8_avx512, exp_avx512, softmax_avx512};
    }
#else
    (void)simd;
#endif
    return portable_kernels();
}

// ======================= dense layers =======================
// y[r][n] = bias[n] + sum over k of x[r][k] * w[n][k], rows `x_stride` and `y_stride` apart.
struct GemmJob {
    const Matrix* w;
    const float*  bias;  // [w->rows] or nullptr
    const float*  x;
    size_t        x_stride, rows;
    float*        y;
    size_t        y_stride;
};

inline constexpr size_t kGemmSegment = 1024u;  // inputs a pass: four widened weight rows and four input rows stay in L1

struct GemmTile {  // outputs [n0, n0 + live) over inputs [k0, k0 + len)
    size_t n0, live, k0, len;
};

// y[r0 + i][n0 + c] += x[r0 + i][k0 ..] . wblock row c, for the up to four rows from r0.
inline void add_dots(const Kernels& kz, const GemmJob& j, size_t r0, const GemmTile& t, const float* wblock) {
    const size_t rows = std::min<size_t>(4u, j.rows - r0);
    DotArgs      g{};
    for (size_t i = 0u; i < 4u; ++i) g.x[i] = j.x + (r0 + (i < rows ? i : 0u)) * j.x_stride + t.k0;
    g.w        = wblock + t.k0;
    g.w_stride = j.w->cols;
    g.len      = t.len;
    float sums[16];
    kz.dot4x4(g, sums);
    for (size_t i = 0u; i < rows; ++i) {
        float* y = j.y + (r0 + i) * j.y_stride + t.n0;
        for (size_t c = 0u; c < t.live; ++c) y[c] += sums[i * 4u + c];
    }
}

// The `live` outputs from n0 against every input segment of every row.
inline void gemm_block(const Kernels& kz, const GemmJob& j, size_t n0, size_t live, const float* wblock) {
    const size_t k = j.w->cols;
    for (size_t k0 = 0u; k0 < k; k0 += kGemmSegment) {
        const GemmTile tile{n0, live, k0, std::min(kGemmSegment, k - k0)};
        for (size_t r0 = 0u; r0 < j.rows; r0 += 4u) add_dots(kz, j, r0, tile, wblock);
    }
}

// `wblock` is scratch for four weight rows, [4 * w->cols].
inline void gemm(const Kernels& kz, const GemmJob& j, float* wblock) {
    const size_t k = j.w->cols, n = j.w->rows;
    for (size_t r = 0u; r < j.rows; ++r) {
        float* y = j.y + r * j.y_stride;
        if (j.bias != nullptr) std::memcpy(y, j.bias, n * sizeof(float));
        else std::fill(y, y + n, 0.0f);
    }
    for (size_t n0 = 0u; n0 < n; n0 += 4u) {
        const size_t live = std::min<size_t>(4u, n - n0);
        kz.widen(j.w->w + n0 * k, wblock, live * k);
        std::fill(wblock + live * k, wblock + 4u * k, 0.0f);
        gemm_block(kz, j, n0, live, wblock);
    }
}

inline void rms_rows(const float* x, size_t rows, size_t dim, const std::vector<float>& weight, float eps, float* out) {
    for (size_t r = 0u; r < rows; ++r) {
        const float* in = x + r * dim;
        double       sq = 0.0;
        for (size_t c = 0u; c < dim; ++c) sq += double(in[c]) * double(in[c]);
        const float rstd = float(1.0 / std::sqrt(sq / double(dim) + double(eps)));
        for (size_t c = 0u; c < dim; ++c) out[r * dim + c] = in[c] * rstd * weight[c];
    }
}

// row = [gate[inter], up[inter]]; leaves silu(gate) * up in the gate half.
inline void swiglu_row(const Kernels& kz, float* row, size_t inter, float* tmp) {
    for (size_t c = 0u; c < inter; ++c) tmp[c] = -row[c];
    kz.exp(tmp, inter);
    for (size_t c = 0u; c < inter; ++c) row[c] = row[c] / (1.0f + tmp[c]) * row[inter + c];
}

inline float gelu_erf(float x) { return 0.5f * x * (1.0f + std::erf(x * 0.70710678118654752f)); }

inline void add_rows(float* x, const float* y, size_t n) {
    for (size_t i = 0u; i < n; ++i) x[i] += y[i];
}

// (a, b) halves of one head turned by the lane angles: (a cos - b sin, b cos + a sin).
inline void rotate_head(const float* v, const float* cs, const float* sn, size_t half, float* out) {
    for (size_t j = 0u; j < half; ++j) {
        out[j]        = v[j] * cs[j] - v[j + half] * sn[j];
        out[j + half] = v[j + half] * cs[j] + v[j] * sn[j];
    }
}

}  // namespace detail

// cos and sin of the 2D rope, [n_h * n_w, head_dim / 2] in raster patch order: lanes [0, head_dim / 4) hold
// row * f_j and the rest col * f_j (the lanes vit_engine.hpp's rope_tables fills, the checkpoint's get_vision_cos_sin).
inline void rope_tables(float theta, size_t head_dim, size_t n_h, size_t n_w, std::vector<float>* cs,
                        std::vector<float>* sn) {
    const size_t       half = head_dim / 2u, nf = half / 2u;
    std::vector<float> inv(nf);
    for (size_t i = 0u; i < nf; ++i) inv[i] = 1.0f / std::pow(theta, float(2u * i) / float(half));
    cs->resize(n_h * n_w * half);
    sn->resize(cs->size());
    for (size_t p = 0u; p < n_h * n_w; ++p) {
        const float pos[2] = {float(p / n_w), float(p % n_w)};
        for (size_t lane = 0u; lane < half; ++lane) {
            const float angle     = pos[lane / nf] * inv[lane % nf];
            (*cs)[p * half + lane] = std::cos(angle);
            (*sn)[p * half + lane] = std::sin(angle);
        }
    }
}

// The raster patch that feeds `slot` (ki * merge + kj) of merged window `window`, or -1 for the zero padding.
inline int64_t unfold_source(size_t merge, size_t n_h, size_t n_w, size_t window, size_t slot) {
    const size_t merged_w = (n_w + merge - 1u) / merge;
    const size_t r = (window / merged_w) * merge + slot / merge, c = (window % merged_w) * merge + slot % merge;
    return r < n_h && c < n_w ? int64_t(r * n_w + c) : int64_t(-1);
}

namespace detail {

// ======================= the tower over one image =======================
inline constexpr size_t kKeyBlock    = 64u;       // keys a score pass holds in L1
inline constexpr size_t kScoreFloats = 1u << 18;  // one task's score rows stay near 1 MiB

struct RowSpan {
    size_t begin = 0u, end = 0u;
    size_t size() const { return end - begin; }
};

struct Dims {  // vit.cfg as the sizes the loops use
    size_t dim, heads, head_dim, inter, patch_in, proj_in, lm_dim, merge;
    explicit Dims(const Config& c)
        : dim(c.dim), heads(c.heads), head_dim(c.head_dim()), inter(c.inter), patch_in(c.patch_in()),
          proj_in(c.proj_in()), lm_dim(c.lm_dim), merge(c.merge) {}
};

struct Geometry {
    size_t n_h = 0u, n_w = 0u, tokens = 0u, keys_pad = 0u, key_blocks = 0u, head_pad = 0u;
    size_t merged_w = 0u, merged = 0u, row_chunk = 0u, merged_chunk = 0u, query_block = 0u;
    float  scale = 0.0f;
};

// Rows a task takes so `tasks` of them cover `rows`: at least 8 (each task widens the weights it reads once, a
// cost of about two rows) and at most 128 (a task's rows stay in L2).
inline size_t chunk_rows(size_t rows, size_t tasks) {
    return std::clamp<size_t>((rows + tasks - 1u) / tasks, 8u, 128u);
}

inline Geometry make_geometry(const Dims& dm, size_t n_h, size_t n_w, size_t threads) {
    Geometry g;
    g.n_h          = n_h;
    g.n_w          = n_w;
    g.tokens       = n_h * n_w;
    g.key_blocks   = (g.tokens + kKeyBlock - 1u) / kKeyBlock;
    g.keys_pad     = g.key_blocks * kKeyBlock;
    g.head_pad     = (dm.head_dim + 15u) / 16u * 16u;
    g.merged_w     = (n_w + dm.merge - 1u) / dm.merge;
    g.merged       = ((n_h + dm.merge - 1u) / dm.merge) * g.merged_w;
    g.row_chunk    = chunk_rows(g.tokens, 2u * threads);  // two tasks a thread evens out the last partial chunk
    g.merged_chunk = chunk_rows(g.merged, threads);       // the aligner's weights are wide: one task a thread
    g.query_block  = std::clamp<size_t>(kScoreFloats / g.keys_pad / 8u * 8u, 8u, 64u);
    g.scale        = 1.0f / std::sqrt(float(dm.head_dim));
    return g;
}

struct Workspace {             // one image at a time
    std::vector<float> x;      // [tokens, dim] residual stream
    std::vector<float> attn;   // [tokens, dim] attention output before o
    std::vector<float> feat;   // [tokens, dim] after the post norm
    std::vector<float> cos, sin;
    std::vector<float> q;      // [heads][tokens][head_dim], rope applied and scaled
    std::vector<float> kt;     // [heads][key_blocks][head_dim][kKeyBlock], rope applied, zero past the last key
    std::vector<float> v;      // [heads][keys_pad][head_pad], zero in the padding
};

struct Scratch {  // one per worker
    std::vector<float> a, b, wblock, scores, heads_out, tmp;
    float              sink[16] = {};
};

inline void grow(std::vector<float>& buf, size_t n) {
    if (buf.size() < n) buf.resize(n);
}

// out[i][16 t ..] += sum over n < len of a[i][n] * b[n * b_stride + 16 t ..] for every row i < rows and slice t.
struct AxpyBatch {
    float*       out;
    size_t       out_stride;
    const float* a;
    size_t       a_stride, rows;
    const float* b;
    size_t       b_stride, len, slices;
};

inline void accumulate(const Kernels& kz, const AxpyBatch& job, float* sink) {
    for (size_t r0 = 0u; r0 < job.rows; r0 += 8u) {
        const size_t live = std::min<size_t>(8u, job.rows - r0);
        for (size_t t = 0u; t < job.slices; ++t) {
            AxpyArgs g{};
            for (size_t i = 0u; i < 8u; ++i) {
                g.out[i] = i < live ? job.out + (r0 + i) * job.out_stride + 16u * t : sink;
                g.a[i]   = job.a + (r0 + (i < live ? i : 0u)) * job.a_stride;
            }
            g.b        = job.b + 16u * t;
            g.b_stride = job.b_stride;
            g.len      = job.len;
            kz.axpy8(g);
        }
    }
    std::fill(sink, sink + 16, 0.0f);
}

class Engine {
public:
    Engine(const Config& cfg, const Weights& w, const Kernels& kz, size_t threads, const std::vector<int>& cpus)
        : cfg_(cfg), dm_(cfg), w_(w), kz_(kz), pool_(threads, cpus), scratch_(pool_.threads()) {}

    size_t      threads() const { return pool_.threads(); }
    const char* kernel_name() const { return kz_.name; }

    // patches: BF16 [n_h * n_w, patch_in]; rows: FP32 [ceil(n_h / merge) * ceil(n_w / merge), lm_dim].
    void forward(const uint16_t* patches, size_t n_h, size_t n_w, std::vector<float>* rows) {
        prepare(n_h, n_w);
        const size_t d = dm_.dim;
        run_rows(geo_.tokens, geo_.row_chunk, [&](RowSpan s, Scratch& sc) { patch_embed(patches, s, sc); });
        for (const BlockWeights& bw : w_.blocks) block(bw);
        run_rows(geo_.tokens, geo_.row_chunk, [&](RowSpan s, Scratch&) {
            rms_rows(ws_.x.data() + s.begin * d, s.size(), d, w_.post, cfg_.eps, ws_.feat.data() + s.begin * d);
        });
        rows->assign(geo_.merged * dm_.lm_dim, 0.0f);
        run_rows(geo_.merged, geo_.merged_chunk, [&](RowSpan s, Scratch& sc) { project(s, sc, rows->data()); });
    }

private:
    template <class Fn>
    void run_rows(size_t total, size_t chunk, const Fn& fn) {
        pool_.run((total + chunk - 1u) / chunk, [&](size_t task, size_t worker) {
            fn(RowSpan{task * chunk, std::min(total, (task + 1u) * chunk)}, scratch_[worker]);
        });
    }

    void prepare(size_t n_h, size_t n_w) {
        geo_ = make_geometry(dm_, n_h, n_w, pool_.threads());
        for (std::vector<float>* buf : {&ws_.x, &ws_.attn, &ws_.feat}) buf->resize(geo_.tokens * dm_.dim);
        ws_.q.resize(dm_.heads * geo_.tokens * dm_.head_dim);
        ws_.kt.assign(dm_.heads * geo_.key_blocks * dm_.head_dim * kKeyBlock, 0.0f);
        ws_.v.assign(dm_.heads * geo_.keys_pad * geo_.head_pad, 0.0f);
        rope_tables(cfg_.rope_theta, dm_.head_dim, n_h, n_w, &ws_.cos, &ws_.sin);
        const size_t rows = std::max(geo_.row_chunk, geo_.merged_chunk);
        const size_t wide = std::max({dm_.patch_in, 3u * dm_.dim, 2u * dm_.inter});
        for (Scratch& sc : scratch_) {
            grow(sc.a, rows * std::max(dm_.dim, dm_.lm_dim));
            grow(sc.b, std::max(geo_.row_chunk * wide, geo_.merged_chunk * dm_.proj_in));
            grow(sc.wblock, 4u * std::max({wide, dm_.proj_in, dm_.lm_dim}));
            grow(sc.scores, geo_.query_block * geo_.keys_pad);
            grow(sc.heads_out, geo_.query_block * geo_.head_pad);
            grow(sc.tmp, dm_.inter);
        }
    }

    void patch_embed(const uint16_t* patches, RowSpan s, Scratch& sc) {
        const size_t pin = dm_.patch_in, d = dm_.dim;
        kz_.widen(patches + s.begin * pin, sc.b.data(), s.size() * pin);
        gemm(kz_, GemmJob{&w_.patch, w_.patch_b.data(), sc.b.data(), pin, s.size(), ws_.x.data() + s.begin * d, d},
             sc.wblock.data());
    }

    void block(const BlockWeights& bw) {
        const size_t query_tasks = (geo_.tokens + geo_.query_block - 1u) / geo_.query_block;
        run_rows(geo_.tokens, geo_.row_chunk, [&](RowSpan s, Scratch& sc) { attention_inputs(bw, s, sc); });
        pool_.run(dm_.heads * query_tasks, [&](size_t task, size_t worker) {
            const size_t q0 = (task % query_tasks) * geo_.query_block;
            attend(task / query_tasks, RowSpan{q0, std::min(geo_.tokens, q0 + geo_.query_block)}, scratch_[worker]);
        });
        run_rows(geo_.tokens, geo_.row_chunk, [&](RowSpan s, Scratch& sc) { mlp(bw, s, sc); });
    }

    // norm1, qkv and the per head layouts the attention kernels read.
    void attention_inputs(const BlockWeights& bw, RowSpan s, Scratch& sc) {
        const size_t d = dm_.dim;
        rms_rows(ws_.x.data() + s.begin * d, s.size(), d, bw.n1, cfg_.eps, sc.a.data());
        gemm(kz_, GemmJob{&bw.qkv, bw.qkv_b.data(), sc.a.data(), d, s.size(), sc.b.data(), 3u * d}, sc.wblock.data());
        for (size_t r = 0u; r < s.size(); ++r) pack_token(sc.b.data() + r * 3u * d, s.begin + r);
    }

    void pack_token(const float* qkv, size_t token) {
        const size_t d = dm_.dim, hd = dm_.head_dim, half = hd / 2u;
        const float* cs = ws_.cos.data() + token * half;
        const float* sn = ws_.sin.data() + token * half;
        for (size_t h = 0u; h < dm_.heads; ++h) {
            float q[kMaxHeadDim], k[kMaxHeadDim];
            rotate_head(qkv + h * hd, cs, sn, half, q);
            rotate_head(qkv + d + h * hd, cs, sn, half, k);
            float* qd = ws_.q.data() + (h * geo_.tokens + token) * hd;
            float* kd = ws_.kt.data() + (h * geo_.key_blocks + token / kKeyBlock) * hd * kKeyBlock + token % kKeyBlock;
            for (size_t j = 0u; j < hd; ++j) {
                qd[j]             = q[j] * geo_.scale;
                kd[j * kKeyBlock] = k[j];
            }
            std::memcpy(ws_.v.data() + (h * geo_.keys_pad + token) * geo_.head_pad, qkv + 2u * d + h * hd,
                        hd * sizeof(float));
        }
    }

    // One head, queries [qs.begin, qs.end): scores against every key, softmax, then the weighted values.
    void attend(size_t head, RowSpan qs, Scratch& sc) {
        const size_t rows = qs.size(), np = geo_.keys_pad, hd = dm_.head_dim, hp = geo_.head_pad;
        float*       s = sc.scores.data();
        float*       o = sc.heads_out.data();
        const float* q = ws_.q.data() + (head * geo_.tokens + qs.begin) * hd;
        const float* kt = ws_.kt.data() + head * geo_.key_blocks * hd * kKeyBlock;
        const float* v  = ws_.v.data() + head * np * hp;
        std::fill(s, s + rows * np, 0.0f);
        std::fill(o, o + rows * hp, 0.0f);
        for (size_t kb = 0u; kb < geo_.key_blocks; ++kb) {
            accumulate(kz_, AxpyBatch{s + kb * kKeyBlock, np, q, hd, rows, kt + kb * hd * kKeyBlock, kKeyBlock, hd,
                                      kKeyBlock / 16u}, sc.sink);
        }
        for (size_t r = 0u; r < rows; ++r) kz_.softmax(s + r * np, geo_.tokens);
        for (size_t kb = 0u; kb < geo_.key_blocks; ++kb) {
            accumulate(kz_, AxpyBatch{o, hp, s + kb * kKeyBlock, np, rows, v + kb * kKeyBlock * hp, hp, kKeyBlock,
                                      hp / 16u}, sc.sink);
        }
        for (size_t r = 0u; r < rows; ++r) {
            std::memcpy(ws_.attn.data() + (qs.begin + r) * dm_.dim + head * hd, o + r * hp, hd * sizeof(float));
        }
    }

    // o and its residual, norm2, then the SwiGLU MLP and its residual.
    void mlp(const BlockWeights& bw, RowSpan s, Scratch& sc) {
        const size_t d = dm_.dim, rows = s.size(), inter = dm_.inter;
        float*       x = ws_.x.data() + s.begin * d;
        const float* attn = ws_.attn.data() + s.begin * d;
        gemm(kz_, GemmJob{&bw.o, bw.o_b.data(), attn, d, rows, sc.a.data(), d}, sc.wblock.data());
        add_rows(x, sc.a.data(), rows * d);
        rms_rows(x, rows, d, bw.n2, cfg_.eps, sc.a.data());
        gemm(kz_, GemmJob{&bw.fc1, nullptr, sc.a.data(), d, rows, sc.b.data(), 2u * inter}, sc.wblock.data());
        for (size_t r = 0u; r < rows; ++r) swiglu_row(kz_, sc.b.data() + r * 2u * inter, inter, sc.tmp.data());
        gemm(kz_, GemmJob{&bw.fc2, nullptr, sc.b.data(), 2u * inter, rows, sc.a.data(), d}, sc.wblock.data());
        add_rows(x, sc.a.data(), rows * d);
    }

    // One merged window as the aligner reads it: [dim * merge * merge], channel major, zeros past the image edge.
    void gather_window(size_t window, float* dst) const {
        const size_t mm = dm_.merge * dm_.merge, d = dm_.dim;
        for (size_t slot = 0u; slot < mm; ++slot) {
            const int64_t src = unfold_source(dm_.merge, geo_.n_h, geo_.n_w, window, slot);
            const float*  row = src < 0 ? nullptr : ws_.feat.data() + size_t(src) * d;
            for (size_t c = 0u; c < d; ++c) dst[c * mm + slot] = row == nullptr ? 0.0f : row[c];
        }
    }

    void project(RowSpan s, Scratch& sc, float* out) {
        const size_t rows = s.size(), in = dm_.proj_in, lm = dm_.lm_dim;
        for (size_t r = 0u; r < rows; ++r) gather_window(s.begin + r, sc.b.data() + r * in);
        gemm(kz_, GemmJob{&w_.proj1, w_.proj1_b.data(), sc.b.data(), in, rows, sc.a.data(), lm}, sc.wblock.data());
        for (size_t i = 0u; i < rows * lm; ++i) sc.a[i] = gelu_erf(sc.a[i]);
        float* rows_out = out + s.begin * lm;
        gemm(kz_, GemmJob{&w_.proj2, w_.proj2_b.data(), sc.a.data(), lm, rows, rows_out, lm}, sc.wblock.data());
    }

    const Config&        cfg_;
    const Dims           dm_;
    const Weights&       w_;
    const Kernels        kz_;
    WorkerPool           pool_;
    std::vector<Scratch> scratch_;
    Workspace            ws_;
    Geometry             geo_;
};

// ======================= image digest and row cache =======================
struct Digest {
    uint64_t lo = 0u, hi = 0u;
    bool operator==(const Digest&) const = default;
};

inline uint64_t mix64(uint64_t z) {
    z = (z ^ (z >> 33)) * 0xFF51AFD7ED558CCDULL;
    z = (z ^ (z >> 33)) * 0xC4CEB9FE1A85EC53ULL;
    return z ^ (z >> 33);
}

// 128 bits over the grid and the patch values: two differently built lanes, each one to one in every word, keyed
// by a per process seed so no input can be prepared to collide.
inline Digest digest_patches(const uint16_t* patches, size_t values, uint32_t n_h, uint32_t n_w, const Digest& seed) {
    uint64_t     a = seed.lo ^ (uint64_t(n_h) << 32 | n_w), b = seed.hi + values;
    const size_t words = values / 4u;
    for (size_t i = 0u; i < words; ++i) {
        uint64_t w = 0u;
        std::memcpy(&w, patches + 4u * i, sizeof(w));
        a = std::rotl(a ^ (w * 0x9E3779B185EBCA87ULL), 31) * 0xC2B2AE3D27D4EB4FULL;
        b = std::rotl(b + w * 0x165667B19E3779F9ULL, 27) * 0x27D4EB2F165667C5ULL + 0x85EBCA77C2B2AE63ULL;
    }
    uint64_t tail = 0u;
    std::memcpy(&tail, patches + 4u * words, (values % 4u) * sizeof(uint16_t));
    return Digest{mix64(a ^ tail), mix64(b + tail * 0x9E3779B185EBCA87ULL)};
}

// Finished rows by digest, least recently used out first once the byte budget is full. Not locked: the tower is.
class RowCache {
public:
    using Rows = std::shared_ptr<const std::vector<uint16_t>>;  // BF16 [merged, lm_dim]
    explicit RowCache(size_t capacity_bytes) : capacity_(capacity_bytes) {}

    Rows get(const Digest& key) {
        const auto it = map_.find(key);
        if (it == map_.end()) return nullptr;
        order_.splice(order_.begin(), order_, it->second.at);
        return it->second.rows;
    }

    void put(const Digest& key, Rows rows) {
        const size_t bytes = rows->size() * sizeof(uint16_t);
        if (bytes > capacity_ || map_.count(key) != 0u) return;
        while (!order_.empty() && bytes_ + bytes > capacity_) {
            const auto oldest = map_.find(order_.back());
            bytes_ -= oldest->second.rows->size() * sizeof(uint16_t);
            map_.erase(oldest);
            order_.pop_back();
        }
        order_.push_front(key);
        map_.emplace(key, Slot{std::move(rows), order_.begin()});
        bytes_ += bytes;
    }

    size_t bytes() const { return bytes_; }
    size_t entries() const { return map_.size(); }

private:
    using Order = std::list<Digest>;
    struct Slot {
        Rows            rows;
        Order::iterator at;
    };
    struct KeyHash {
        size_t operator()(const Digest& d) const noexcept { return size_t(d.lo ^ d.hi); }
    };
    size_t                                    capacity_, bytes_ = 0u;
    Order                                     order_;
    std::unordered_map<Digest, Slot, KeyHash> map_;
};

inline bool env_u64(const char* name, uint64_t* value, std::string* err) {
    const char* raw = std::getenv(name);
    if (raw == nullptr || *raw == '\0') return true;
    return parse_u64(trimmed(raw), value) || fail(err, std::string(name) + "=" + raw + " is not a count");
}

// fn() with any exception (no memory for a buffer, a thread the host refused) turned into a refusal.
template <class Fn>
bool guarded(std::string* err, const char* doing, const Fn& fn) {
    try {
        return fn();
    } catch (const std::exception& e) {
        return fail(err, std::string(doing) + " ran out of memory or hit a library error (" + e.what() + ")");
    }
}

}  // namespace detail

// ======================= what the text model reads =======================
// The embedding rows that replace the token embedding at every image span position, and the positions whose MoE
// gate takes bias_vl (and whose engram is off): every position that is not text.
struct OverrideRows {
    struct Run {  // prompt positions [pos, pos + count) take rows [row, row + count)
        uint32_t pos = 0u, count = 0u, row = 0u;
        uint64_t key = 0u;  // the image's digest folded to 64 bits (differs between runs of the runner)
    };
    uint32_t              n_tokens = 0u, lm_dim = 0u;
    std::vector<uint32_t> positions;   // ascending, one per row
    std::vector<uint16_t> rows;        // BF16 [positions.size(), lm_dim]
    std::vector<uint8_t>  image_mask;  // [n_tokens], 1 on image span positions
    std::vector<Run>      runs;        // one per image, in prompt order
    uint32_t              cache_hits = 0u;  // images of this prompt the digest cache served

    size_t          size() const { return positions.size(); }
    const uint16_t* row(size_t i) const { return rows.data() + i * lm_dim; }

    // The row of one prompt position, nullptr on text.
    const uint16_t* find(uint32_t position) const {
        for (const Run& r : runs) {
            if (position >= r.pos && position - r.pos < r.count) return row(size_t(r.row) + (position - r.pos));
        }
        return nullptr;
    }

    // step.is_image for prompt positions [p0, p0 + count): 1 on image positions, 0 on text and past the prompt.
    std::vector<int32_t> is_image(uint32_t p0, uint32_t count) const {
        std::vector<int32_t> flags(count, 0);
        for (uint32_t i = 0u; i < count && uint64_t(p0) + i < image_mask.size(); ++i) flags[i] = image_mask[p0 + i];
        return flags;
    }

    // The prompt ids with every image span position swapped for a negative id made of that image's digest and the
    // place in its span. Two prompts share a prefix of these exactly when they share tokens and images, which the
    // bare ids (129264 at every span position) cannot tell: compare these for KV prefix reuse and checkpoints, and
    // keep feeding the model the real ids.
    std::vector<int32_t> match_ids(const std::vector<int32_t>& prompt_ids) const {
        std::vector<int32_t> ids = prompt_ids;
        for (const Run& r : runs) {
            for (uint32_t i = 0u; i < r.count && size_t(r.pos) + i < ids.size(); ++i) {
                ids[r.pos + i] = -1 - int32_t(detail::mix64(r.key + i) & 0x7FFFFFFEu);
            }
        }
        return ids;
    }

    // fn(chunk_row, src, rows) for every stretch of image positions inside [p0, p0 + count): chunk_row counts
    // from p0 and src is BF16 [rows, lm_dim].
    template <class Fn>
    void for_chunk(uint32_t p0, uint32_t count, Fn&& fn) const {
        const uint64_t end = uint64_t(p0) + count;
        for (const Run& r : runs) {
            const uint64_t lo = std::max<uint64_t>(p0, r.pos), hi = std::min<uint64_t>(end, uint64_t(r.pos) + r.count);
            if (lo < hi) fn(uint32_t(lo - p0), row(size_t(r.row) + size_t(lo - r.pos)), uint32_t(hi - lo));
        }
    }
};

// [rows][hc_mult][lm_dim]: each row repeated into the hc_mult embedding copies, the layout of step.hc, so one
// H2D covers a whole stretch.
inline std::vector<uint16_t> hc_payload(const uint16_t* src, size_t rows, size_t lm_dim, size_t hc_mult) {
    std::vector<uint16_t> out(rows * hc_mult * lm_dim);
    for (size_t r = 0u; r < rows; ++r) {
        for (size_t c = 0u; c < hc_mult; ++c) {
            std::memcpy(out.data() + (r * hc_mult + c) * lm_dim, src + r * lm_dim, lm_dim * sizeof(uint16_t));
        }
    }
    return out;
}

// ======================= the tower =======================
class Dsv41VisionTower {
public:
    using Rows = detail::RowCache::Rows;

    struct Options {
        size_t           threads     = 16u;           // workers plus the calling thread, 1 to 64
        size_t           cache_bytes = 1024u << 20;   // digest cache budget
        size_t           max_patches = 16384u;        // largest image, in ViT patches
        bool             simd        = true;          // false: portable kernels
        std::vector<int> cpus;                        // Linux cores for the workers, empty: the process's own
        // Defaults (threads at most the host's count) changed by the BANZ_DSV41_VISION_* variables.
        static bool from_env(Options* out, std::string* err);
    };

    struct Stats {
        uint64_t images = 0u, cache_hits = 0u, forwards = 0u;
        double   last_forward_ms = 0.0;
        size_t   cache_bytes = 0u, cache_entries = 0u;
    };

    // Loads vit.cfg, manifest.tsv and weights.bf16 from the pack's vision/ folder and starts the workers.
    bool init(const std::string& vision_dir, std::string* err) {
        Options opt;
        return Options::from_env(&opt, err) && init(vision_dir, opt, err);
    }
    bool init(const std::string& vision_dir, const Options& opt, std::string* err);

    // Every call below may come from any thread; a tower that is not loaded reports empty values.
    bool        ready() const { return read([](const State&) { return true; }, false); }
    Config      config() const { return read([](const State& s) { return s.cfg; }, Config{}); }
    std::string kernel_name() const { return read([](const State& s) { return s.engine->kernel_name(); }, ""); }
    size_t      threads() const { return read([](const State& s) { return s.engine->threads(); }, size_t(0u)); }
    bool        weights_mapped() const { return read([](const State& s) { return s.weights.blob.mapped(); }, false); }
    uint64_t    weight_bytes() const {
        return read([](const State& s) { return s.weights.blob.n_words() * 2u; }, uint64_t(0u));
    }
    Stats stats() const;

    // The stage file of one request: rows_out gets the span rows and the image mask, token_types_out the type of
    // every position. An image the digest cache holds costs no tower run. Like every call here it returns false
    // with *err set on any failure, a host without memory for the image included.
    bool encode_stage_file(const std::string& stage_path, OverrideRows* rows_out, std::vector<int8_t>* token_types_out,
                           std::string* err);
    bool encode_stage(const Stage& stage, OverrideRows* rows_out, std::string* err);

    // The projected rows of one image, BF16 [ceil(h / merge) * ceil(w / merge), lm_dim], through the digest cache.
    Rows encode_image(const uint16_t* patches, uint32_t n_vit_h, uint32_t n_vit_w, std::string* err);

    // The same rows before rounding, straight from the tower (no cache): for parity tools and tests.
    bool forward_f32(const uint16_t* patches, uint32_t n_vit_h, uint32_t n_vit_w, std::vector<float>* rows,
                     std::string* err);

private:
    struct State {
        explicit State(const Options& o) : opt(o), cache(o.cache_bytes) {}
        Options                         opt;
        Config                          cfg;
        detail::Weights                 weights;
        std::unique_ptr<detail::Engine> engine;  // after the weights it reads
        detail::RowCache                cache;
        detail::Digest                  seed;
    };

    struct Encoded {
        Rows     rows;         // nullptr: refused, *err says why
        bool     hit = false;  // served by the digest cache
        uint64_t key = 0u;     // the digest folded to 64 bits
    };

    // fn(state) under the lock, or `unloaded` when init has not succeeded.
    template <class Fn, class T>
    T read(const Fn& fn, T unloaded) const {
        const std::lock_guard<std::mutex> lock(mu_);
        return st_ != nullptr ? T(fn(*st_)) : unloaded;
    }

    // The *_locked members run with mu_ held.
    bool    init_locked(const std::string& vision_dir, const Options& opt, std::string* err);
    bool    check_image(const uint16_t* patches, uint32_t n_vit_h, uint32_t n_vit_w, std::string* err) const;
    Encoded encode_locked(const uint16_t* patches, uint32_t n_vit_h, uint32_t n_vit_w, std::string* err);
    bool    encode_stage_locked(const Stage& stage, OverrideRows* rows_out, std::string* err);
    Rows    round_rows(const std::vector<float>& wide, uint32_t n_vit_h, uint32_t n_vit_w, std::string* err) const;
    void    run_tower(const uint16_t* patches, uint32_t n_vit_h, uint32_t n_vit_w, std::vector<float>* rows);
    void    append_span(const StageImage& im, const Encoded& image, OverrideRows* out) const;

    std::unique_ptr<State> st_;
    mutable std::mutex     mu_;  // one image at a time: the workers and the workspace are shared
    Stats                  stats_;
};

inline bool Dsv41VisionTower::Options::from_env(Options* out, std::string* err) {
    Options  opt;
    uint64_t threads = std::min<uint64_t>(opt.threads, std::max(1u, std::thread::hardware_concurrency()));
    uint64_t cache_mb = opt.cache_bytes >> 20, max_patches = opt.max_patches, simd = 1u;
    if (!detail::env_u64("BANZ_DSV41_VISION_THREADS", &threads, err) ||
        !detail::env_u64("BANZ_DSV41_VISION_CACHE_MB", &cache_mb, err) ||
        !detail::env_u64("BANZ_DSV41_VISION_MAX_PATCHES", &max_patches, err) ||
        !detail::env_u64("BANZ_DSV41_VISION_SIMD", &simd, err)) {
        return false;
    }
    const char* cpus = std::getenv("BANZ_DSV41_VISION_CPUS");
    if (cpus != nullptr && *cpus != '\0' && !detail::parse_cpu_list(cpus, &opt.cpus)) {
        return detail::fail(err, std::string("BANZ_DSV41_VISION_CPUS=") + cpus + " is not a core list like 96-111,120");
    }
    opt.threads     = size_t(threads);
    opt.cache_bytes = size_t(std::min<uint64_t>(cache_mb, 1u << 20)) << 20;  // at most 1 TiB, never wrapped
    opt.max_patches = size_t(max_patches);
    opt.simd        = simd != 0u;
    *out            = std::move(opt);
    return true;
}

inline bool Dsv41VisionTower::init(const std::string& vision_dir, const Options& opt, std::string* err) {
    const std::lock_guard<std::mutex> lock(mu_);
    st_.reset();
    return detail::guarded(err, "loading the tower", [&] { return init_locked(vision_dir, opt, err); });
}

inline bool Dsv41VisionTower::init_locked(const std::string& vision_dir, const Options& opt, std::string* err) {
    if (opt.threads == 0u || opt.threads > kMaxThreads || opt.max_patches == 0u) {
        return detail::fail(err, "threads must be 1 to " + std::to_string(kMaxThreads) +
                                     " and max_patches above 0, got " + std::to_string(opt.threads) + " and " +
                                     std::to_string(opt.max_patches));
    }
    auto st = std::make_unique<State>(opt);
    if (!load_config(vision_dir + "/vit.cfg", &st->cfg, err)) return false;
    if (!st->weights.load(vision_dir, st->cfg, err)) return false;
    const detail::Kernels kernels = detail::pick_kernels(opt.simd);
    st->engine = std::make_unique<detail::Engine>(st->cfg, st->weights, kernels, opt.threads, opt.cpus);
    std::random_device entropy;
    st->seed = detail::Digest{uint64_t(entropy()) << 32 | entropy(), uint64_t(entropy()) << 32 | entropy()};
    stats_   = Stats{};
    st_      = std::move(st);
    return true;
}

inline Dsv41VisionTower::Stats Dsv41VisionTower::stats() const {
    const std::lock_guard<std::mutex> lock(mu_);
    Stats s = stats_;
    if (st_ != nullptr) {
        s.cache_bytes   = st_->cache.bytes();
        s.cache_entries = st_->cache.entries();
    }
    return s;
}

inline bool Dsv41VisionTower::check_image(const uint16_t* patches, uint32_t n_vit_h, uint32_t n_vit_w,
                                          std::string* err) const {
    if (st_ == nullptr) return detail::fail(err, "the tower is not loaded (init failed or was not called)");
    const uint64_t count = uint64_t(n_vit_h) * n_vit_w;
    if (patches == nullptr || count == 0u || count > st_->opt.max_patches) {
        return detail::fail(err, "an image of " + std::to_string(n_vit_h) + " x " + std::to_string(n_vit_w) +
                                     " patches is outside 1 to " + std::to_string(st_->opt.max_patches) +
                                     " (lower the server's image size or raise BANZ_DSV41_VISION_MAX_PATCHES)");
    }
    return true;
}

inline void Dsv41VisionTower::run_tower(const uint16_t* patches, uint32_t n_vit_h, uint32_t n_vit_w,
                                        std::vector<float>* rows) {
    const auto t0 = std::chrono::steady_clock::now();
    st_->engine->forward(patches, n_vit_h, n_vit_w, rows);
    stats_.last_forward_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    ++stats_.forwards;
}

inline bool Dsv41VisionTower::forward_f32(const uint16_t* patches, uint32_t n_vit_h, uint32_t n_vit_w,
                                          std::vector<float>* rows, std::string* err) {
    const std::lock_guard<std::mutex> lock(mu_);
    if (rows == nullptr) return detail::fail(err, "forward_f32 needs an output");
    if (!check_image(patches, n_vit_h, n_vit_w, err)) return false;
    return detail::guarded(err, "the tower run", [&] { return (run_tower(patches, n_vit_h, n_vit_w, rows), true); });
}

// The tower's FP32 rows as BF16, refused when any value is not finite.
inline Dsv41VisionTower::Rows Dsv41VisionTower::round_rows(const std::vector<float>& wide, uint32_t n_vit_h,
                                                           uint32_t n_vit_w, std::string* err) const {
    auto rounded = std::make_shared<std::vector<uint16_t>>(wide.size());
    std::transform(wide.begin(), wide.end(), rounded->begin(), f32_to_bf16);
    if (std::all_of(rounded->begin(), rounded->end(), bf16_finite)) return rounded;
    detail::fail(err, "the " + std::to_string(n_vit_h) + " x " + std::to_string(n_vit_w) +
                          " image gave rows that are not finite (patches or weights.bf16 damaged?)");
    return nullptr;
}

inline Dsv41VisionTower::Encoded Dsv41VisionTower::encode_locked(const uint16_t* patches, uint32_t n_vit_h,
                                                                 uint32_t n_vit_w, std::string* err) {
    Encoded out;
    if (!check_image(patches, n_vit_h, n_vit_w, err)) return out;
    const size_t         values = size_t(n_vit_h) * n_vit_w * st_->cfg.patch_in();
    const detail::Digest digest = detail::digest_patches(patches, values, n_vit_h, n_vit_w, st_->seed);
    ++stats_.images;
    out.key  = digest.lo ^ std::rotl(digest.hi, 32);
    out.rows = st_->cache.get(digest);
    out.hit  = out.rows != nullptr;
    if (out.hit) {
        ++stats_.cache_hits;
        return out;
    }
    std::vector<float> wide;
    run_tower(patches, n_vit_h, n_vit_w, &wide);
    out.rows = round_rows(wide, n_vit_h, n_vit_w, err);
    if (out.rows != nullptr) st_->cache.put(digest, out.rows);
    return out;
}

inline Dsv41VisionTower::Rows Dsv41VisionTower::encode_image(const uint16_t* patches, uint32_t n_vit_h,
                                                             uint32_t n_vit_w, std::string* err) {
    const std::lock_guard<std::mutex> lock(mu_);
    Encoded                           image;
    (void)detail::guarded(err, "encoding the image", [&] {
        image = encode_locked(patches, n_vit_h, n_vit_w, err);
        return image.rows != nullptr;
    });
    return image.rows;
}

// START, then each LLM row of image rows and its NEWLINE, then END: the checkpoint's merge_image_embeddings.
inline void Dsv41VisionTower::append_span(const StageImage& im, const Encoded& image, OverrideRows* out) const {
    const uint32_t merge = st_->cfg.merge, lm = st_->cfg.lm_dim;
    const uint32_t h = llm_side(im.n_vit_h, merge), w = llm_side(im.n_vit_w, merge);
    const uint32_t first = uint32_t(out->positions.size());
    const auto     push  = [&](const uint16_t* row) {
        out->positions.push_back(im.start + (uint32_t(out->positions.size()) - first));
        out->rows.insert(out->rows.end(), row, row + lm);
    };
    out->runs.push_back(OverrideRows::Run{im.start, uint32_t(span_tokens(im, merge)), first, image.key});
    push(st_->weights.img_start.data());
    for (uint32_t r = 0u; r < h; ++r) {
        for (uint32_t c = 0u; c < w; ++c) push(image.rows->data() + (size_t(r) * w + c) * lm);
        push(st_->weights.img_newline.data());
    }
    push(st_->weights.img_end.data());
}

inline bool Dsv41VisionTower::encode_stage(const Stage& stage, OverrideRows* rows_out, std::string* err) {
    const std::lock_guard<std::mutex> lock(mu_);
    if (rows_out == nullptr) return detail::fail(err, "encode_stage needs an output");
    return detail::guarded(err, "encoding the stage", [&] { return encode_stage_locked(stage, rows_out, err); });
}

inline bool Dsv41VisionTower::encode_stage_locked(const Stage& stage, OverrideRows* rows_out, std::string* err) {
    if (st_ == nullptr) return detail::fail(err, "the tower is not loaded (init failed or was not called)");
    if (!check_stage_layout(stage, err, st_->cfg.merge)) return false;
    OverrideRows out;
    out.n_tokens = uint32_t(stage.token_types.size());
    out.lm_dim   = st_->cfg.lm_dim;
    out.image_mask.resize(stage.token_types.size());
    std::transform(stage.token_types.begin(), stage.token_types.end(), out.image_mask.begin(),
                   [](int8_t t) { return uint8_t(t != kText); });
    for (const StageImage& im : stage.images) {
        if (im.patches.size() != size_t(im.n_vit_h) * im.n_vit_w * st_->cfg.patch_in()) {
            return detail::fail(err, "an image holds " + std::to_string(im.patches.size()) + " patch values, its " +
                                         std::to_string(im.n_vit_h) + " x " + std::to_string(im.n_vit_w) +
                                         " grid wants " + std::to_string(st_->cfg.patch_in()) + " a patch");
        }
        const Encoded image = encode_locked(im.patches.data(), im.n_vit_h, im.n_vit_w, err);
        if (image.rows == nullptr) return false;
        out.cache_hits += image.hit ? 1u : 0u;
        append_span(im, image, &out);
    }
    *rows_out = std::move(out);
    return true;
}

inline bool Dsv41VisionTower::encode_stage_file(const std::string& stage_path, OverrideRows* rows_out,
                                                std::vector<int8_t>* token_types_out, std::string* err) {
    if (rows_out == nullptr || token_types_out == nullptr) {
        return detail::fail(err, "encode_stage_file needs both outputs");
    }
    const uint32_t patch_in = read([](const State& s) { return s.cfg.patch_in(); }, uint32_t(0u));
    if (patch_in == 0u) return detail::fail(err, "the tower is not loaded (init failed or was not called)");
    if (patch_in != kStagePatchElems) {
        return detail::fail(err, "this pack reads " + std::to_string(patch_in) + " values a patch, the server's " +
                                     "stage file carries " + std::to_string(kStagePatchElems) + " (3 x 14 x 14)");
    }
    Stage      stage;
    const bool parsed =
        detail::guarded(err, "reading the stage file", [&] { return parse_stage_file(stage_path, &stage, err); });
    if (!parsed || !encode_stage(stage, rows_out, err)) return false;
    *token_types_out = std::move(stage.token_types);
    return true;
}

}  // namespace banz::dsv41::vision_cpu
