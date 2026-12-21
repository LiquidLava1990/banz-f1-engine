// Weight upload planning: pack folder manifest, TOC placement, sharding checks, sidecars, HBM budget.
#include "banz/weight_upload.hpp"

#include "banz/layer_graph.hpp"
#include "weight_upload_detail.hpp"

#include <algorithm>
#include <cctype>
#include <charconv>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <map>
#include <optional>
#include <sstream>
#include <unordered_set>

namespace banz::weights {
namespace {

namespace fs = std::filesystem;
using detail::checked_add;
using detail::checked_align_up;
using detail::checked_mul;
using detail::fail;
using detail::range_within;

// ---------------------------------------------------------------- manifest.json token walk
// Keeps the top-level scalars and the flat objects of "ranks"; every other value is skipped whole.
struct Tok {
    char        kind = 0; // one of {}[]:, or 's' (string) or 'v' (bare scalar)
    std::string text;
};

const std::string kPunct = "{}[]:,";

bool read_string(const std::string& j, size_t& i, std::string& out) {
    for (++i; i < j.size() && j[i] != '"'; ++i) {
        if (j[i] == '\\' && i + 1 < j.size()) ++i; // the escaped character is kept as is
        out += j[i];
    }
    if (i >= j.size()) return false;
    ++i;
    return true;
}

bool bare_char(char c) {
    return kPunct.find(c) == std::string::npos && c != '"' && std::isspace(static_cast<unsigned char>(c)) == 0;
}

bool tokenize(const std::string& j, std::vector<Tok>& toks) {
    for (size_t i = 0; i < j.size();) {
        Tok t;
        if (std::isspace(static_cast<unsigned char>(j[i])) != 0) {
            ++i;
            continue;
        }
        if (kPunct.find(j[i]) != std::string::npos) {
            t.kind = j[i++];
        } else if (j[i] == '"') {
            t.kind = 's';
            if (!read_string(j, i, t.text)) return false;
        } else {
            t.kind = 'v';
            while (i < j.size() && bare_char(j[i])) t.text += j[i++];
        }
        toks.push_back(std::move(t));
    }
    return true;
}

using Flat = std::map<std::string, std::string>;

struct Walk {
    const std::vector<Tok>& t;
    size_t                  i  = 0;
    bool                    ok = true;

    char peek() const { return i < t.size() ? t[i].kind : '\0'; }
    bool eat(char k) {
        ok = ok && peek() == k;
        i += ok ? 1u : 0u;
        return ok;
    }
    void skip_value() {
        int depth = 0;
        do {
            const char k = peek();
            ok           = ok && k != '\0';
            depth += (k == '{' || k == '[') ? 1 : ((k == '}' || k == ']') ? -1 : 0);
            ++i;
        } while (ok && depth > 0);
    }
    void scalar_or_skip(Flat& out, const std::string& key) {
        const char k = peek();
        if (k == 's' || k == 'v') {
            out[key] = t[i++].text;
            return;
        }
        skip_value();
    }
    template <class F> void object(F&& on_key) {
        if (!eat('{') || (peek() == '}' && eat('}'))) return;
        while (ok && peek() == 's') {
            const std::string key = t[i++].text;
            if (!eat(':')) return;
            on_key(key);
            if (peek() != ',') break;
            ++i;
        }
        eat('}');
    }
    template <class F> void array(F&& on_item) {
        if (!eat('[') || (peek() == ']' && eat(']'))) return;
        while (ok) {
            on_item();
            if (peek() != ',') break;
            ++i;
        }
        eat(']');
    }
};

void read_rank_entry(Walk& w, std::vector<Flat>& ranks) {
    Flat f;
    w.object([&](const std::string& k) { w.scalar_or_skip(f, k); });
    ranks.push_back(std::move(f));
}

bool walk_manifest(const std::vector<Tok>& toks, Flat& top, std::vector<Flat>& ranks) {
    Walk w{toks};
    w.object([&](const std::string& key) {
        if (key == "ranks" && w.peek() == '[') {
            w.array([&] { read_rank_entry(w, ranks); });
        } else {
            w.scalar_or_skip(top, key);
        }
    });
    return w.ok && w.i == toks.size();
}

bool to_u64(const std::string& s, uint64_t& out) {
    const bool  hex = s.size() > 2u && s[0] == '0' && (s[1] == 'x' || s[1] == 'X');
    const char* b   = s.data() + (hex ? 2 : 0);
    const char* e   = s.data() + s.size();
    const auto  r   = std::from_chars(b, e, out, hex ? 16 : 10);
    return b != e && r.ec == std::errc() && r.ptr == e;
}

const std::string* field(const Flat& f, const char* key) {
    const auto it = f.find(key);
    return it == f.end() ? nullptr : &it->second;
}

uint64_t u64_or(const Flat& f, const char* key, uint64_t dflt) {
    const std::string* v = field(f, key);
    uint64_t           x = 0u;
    return (v != nullptr && to_u64(*v, x)) ? x : dflt;
}

bool rank_from(const Flat& f, PackRankFile& r) {
    const std::string* file = field(f, "file");
    const std::string* rank = field(f, "rank");
    const std::string* crc  = field(f, "toc_crc32");
    uint64_t           crcv = 0u, rankv = 0u;
    if (file == nullptr || file->empty() || rank == nullptr || !to_u64(*rank, rankv) || rankv > UINT32_MAX) return false;
    r.rank          = static_cast<uint32_t>(rankv);
    r.file          = *file;
    r.file_bytes    = u64_or(f, "file_bytes", 0u);
    r.data_bytes    = u64_or(f, "data_bytes", 0u);
    r.tensor_count  = static_cast<uint32_t>(u64_or(f, "tensor_count", 0u));
    r.has_toc_crc32 = crc != nullptr && to_u64(*crc, crcv) && crcv <= 0xFFFFFFFFull;
    r.toc_crc32     = static_cast<uint32_t>(crcv);
    return true;
}

// ---------------------------------------------------------------- pack checks
struct Resolved {
    std::string  file;
    PackManifest man;
    bool         has_manifest = false;
};

bool resolve_pack(const PlanRequest& req, Resolved& r, std::string* err) {
    const fs::path  p(req.pack);
    std::error_code ec;
    if (fs::is_directory(p, ec)) {
        if (!read_pack_manifest(req.pack, r.man, err)) return false;
        const PackRankFile* e = r.man.rank_entry(req.sharding.rank);
        if (e == nullptr) {
            return fail(err, req.pack + "/manifest.json has no entry for rank " + std::to_string(req.sharding.rank));
        }
        r.file         = (p / e->file).string();
        r.has_manifest = true;
        return true;
    }
    if (!fs::is_regular_file(p, ec)) return fail(err, "no pack folder or .bnzw file at '" + req.pack + "'");
    r.file = req.pack;
    if (!fs::exists(p.parent_path() / "manifest.json", ec)) return true;
    r.has_manifest = read_pack_manifest(p.parent_path().string(), r.man, err);
    return r.has_manifest;
}

bool mismatch(std::string* err, const std::string& name, const char* what, uint64_t manifest, uint64_t file) {
    return fail(err, name + ": " + what + " is " + std::to_string(file) + " but manifest.json says " +
                         std::to_string(manifest) +
                         " (manifest.json and the rank file come from different pack builds; regenerate manifest.json "
                         "or recopy the pack)");
}

bool check_against_manifest(const Resolved& r, const ge::BnzwLoader& L, std::string* err) {
    if (!r.has_manifest) return true;
    const std::string   name = fs::path(r.file).filename().string();
    const PackRankFile* e    = r.man.file_entry(name);
    const auto&         h    = L.header();
    const auto&         toc  = L.manifest();
    if (e == nullptr) return fail(err, name + " is not listed in " + r.man.dir + "/manifest.json");
    if (r.man.world_size != h.world_size) return mismatch(err, name, "world_size", r.man.world_size, h.world_size);
    if (e->rank != h.rank) return mismatch(err, name, "rank", e->rank, h.rank);
    if (e->has_toc_crc32 && toc.has_toc_crc32 && e->toc_crc32 != toc.toc_crc32) {
        return mismatch(err, name, "toc_crc32", e->toc_crc32, toc.toc_crc32);
    }
    if (e->tensor_count != 0u && e->tensor_count != h.tensor_count) {
        return mismatch(err, name, "tensor_count", e->tensor_count, h.tensor_count);
    }
    if (e->data_bytes != 0u && e->data_bytes != h.data_bytes) return mismatch(err, name, "data_bytes", e->data_bytes, h.data_bytes);
    if (e->file_bytes != 0u && e->file_bytes != L.file_size()) return mismatch(err, name, "file_bytes", e->file_bytes, L.file_size());
    return true;
}

std::string dims_text(const std::vector<int64_t>& d) {
    std::string s = "[";
    for (size_t i = 0; i < d.size(); ++i) s += (i != 0u ? "," : "") + std::to_string(d[i]);
    return s + "]";
}

bool same_except(const std::vector<int64_t>& a, const std::vector<int64_t>& b, int32_t axis) {
    if (a.size() != b.size()) return false;
    for (size_t d = 0; d < a.size(); ++d) {
        if (static_cast<int32_t>(d) != axis && a[d] != b[d]) return false;
    }
    return true;
}

constexpr const char* kEpLocal = "ep_local_experts"; // the only ep_mode LayerGraph::bind_weights binds EP for

// Global expert id in a tensor name ("...experts.<id>..." or "...expert.<id>..."), read as banz_pack.py
// extract_expert_id reads it; nullopt when the name carries none (UINT64_MAX for an id past 64 bits).
std::optional<uint64_t> expert_id(const std::string& name) {
    std::vector<std::string> parts;
    std::stringstream        ss(name);
    for (std::string p; std::getline(ss, p, '.');) parts.push_back(p);
    for (size_t i = 0; i + 1 < parts.size(); ++i) {
        const std::string& n      = parts[i + 1];
        const bool         digits = !n.empty() && std::all_of(n.begin(), n.end(), [](char c) { return c >= '0' && c <= '9'; });
        if ((parts[i] == "experts" || parts[i] == "expert") && digits) {
            uint64_t id = 0u;
            return to_u64(n, id) ? id : UINT64_MAX;
        }
    }
    return std::nullopt;
}

std::string ep_rule_text(const ShardingRules& s) {
    return " (ep_local_experts: expert e whole on rank e % TP" + std::to_string(s.world_size) +
           (s.n_routed_experts != 0u ? ", " + std::to_string(s.n_routed_experts) + " routed experts" : std::string()) +
           "; this is rank " + std::to_string(s.rank) + ")";
}

// A stacked [E, ...] expert tensor of rank r holds experts r, r + TP, ... in order: count(r, E, TP) of them.
std::string ep_stack_problem(const ge::BnzwTensorEntry& e, const ShardingRules& s) {
    const auto& g = e.global_shape;
    if (e.shape.empty() || !same_except(e.shape, g, 0) || g[0] <= 0 || e.shape[0] < 0) {
        return "is not a stacked expert slice of " + dims_text(g) + ep_rule_text(s);
    }
    const uint64_t global_e = static_cast<uint64_t>(g[0]);
    const uint64_t local_e  = global_e > s.rank ? (global_e - s.rank + s.world_size - 1u) / s.world_size : 0u;
    const bool     count_ok = s.n_routed_experts == 0u || global_e == s.n_routed_experts;
    if (count_ok && static_cast<uint64_t>(e.shape[0]) == local_e) return "";
    return "stacks " + std::to_string(e.shape[0]) + " of " + std::to_string(global_e) + " experts where rank " +
           std::to_string(s.rank) + " holds " + std::to_string(local_e) + ep_rule_text(s);
}

// Empty when an "ep" TOC entry is what ep_local_experts puts on this rank: a whole expert e with e % TP == rank
// (named by its global id, below the spec's expert count), or a stacked slice (ep_stack_problem).
std::string ep_slice_problem(const ge::BnzwTensorEntry& e, const ShardingRules& s) {
    if (e.shard_axis != 0 || e.shard_index != s.rank) {
        return "has shard_axis " + std::to_string(e.shard_axis) + ", shard_index " + std::to_string(e.shard_index) +
               "; an expert slice of rank " + std::to_string(s.rank) + " needs axis 0 and shard_index " +
               std::to_string(s.rank);
    }
    const std::optional<uint64_t> id = expert_id(e.name);
    if (!id) return ep_stack_problem(e, s);
    const bool in_spec = s.n_routed_experts == 0u || *id < s.n_routed_experts;
    if (in_spec && *id % s.world_size == s.rank && e.shape == e.global_shape) return "";
    return "holds expert " + std::to_string(*id) + " " + dims_text(e.shape) + " of " + dims_text(e.global_shape) +
           ep_rule_text(s);
}

// A routed expert of the layers ("layers.L.ffn.experts.E..."), the tensors a TP-sharded MoE pack slices by rank.
bool is_layer_expert(const std::string& name) {
    return name.rfind("layers.", 0) == 0 && name.find(".ffn.experts.") != std::string::npos && expert_id(name).has_value();
}

// Under ep_local_experts at TP >= 2, LayerGraph binds whole experts by global id: a TP-sliced expert cannot bind.
// A TP-sharded MoE pack turns that around for the layers' experts: every one of them must be a slice.
std::string expert_layout_problem(const ge::BnzwTensorEntry& e, const ShardingRules& s) {
    const bool sliced = e.shard_mode != "ep" && e.shard_mode != "rep";
    if (s.ep_mode != kEpLocal || s.world_size < 2u || !expert_id(e.name)) return "";
    if (s.tp_sharded_moe && is_layer_expert(e.name)) {
        return sliced ? "" : "is a routed expert stored whole ('" + e.shard_mode + "'), but the pack's moe_layout says "
                             "every rank holds a 1/" + std::to_string(s.world_size) + " slice of every layer expert";
    }
    if (!sliced) return "";
    return "is a routed expert stored '" + e.shard_mode + "' (sliced by TP), but the spec places whole experts per rank" +
           ep_rule_text(s) + "; repack with --ep, or load it as a TP-sharded MoE pack (moe_layout tp<W>_shard_<I>)";
}

// A rank file whose TOC says its layer experts are TP-sharded reads right only under the matching rule (and back).
bool check_moe_layout(const ge::BnzwLoader& L, const ShardingRules& s, const std::string& name, std::string* err) {
    const std::string& tag    = L.manifest().moe_layout;
    const bool         tp_toc = tag.rfind("tp", 0) == 0;
    if (tag.empty() || tp_toc == s.tp_sharded_moe) return true;
    return fail(err, name + " has moe_layout '" + tag + "' but the plan reads its routed experts as " +
                         (s.tp_sharded_moe ? "TP-sharded slices" : "whole experts (EP)") +
                         "; compile the graph for the pack's layout (dsv41::read_moe_pack_layout)");
}

// Empty when the TOC entry is a valid rank-local piece of its global tensor under the sharding rules.
std::string shard_problem(const ge::BnzwTensorEntry& e, const ShardingRules& s) {
    uint64_t numel = 0u, bytes = 0u;
    if (!e.checked_numel(numel) || !checked_mul(numel, ge::bnzw_dtype_bytes(e.dtype), bytes) || bytes != e.nbytes) {
        return "has nbytes " + std::to_string(e.nbytes) + " for " + e.dtype_str + " " + dims_text(e.shape);
    }
    const uint32_t world = s.world_size;
    const auto&    g     = e.global_shape;
    const int32_t  a     = e.shard_axis;
    const bool     on    = a >= 0 && static_cast<size_t>(a) < e.shape.size() && same_except(e.shape, g, a);
    const auto&    m     = e.shard_mode;
    if (m == "rep") return e.shape == g ? "" : "is replicated but differs from global_shape " + dims_text(g);
    if (m == "shard" || m == "fused2" || m == "fused3") {
        return on && e.shape[a] * world == g[a] ? "" : "is not a 1/" + std::to_string(world) + " slice of " + dims_text(g);
    }
    if (m == "kv_rep_shard") {
        const bool ok = on && e.shape[a] > 0 && g[a] % e.shape[a] == 0 && world % (g[a] / e.shape[a]) == 0;
        return ok ? "" : "is not a KV head group slice of " + dims_text(g);
    }
    if (m == "ep") return ep_slice_problem(e, s);
    return "has unknown shard_mode '" + m + "'";
}

// An expert parallel pack (manifest "ep" or any "ep" slice) binds only under ep_local_experts.
bool check_ep_mode(const ge::BnzwLoader& L, const ShardingRules& s, const std::string& name, std::string* err) {
    const auto& ts      = L.manifest().tensors;
    const bool  ep_pack = L.manifest().ep ||
                         std::any_of(ts.begin(), ts.end(), [](const ge::BnzwTensorEntry& e) { return e.shard_mode == "ep"; });
    if (!ep_pack || s.ep_mode == kEpLocal) return true;
    return fail(err, name + " is expert parallel (EP: expert e on rank e % TP) but the spec's sharding.ep_mode is '" +
                         s.ep_mode + "'; only ep_local_experts binds EP weights (LayerGraph::bind_weights)");
}

bool check_pack_sharding(const ge::BnzwLoader& L, const ShardingRules& s, const std::string& name, std::string* err) {
    const auto& h = L.header();
    if (h.world_size != s.world_size) {
        return fail(err, name + " was packed for TP" + std::to_string(h.world_size) + " but the plan runs TP" +
                             std::to_string(s.world_size));
    }
    if (h.rank != s.rank) {
        return fail(err, name + " holds rank " + std::to_string(h.rank) + " but this card is rank " + std::to_string(s.rank));
    }
    if (!check_ep_mode(L, s, name, err) || !check_moe_layout(L, s, name, err)) return false;
    for (const auto& e : L.manifest().tensors) {
        std::string why = shard_problem(e, s);
        if (why.empty()) why = expert_layout_problem(e, s);
        if (!why.empty()) return fail(err, name + ": tensor " + e.name + " " + why);
    }
    return true;
}

// ---------------------------------------------------------------- placement
bool selected(const std::string& name, const std::vector<std::string>& prefixes) {
    return prefixes.empty() ||
           std::any_of(prefixes.begin(), prefixes.end(), [&](const std::string& p) { return name.rfind(p, 0) == 0; });
}

// Adds a file range at a region offset, extending the last span when both sides stay contiguous.
void add_span(const std::string& file, uint64_t file_off, uint64_t bytes, uint64_t hbm_off, PlacementPlan& out) {
    if (!out.spans.empty()) {
        UploadSpan& b = out.spans.back();
        if (b.file == file && hbm_off >= b.hbm_offset && b.file_offset + (hbm_off - b.hbm_offset) == file_off) {
            b.bytes = std::max(b.bytes, hbm_off + bytes - b.hbm_offset);
            return;
        }
    }
    out.spans.push_back({file, file_off, bytes, hbm_off});
}

// Mirrors the pack layout; a skipped tensor removes its whole 256 B aligned slot, so the rest stay aligned. The
// loader bounds every TOC range by the payload; the region end is still computed in checked math.
bool place_pack(const ge::BnzwLoader& L, const std::string& file, const std::vector<std::string>& prefixes,
                PlacementPlan& out, std::string* err) {
    std::vector<const ge::BnzwTensorEntry*> order;
    for (const auto& e : L.manifest().tensors) order.push_back(&e);
    std::sort(order.begin(), order.end(), [](const auto* a, const auto* b) { return a->offset < b->offset; });
    uint64_t removed = 0u;
    for (size_t k = 0; k < order.size(); ++k) {
        const auto& e = *order[k];
        if (!selected(e.name, prefixes)) {
            removed += (k + 1 < order.size() ? order[k + 1]->offset : e.offset + e.nbytes) - e.offset;
            continue;
        }
        const uint64_t off = e.offset - removed;
        out.tensors.push_back({e.name, off, e.nbytes, e.dtype, e.shape, e.has_crc32, e.crc32});
        add_span(file, L.header().data_offset + e.offset, e.nbytes, off, out);
    }
    uint64_t end = 0u;
    if (out.spans.empty()) return true;
    if (!checked_add(out.spans.back().hbm_offset, out.spans.back().bytes, end) ||
        !checked_align_up(end, kRegionAlign, out.weights_bytes)) {
        return fail(err, file + ": the pack region end overflows 64 bits");
    }
    return true;
}

struct SidecarFile {
    std::string   path;
    ge::BnzwDType dtype = ge::BnzwDType::BF16;
    uint64_t      esize = 2u;
};

bool find_sidecar_data(const fs::path& dir, SidecarFile& f) {
    static const std::pair<const char*, ge::BnzwDType> kFiles[] = {
        {"weights.bf16", ge::BnzwDType::BF16}, {"weights.f32", ge::BnzwDType::F32}, {"weights.f16", ge::BnzwDType::F16}};
    for (const auto& [file, dt] : kFiles) {
        if (!fs::is_regular_file(dir / file)) continue;
        f = {(dir / file).string(), dt, ge::bnzw_dtype_bytes(dt)};
        return true;
    }
    return false;
}

// manifest.tsv row: name<TAB>offset_elements<TAB>numel<TAB>d0,d1,... Empty when the row is well formed, every dim
// fits int64 and the shape's element count equals numel in checked 64-bit math; else why not.
std::string parse_sidecar_row(std::string line, TensorPlacement& t, uint64_t& off, uint64_t& numel) {
    if (!line.empty() && line.back() == '\r') line.pop_back();
    std::istringstream ss(line);
    std::string        o, n, s;
    if (!std::getline(ss, t.name, '\t') || !std::getline(ss, o, '\t') || !std::getline(ss, n, '\t') ||
        !std::getline(ss, s) || t.name.empty()) {
        return "is not name, offset, numel, shape";
    }
    if (!to_u64(o, off) || !to_u64(n, numel)) return "has an offset or numel that is not an unsigned 64-bit number";
    uint64_t           prod = 1u, d = 0u;
    std::istringstream ds(s);
    for (std::string tok; std::getline(ds, tok, ',');) {
        if (!to_u64(tok, d) || d > static_cast<uint64_t>(INT64_MAX)) return "has a dim '" + tok + "' outside 0..INT64_MAX";
        if (!checked_mul(prod, d, prod)) return "has a shape whose element count overflows 64 bits";
        t.shape.push_back(static_cast<int64_t>(d));
    }
    if (t.shape.empty() || prod != numel) return "has a shape of " + std::to_string(prod) + " elements but numel " + n;
    return "";
}

// One sidecar row placed at base + offset * element size, checked (by subtraction) to end inside the data file.
bool place_sidecar_row(const SidecarFile& f, uint64_t file_bytes, uint64_t base, uint64_t off, uint64_t numel,
                       TensorPlacement& t, std::string* err) {
    uint64_t start = 0u, bytes = 0u;
    if (!checked_mul(off, f.esize, start) || !checked_mul(numel, f.esize, bytes) ||
        !range_within(start, bytes, file_bytes) || !checked_add(base, start, t.hbm_offset)) {
        return fail(err, "sidecar tensor " + t.name + " (offset " + std::to_string(off) + ", " + std::to_string(numel) +
                             " elements) ends past the end of " + f.path + " (" + std::to_string(file_bytes) + " bytes)");
    }
    t.bytes = bytes;
    t.dtype = f.dtype;
    return true;
}

bool place_sidecar(const std::string& dir, PlacementPlan& out, std::string* err) {
    SidecarFile f;
    if (!find_sidecar_data(dir, f)) return fail(err, "sidecar " + dir + " has no weights.bf16, weights.f32 or weights.f16");
    std::ifstream tsv(fs::path(dir) / "manifest.tsv");
    if (!tsv) return fail(err, "sidecar " + dir + " has no manifest.tsv");
    std::error_code ec;
    const uint64_t  file_bytes = fs::file_size(f.path, ec);
    uint64_t        base = 0u, end = 0u;
    if (ec || file_bytes == 0u) return fail(err, "sidecar data " + f.path + " is empty or unreadable");
    if (!checked_align_up(out.weights_bytes, kRegionAlign, base) || !checked_add(base, file_bytes, end) ||
        !checked_align_up(end, kRegionAlign, end)) {
        return fail(err, "sidecar " + dir + " would end the weights region past 64 bits");
    }
    std::string line;
    for (size_t row = 1; std::getline(tsv, line); ++row) {
        TensorPlacement t;
        uint64_t        off = 0u, numel = 0u;
        if (line.empty()) continue;
        const std::string why = parse_sidecar_row(line, t, off, numel);
        if (!why.empty()) {
            return fail(err, dir + "/manifest.tsv row " + std::to_string(row) + " (" + t.name + ") " + why);
        }
        if (!place_sidecar_row(f, file_bytes, base, off, numel, t, err)) return false;
        out.tensors.push_back(std::move(t));
    }
    out.spans.push_back({f.path, 0u, file_bytes, base});
    out.weights_bytes = end;
    return true;
}

bool unique_names(const PlacementPlan& out, std::string* err) {
    std::unordered_set<std::string> seen;
    seen.reserve(out.tensors.size() * 2u);
    for (const auto& t : out.tensors) {
        if (!seen.insert(t.name).second) return fail(err, "tensor name " + t.name + " is placed twice (pack and sidecar?)");
    }
    return true;
}

// Peak HBM = weights + the plan's reserved bytes, saturating: a sum past 2^64 never fits.
void set_budget(const HbmBudget& budget, PlacementPlan& out) {
    uint64_t   peak  = 0u;
    const bool exact = checked_add(out.weights_bytes, budget.reserved_bytes, peak);
    out.reserved_bytes = budget.reserved_bytes;
    out.budget_bytes   = budget.capacity_bytes;
    out.peak_hbm_bytes = exact ? peak : UINT64_MAX;
    out.fits           = exact && out.weights_bytes != 0u && peak <= out.budget_bytes;
}

bool plan_checked(const PlanRequest& req, PlacementPlan& out, std::string* err) {
    if (req.sharding.world_size == 0u || req.sharding.rank >= req.sharding.world_size) {
        return fail(err, "rank " + std::to_string(req.sharding.rank) + " is outside TP" + std::to_string(req.sharding.world_size));
    }
    Resolved r;
    if (!resolve_pack(req, r, err)) return false;
    ge::BnzwLoader loader;
    std::string    lerr;
    if (!loader.open(r.file, true, &lerr)) return fail(err, r.file + ": " + lerr);
    const std::string name = fs::path(r.file).filename().string();
    if (!check_against_manifest(r, loader, err) || !check_pack_sharding(loader, req.sharding, name, err)) return false;
    out.pack_file  = r.file;
    out.rank       = req.sharding.rank;
    out.world_size = req.sharding.world_size;
    if (!place_pack(loader, r.file, req.only_prefixes, out, err)) return false;
    for (const auto& d : req.sidecar_dirs) {
        if (!place_sidecar(d, out, err)) return false;
    }
    std::stable_sort(out.tensors.begin(), out.tensors.end(),
                     [](const TensorPlacement& a, const TensorPlacement& b) { return a.hbm_offset < b.hbm_offset; });
    set_budget(req.budget, out);
    return unique_names(out, err) && validate_plan(out, err);
}

// The span that starts at or before `t` holds the whole view (spans are ascending and disjoint by now).
bool view_in_span(const std::vector<UploadSpan>& spans, const TensorPlacement& t) {
    auto it = std::upper_bound(spans.begin(), spans.end(), t.hbm_offset,
                               [](uint64_t off, const UploadSpan& s) { return off < s.hbm_offset; });
    if (it == spans.begin()) return false;
    --it;
    return range_within(t.hbm_offset - it->hbm_offset, t.bytes, it->bytes);
}

} // namespace

bool validate_plan(const PlacementPlan& p, std::string* err) {
    if (p.weights_bytes % kRegionAlign != 0u) {
        return fail(err, "the weights region of " + std::to_string(p.weights_bytes) + " bytes is not 256 B aligned");
    }
    for (size_t i = 0; i < p.spans.size(); ++i) {
        const UploadSpan& sp = p.spans[i];
        if (!range_within(sp.hbm_offset, sp.bytes, p.weights_bytes)) {
            return fail(err, "span " + std::to_string(i) + " of " + sp.file + " (offset " + std::to_string(sp.hbm_offset) +
                                 ", " + std::to_string(sp.bytes) + " bytes) ends past the weights region of " +
                                 std::to_string(p.weights_bytes) + " bytes");
        }
        if (i > 0u && p.spans[i - 1].hbm_offset + p.spans[i - 1].bytes > sp.hbm_offset) {
            return fail(err, "spans " + std::to_string(i - 1) + " and " + std::to_string(i) + " overlap or are out of order");
        }
    }
    for (const auto& t : p.tensors) {
        if (!view_in_span(p.spans, t)) {
            return fail(err, "tensor " + t.name + " (offset " + std::to_string(t.hbm_offset) + ", " + std::to_string(t.bytes) +
                                 " bytes) is not inside one upload span of the weights region");
        }
    }
    return true;
}

const PackRankFile* PackManifest::rank_entry(uint32_t rank) const noexcept {
    for (const auto& r : ranks) {
        if (r.rank == rank) return &r;
    }
    return nullptr;
}

const PackRankFile* PackManifest::file_entry(const std::string& file_name) const noexcept {
    for (const auto& r : ranks) {
        if (r.file == file_name) return &r;
    }
    return nullptr;
}

bool read_pack_manifest(const std::string& dir, PackManifest& out, std::string* err) {
    out              = PackManifest{};
    out.dir          = dir;
    const fs::path p = fs::path(dir) / "manifest.json";
    std::ifstream  in(p, std::ios::binary);
    if (!in) return fail(err, "no manifest.json in " + dir);
    std::stringstream ss;
    ss << in.rdbuf();
    std::vector<Tok>  toks;
    Flat              top;
    std::vector<Flat> ranks;
    if (!tokenize(ss.str(), toks) || !walk_manifest(toks, top, ranks)) return fail(err, p.string() + " is not valid JSON");
    const uint64_t world = u64_or(top, "world_size", 1u);
    if (world > UINT32_MAX) return fail(err, p.string() + " has world_size " + std::to_string(world) + " past 32 bits");
    out.world_size = static_cast<uint32_t>(world);
    out.ep         = field(top, "ep") != nullptr && *field(top, "ep") == "true";
    out.model_id   = field(top, "model_id") != nullptr ? *field(top, "model_id") : "";
    out.model_spec = field(top, "model_spec") != nullptr ? *field(top, "model_spec") : "";
    out.moe_layout = field(top, "moe_layout") != nullptr ? *field(top, "moe_layout") : "";
    for (const Flat& f : ranks) {
        PackRankFile r;
        if (!rank_from(f, r)) return fail(err, p.string() + ": a ranks entry has no rank or file");
        out.ranks.push_back(std::move(r));
    }
    if (out.ranks.empty() || out.world_size == 0u) return fail(err, p.string() + " lists no ranks");
    return true;
}

HbmBudget budget_from_plan(const ge::HbmBudgetBreakdown& hbm) {
    using detail::saturating_add;
    HbmBudget b;
    b.capacity_bytes = hbm.budget_limit_bytes;
    b.reserved_bytes = saturating_add(saturating_add(hbm.kv_cache_bytes, hbm.recurrent_cow_bytes),
                                      saturating_add(hbm.activations_bytes, hbm.workspaces_bytes));
    return b;
}

bool plan_rank_upload(const PlanRequest& req, PlacementPlan& out, std::string* err) {
    out = PlacementPlan{};
    try {
        return plan_checked(req, out, err);
    } catch (const std::exception& e) {
        return fail(err, std::string("pack read failed: ") + e.what());
    }
}

std::string format_budget(const PlacementPlan& p) {
    const double gib  = static_cast<double>(1ull << 30);
    const double over = p.fits ? 0.0 : (static_cast<double>(p.peak_hbm_bytes) - static_cast<double>(p.budget_bytes)) / gib;
    char         buf[384];
    std::snprintf(buf, sizeof(buf),
                  "rank %u of TP%u: weights %.2f GiB + plan %.2f GiB = peak %.2f GiB of %.2f GiB budget, %s%.2f GiB "
                  "(%zu tensors, %zu spans)",
                  p.rank, p.world_size, static_cast<double>(p.weights_bytes) / gib, static_cast<double>(p.reserved_bytes) / gib,
                  static_cast<double>(p.peak_hbm_bytes) / gib, static_cast<double>(p.budget_bytes) / gib,
                  p.fits ? "fits, headroom " : "DOES NOT FIT, over by ",
                  p.fits ? static_cast<double>(p.budget_bytes - p.peak_hbm_bytes) / gib : over, p.tensors.size(), p.spans.size());
    return buf;
}

} // namespace banz::weights
