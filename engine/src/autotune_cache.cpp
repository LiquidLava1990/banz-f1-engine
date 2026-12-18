// Load-time self-tuning (V11-01); see banz/autotune_cache.hpp.
#include "banz/autotune_cache.hpp"

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <charconv>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>

#include <sys/stat.h>
#include <unistd.h>

namespace banz::autotune {
namespace {

std::string_view trim(std::string_view s) {
    while (!s.empty() && (s.front() == ' ' || s.front() == '\t' || s.front() == '\r')) s.remove_prefix(1);
    while (!s.empty() && (s.back() == ' ' || s.back() == '\t' || s.back() == '\r' || s.back() == ',')) {
        s.remove_suffix(1);
    }
    return s;
}

bool to_i64(std::string_view s, int64_t& v) {
    s = trim(s);
    const auto r = std::from_chars(s.data(), s.data() + s.size(), v);
    return r.ec == std::errc{} && r.ptr == s.data() + s.size();
}

bool fail(std::string* err, const std::string& msg) {
    if (err) *err = msg;
    return false;
}

bool parse_candidate_list(std::string_view list, const KnobDescriptor& k, std::vector<int64_t>& out, std::string* err) {
    while (!list.empty()) {
        const size_t comma = list.find(',');
        int64_t v = 0;
        if (!to_i64(list.substr(0, comma), v)) return fail(err, "bad number for " + std::string(k.name));
        if (v < k.lo || v > k.hi) return fail(err, std::string(k.name) + " candidate outside its bounds");
        out.push_back(v);
        list = comma == std::string_view::npos ? std::string_view{} : list.substr(comma + 1);
    }
    return true;
}

bool gated_value_ok(const KnobDescriptor& k, int64_t v, const GatedCandidates& gated) {
    if (v == k.def || k.cls == KnobClass::Exact) return true;
    const auto it = gated.find(std::string(k.name));
    return it != gated.end() && std::find(it->second.begin(), it->second.end(), v) != it->second.end();
}

const std::vector<int64_t>& gated_for(const GatedCandidates& gated, std::string_view name) {
    static const std::vector<int64_t> kNone;
    const auto it = gated.find(std::string(name));
    return it == gated.end() ? kNone : it->second;
}

std::string fmt(double v) {
    char buf[32];
    std::snprintf(buf, sizeof buf, "%.3f", v);
    return buf;
}

}  // namespace

const KnobDescriptor* find_knob(std::string_view name) noexcept {
    for (const KnobDescriptor& k : kKnobRegistry) {
        if (k.name == name) return &k;
    }
    return nullptr;
}

bool parse_gated_candidates(std::string_view text, GatedCandidates& out, std::string* err) {
    std::istringstream in{std::string(text)};
    for (std::string line; std::getline(in, line);) {
        const std::string_view t = trim(line);
        if (t.empty() || t.front() == '#') continue;
        const size_t eq = t.find('=');
        const KnobDescriptor* k = eq == std::string_view::npos ? nullptr : find_knob(trim(t.substr(0, eq)));
        if (!k) return fail(err, "not a knob: " + std::string(t));
        if (!parse_candidate_list(t.substr(eq + 1), *k, out[std::string(k->name)], err)) return false;
    }
    return true;
}

bool validate_values(const KnobValues& values, const GatedCandidates& gated, std::string* why) {
    for (const auto& [name, v] : values) {
        const KnobDescriptor* k = find_knob(name);
        if (!k) return fail(why, "not a knob (answers could change): " + name);
        if (v != k->def && (v < k->lo || v > k->hi)) return fail(why, name + " outside its bounds");
        if (!gated_value_ok(*k, v, gated)) return fail(why, name + " picks a shape nobody gated");
    }
    return true;
}

Line fit_line(const std::vector<Sample>& s) {
    const double n = double(s.size());
    double sx = 0.0, sy = 0.0, sxx = 0.0, sxy = 0.0;
    for (const Sample& p : s) {
        sx += double(p.x);
        sy += p.y;
        sxx += double(p.x) * double(p.x);
        sxy += double(p.x) * p.y;
    }
    const double den = n * sxx - sx * sx;
    if (s.size() < 2u || std::fabs(den) < 1e-12) return {};
    const double b = (n * sxy - sx * sy) / den;
    return {(sy - b * sx) / n, b, true};
}

std::optional<int64_t> crossover(const std::vector<Sample>& a, const std::vector<Sample>& b) {
    if (a.size() != b.size() || a.empty()) return std::nullopt;
    std::optional<int64_t> from;
    for (size_t i = 0; i < a.size(); ++i) {
        if (a[i].x != b[i].x) return std::nullopt;
        if (b[i].y < a[i].y) {
            if (!from) from = a[i].x;
        } else {
            from.reset();
        }
    }
    return from;
}

int64_t snap_to_gated(int64_t x, const std::vector<int64_t>& gated, int64_t def) {
    if (gated.empty()) return def;
    int64_t best = gated.front();
    for (const int64_t g : gated) {
        const int64_t d = std::llabs(g - x), bd = std::llabs(best - x);
        if (d < bd || (d == bd && g > best)) best = g;
    }
    return best;
}

int64_t largest_within(const std::vector<int64_t>& gated, const std::function<double(int64_t)>& cost, double budget,
                       int64_t def) {
    int64_t best = def;
    bool found = false;
    for (const int64_t g : gated) {
        if (cost(g) <= budget && (!found || g > best)) {
            best = g;
            found = true;
        }
    }
    return best;
}

int64_t pick_draft_k(const Line& step, uint32_t lanes, double accept_rate, const std::vector<int64_t>& gated,
                     int64_t def) {
    if (gated.empty() || !step.ok || accept_rate <= 0.0 || accept_rate >= 1.0) return def;
    int64_t best = def;
    double best_rate = -1.0;
    for (const int64_t k : gated) {
        const double tokens = (1.0 - std::pow(accept_rate, double(k + 1))) / (1.0 - accept_rate);
        const double ms = step.a + step.b * double(lanes) * double(k + 1);
        if (ms > 0.0 && tokens / ms > best_rate) {
            best_rate = tokens / ms;
            best = k;
        }
    }
    return best;
}

std::vector<std::string> lever_args(const KnobValues& values) {
    std::vector<std::string> out;
    for (const auto& [name, v] : values) {
        const KnobDescriptor* k = find_knob(name);
        if (!k) continue;
        const bool wrapper_var = !k->lever.empty() && std::isupper(static_cast<unsigned char>(k->lever.front()));
        out.push_back(wrapper_var ? std::string(k->lever) + "=" + std::to_string(v)
                                  : "--lever " + std::string(k->lever) + "=" + std::to_string(v));
    }
    return out;
}

Mode mode_from_env(const char* value) noexcept {
    const std::string_view v = value ? value : "";
    if (v == "cache") return Mode::Cache;
    if (v == "calibrate") return Mode::Calibrate;
    return Mode::Off;
}

// ---- Tier 1 calibration: one picker per knob family, each recording its evidence.
namespace {

struct Calib {
    const CalibrationProbes& p;
    const CalibrationPlan&   plan;
    const GatedCandidates&   gated;
    TuneResult&              out;

    void set(std::string_view name, int64_t v, std::string evidence) {
        out.values[std::string(name)] = v;
        out.evidence[std::string(name)] = std::move(evidence);
    }
};

void pick_slices(Calib& c) {
    const double budget = c.plan.stall_budget * c.p.step_ms(c.plan.lanes, c.plan.context_tokens);
    for (const std::string_view knob : {std::string_view("read_slice_rows"), std::string_view("dual_step_tokens")}) {
        const auto& cands = gated_for(c.gated, knob);
        if (cands.empty()) continue;
        std::string ev = "budget " + fmt(budget) + " ms;";
        const auto cost = [&](int64_t rows) {
            const double ms = c.p.slice_ms(static_cast<uint32_t>(rows), c.plan.context_tokens);
            ev += " " + std::to_string(rows) + ":" + fmt(ms);
            return ms;
        };
        c.set(knob, largest_within(cands, cost, budget, find_knob(knob)->def), ev);
    }
}

std::vector<Sample> ar_samples(const Calib& c, ArPath path) {
    std::vector<Sample> s;
    for (const uint64_t bytes : c.plan.ar_bytes) s.push_back({int64_t(bytes), c.p.allreduce_us(path, bytes)});
    return s;
}

void pick_threshold(Calib& c, std::string_view knob, const std::vector<Sample>& slow_small,
                    const std::vector<Sample>& fast_large) {
    const auto& cands = gated_for(c.gated, knob);
    if (cands.empty()) return;
    const std::optional<int64_t> x = crossover(slow_small, fast_large);
    const int64_t def = find_knob(knob)->def;
    const int64_t pick = x ? snap_to_gated(*x, cands, def) : def;
    c.set(knob, pick, x ? "measured crossover " + std::to_string(*x) : "no crossover in the measured range");
}

void pick_allreduce_and_moe(Calib& c) {
    if (c.plan.tensor_parallel) {
        pick_threshold(c, "ar_roce_min_bytes", ar_samples(c, ArPath::Shm), ar_samples(c, ArPath::Roce));
        pick_threshold(c, "ar_two_shot_min_bytes", ar_samples(c, ArPath::OneShot), ar_samples(c, ArPath::TwoShot));
    }
    std::vector<Sample> tpc, mme;
    for (const uint32_t rows : c.plan.moe_rows) {
        tpc.push_back({rows, c.p.moe_layer_us(MoePath::TpcGemv, rows)});
        mme.push_back({rows, c.p.moe_layer_us(MoePath::Mme, rows)});
    }
    pick_threshold(c, "moe_mme_min_rows", tpc, mme);
}

Line step_curve(const Calib& c) {
    std::vector<Sample> s;
    for (const uint32_t rows : c.plan.step_rows) s.push_back({rows, c.p.step_ms(rows, c.plan.context_tokens)});
    return fit_line(s);
}

void pick_draft(Calib& c) {
    const auto& cands = gated_for(c.gated, "draft_k");
    if (cands.empty() || !c.p.draft_accept_rate) return;
    const Line l = step_curve(c);
    const double accept = c.p.draft_accept_rate();
    c.set("draft_k", pick_draft_k(l, c.plan.lanes, accept, cands, find_knob("draft_k")->def),
          "step ms = " + fmt(l.a) + " + " + fmt(l.b) + " x rows; accept " + fmt(accept));
}

void pick_exact(Calib& c) {
    const double on = c.p.enqueue_ahead_step_ms(true, c.plan.lanes);
    const double off = c.p.enqueue_ahead_step_ms(false, c.plan.lanes);
    c.set("enqueue_ahead", on < off ? 1 : 0, "on " + fmt(on) + " ms, off " + fmt(off) + " ms");
    const uint64_t ctx = c.plan.context_tokens;
    const TierPolicy uniform{ctx, ctx, ctx, c.plan.tiers.block_tokens, c.plan.tiers.max_slots};
    const HbmBudget hbm{c.p.hbm_free_after_peak(), 0u, 0u, 0u, 0u, 0u};
    const KvPlan kv = plan_kv_tiers(hbm, c.plan.kv_bytes_per_token, c.plan.state_bytes_per_slot, uniform);
    if (kv.refusal.empty()) {
        c.set("max_seqs", std::min<int64_t>(kv.slots(), find_knob("max_seqs")->hi), "uniform slots in free HBM");
        c.set("context_tokens", int64_t(ctx), "serving context of every slot");
    }
    const PoolSize pool = pool_bytes_for(1u, c.p.scal_pool_need(), 1u, 1.0, uint64_t(224) << 20);
    c.set("chain_slab_mib", int64_t(pool.bytes >> 20), pool.over_window ? "need above 224 MiB" : "measured need");
}

}  // namespace

TuneResult calibrate(const CalibrationProbes& probes, const CalibrationPlan& plan, const GatedCandidates& gated) {
    TuneResult out;
    if (!probes.card_busy || !probes.step_ms || !probes.slice_ms || !probes.hbm_free_after_peak ||
        !probes.scal_pool_need || !probes.allreduce_us || !probes.moe_layer_us || !probes.enqueue_ahead_step_ms) {
        out.refusal = "calibration probes incomplete";
        return out;
    }
    if (probes.card_busy()) {
        out.refusal = "card busy";
        return out;
    }
    Calib c{probes, plan, gated, out};
    pick_slices(c);
    pick_allreduce_and_moe(c);
    pick_draft(c);
    pick_exact(c);
    out.reference_step_ms = probes.step_ms(1u, plan.context_tokens);
    return out;
}

// ---- Cache file.
namespace {

std::string json_escape(std::string_view s) {
    std::string o;
    for (const char ch : s) {
        if (ch == '"' || ch == '\\') o.push_back('\\');
        o.push_back(ch);
    }
    return o;
}

std::string json_unescape(std::string_view s) {
    std::string o;
    for (size_t i = 0; i < s.size(); ++i) {
        if (s[i] == '\\' && i + 1 < s.size()) ++i;
        o.push_back(s[i]);
    }
    return o;
}

// One `"name": value` line of the cache format; false for lines that are not fields.
bool split_field(std::string_view line, std::string& name, std::string_view& value) {
    line = trim(line);
    if (line.size() < 4 || line.front() != '"') return false;
    const size_t close = line.find("\": ");
    if (close == std::string_view::npos) return false;
    name = std::string(line.substr(1, close - 1));
    value = trim(line.substr(close + 3));
    return true;
}

bool apply_field(const std::string& name, std::string_view value, CacheRecord& out) {
    int64_t v = 0;
    if (name == "key_text") {
        if (value.size() < 2 || value.front() != '"' || value.back() != '"') return false;
        out.key_text = json_unescape(value.substr(1, value.size() - 2));
        return true;
    }
    if (name == "reference_step_ms") return std::sscanf(std::string(value).c_str(), "%lf", &out.reference_step_ms) == 1;
    if (!to_i64(value, v)) return false;
    if (name == "schema") out.schema = static_cast<uint32_t>(v);
    if (name == "created_unix") out.created_unix = v;
    if (name.rfind("knob.", 0) == 0) out.values[name.substr(5)] = v;
    return true;
}

}  // namespace

std::string to_json(const CacheRecord& rec) {
    std::ostringstream o;
    o << "{\n  \"schema\": " << rec.schema << ",\n  \"key_text\": \"" << json_escape(rec.key_text) << "\",\n"
      << "  \"created_unix\": " << rec.created_unix << ",\n  \"reference_step_ms\": " << fmt(rec.reference_step_ms);
    for (const auto& [name, v] : rec.values) o << ",\n  \"knob." << json_escape(name) << "\": " << v;
    o << "\n}\n";
    return o.str();
}

bool parse_cache(std::string_view text, CacheRecord& out, std::string* err) {
    out = CacheRecord{};
    out.schema = 0u;
    std::istringstream in{std::string(text)};
    std::string name;
    std::string_view value;
    for (std::string line; std::getline(in, line);) {
        if (!split_field(line, name, value)) continue;
        if (!apply_field(name, value, out)) return fail(err, "bad cache field " + name);
    }
    if (out.schema == 0u || out.key_text.empty()) return fail(err, "not an autotune cache file");
    return true;
}

namespace {

std::string os_error(const std::string& what) { return what + ": " + std::strerror(errno); }

// One writer's private temp file next to the cache path. mkstemp creates a unique name with O_EXCL, so concurrent
// writers never share, truncate or rename each other's temp file; the destructor removes it unless committed.
class TempFile {
public:
    TempFile() = default;
    TempFile(const TempFile&) = delete;
    TempFile& operator=(const TempFile&) = delete;
    ~TempFile() {
        if (fd_ >= 0) ::close(fd_);
        if (!name_.empty()) ::unlink(name_.c_str());
    }

    bool open(const std::string& path, std::string* err) {
        std::string pattern = path + ".tmp.XXXXXX";
        fd_ = ::mkstemp(pattern.data());
        if (fd_ < 0) return fail(err, os_error("cannot create a temp file next to " + path));
        name_ = pattern;
        // mkstemp makes 0600; cache files stay readable by the other serving users as before.
        return ::fchmod(fd_, 0644) == 0 || fail(err, os_error("cannot chmod " + name_));
    }

    bool write_all(std::string_view text, std::string* err) {
        for (size_t done = 0u; done < text.size();) {
            const ssize_t n = ::write(fd_, text.data() + done, text.size() - done);
            if (n < 0 && errno == EINTR) continue;
            if (n <= 0) return fail(err, os_error("cannot write " + name_));
            done += static_cast<size_t>(n);
        }
        return true;
    }

    // fsync, a checked close, then an atomic rename over `path`: a reader sees the old or the new whole record.
    bool commit(const std::string& path, std::string* err) {
        if (::fsync(fd_) != 0) return fail(err, os_error("cannot flush " + name_));
        const int rc = ::close(fd_);
        fd_ = -1;
        if (rc != 0) return fail(err, os_error("cannot close " + name_));
        if (std::rename(name_.c_str(), path.c_str()) != 0) return fail(err, os_error("cannot rename " + name_ + " to " + path));
        name_.clear();
        return true;
    }

private:
    std::string name_;
    int         fd_ = -1;
};

} // namespace

bool write_cache_file(const std::string& path, const CacheRecord& rec, std::string* err) {
    if (path.empty()) return fail(err, "no cache path (model id has a path separator?)");
    const std::filesystem::path parent = std::filesystem::path(path).parent_path();
    std::error_code             ec;
    if (!parent.empty() && !std::filesystem::create_directories(parent, ec) && ec) {
        return fail(err, "cannot create " + parent.string() + ": " + ec.message());
    }
    TempFile tmp;
    return tmp.open(path, err) && tmp.write_all(to_json(rec), err) && tmp.commit(path, err);
}

// ---- Load-time resolution.
namespace {

KnobValues changed_only(const KnobValues& values) {
    KnobValues out;
    for (const auto& [name, v] : values) {
        const KnobDescriptor* k = find_knob(name);
        if (k && v != k->def) out[name] = v;
    }
    return out;
}

Resolved finish(std::string source, KnobValues values, std::string reason, const CopyKeyParts& key) {
    Resolved r;
    r.source = std::move(source);
    r.values = changed_only(values);
    r.reason = std::move(reason);
    r.log_line = "[AUTOTUNE] source=" + r.source + " key=" + key_hex(key) + " knobs=" + std::to_string(r.values.size()) +
                 " reason=" + r.reason;
    return r;
}

// Empty string: the cache is fresh. Otherwise why it cannot be used.
std::string cache_problem(const LoadContext& ctx, const CacheRecord& rec, const CalibrationProbes* probes,
                          const CalibrationPlan* plan) {
    std::string why;
    if (rec.schema != kCacheSchema) return "stale: schema";
    if (rec.key_text != canonical_key_text(ctx.key)) return "cache miss";
    if (!validate_values(rec.values, ctx.gated, &why)) return "refused: " + why;
    if (!probes || !probes->step_ms || !plan || rec.reference_step_ms <= 0.0) return {};
    const double now = probes->step_ms(1u, plan->context_tokens);
    const double drift = std::fabs(now - rec.reference_step_ms) / rec.reference_step_ms;
    return drift > ctx.drift_limit ? "stale: reference step drifted " + fmt(drift * 100.0) + "%" : std::string{};
}

std::string read_cache_problem(const LoadContext& ctx, const std::string& path, const CalibrationProbes* probes,
                               const CalibrationPlan* plan, CacheRecord& rec) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return "cache miss";
    std::ostringstream ss;
    ss << f.rdbuf();
    std::string err;
    if (!parse_cache(ss.str(), rec, &err)) return "refused: " + err;
    return cache_problem(ctx, rec, probes, plan);
}

Resolved run_tier1(const LoadContext& ctx, const std::string& path, const CalibrationProbes& probes,
                   const CalibrationPlan& plan) {
    TuneResult t = calibrate(probes, plan, ctx.gated);
    std::string why;
    if (!t.refusal.empty()) return finish("tier0", {}, t.refusal, ctx.key);
    if (!validate_values(t.values, ctx.gated, &why)) return finish("tier0", {}, "tier1 refused: " + why, ctx.key);
    CacheRecord rec{canonical_key_text(ctx.key), kCacheSchema, ctx.now_unix, t.reference_step_ms, t.values};
    std::string err;
    const bool saved = write_cache_file(path, rec, &err);
    return finish("tier1", t.values, saved ? "measured" : "measured, cache not saved: " + err, ctx.key);
}

}  // namespace

Resolved resolve_at_load(const LoadContext& ctx, const CalibrationProbes* probes, const CalibrationPlan* plan) {
    if (ctx.mode == Mode::Off) return finish("tier0", {}, "off", ctx.key);
    if (ctx.spec_fixed) return finish("tier0", {}, "spec mode fixed", ctx.key);
    const std::string path = cache_path(ctx.root, ctx.key);
    if (path.empty()) return finish("tier0", {}, "no cache path for this model id", ctx.key);
    CacheRecord rec;
    const std::string problem = read_cache_problem(ctx, path, probes, plan, rec);
    if (problem.empty()) return finish("cache", rec.values, "fresh", ctx.key);
    if (ctx.mode != Mode::Calibrate || !probes || !plan) return finish("tier0", {}, problem, ctx.key);
    return run_tier1(ctx, path, *probes, *plan);
}

}  // namespace banz::autotune
