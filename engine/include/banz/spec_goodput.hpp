// Guess depth by goodput: picks how many guessed tokens the replies of one write step verify, from each reply's
// recent acceptance and the measured step time, so guesses are verified only when they buy time. Shared engine part
// (GLM DFlash2 now, DeepSeek MTP later): the caller gives the drafter's largest depth and the lane count, and seeds
// the step time line from the model spec or autotune; no model constants live here.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <span>
#include <vector>

namespace banz::spec {

// Chance the `n`-th guess of a reply is kept when each is kept with probability `accept` after the ones before it.
inline double keep_chance(double accept, uint32_t n) noexcept {
    const double a = std::clamp(accept, 0.0, 1.0);
    double p = 1.0;
    for (uint32_t j = 0u; j < n; ++j) p *= a;
    return p;
}

// The lane whose next guess is likeliest kept (its acceptance to the power of the guess position) among the lanes
// below their cap; ties go to the lower lane. Returns ks.size() when every lane is at its cap. The one picker of every
// guess planner (goodput, the GLM block padding, the p/q lane budget).
inline size_t likeliest_lane(std::span<const uint32_t> ks, std::span<const double> accepts,
                             std::span<const uint32_t> caps) noexcept {
    size_t pick = ks.size();
    double pick_p = -1.0;
    const size_t n = std::min({ks.size(), accepts.size(), caps.size()});
    for (size_t i = 0u; i < n; ++i) {
        if (ks[i] >= caps[i]) continue;
        const double p = keep_chance(accepts[i], ks[i] + 1u);
        if (p > pick_p) {
            pick_p = p;
            pick = i;
        }
    }
    return pick;
}

// Expected tokens one reply writes in a step that verifies `k` guesses when each guess is kept with probability
// `accept` once the ones before it were kept: its own token plus accept + accept^2 + ... + accept^k.
inline double expected_tokens(double accept, uint32_t k) noexcept {
    const double a = std::clamp(accept, 0.0, 1.0);
    double sum = 1.0;
    double term = 1.0;
    for (uint32_t j = 0u; j < k; ++j) {
        term *= a;
        sum += term;
    }
    return sum;
}

// One reply's chance to keep a guess, from its recent steps with older steps fading. A step that verified `verified`
// guesses and kept `kept` of them tried min(kept + 1, verified) guesses in order and kept `kept`.
class AcceptanceTracker {
public:
    explicit AcceptanceTracker(double prior = 0.5, double alpha = 0.25) noexcept : prior_(prior), alpha_(alpha) {}

    void observe(uint32_t verified, uint32_t kept) noexcept {
        if (verified == 0u) return;
        const double tried = double(std::min(kept + 1u, verified));
        kept_ = (1.0 - alpha_) * kept_ + alpha_ * double(std::min(kept, verified));
        tried_ = (1.0 - alpha_) * tried_ + alpha_ * tried;
    }
    double accept() const noexcept { return tried_ > 0.0 ? kept_ / tried_ : prior_; }

private:
    double prior_;
    double alpha_;
    double kept_  = 0.0;
    double tried_ = 0.0;
};

// Step time of one lane count as a line in the extra verified rows (lanes x k), fitted from recent steps with older
// steps fading. Until two different row counts are seen the slope is the seeded one.
class StepTimeLine {
public:
    void seed(double base_ms, double per_row_ms) noexcept {
        seed_base_ = std::max(0.0, base_ms);
        seed_slope_ = std::max(0.0, per_row_ms);
    }
    void observe(double extra_rows, double step_ms, double alpha) noexcept {
        if (!(step_ms > 0.0) || extra_rows < 0.0) return;
        w_ = (1.0 - alpha) * w_ + alpha;
        x_ = (1.0 - alpha) * x_ + alpha * extra_rows;
        y_ = (1.0 - alpha) * y_ + alpha * step_ms;
        xx_ = (1.0 - alpha) * xx_ + alpha * extra_rows * extra_rows;
        xy_ = (1.0 - alpha) * xy_ + alpha * extra_rows * step_ms;
    }
    bool known() const noexcept { return w_ > 0.0 || seed_base_ > 0.0; }
    double slope() const noexcept {
        if (w_ <= 0.0) return seed_slope_;
        const double mx = x_ / w_;
        const double var = xx_ / w_ - mx * mx;
        if (var < 1e-6) return seed_slope_;
        return std::max(0.0, (xy_ / w_ - mx * (y_ / w_)) / var);
    }
    double predict(double extra_rows) const noexcept {
        if (w_ <= 0.0) return seed_base_ + seed_slope_ * extra_rows;
        const double s = slope();
        return std::max(1e-3, (y_ - s * x_) / w_ + s * extra_rows);
    }

private:
    double w_ = 0.0, x_ = 0.0, y_ = 0.0, xx_ = 0.0, xy_ = 0.0;
    double seed_base_ = 0.0, seed_slope_ = 0.0;
};

// One point of a seeded step time curve: `lanes` replies take `base_ms` with no guesses plus `per_row_ms` for each
// extra verified row.
struct StepCurvePoint {
    uint32_t lanes      = 0u;
    double   base_ms    = 0.0;
    double   per_row_ms = 0.0;
};

// Parses "lanes:base_ms:per_row_ms" points joined by commas (the autotune cache's step(rows) curve, or the
// BANZ_SPEC_STEP_CURVE knob). Any malformed point returns no points, so a bad knob seeds nothing.
inline std::vector<StepCurvePoint> parse_step_curve(const char* text) {
    std::vector<StepCurvePoint> points;
    if (text == nullptr) return points;
    const char* p = text;
    while (*p != '\0') {
        char* end = nullptr;
        StepCurvePoint pt;
        pt.lanes = static_cast<uint32_t>(std::strtoul(p, &end, 10));
        if (end == p || *end != ':' || pt.lanes == 0u) return {};
        pt.base_ms = std::strtod(end + 1, &end);
        if (*end != ':' || !(pt.base_ms > 0.0)) return {};
        pt.per_row_ms = std::strtod(end + 1, &end);
        if ((*end != ',' && *end != '\0') || pt.per_row_ms < 0.0) return {};
        points.push_back(pt);
        p = (*end == ',') ? end + 1 : end;
    }
    return points;
}

struct GoodputConfig {
    uint32_t max_k       = 7u;   // largest guess depth the drafter gives
    uint32_t max_lanes   = 64u;  // largest lane count with its own step time line
    double   time_alpha  = 0.2;  // weight of the newest step time sample
    uint32_t probe_every = 16u;  // one step in this many tries another depth so the lines and acceptance stay known
};

// Chooses how many guesses each reply of a write step verifies. `best_lane_ks` is the pure choice; `next_lane_ks`
// adds the probe schedule. Verify rows are ragged (each reply its own count), so a reply that keeps guesses gets
// them and one that does not gets none.
class GoodputController {
public:
    static constexpr uint32_t kNoRowBudget = 0xFFFFFFFFu;

    explicit GoodputController(GoodputConfig cfg) : cfg_(cfg), lines_(std::max<uint32_t>(cfg.max_lanes, 1u) + 1u) {}

    StepTimeLine& line(uint32_t lanes) noexcept { return lines_[std::min<size_t>(lanes, lines_.size() - 1u)]; }

    // Seeds every lane count from the curve points: straight lines between points, the nearest segment past the
    // ends, the one point everywhere when there is only one. Measured steps take over as they arrive.
    void seed_curve(std::vector<StepCurvePoint> points) noexcept {
        if (points.empty()) return;
        std::sort(points.begin(), points.end(),
                  [](const StepCurvePoint& a, const StepCurvePoint& b) { return a.lanes < b.lanes; });
        for (uint32_t lanes = 1u; lanes < lines_.size(); ++lanes) {
            const StepCurvePoint s = curve_at(points, lanes);
            lines_[lanes].seed(s.base_ms, s.per_row_ms);
        }
    }

    // A step of `lanes` replies that verified `extra_rows` guessed rows in all took `step_ms`.
    void observe_rows(uint32_t lanes, uint32_t extra_rows, double step_ms) noexcept {
        if (lanes == 0u) return;
        line(lanes).observe(double(extra_rows), step_ms, cfg_.time_alpha);
    }

    // Guesses per reply with the most expected tokens per ms, at most `max_extra_rows` guessed rows in all. Guesses
    // are added one at a time to the reply whose next guess is most likely kept (accept^(k+1)), and the best total
    // is kept. Every reply gets the largest depth while the lane count has no step times (today's behavior).
    std::vector<uint32_t> best_lane_ks(const std::vector<double>& accepts,
                                       uint32_t max_extra_rows = kNoRowBudget) noexcept {
        const auto lanes = static_cast<uint32_t>(accepts.size());
        std::vector<uint32_t> ks(lanes, 0u);
        if (lanes == 0u) return ks;
        if (!line(lanes).known()) return std::vector<uint32_t>(lanes, cfg_.max_k);
        std::vector<uint32_t> best = ks;
        double tokens = double(lanes);
        double best_rate = tokens / line(lanes).predict(0.0);
        const auto max_rows = static_cast<uint32_t>(std::min<uint64_t>(uint64_t(lanes) * cfg_.max_k, max_extra_rows));
        const std::vector<uint32_t> caps(lanes, cfg_.max_k);
        for (uint32_t rows = 1u; rows <= max_rows; ++rows) {
            const size_t i = likeliest_lane(ks, accepts, caps);
            if (i >= ks.size()) break;
            tokens += keep_chance(accepts[i], ks[i] + 1u);
            ++ks[i];
            const double rate = tokens / line(lanes).predict(double(rows));
            if (rate > best_rate * (1.0 + 1e-9)) {
                best_rate = rate;
                best = ks;
            }
        }
        return best;
    }

    // `best_lane_ks`, except one step in `probe_every` gives every reply one guess when none were chosen (so
    // acceptance can come back) and none when some were (so the no-guess step time stays measured).
    std::vector<uint32_t> next_lane_ks(const std::vector<double>& accepts,
                                       uint32_t max_extra_rows = kNoRowBudget) noexcept {
        std::vector<uint32_t> ks = best_lane_ks(accepts, max_extra_rows);
        ++steps_;
        if (cfg_.probe_every == 0u || cfg_.max_k == 0u || (steps_ % cfg_.probe_every) != 0u) return ks;
        const bool none = std::all_of(ks.begin(), ks.end(), [](uint32_t k) { return k == 0u; });
        const uint32_t probe = (none && max_extra_rows >= ks.size()) ? 1u : 0u;
        std::fill(ks.begin(), ks.end(), probe);
        return ks;
    }

private:
    // The curve at `lanes` from points sorted by lane count (see `seed_curve`).
    static StepCurvePoint curve_at(const std::vector<StepCurvePoint>& pts, uint32_t lanes) noexcept {
        if (pts.size() == 1u) return pts[0];
        size_t hi = 1u;
        while (hi + 1u < pts.size() && pts[hi].lanes < lanes) ++hi;
        const StepCurvePoint& a = pts[hi - 1u];
        const StepCurvePoint& b = pts[hi];
        const double span = double(b.lanes) - double(a.lanes);
        const double t = span > 0.0 ? (double(lanes) - double(a.lanes)) / span : 0.0;
        return {lanes, std::max(0.0, a.base_ms + t * (b.base_ms - a.base_ms)),
                std::max(0.0, a.per_row_ms + t * (b.per_row_ms - a.per_row_ms))};
    }

    GoodputConfig cfg_;
    std::vector<StepTimeLine> lines_;
    uint64_t steps_ = 0u;
};

} // namespace banz::spec
