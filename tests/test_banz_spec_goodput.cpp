// CPU test for the guess depth by goodput controller at GLM-5.3 Flash (TP4, DFlash2 up to 7 guesses) and
// DeepSeek V4.1 Flash 1214 (TP8, 3 MTP layers) shapes. Step time lines are seeded from GLM measurements at 100K
// (1 lane: 38 ms plus 1.1 ms per extra row; 8 lanes: 53 ms plus 2.1 ms per extra row). Returns 0 on PASS.

#include "banz/spec_goodput.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <numeric>
#include <vector>

namespace sp = banz::spec;

namespace {

int g_failed = 0;

void check(bool ok, const char* what) {
    if (ok) return;
    ++g_failed;
    std::fprintf(stderr, "FAIL: %s\n", what);
}

std::vector<double> lanes_at(uint32_t lanes, double accept) { return std::vector<double>(lanes, accept); }
uint32_t sum_of(const std::vector<uint32_t>& ks) { return std::accumulate(ks.begin(), ks.end(), 0u); }
uint32_t max_of(const std::vector<uint32_t>& ks) { return ks.empty() ? 0u : *std::max_element(ks.begin(), ks.end()); }

sp::GoodputController seeded(uint32_t max_k) {
    sp::GoodputController c({max_k, 64u, 0.2, 16u});
    c.line(1u).seed(38.0, 1.1);
    c.line(8u).seed(53.0, 2.1);
    c.line(16u).seed(70.0, 2.6);
    return c;
}

// One lane picker serves every guess planner (goodput, the v1.10 block padding and the p/q lane budget).
void test_likeliest_lane() {
    const std::vector<uint32_t> ks{0u, 1u, 0u};
    const std::vector<double> acc{0.5, 0.9, 0.5};
    const std::vector<uint32_t> open{7u, 7u, 7u}, one_capped{7u, 1u, 7u}, all_capped{0u, 1u, 0u};
    check(sp::likeliest_lane(ks, acc, open) == 1u, "the lane whose next guess is likeliest kept wins (0.81 over 0.5)");
    check(sp::likeliest_lane(ks, acc, one_capped) == 0u, "a lane at its cap is skipped; ties go to the lower lane");
    check(sp::likeliest_lane(ks, acc, all_capped) == 3u, "every lane at its cap: none");
    check(sp::likeliest_lane({}, {}, {}) == 0u, "no lanes: none");
}

void test_expected_tokens() {
    check(sp::expected_tokens(0.0, 5u) == 1.0, "no acceptance writes one token");
    check(sp::expected_tokens(1.0, 3u) == 4.0, "full acceptance writes every guess plus one");
    check(std::fabs(sp::expected_tokens(0.5, 2u) - 1.75) < 1e-12, "half acceptance over 2 guesses is 1.75");
}

void test_acceptance() {
    sp::AcceptanceTracker fresh(0.5);
    check(fresh.accept() == 0.5, "no history keeps the prior");
    sp::AcceptanceTracker none;
    none.observe(3u, 0u);
    check(none.accept() == 0.0, "a first guess rejected is 0 of 1 tried");
    sp::AcceptanceTracker one;
    one.observe(3u, 1u);
    check(std::fabs(one.accept() - 0.5) < 1e-12, "1 kept of 3 verified tried 2 guesses");
    sp::AcceptanceTracker all;
    for (int i = 0; i < 40; ++i) all.observe(3u, 3u);
    check(all.accept() > 0.999, "every guess kept tends to 1");
}

void test_step_line() {
    sp::StepTimeLine empty;
    check(!empty.known(), "an unseeded line with no steps is unknown");
    sp::StepTimeLine line;
    line.seed(53.0, 2.1);
    check(std::fabs(line.predict(24.0) - 103.4) < 1e-9, "a seeded line predicts from the seed");
    sp::StepTimeLine fit;
    for (int i = 0; i < 20; ++i) {
        fit.observe(0.0, 53.0, 0.2);
        fit.observe(24.0, 103.4, 0.2);
    }
    check(std::fabs(fit.slope() - 2.1) < 1e-6, "two row counts fit the measured slope");
    check(std::fabs(fit.predict(8.0) - 69.8) < 1e-6, "the fitted line predicts between the points");
}

void test_glm_choices() {
    auto c = seeded(7u);
    check(sum_of(c.best_lane_ks(lanes_at(8u, 0.12))) == 0u, "8 sampled lanes at 0.13 accepted per step guess nothing");
    check(c.best_lane_ks(lanes_at(1u, 0.53))[0] >= 3u, "a lone sampled lane keeps guessing (46 vs 26 t/s measured)");
    const auto k8 = c.best_lane_ks(lanes_at(8u, 0.72));
    check(sum_of(k8) == 16u && max_of(k8) == 2u, "8 lanes keeping most guesses verify 2 each");
    const uint32_t a = sum_of(c.best_lane_ks(lanes_at(1u, 0.6)));
    const uint32_t b = sum_of(c.best_lane_ks(lanes_at(8u, 0.6))) / 8u;
    const uint32_t d = sum_of(c.best_lane_ks(lanes_at(16u, 0.6))) / 16u;
    check(a >= b && b >= d, "guesses per lane shrink as lanes grow at the same acceptance");
    const auto mixed = c.best_lane_ks({0.9, 0.9, 0.9, 0.9, 0.1, 0.1, 0.1, 0.1});
    check(mixed[0] == 6u && mixed[3] == 6u && mixed[4] == 0u, "lanes keeping guesses get them, the others none");
    check(max_of(c.best_lane_ks(lanes_at(5u, 0.1))) == 7u, "a lane count with no step times keeps today's depth");
    check(c.best_lane_ks({}).empty(), "no lanes, no guesses");
    check(sum_of(c.best_lane_ks(lanes_at(8u, 0.95), 10u)) <= 10u, "the step's verify row budget holds");
}

void test_probes() {
    auto low = seeded(7u);
    uint32_t probes = 0u;
    for (int i = 1; i <= 32; ++i) probes += sum_of(low.next_lane_ks(lanes_at(8u, 0.12))) > 0u ? 1u : 0u;
    check(probes == 2u, "a group at no guesses tries one guess each every 16 steps");
    auto high = seeded(7u);
    uint32_t zeros = 0u;
    for (int i = 1; i <= 16; ++i) zeros += sum_of(high.next_lane_ks(lanes_at(1u, 0.9))) == 0u ? 1u : 0u;
    check(zeros == 1u, "a guessing group measures a no-guess step every 16 steps");
}

void test_learning() {
    sp::GoodputController c({7u, 64u, 0.2, 16u});
    for (int i = 0; i < 10; ++i) {
        c.observe_rows(8u, 0u, 53.0);
        c.observe_rows(8u, 24u, 103.4);
    }
    check(sum_of(c.best_lane_ks(lanes_at(8u, 0.12))) == 0u, "learned times turn guesses off at low acceptance");
    check(sum_of(c.best_lane_ks(lanes_at(8u, 0.85))) > 0u, "learned times keep guesses at high acceptance");
}

// The step curve knob (BANZ_SPEC_STEP_CURVE, or the autotune cache's step(rows) curve): "lanes:base:per_row,...".
void test_step_curve_knob() {
    const auto pts = sp::parse_step_curve("1:38:1.1,8:53:2.1");
    check(pts.size() == 2u && pts[1].lanes == 8u && pts[1].base_ms == 53.0, "a curve string parses");
    check(sp::parse_step_curve("8:53").empty(), "a point without its row cost seeds nothing");
    check(sp::parse_step_curve("x:1:2").empty(), "text in a point seeds nothing");
    check(sp::parse_step_curve("0:5:1").empty(), "a point for 0 lanes seeds nothing");
    check(sp::parse_step_curve(nullptr).empty() && sp::parse_step_curve("").empty(), "no knob seeds nothing");
    sp::GoodputController c({7u, 64u, 0.2, 16u});
    c.seed_curve(pts);
    check(std::fabs(c.line(4u).predict(0.0) - (38.0 + 15.0 * 3.0 / 7.0)) < 1e-9, "lane counts between points interpolate");
    check(std::fabs(c.line(4u).slope() - (1.1 + 3.0 / 7.0)) < 1e-9, "the row cost interpolates too");
    check(std::fabs(c.line(16u).predict(0.0) - (53.0 + 15.0 * 8.0 / 7.0)) < 1e-9, "past the last point the line extends");
    check(sum_of(c.best_lane_ks(lanes_at(8u, 0.12))) == 0u, "a seeded curve decides before any step is measured");
}

void test_deepseek_mtp() {
    auto c = seeded(3u);
    check(c.best_lane_ks(lanes_at(1u, 0.8))[0] == 3u, "a lone DeepSeek lane uses all 3 MTP guesses");
    check(sum_of(c.best_lane_ks(lanes_at(8u, 0.1))) == 0u, "8 DeepSeek lanes at low acceptance verify none");
    for (double acc : {0.3, 0.6, 0.95}) {
        check(max_of(c.best_lane_ks(lanes_at(16u, acc))) <= 3u, "DeepSeek never verifies more than 3 MTP guesses");
    }
}

} // namespace

int main() {
    test_expected_tokens();
    test_likeliest_lane();
    test_acceptance();
    test_step_line();
    test_glm_choices();
    test_probes();
    test_learning();
    test_step_curve_knob();
    test_deepseek_mtp();
    if (g_failed != 0) {
        std::fprintf(stderr, "test_banz_spec_goodput: %d FAILED\n", g_failed);
        return 1;
    }
    std::printf("test_banz_spec_goodput: PASS\n");
    return 0;
}
