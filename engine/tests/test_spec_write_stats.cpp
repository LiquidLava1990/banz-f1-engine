// Host test for banz::spec::WriteStepStats: per path step, lane, row, guess, token and time totals, at Qwen sizes
// (one DFlash2 chat verifying 7 guesses beside 4 plain lanes) and DeepSeek V4.1 Flash TP8 sizes (16 lanes verifying
// 3 MTP guesses each, 64 rows). No card needed.
#include "banz/spec_write_stats.hpp"

#include <cstdio>
#include <cstring>

namespace {

using banz::spec::WritePath;
using banz::spec::WriteStepStats;

int g_failures = 0;

void check(bool ok, const char* what) {
    if (!ok) {
        ++g_failures;
        std::printf("[FAIL] %s\n", what);
    }
}

void test_qwen_mix() {
    WriteStepStats st;
    st.note_step(WritePath::kPlain, 4u, 41.5);
    for (int i = 0; i < 3; ++i) st.note_lane(WritePath::kPlain, 0u, 1u);
    st.note_one_lane_step(WritePath::kSpecOne, 8u, 7u, 3u, 30.0);
    st.note_step(WritePath::kFused, 2u, 880.0);
    st.note_lane(WritePath::kFused, 0u, 1u);
    st.note_lane(WritePath::kFused, 0u, 1u);
    const auto& plain = st.path(WritePath::kPlain);
    check(plain.steps == 1u && plain.lanes == 3u && plain.rows == 4u && plain.written == 3u,
          "plain step keeps padded rows apart from the lanes that wrote");
    const auto& one = st.path(WritePath::kSpecOne);
    check(one.rows == 8u && one.guesses == 7u && one.written == 3u, "one chat verify counts its rows and tokens");
    check(st.path(WritePath::kFused).written == 2u, "fused read step counts its writing lanes");
    char line[256] = {0};
    check(st.format(line, sizeof(line)) > 0, "format writes the counters");
    check(std::strcmp(line, "plain=1/3/4/0/3/42 spec1=1/1/8/7/3/30 specB=0/0/0/0/0/0 fused=1/2/2/0/2/880") == 0,
          "format lists steps/lanes/rows/guesses/written/ms per path");
}

void test_deepseek_tp8_batch() {
    WriteStepStats st;
    const uint32_t lanes = 16u;
    const uint32_t mtp_guesses = 3u;
    st.note_step(WritePath::kSpecBatch, lanes * (mtp_guesses + 1u), 61.0);
    for (uint32_t i = 0u; i < lanes; ++i) st.note_lane(WritePath::kSpecBatch, mtp_guesses, 1u + (i % 4u));
    const auto& b = st.path(WritePath::kSpecBatch);
    check(b.steps == 1u && b.lanes == 16u && b.rows == 64u && b.guesses == 48u, "TP8 batch rows and guesses");
    check(b.written == 40u, "TP8 batch tokens written: 16 lanes keeping 0 to 3 guesses");
}

void test_guards() {
    WriteStepStats st;
    st.note_step(static_cast<WritePath>(9), 5u, -3.0);
    check(st.path(WritePath::kPlain).steps == 1u && st.path(WritePath::kPlain).ms == 0.0,
          "unknown path lands on plain and negative time counts as 0");
    char tiny[8] = {0};
    check(st.format(tiny, sizeof(tiny)) >= int(sizeof(tiny)) - 1, "short buffer reports the full length");
    check(std::strlen(tiny) == sizeof(tiny) - 1u, "short buffer stays terminated");
}

}  // namespace

int main() {
    test_qwen_mix();
    test_deepseek_tp8_batch();
    test_guards();
    if (g_failures != 0) {
        std::printf("[FAIL] spec write stats: %d checks failed\n", g_failures);
        return 1;
    }
    std::printf("[PASS] spec write stats\n");
    return 0;
}
