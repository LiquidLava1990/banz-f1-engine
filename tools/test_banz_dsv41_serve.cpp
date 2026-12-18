// SPDX-License-Identifier: Apache-2.0
// test_banz_dsv41_serve: the 1214 runner's request loop (tools/banz_dsv41_serve.hpp, e2 HANDOFF C3e9a) on a fake
// stepper, no card: the frames of a greedy request, EOS, the position bound, a refused prompt, a cancel, a failed
// step, the thinking flag, seeded sampling, pings, a bad line, shutdown, and the 1214 server's effort names.

#include "banz_dsv41_serve.hpp"

#include <cstdio>
#include <functional>
#include <string>
#include <vector>

namespace {

namespace sv = banz::dsv41::serve;
namespace p3 = banz_glm53_p3;

constexpr size_t kVocab = 200000u;

int g_checks = 0;
int g_fails  = 0;

void check(bool ok, const std::string& what) {
    ++g_checks;
    if (!ok) {
        ++g_fails;
        std::printf("FAIL %s\n", what.c_str());
    }
}

bool has(const std::string& frame, const std::string& part) { return frame.find(part) != std::string::npos; }

// Each step's logits peak at next(token); positions and resets are recorded; a step at `fail_at` fails.
class Fake final : public sv::Stepper {
public:
    std::function<int32_t(int32_t)> next = [](int32_t t) { return t + 1; };
    std::vector<int32_t>            positions;
    int                             resets  = 0;
    int32_t                         fail_at = -1;

    bool reset(std::string&) override {
        ++resets;
        positions.clear();
        return true;
    }
    uint64_t free_hbm_bytes() const override { return 64ull << 30; }
    bool step(int32_t p, int32_t token, bool want, std::vector<float>& logits, std::string& err) override {
        positions.push_back(p);
        if (p == fail_at) return (err = "fake failure", false);
        if (want) {
            logits.assign(kVocab, 0.0f);
            logits[size_t(next(token)) % kVocab] = 10.0f;
        }
        return true;
    }
};

struct Rig {
    std::vector<std::string> frames;
    sv::Wire                 wire{[this](const std::string& l) { frames.push_back(l); }};
    sv::Inbox                inbox{wire};
    Fake                     fake;
    sv::Loop                 loop{fake, wire, inbox, kVocab};
};

std::string generate(uint64_t id, const std::vector<int32_t>& prompt, uint32_t max_tokens, const std::string& extra = "") {
    std::string ids;
    for (const int32_t t : prompt) ids += (ids.empty() ? "" : ",") + std::to_string(t);
    return "{\"cmd\":\"generate\",\"id\":" + std::to_string(id) + ",\"prompt_ids\":[" + ids +
           "],\"max_tokens\":" + std::to_string(max_tokens) + ",\"temperature\":0.0,\"top_k\":0,\"top_p\":1.0" +
           ",\"min_p\":0.0,\"stop\":[],\"cached_prefix_tokens\":0,\"prefix_block_hashes\":[],\"levers\":{}" + extra + "}";
}

std::vector<int32_t> run_of(int32_t first, size_t n) {
    std::vector<int32_t> v(n);
    for (size_t i = 0; i < n; ++i) v[i] = first + int32_t(i);
    return v;
}

void test_greedy_length() {
    Rig rig;
    rig.inbox.line(generate(7, {5, 6, 7}, 3, ",\"reasoning_effort\":\"low\""));
    p3::StdioGenerateReq req;
    const bool           queued = rig.frames.empty() && rig.inbox.next(req); // a refused line queues nothing
    check(queued, "greedy: the 1214 server's effort name low parses (the runner ignores it)");
    if (!queued) return;
    check(rig.loop.serve(req), "greedy: serve ok");
    check(rig.fake.resets == 1, "greedy: one reset");
    check(rig.fake.positions == std::vector<int32_t>({0, 1, 2, 3, 4}), "greedy: positions 0 to 4");
    check(rig.frames.size() == 6u, "greedy: 3 progress, 2 token, 1 terminal frames");
    if (rig.frames.size() != 6u) return;
    check(has(rig.frames[0], "\"event\":\"progress\"") && has(rig.frames[0], "\"id\":7"), "greedy: progress frame");
    check(has(rig.frames[3], "\"tok\":8") && has(rig.frames[3], "\"done\":false"), "greedy: first token 8");
    check(has(rig.frames[4], "\"tok\":9"), "greedy: second token 9");
    check(has(rig.frames[5], "\"tok\":10") && has(rig.frames[5], "\"finish_reason\":\"length\"") &&
              has(rig.frames[5], "\"output_tokens\":3") && has(rig.frames[5], "\"prompt_tokens\":3"),
          "greedy: terminal carries token 10, length, 3 out, 3 in");
    check(has(rig.frames[5], "\"free_hbm_bytes\":68719476736") && has(rig.frames[5], "\"free_hbm_gib\":64.000"),
          "greedy: terminal stats report the ranks' free HBM (the server's admission reads it)");
}

void test_eos_and_cancel() {
    Rig rig;
    rig.fake.next = [](int32_t t) { return t == 20 ? sv::kEosId : t + 1; };
    rig.inbox.line(generate(3, {18}, 10));
    p3::StdioGenerateReq req;
    check(rig.inbox.next(req) && rig.loop.serve(req), "eos: serve ok");
    check(rig.frames.size() == 4u && has(rig.frames.back(), "\"finish_reason\":\"stop\"") &&
              !has(rig.frames.back(), "\"tok\"") && has(rig.frames.back(), "\"output_tokens\":3"),
          "eos: tokens 19 and 20 then a stop terminal without the EOS id");
    rig.frames.clear();
    rig.inbox.line("{\"cmd\":\"cancel\",\"id\":5}");
    rig.inbox.line(generate(5, {1, 2}, 4));
    check(rig.inbox.next(req) && rig.loop.serve(req), "cancel: serve ok");
    check(rig.frames.size() == 1u && has(rig.frames[0], "\"finish_reason\":\"cancelled\"") && rig.fake.positions.empty(),
          "cancel: a cancelled terminal before any step");
}

void test_bounds_and_failure() {
    Rig                  rig;
    p3::StdioGenerateReq req;
    rig.inbox.line(generate(1, run_of(2, 512), 4));
    check(rig.inbox.next(req) && rig.loop.serve(req), "long prompt: serve ok");
    check(rig.frames.size() == 1u && has(rig.frames[0], "below 512 tokens") && rig.fake.resets == 0,
          "long prompt: refused before any step");
    rig.frames.clear();
    rig.inbox.line(generate(2, run_of(2, 510), 100));
    check(rig.inbox.next(req) && rig.loop.serve(req), "bound: serve ok");
    check(!rig.frames.empty() && has(rig.frames.back(), "\"finish_reason\":\"length\"") &&
              has(rig.frames.back(), "\"output_tokens\":3") && rig.fake.positions.back() == 511,
          "bound: 3 tokens, the last step at position 511");
    rig.frames.clear();
    rig.fake.fail_at = 1;
    rig.inbox.line(generate(4, {9, 9, 9}, 2));
    check(rig.inbox.next(req) && !rig.loop.serve(req), "failure: serve reports the failed step");
    check(!rig.frames.empty() && has(rig.frames.back(), "fake failure") && has(rig.frames.back(), "\"id\":4"),
          "failure: an error frame for the request");
}

void test_thinking_and_sampling() {
    Rig rig;
    rig.fake.next = [](int32_t t) { return t == sv::kThinkClose ? 42 : t + 1; };
    p3::StdioGenerateReq req;
    rig.inbox.line(generate(6, {3, sv::kThinkOpen}, 3));
    check(rig.inbox.next(req) && rig.loop.serve(req), "thinking: serve ok");
    check(rig.frames.size() == 5u, "thinking: 2 progress, 2 token, 1 terminal frames");
    if (rig.frames.size() == 5u) {
        check(has(rig.frames[2], "\"tok\":128822") && has(rig.frames[2], "\"is_thinking\":true"), "thinking: the close tag is thinking");
        check(has(rig.frames[3], "\"tok\":42") && has(rig.frames[3], "\"is_thinking\":false"), "thinking: the answer is not");
    }
    std::vector<float> logits(kVocab, 0.0f);
    logits[77] = 30.0f;
    p3::SamplingParams sp;
    sp.temperature = 0.7f;
    sp.seed        = 3u;
    const sv::Pick a = sv::sample(logits, sp, 0u), b = sv::sample(logits, sp, 0u);
    check(a.token == 77 && b.token == 77 && a.prob > 0.99, "sampling: a peaked draw takes the peak, seeded");
    check(sv::greedy(logits).token == 77 && sv::sample({}, sp, 0u).token == -1, "sampling: greedy peak, empty refused");
}

void test_inbox() {
    Rig rig;
    rig.inbox.line("{\"cmd\":\"ping\",\"seq\":9}");
    check(rig.frames.size() == 1u && rig.frames[0] == p3::format_pong_jsonl(9u), "inbox: ping answered at once");
    rig.inbox.line("{not json");
    check(rig.frames.size() == 2u && has(rig.frames[1], "error"), "inbox: a bad line gets an error frame");
    rig.inbox.line("   ");
    check(rig.frames.size() == 2u, "inbox: a blank line is skipped");
    check(sv::without_effort("{\"reasoning_effort\": \"off\",\"levers\":{\"reasoning_effort\":\"low\"},\"x\":1}") ==
              "{\"reasoning_effort\": null,\"levers\":{\"reasoning_effort\":null},\"x\":1}",
          "effort: every effort name to null");
    check(sv::without_effort("{\"reasoning_effort\":null}") == "{\"reasoning_effort\":null}", "effort: null stays");
    rig.inbox.line("{\"cmd\":\"shutdown\"}");
    p3::StdioGenerateReq req;
    check(!rig.inbox.next(req), "inbox: shutdown closes it");
    check(sv::format_ready(4u) ==
              "{\"event\":\"ready\",\"model\":\"deepseek_v4.1_flash_1214\",\"tp\":4,\"protocol_version\":1,\"max_slots\":1}",
          "ready line: protocol v1, one slot");
}

} // namespace

int main() {
    test_greedy_length();
    test_eos_and_cancel();
    test_bounds_and_failure();
    test_thinking_and_sampling();
    test_inbox();
    std::printf("test_banz_dsv41_serve: %d checks, %d failures\n", g_checks, g_fails);
    return g_fails == 0 ? 0 : 1;
}
