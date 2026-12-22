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
    const std::string ready_off = sv::format_ready(4u, 8u, true, false);
    check(has(ready_off, "\"prefix_checkpoints\":false"), "ready line: v2 prefix_checkpoints off by default");
    const std::string ready_on = sv::format_ready(4u, 8u, true, true);
    check(has(ready_on, "\"prefix_checkpoints\":true") && has(ready_on, "\"continuous_batching\":true"),
          "ready line: v2 advertises prefix_checkpoints:true when enabled");
    const std::string ready_1slot = sv::format_ready(4u, 1u, true, true);
    check(has(ready_1slot, "\"prefix_checkpoints\":false"),
          "ready line: single-slot v2 keeps prefix_checkpoints:false");
    const std::string ready_env = sv::format_ready(4u, 8u, true);
    check(has(ready_env, sv::radix_checkpoints_env_enabled() ? "\"prefix_checkpoints\":true"
                                                             : "\"prefix_checkpoints\":false"),
          "ready line: default follows BANZ_DSV41_RADIX_CHECKPOINTS env");
}

// Multi-slot fake BatchStepper supporting bit-exact in-HBM resume_slot for radix checkpoint tests.
class FakeCheckpointBatchStepper final : public sv::BatchStepper {
public:
    uint32_t                             trunc_room = 64u;
    std::vector<uint32_t>                reset_slots;
    std::vector<std::pair<uint32_t, uint64_t>> resume_calls;
    std::vector<std::pair<uint32_t, int32_t>>  stepped_slot_pos;

    uint32_t max_prefix_truncate_room() const override { return trunc_room; }

    bool reset_slot(uint32_t slot_id, std::string&) override {
        reset_slots.push_back(slot_id);
        return true;
    }

    bool resume_slot(uint32_t slot_id, std::span<const int32_t>, uint64_t committed,
                     bool, std::string&) override {
        resume_calls.push_back({slot_id, committed});
        return true;
    }

    bool step_batch(const std::vector<sv::BatchRow>& rows,
                    uint32_t,
                    bool,
                    std::vector<std::vector<float>>& logits_out,
                    std::string&) override {
        logits_out.assign(rows.size(), {});
        for (size_t i = 0u; i < rows.size(); ++i) {
            const sv::BatchRow& r = rows[i];
            stepped_slot_pos.push_back({r.slot_id, r.position});
            if (r.want_logits) {
                logits_out[i].assign(kVocab, 0.0f);
                const size_t next_tok = static_cast<size_t>((r.token + 1) % int32_t(kVocab));
                logits_out[i][next_tok] = 10.0f;
            }
        }
        return true;
    }

    uint64_t free_hbm_bytes() const override { return 48ull << 30; }
};

std::string enqueue_v2(uint64_t id,
                       const std::vector<int32_t>& prompt,
                       uint32_t max_tokens,
                       const std::string& extra = "") {
    std::string ids;
    for (const int32_t t : prompt) ids += (ids.empty() ? "" : ",") + std::to_string(t);
    return "{\"cmd\":\"enqueue\",\"req_id\":" + std::to_string(id) + ",\"prompt_ids\":[" + ids +
           "],\"max_tokens\":" + std::to_string(max_tokens) + ",\"temperature\":0.0,\"top_k\":0,\"top_p\":1.0" +
           ",\"min_p\":0.0,\"stop\":[],\"cached_prefix_tokens\":0,\"prefix_block_hashes\":[],\"levers\":{}" + extra +
           "}";
}

void drain_loop(sv::BatchLoop& loop, int max_ticks = 64) {
    for (int i = 0; i < max_ticks; ++i) {
        check(loop.tick(), "radix: tick ok");
        if (loop.scheduler().empty() && loop.pending_count() == 0u) break;
    }
}

bool any_frame_has(const std::vector<std::string>& frames, const std::string& a, const std::string& b = "") {
    for (const std::string& f : frames) {
        if (has(f, a) && (b.empty() || has(f, b))) return true;
    }
    return false;
}

void test_radix_checkpoints_pin_reuse_evict_lru() {
    std::vector<std::string> frames;
    sv::Wire                 wire([&](const std::string& l) { frames.push_back(l); });

    // 1) Opt-in guard: when disabled (default), evict_slot returns a non-fatal error.
    {
        sv::Inbox inbox_off(wire, true, false);
        inbox_off.line("{\"cmd\":\"evict_slot\",\"checkpoint_id\":1,\"cmd_seq\":5}");
        check(frames.size() == 1u && has(frames[0], "\"event\":\"error\"") &&
                  has(frames[0], "\"cmd_seq\":5") && has(frames[0], "prefix checkpoints not enabled") &&
                  !has(frames[0], "\"fatal\":true"),
              "radix off: evict_slot refused with non-fatal cmd_seq error");
        frames.clear();
    }

    // 2) Enabled 2-slot BatchLoop: pin checkpoints on slots 0 and 1 without clobbering.
    sv::Inbox                   inbox(wire, true, true);
    FakeCheckpointBatchStepper  stepper;
    banz::dsv41::sched::SchedConfig cfg{};
    cfg.max_slots     = 2u;
    cfg.max_positions = 256u;
    sv::BatchLoop loop(stepper, wire, inbox, kVocab, cfg);
    check(loop.radix_checkpoints_enabled(), "radix on: BatchLoop inherits checkpoints_enabled");

    const std::vector<int32_t> prompt_a = {10, 11, 12, 13, 14, 15, 16, 17};
    const std::vector<int32_t> prompt_b = {50, 51, 52, 53, 54, 55, 56, 57};

    // Req 1 -> pins checkpoint 1 on slot 0.
    inbox.line(enqueue_v2(1u, prompt_a, 2u));
    drain_loop(loop);
    check(loop.slot_checkpoint_id(0u) == 1ULL && loop.slot_checkpoint_id(1u) == 0ULL,
          "radix pin: req 1 pins checkpoint 1 on slot 0");
    check(any_frame_has(frames, "\"event\":\"done\"", "\"checkpoint_id\":1") &&
              any_frame_has(frames, "\"event\":\"done\"", "\"checkpoint_tokens\":8") &&
              any_frame_has(frames, "\"event\":\"done\"", "\"slot_id\":0"),
          "radix pin: done frame reports checkpoint_id=1, checkpoint_tokens=8, slot_id=0");

    // Req 2 (unrelated) -> chooses unpinned slot 1 so slot 0 stays pinned, zero evictions!
    frames.clear();
    inbox.line(enqueue_v2(2u, prompt_b, 2u));
    drain_loop(loop);
    check(loop.slot_checkpoint_id(0u) == 1ULL && loop.slot_checkpoint_id(1u) == 2ULL,
          "radix pin: req 2 preserves slot 0 pin and pins checkpoint 2 on slot 1");
    check(!any_frame_has(frames, "\"event\":\"checkpoint_evicted\""),
          "radix pin: cold req 2 emits no checkpoint_evicted when an unpinned slot is free");
    check(any_frame_has(frames, "\"event\":\"done\"", "\"checkpoint_id\":2") &&
              any_frame_has(frames, "\"event\":\"done\"", "\"slot_id\":1"),
          "radix pin: req 2 done reports checkpoint_id=2 on slot 1");

    // 3) Reuse hit via `checkpoint_id`: extend prompt_b by 4 tokens -> resumes slot 1 at pos 8!
    frames.clear();
    stepper.reset_slots.clear();
    stepper.resume_calls.clear();
    stepper.stepped_slot_pos.clear();
    std::vector<int32_t> prompt_b_ext = prompt_b;
    prompt_b_ext.insert(prompt_b_ext.end(), {58, 59, 60, 61});
    inbox.line(enqueue_v2(3u, prompt_b_ext, 2u, ",\"checkpoint_id\":2,\"checkpoint_tokens\":8,\"slot_affinity\":1"));
    drain_loop(loop);
    check(stepper.reset_slots.empty(), "radix reuse: no reset_slot on checkpoint hit");
    check(stepper.resume_calls.size() == 1u && stepper.resume_calls[0].first == 1u &&
              stepper.resume_calls[0].second == 8u,
          "radix reuse: resume_slot called on slot 1 at committed=8");
    check(!stepper.stepped_slot_pos.empty() && stepper.stepped_slot_pos.front().first == 1u &&
              stepper.stepped_slot_pos.front().second == 8,
          "radix reuse: prefill starts at position 8 (0..7 skipped)");
    check(any_frame_has(frames, "\"event\":\"checkpoint_evicted\"", "\"checkpoint_ids\":[2]"),
          "radix reuse: emits checkpoint_evicted for consumed parent checkpoint 2");
    check(any_frame_has(frames, "\"event\":\"done\"", "\"cached_tokens\":8") &&
              any_frame_has(frames, "\"event\":\"done\"", "\"prefix_prefill_skipped\":true") &&
              any_frame_has(frames, "\"event\":\"done\"", "\"checkpoint_id\":3") &&
              any_frame_has(frames, "\"event\":\"done\"", "\"checkpoint_tokens\":12"),
          "radix reuse: done reports cached_tokens=8, prefix_prefill_skipped=true, new checkpoint_id=3");
    check(loop.slot_checkpoint_id(1u) == 3ULL && loop.slot_checkpoint_id(0u) == 1ULL,
          "radix reuse: slot 1 updated to checkpoint 3 while slot 0 keeps checkpoint 1");

    // 4) Exact-prompt reuse hit via `parent_checkpoint_id` + explicit `checkpoint_id` pin (99)!
    frames.clear();
    stepper.reset_slots.clear();
    stepper.resume_calls.clear();
    stepper.stepped_slot_pos.clear();
    inbox.line(enqueue_v2(4u, prompt_a, 1u, ",\"parent_checkpoint_id\":1,\"checkpoint_id\":99"));
    drain_loop(loop);
    check(stepper.reset_slots.empty() && stepper.stepped_slot_pos.empty(),
          "radix exact hit: zero prefill/decode rows stepped for 1-token exact prompt hit");
    check(any_frame_has(frames, "\"event\":\"checkpoint_evicted\"", "\"checkpoint_ids\":[1]"),
          "radix exact hit: emits checkpoint_evicted for consumed parent checkpoint 1");
    check(any_frame_has(frames, "\"event\":\"done\"", "\"cached_tokens\":8") &&
              any_frame_has(frames, "\"event\":\"done\"", "\"prefix_prefill_skipped\":true") &&
              any_frame_has(frames, "\"event\":\"done\"", "\"checkpoint_id\":99"),
          "radix exact hit: done reports cached_tokens=8 and explicit checkpoint_id=99");
    check(loop.slot_checkpoint_id(0u) == 99ULL, "radix exact hit: slot 0 pinned as checkpoint 99");

    // 5) `checkpoint_evicted` LRU emission when all slots are pinned:
    // Slot 1 holds checkpoint 3 (older LRU seq=3), slot 0 holds checkpoint 99 (newer LRU seq=4).
    // Submitting unrelated prompt_c must evict slot 1 (checkpoint 3) with reason "lru"!
    frames.clear();
    const std::vector<int32_t> prompt_c = {90, 91, 92, 93, 94, 95, 96, 97};
    inbox.line(enqueue_v2(5u, prompt_c, 2u));
    drain_loop(loop);
    check(any_frame_has(frames, "\"event\":\"checkpoint_evicted\"", "\"checkpoint_ids\":[3]") &&
              any_frame_has(frames, "\"event\":\"checkpoint_evicted\"", "\"reason\":\"lru\""),
          "radix lru: emits checkpoint_evicted([3], lru) when reclaiming oldest pinned slot");
    check(loop.slot_checkpoint_id(0u) == 99ULL && loop.slot_checkpoint_id(1u) == 100ULL,
          "radix lru: slot 0 keeps 99, slot 1 now holds checkpoint 100");

    // 6) `evict_idle_slot` (offload_to_ddr=true) + `evict_slot` commands (live, tombstoned, invalid, unknown).
    // Without a host RAM tier nothing is offloaded, and the runner says so instead of answering slot_offloaded.
    frames.clear();
    inbox.line("{\"cmd\":\"evict_idle_slot\",\"checkpoint_id\":100,\"slot_affinity\":1,\"offload_to_ddr\":true,\"cmd_seq\":20}");
    inbox.line("{\"cmd\":\"evict_slot\",\"checkpoint_id\":99,\"cmd_seq\":21}");
    inbox.line("{\"cmd\":\"evict_slot\",\"checkpoint_id\":3,\"cmd_seq\":22}"); // tombstoned by LRU!
    inbox.line("{\"cmd\":\"evict_slot\",\"checkpoint_id\":0,\"cmd_seq\":23}"); // invalid wildcard 0
    inbox.line("{\"cmd\":\"evict_slot\",\"checkpoint_id\":77777,\"cmd_seq\":24}"); // unknown
    check(loop.tick(), "radix evict: tick processes queued evict commands");
    check(any_frame_has(frames, "\"event\":\"error\"", "\"cmd_seq\":20") &&
              !any_frame_has(frames, "\"event\":\"slot_offloaded\"", "\"checkpoint_id\":100"),
          "radix evict_idle_slot: refused with cmd_seq=20 while host RAM holds nothing of the chat");
    check(any_frame_has(frames, "\"event\":\"slot_evicted\"", "\"checkpoint_id\":99") &&
              any_frame_has(frames, "\"event\":\"slot_evicted\"", "\"cmd_seq\":21"),
          "radix evict_slot: live checkpoint 99 acked with slot_evicted and cmd_seq=21");
    check(loop.slot_checkpoint_id(0u) == 0ULL && loop.slot_checkpoint_id(1u) == 100ULL,
          "radix evict_slot: slot 0 cleared while slot 1 keeps id 100 and its KV");
    check(any_frame_has(frames, "\"event\":\"slot_evicted\"", "\"checkpoint_id\":3") &&
              any_frame_has(frames, "\"event\":\"slot_evicted\"", "\"cmd_seq\":22"),
          "radix evict_slot: already LRU-evicted tombstone 3 acked idempotently");
    check(any_frame_has(frames, "\"event\":\"error\"", "\"cmd_seq\":23") &&
              any_frame_has(frames, "\"event\":\"error\"", "\"cmd_seq\":24"),
          "radix evict_slot: checkpoint_id=0 and unknown id emit non-fatal cmd_seq errors");

    // 7) After evict_slot(99), requesting checkpoint_id=99 misses and performs full prefill (reset_slot).
    frames.clear();
    stepper.reset_slots.clear();
    stepper.resume_calls.clear();
    inbox.line(enqueue_v2(6u, prompt_a, 2u, ",\"checkpoint_id\":99"));
    drain_loop(loop);
    check(stepper.reset_slots.size() == 1u && stepper.reset_slots[0] == 0u && stepper.resume_calls.empty(),
          "radix post-evict: evicted checkpoint 99 misses and resets slot 0");
    check(any_frame_has(frames, "\"event\":\"done\"", "\"prefix_prefill_skipped\":false"),
          "radix post-evict: done reports prefix_prefill_skipped=false after eviction");
}

// A stepper with a host RAM tier whose copies are done by the next order.
class FakeHostStepper final : public sv::BatchStepper {
public:
    banz::dsv41::kvhost::Store        store;
    std::vector<uint64_t>             resumed_at;
    std::vector<std::vector<int32_t>> tails;

    FakeHostStepper() { store.init(2u, 64u, 5u, 2176u, 4u); }
    banz::dsv41::kvhost::Store* kv_host() override { return &store; }
    uint32_t kv_page(uint32_t slot_id, uint32_t p) const override { return slot_id * 64u + p; }
    bool     kv_host_pump(std::string&) override { return finish_copies(); }
    uint32_t max_prefix_truncate_room() const override { return 1024u; }
    uint64_t free_hbm_bytes() const override { return 48ull << 30; }
    bool     reset_slot(uint32_t, std::string&) override { return true; }
    bool     resume_slot(uint32_t, std::span<const int32_t> tail, uint64_t committed, bool, std::string&) override {
        resumed_at.push_back(committed);
        tails.emplace_back(tail.begin(), tail.end());
        return true;
    }
    bool step_batch(const std::vector<sv::BatchRow>& rows, uint32_t, bool, std::vector<std::vector<float>>& logits_out,
                    std::string&) override {
        logits_out.assign(rows.size(), {});
        for (size_t i = 0u; i < rows.size(); ++i) {
            if (!rows[i].want_logits) continue;
            logits_out[i].assign(kVocab, 0.0f);
            logits_out[i][size_t(rows[i].token + 1) % kVocab] = 10.0f;
        }
        return finish_copies();
    }

private:
    bool finish_copies() {
        store.retire({store.queues()[0].end(), store.queues()[1].end()});
        return true;
    }
};

// Three chats on two slots: the first is evicted, and its next turn comes back from host RAM instead of a full prefill.
void test_host_tier_brings_a_chat_back() {
    std::vector<std::string>        frames;
    sv::Wire                        wire([&](const std::string& l) { frames.push_back(l); });
    sv::Inbox                       inbox(wire, true, false);
    FakeHostStepper                 stepper;
    banz::dsv41::sched::SchedConfig cfg{};
    cfg.max_slots     = 2u;
    cfg.max_positions = 1024u;
    sv::BatchLoop loop(stepper, wire, inbox, kVocab, cfg);
    const auto    prompt = [](int32_t seed) {
        std::vector<int32_t> ids(300u);
        for (size_t i = 0u; i < ids.size(); ++i) ids[i] = (int32_t(i) * 7 + seed) % 50 + 10;
        return ids;
    };
    for (int32_t chat = 0; chat < 3; ++chat) {
        inbox.line(enqueue_v2(uint64_t(chat) + 1u, prompt(chat), 2u));
        drain_loop(loop);
    }
    check(stepper.resumed_at.empty() && stepper.store.stats().saved_pages == 6u, "host tier: two full pages a chat are saved");
    frames.clear();
    std::vector<int32_t> next = prompt(0);
    next.insert(next.end(), {70, 71, 72, 73});
    inbox.line(enqueue_v2(9u, next, 2u));
    drain_loop(loop);
    check(stepper.store.stats().restores == 1u && stepper.resumed_at == std::vector<uint64_t>{256u},
          "host tier: the evicted chat resumes at its last full page");
    check(!stepper.tails.empty() && std::equal(stepper.tails[0].begin(), stepper.tails[0].end(), next.begin() + 249),
          "host tier: the n-gram look back is the prompt's own tokens");
    check(any_frame_has(frames, "\"event\":\"done\"", "\"cached_tokens\":256"), "host tier: done reports 256 cached tokens");
}

// Fake BatchStepper spying on BatchRow tree metadata, compact_tree_kv calls, and rollback calls.
class FakeSpecBatchStepper final : public sv::BatchStepper {
public:
    std::function<int32_t(const sv::BatchRow&)> target_next = [](const sv::BatchRow& r) { return r.token + 1; };
    std::vector<sv::BatchRow>                   last_rows;
    uint32_t                                    last_bucket = 0u;
    struct CompactRecord {
        uint32_t                               slot_id  = 0u;
        int32_t                                root_pos = 0;
        std::vector<sv::mtp::KvCompactMove>    moves;
    };
    struct RollbackRecord {
        uint32_t             slot_id   = 0u;
        uint64_t             committed = 0u;
        std::vector<int32_t> tail;
    };
    std::vector<CompactRecord>  compacts;
    std::vector<RollbackRecord> rollbacks;

    uint32_t max_verify_depth() const override { return 15u; }
    uint64_t free_hbm_bytes() const override { return 48ull << 30; }

    bool reset_slot(uint32_t, std::string&) override { return true; }

    bool rollback_slot(uint32_t slot_id, std::span<const int32_t> tail, uint64_t committed, std::string&) override {
        rollbacks.push_back(RollbackRecord{slot_id, committed, std::vector<int32_t>(tail.begin(), tail.end())});
        return true;
    }

    bool compact_tree_kv(uint32_t slot_id, int32_t root_pos,
                         std::span<const sv::mtp::KvCompactMove> moves, std::string&) override {
        compacts.push_back(
            CompactRecord{slot_id, root_pos, std::vector<sv::mtp::KvCompactMove>(moves.begin(), moves.end())});
        return true;
    }

    bool step_batch(const std::vector<sv::BatchRow>& rows, uint32_t padded_bucket, bool,
                    std::vector<std::vector<float>>& logits_out, std::string&) override {
        last_rows   = rows;
        last_bucket = padded_bucket;
        logits_out.assign(rows.size(), {});
        for (size_t i = 0u; i < rows.size(); ++i) {
            if (!rows[i].want_logits) continue;
            logits_out[i].assign(256u, -5.0f);
            const int32_t tok = target_next(rows[i]);
            if (tok >= 0 && size_t(tok) < logits_out[i].size()) logits_out[i][size_t(tok)] = 10.0f;
        }
        return true;
    }

    bool step_batch_reduced(const std::vector<sv::BatchRow>& rows, uint32_t padded_bucket, bool,
                            std::vector<std::vector<float>>& logits_out, std::vector<int32_t>& greedy_out,
                            std::vector<sv::TopkRow>& topk_out, std::string&) override {
        last_rows   = rows;
        last_bucket = padded_bucket;
        logits_out.assign(rows.size(), {});
        greedy_out.assign(rows.size(), -1);
        topk_out.assign(rows.size(), sv::TopkRow{});
        for (size_t i = 0u; i < rows.size(); ++i) {
            const int32_t tok = target_next(rows[i]);
            if (rows[i].want_greedy) greedy_out[i] = tok;
            if (rows[i].want_logits) {
                logits_out[i].assign(256u, -5.0f);
                if (tok >= 0 && size_t(tok) < logits_out[i].size()) logits_out[i][size_t(tok)] = 10.0f;
            }
        }
        return true;
    }
};

// Fake DraftSource capable of returning branched trees or per-slot confidence vectors and spying on DraftReq/CommitReq.
class FakeTreeConfDrafter final : public sv::DraftSource {
public:
    bool                             emit_depth0_tree = false;
    std::vector<sv::DraftReq>        last_reqs;
    std::vector<sv::CommitReq>       all_commits;
    std::function<sv::DraftOut(const sv::DraftReq&)> custom_draft;

    bool draft(uint32_t, int32_t, int32_t anchor, uint32_t depth, std::vector<int32_t>& out, std::string&) override {
        out.clear();
        for (uint32_t i = 0u; i < depth; ++i) out.push_back(anchor + int32_t(i + 1u));
        return true;
    }

    bool commit(uint32_t slot, int32_t p, uint32_t kept, std::string&) override {
        all_commits.push_back(sv::CommitReq{slot, p, kept, false, {}});
        return true;
    }

    bool draft_batch(const std::vector<sv::DraftReq>& reqs, std::vector<sv::DraftOut>& outs, std::string&) override {
        last_reqs = reqs;
        outs.assign(reqs.size(), sv::DraftOut{});
        for (size_t i = 0u; i < reqs.size(); ++i) {
            const sv::DraftReq& r = reqs[i];
            if (custom_draft) {
                outs[i] = custom_draft(r);
                continue;
            }
            if (emit_depth0_tree && r.allow_tree) {
                sv::mtp::DraftTree t{};
                t.kind  = sv::mtp::TreeSplitKind::Depth0;
                t.nodes = {
                    {r.anchor, -1, 0u, 0u},  // 0: root
                    {20,        0, 1u, 0u},  // 1: Branch A
                    {21,        1, 2u, 0u},  // 2
                    {22,        2, 3u, 0u},  // 3
                    {23,        3, 4u, 0u},  // 4
                    {50,        0, 1u, 0u},  // 5: Branch B
                    {51,        5, 2u, 0u},  // 6
                    {52,        6, 3u, 0u},  // 7
                };
                sv::mtp::compute_tree_masks(t);
                for (size_t j = 1u; j < t.nodes.size(); ++j) outs[i].tokens.push_back(t.nodes[j].token);
                outs[i].tree = std::move(t);
            } else {
                const uint32_t n = r.max_depth > 0u ? r.max_depth : r.depth;
                for (uint32_t j = 0u; j < n; ++j) outs[i].tokens.push_back(r.anchor + int32_t(j + 1u));
            }
        }
        return true;
    }

    bool commit_batch(const std::vector<sv::CommitReq>& reqs, std::string&) override {
        for (const sv::CommitReq& c : reqs) all_commits.push_back(c);
        return true;
    }
};

void test_serve_tree_branch_a_and_b_and_conf_gate() {
    // 1) Branch A wins: ZERO compact_tree_kv calls, exact BatchRow rope_position + tree_meta, exact token output.
    {
        std::vector<std::string> frames;
        sv::Wire                 wire([&](const std::string& l) { frames.push_back(l); });
        sv::Inbox                inbox(wire, true, false);
        FakeSpecBatchStepper     stepper;
        FakeTreeConfDrafter      drafter;
        drafter.emit_depth0_tree = true;

        // Prompt ends at token 9 -> prefill emits token 10 (anchor at pos 2).
        // Tree verify: node 0 (anchor=10) -> target emits 20 (Branch A!), 20->21, 21->22, 22->99 (bonus).
        stepper.target_next = [](const sv::BatchRow& r) -> int32_t {
            if (r.token == 9) return 10;
            if (r.token == 10) return 20;
            if (r.token == 20) return 21;
            if (r.token == 21) return 22;
            if (r.token == 22) return 99;
            return 100;
        };

        sv::mtp::MtpConfig mcfg{};
        mcfg.mode         = sv::mtp::MtpMode::Auto;
        mcfg.tree_enabled = true;
        sv::SpecDecoder spec(stepper, drafter, mcfg);
        spec.set_suffix_enabled(false);

        banz::dsv41::sched::SchedConfig scfg{};
        scfg.max_slots     = 4u;
        scfg.max_positions = 256u;
        sv::BatchLoop loop(stepper, wire, inbox, 256u, scfg);
        loop.set_speculation(&spec);

        inbox.line(enqueue_v2(101u, {8, 9}, 5u));
        check(loop.tick(), "tree A: prefill tick ok");
        check(loop.tick(), "tree A: verify tick ok");
        check(stepper.last_rows.size() == 8u, "tree A: emitted 8 tree verify rows (fits b=8)");
        check(stepper.last_bucket == 8u, "tree A: bucket promoted to b=8");
        if (stepper.last_rows.size() == 8u) {
            check(stepper.last_rows[5].position == 7 && stepper.last_rows[5].rope_position == 3 &&
                      stepper.last_rows[5].tree_meta == banz::dsv41::mtp::pack_tree_meta(5u, 0x21u),
                  "tree A: node 5 carries physical pos P+5, logical rope_position P+1, and tree_meta (5<<16)|0x21");
        }
        check(stepper.compacts.empty(), "tree A: ZERO compact_tree_kv calls when Branch A wins");
        check(spec.stats().tree_verifies == 1u && spec.stats().tree_branch_b_wins == 0u,
              "tree A: stats recorded 1 tree verify, 0 Branch B wins");
        check(any_frame_has(frames, "\"tok\":20") && any_frame_has(frames, "\"tok\":21") &&
                  any_frame_has(frames, "\"tok\":22") && any_frame_has(frames, "\"tok\":99"),
              "tree A: emitted winning Branch A tokens 20,21,22 and bonus 99");
    }

    // 2) Branch B wins: compact_tree_kv called with [{5->1},{6->2},{7->3}], rollback & commit_batch carry winning state!
    {
        std::vector<std::string> frames;
        sv::Wire                 wire([&](const std::string& l) { frames.push_back(l); });
        sv::Inbox                inbox(wire, true, false);
        FakeSpecBatchStepper     stepper;
        FakeTreeConfDrafter      drafter;
        drafter.emit_depth0_tree = true;

        // Node 0 (anchor=10) -> target emits 50 (Branch B!), 50->51, 51->52, 52->77 (bonus).
        stepper.target_next = [](const sv::BatchRow& r) -> int32_t {
            if (r.token == 9) return 10;
            if (r.token == 10) return 50;
            if (r.token == 50) return 51;
            if (r.token == 51) return 52;
            if (r.token == 52) return 77;
            return 100;
        };

        sv::mtp::MtpConfig mcfg{};
        mcfg.mode         = sv::mtp::MtpMode::Auto;
        mcfg.tree_enabled = true;
        sv::SpecDecoder spec(stepper, drafter, mcfg);
        spec.set_suffix_enabled(false);

        banz::dsv41::sched::SchedConfig scfg{};
        scfg.max_slots     = 4u;
        scfg.max_positions = 256u;
        sv::BatchLoop loop(stepper, wire, inbox, 256u, scfg);
        loop.set_speculation(&spec);

        inbox.line(enqueue_v2(102u, {8, 9}, 6u));
        check(loop.tick(), "tree B: prefill tick ok");
        check(loop.tick(), "tree B: verify tick ok");
        check(stepper.compacts.size() == 1u, "tree B: compact_tree_kv invoked once for Branch B win");
        if (stepper.compacts.size() == 1u) {
            const auto& c = stepper.compacts[0];
            check(c.root_pos == 2 && c.moves.size() == 3u &&
                      c.moves[0].src_node == 5u && c.moves[0].dst_slot == 1u &&
                      c.moves[1].src_node == 6u && c.moves[1].dst_slot == 2u &&
                      c.moves[2].src_node == 7u && c.moves[2].dst_slot == 3u,
                  "tree B: exact KV compaction moves [5->1, 6->2, 7->3] at root_pos=2");
        }
        check(stepper.rollbacks.size() == 1u && stepper.rollbacks[0].committed == 6u,
              "tree B: rollback committed=6 (2 prompt + root + 3 Branch B drafts)");
        if (stepper.rollbacks.size() == 1u) {
            check(stepper.rollbacks[0].tail == std::vector<int32_t>({8, 9, 10, 50, 51, 52}),
                  "tree B: rollback tail carries winning Branch B tokens {8,9,10,50,51,52}");
        }
        check(!drafter.all_commits.empty() && drafter.all_commits.back().kv_copies.size() == 3u,
              "tree B: commit_batch receives exact 3 kv_copies for tap compaction");
        check(spec.stats().tree_verifies == 1u && spec.stats().tree_branch_b_wins == 1u,
              "tree B: stats recorded 1 tree verify, 1 Branch B win");
        check(any_frame_has(frames, "\"tok\":50") && any_frame_has(frames, "\"tok\":51") &&
                  any_frame_has(frames, "\"tok\":52") && any_frame_has(frames, "\"tok\":77"),
              "tree B: emitted winning Branch B tokens 50,51,52 and bonus 77");
    }

    // 3) B=24 confidence-gated multi-slot budget redistribution staying <= 96 verify rows & <= 72 draft rows!
    {
        std::vector<std::string> frames;
        sv::Wire                 wire([&](const std::string& l) { frames.push_back(l); });
        sv::Inbox                inbox(wire, true, false);
        FakeSpecBatchStepper     stepper;
        FakeTreeConfDrafter      drafter;

        // Slots 0..11: low confidence (P_cum drops below 0.12 at step 1 -> pruned to k=1).
        // Slots 12..23: high confidence (P_cum >= 0.60 through step 4 -> promoted up to k=5).
        drafter.custom_draft = [](const sv::DraftReq& r) {
            sv::DraftOut o;
            const uint32_t n = 5u;
            for (uint32_t j = 0u; j < n; ++j) o.tokens.push_back(r.anchor + int32_t(j + 1u));
            if (r.slot < 12u) {
                o.cum_probs = {0.30f, 0.08f, 0.02f, 0.01f, 0.005f};
            } else {
                o.cum_probs = {0.95f, 0.90f, 0.85f, 0.78f, 0.70f};
            }
            return o;
        };

        sv::mtp::MtpConfig mcfg{};
        mcfg.mode       = sv::mtp::MtpMode::Auto;
        mcfg.conf_gate  = true;
        mcfg.conf_min_p = 0.12f;
        mcfg.conf_high_p = 0.35f;
        sv::SpecDecoder spec(stepper, drafter, mcfg);
        spec.set_suffix_enabled(false);

        banz::dsv41::sched::SchedConfig scfg{};
        scfg.max_slots     = 24u;
        scfg.max_positions = 256u;
        sv::BatchLoop loop(stepper, wire, inbox, 256u, scfg);
        loop.set_speculation(&spec);

        for (uint32_t i = 0u; i < 24u; ++i) {
            inbox.line(enqueue_v2(200u + i, {10 + int32_t(i), 11 + int32_t(i)}, 128u));
        }
        // Prefill all 24 slots first (at least one tick to admit from inbox and run prefill).
        do {
            check(loop.tick(), "conf B=24: prefill tick ok");
        } while (loop.scheduler().count_state(banz::dsv41::sched::SlotState::kPrefill) > 0u ||
                 loop.pending_count() > 0u);
        // Snapshot stats right before the pure 24-slot decode step!
        const uint64_t pruned_before   = spec.stats().conf_pruned_rows;
        const uint64_t promoted_before = spec.stats().conf_promoted_rows;
        check(loop.tick(), "conf B=24: decode tick 1 ok");
        uint32_t sum_draft_caps = 0u;
        for (const sv::DraftReq& r : drafter.last_reqs) sum_draft_caps += r.draft_cap;
        check(drafter.last_reqs.size() == 24u, "conf B=24: 24 draft reqs");
        check(sum_draft_caps <= 72u, "conf B=24: MtpDraft total draft_cap <= 72 (not 120!)");
        check(stepper.last_rows.size() <= 96u, "conf B=24: total verify rows <= 96 (stays inside b=96!)");
        check(stepper.last_rows.size() == 96u, "conf B=24: redistributed freed rows to fill exact b=96");
        check((spec.stats().conf_pruned_rows - pruned_before) == 24u &&
                  (spec.stats().conf_promoted_rows - promoted_before) == 24u,
              "conf B=24: 12 low slots pruned (-24 rows) and 12 high slots promoted (+24 rows)");
        // Verify next tick proactively shifts draft_cap <= 72 toward high-confidence slots!
        check(loop.tick(), "conf B=24: decode tick 2 ok");
        uint32_t sum_draft_caps_2 = 0u;
        uint32_t low_cap_sum = 0u, high_cap_sum = 0u;
        for (const sv::DraftReq& r : drafter.last_reqs) {
            sum_draft_caps_2 += r.draft_cap;
            if (r.slot < 12u) low_cap_sum += r.draft_cap;
            else high_cap_sum += r.draft_cap;
        }
        check(sum_draft_caps_2 <= 72u && high_cap_sum > low_cap_sum,
              "conf B=24 tick 2: adaptive draft_cap stays <= 72 and allocates more draft budget to high-conf slots");
    }
}

} // namespace

int main() {
    ::setenv("BANZ_DSV41_PREFIX_REUSE", "1", 1);  // read once, by the first match of a prompt over 64 tokens
    test_greedy_length();
    test_eos_and_cancel();
    test_bounds_and_failure();
    test_thinking_and_sampling();
    test_inbox();
    test_radix_checkpoints_pin_reuse_evict_lru();
    test_host_tier_brings_a_chat_back();
    test_serve_tree_branch_a_and_b_and_conf_gate();
    std::printf("test_banz_dsv41_serve: %d checks, %d failures\n", g_checks, g_fails);
    return g_fails == 0 ? 0 : 1;
}
