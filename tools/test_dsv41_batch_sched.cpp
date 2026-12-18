// SPDX-License-Identifier: Apache-2.0
// Standalone CPU-only test for DeepSeek V4.1 continuous batching scheduler and protocol v2 serving.
// Covers: v1 generate compatibility, v2 ready handshake, B=8 concurrent decode (ZOS ON), B=23 decode
// interleaved with a 100K chunked prefill (zero decoder starvation), per-request prefill budget hint,
// cancel mid-prefill/mid-decode/queued/pre-arrival, EOS slot release and reuse (including B=4
// simultaneous EOS and reuse ordering), drain-tail buckets
// 23 -> 16 -> 8 -> 1, positions > 512 (100,000+), YOCO KV retention accounting, and queue backpressure.

#include "banz_dsv41_serve.hpp"

#include <cstdio>
#include <functional>
#include <string>
#include <unordered_map>
#include <vector>

namespace {

namespace sc   = banz::dsv41::sched;
namespace sv   = banz::dsv41::serve;
namespace p3   = banz_glm53_p3;
namespace yoco = banz::dsv41_yoco;

constexpr size_t kVocab = 256u;

int g_checks = 0;
int g_fails  = 0;

void check(bool ok, const std::string& what) {
    ++g_checks;
    if (!ok) {
        ++g_fails;
        std::printf("FAIL: %s\n", what.c_str());
    }
}

bool has(const std::string& s, const std::string& sub) { return s.find(sub) != std::string::npos; }

class FakeSingle final : public sv::Stepper {
public:
    int                  resets = 0;
    std::vector<int32_t> positions;

    bool reset(std::string&) override {
        ++resets;
        positions.clear();
        return true;
    }
    uint64_t free_hbm_bytes() const override { return 48ull << 30; }
    bool step(int32_t p, int32_t token, bool want, std::vector<float>& logits, std::string&) override {
        positions.push_back(p);
        if (want) {
            logits.assign(kVocab, 0.0f);
            logits[size_t(token + 1) % kVocab] = 10.0f;
        }
        return true;
    }
};

class FakeBatch final : public sv::BatchStepper {
public:
    std::function<int32_t(uint32_t, int32_t, int32_t)> next_tok = [](uint32_t, int32_t, int32_t t) {
        const int32_t v = (t + 1) % int32_t(kVocab);
        return v == sv::kEosId ? 2 : v;
    };
    uint32_t              resets          = 0u;
    uint32_t              batch_calls     = 0u;
    uint32_t              last_bucket     = 0u;
    bool                  last_zos        = false;
    int32_t               max_pos_seen    = -1;
    std::vector<uint32_t> last_decode_sids;
    std::vector<uint32_t> reset_order;
    std::unordered_map<uint32_t, int32_t> slot_max_pos;

    bool reset_slot(uint32_t slot_id, std::string&) override {
        ++resets;
        reset_order.push_back(slot_id);
        slot_max_pos[slot_id] = -1;
        return true;
    }

    bool step_batch(const std::vector<sv::BatchRow>& rows,
                    uint32_t padded_bucket,
                    bool zero_overhead_sync,
                    std::vector<std::vector<float>>& logits_out,
                    std::string&) override {
        ++batch_calls;
        last_bucket = padded_bucket;
        last_zos    = zero_overhead_sync;
        last_decode_sids.clear();
        logits_out.resize(rows.size());
        for (size_t i = 0u; i < rows.size(); ++i) {
            const sv::BatchRow& r = rows[i];
            if (r.position > max_pos_seen) max_pos_seen = r.position;
            if (r.position > slot_max_pos[r.slot_id]) slot_max_pos[r.slot_id] = r.position;
            if (r.want_logits) {
                last_decode_sids.push_back(r.slot_id);
                logits_out[i].assign(kVocab, 0.0f);
                const int32_t nxt = next_tok(r.slot_id, r.position, r.token);
                logits_out[i][size_t(nxt) % kVocab] = 12.0f;
            } else {
                logits_out[i].clear();
            }
        }
        return true;
    }

    uint64_t free_hbm_bytes() const override { return 48ull << 30; }
};

std::string make_prompt_json(int32_t first, size_t n) {
    std::string out;
    out.reserve(n * 4u + 2u);
    out.push_back('[');
    for (size_t i = 0u; i < n; ++i) {
        if (i > 0u) out.push_back(',');
        out += std::to_string((first + int32_t(i)) % 200 + 2);
    }
    out.push_back(']');
    return out;
}

std::string cmd_gen(uint64_t id, size_t prompt_len, uint32_t max_toks) {
    return "{\"cmd\":\"generate\",\"id\":" + std::to_string(id) + ",\"prompt_ids\":" + make_prompt_json(5, prompt_len) +
           ",\"max_tokens\":" + std::to_string(max_toks) + ",\"temperature\":0.0}";
}

std::string cmd_enq(uint64_t id, size_t prompt_len, uint32_t max_toks, uint32_t budget = 0u, int32_t affinity = -1) {
    std::string s = "{\"cmd\":\"enqueue\",\"req_id\":" + std::to_string(id) +
                    ",\"prompt_ids\":" + make_prompt_json(5, prompt_len) +
                    ",\"max_tokens\":" + std::to_string(max_toks) + ",\"temperature\":0.0";
    if (budget > 0u) s += ",\"prefill_budget_tokens\":" + std::to_string(budget);
    if (affinity >= 0) s += ",\"slot_affinity\":" + std::to_string(affinity);
    s += "}";
    return s;
}

void test_v1_compat_and_ready() {
    check(sv::format_ready(4u) ==
              "{\"event\":\"ready\",\"model\":\"deepseek_v4.1_flash_1214\",\"tp\":4,\"protocol_version\":1,\"max_slots\":1}",
          "v1 ready line byte-exact");
    const std::string r24 = sv::format_ready(4u, 24u, true);
    check(has(r24, "\"protocol_version\":2") && has(r24, "\"max_slots\":24") &&
              has(r24, "\"continuous_batching\":true") && has(r24, "\"chunked_prefill\":true") &&
              has(r24, "\"queued_progress\":true"),
          "v2 ready line announces max_slots=24 and continuous_batching");
    const std::string r1v2 = sv::format_ready(4u, 1u, true);
    check(has(r1v2, "\"protocol_version\":2") && has(r1v2, "\"max_slots\":1") &&
              has(r1v2, "\"continuous_batching\":false"),
          "v2 ready line with 1 slot disables continuous_batching");
    std::vector<std::string> frames;
    sv::Wire                 wire([&](const std::string& l) { frames.push_back(l); });
    sv::Inbox                inbox_v1(wire, false);
    inbox_v1.line(cmd_enq(10, 3, 2));
    check(frames.size() == 1u && has(frames[0], "\"event\":\"error\""), "v1 inbox rejects enqueue");
    frames.clear();
    inbox_v1.line(cmd_gen(11, 3, 2));
    FakeSingle           fs;
    sv::Loop             loop(fs, wire, inbox_v1, kVocab);
    p3::StdioGenerateReq req;
    check(inbox_v1.next(req) && loop.serve(req), "v1 generate still serves");
    check(fs.resets == 1 && !frames.empty() && has(frames.back(), "\"finish_reason\":\"length\""),
          "v1 generate finishes with length");
}

void test_b8_concurrent_decode() {
    std::vector<std::string> frames;
    sv::Wire                 wire([&](const std::string& l) { frames.push_back(l); });
    sv::Inbox                inbox(wire, true);
    FakeBatch                fb;
    sc::SchedConfig          cfg{};
    cfg.max_slots     = 24u;
    cfg.max_positions = 512u;
    sv::BatchLoop loop(fb, wire, inbox, kVocab, cfg);
    for (uint64_t id = 1u; id <= 8u; ++id) inbox.line(cmd_enq(id, 3u, 4u));
    check(loop.tick(), "b8: prefill tick ok");
    check(loop.last_plan().prefills.size() == 8u, "b8: all 8 prefills scheduled");
    check(loop.tick(), "b8: decode tick ok");
    check(loop.last_plan().decodes.size() == 8u, "b8: all 8 decode concurrently");
    check(fb.last_bucket == 8u && fb.last_zos, "b8: bucket=8 and ZOS ON");
    while (!loop.scheduler().empty()) check(loop.tick(), "b8: drain tick ok");
    check(loop.completed() == 8u, "b8: all 8 completed");
}

void test_b23_with_100k_chunked_prefill() {
    std::vector<std::string> frames;
    sv::Wire                 wire([&](const std::string& l) { frames.push_back(l); });
    sv::Inbox                inbox(wire, true);
    FakeBatch                fb;
    sc::SchedConfig          cfg{};
    cfg.max_slots                 = 24u;
    cfg.max_positions             = 131072u;
    cfg.indexer_active            = true;
    cfg.solo_prefill_budget       = 2048u;
    cfg.concurrent_prefill_budget = 1024u;
    sv::BatchLoop loop(fb, wire, inbox, kVocab, cfg);
    for (uint64_t id = 1u; id <= 23u; ++id) inbox.line(cmd_enq(id, 2u, 15u));
    inbox.line(cmd_enq(999u, 100000u, 4u));
    check(loop.tick(), "b23+100k: first tick ok");
    check(loop.last_plan().effective_prefill_budget == 2048u, "b23+100k: solo budget on initial prefill");
    check(loop.last_plan().scheduled_prefill_tokens == 2048u, "b23+100k: initial chunk uses full 2048");
    uint32_t interleaved_steps = 0u;
    while (loop.scheduler().count_state(sc::SlotState::kDecode) == 23u &&
           loop.scheduler().count_state(sc::SlotState::kPrefill) == 1u) {
        const size_t before = frames.size();
        check(loop.tick(), "b23+100k: interleaved tick ok");
        const sc::StepPlan& pl = loop.last_plan();
        check(pl.decodes.size() == 23u, "b23+100k: all 23 decoders scheduled (no starvation)");
        check(pl.effective_prefill_budget == 1024u, "b23+100k: concurrent budget dropped to 1024");
        check(pl.scheduled_prefill_tokens == 1024u, "b23+100k: prefill chunk clamped to 1024");
        check(pl.padded_decode_bucket == 24u && pl.next_lower_bucket == 16u, "b23+100k: bucket 24, next 16");
        check(!pl.zos.zero_overhead_sync, "b23+100k: ZOS OFF during mixed/high-concurrency step");
        uint32_t dec_emitted = 0u;
        for (size_t i = before; i < frames.size(); ++i) {
            if (has(frames[i], "\"event\":\"token\"") || has(frames[i], "\"event\":\"done\"")) ++dec_emitted;
        }
        check(dec_emitted == 23u, "b23+100k: all 23 decoders emitted output this step");
        ++interleaved_steps;
    }
    check(interleaved_steps == 14u, "b23+100k: 14 interleaved decode steps before 23 finish");
    bool saw_solo_2048 = false;
    while (!loop.scheduler().empty()) {
        check(loop.tick(), "b23+100k: tail tick ok");
        if (loop.last_plan().effective_prefill_budget == 2048u && !loop.last_plan().prefills.empty()) {
            saw_solo_2048 = true;
        }
    }
    check(saw_solo_2048, "b23+100k: 100K prefill ramped back to solo 2048 budget");
    check(loop.completed() == 24u, "b23+100k: all 24 requests completed");
    check(fb.max_pos_seen == 100002, "b23+100k: stepped past 100,000 positions");
}

void test_cancel_and_hint() {
    std::vector<std::string> frames;
    sv::Wire                 wire([&](const std::string& l) { frames.push_back(l); });
    sv::Inbox                inbox(wire, true);
    FakeBatch                fb;
    sc::SchedConfig          cfg{};
    cfg.max_slots      = 4u;
    cfg.max_positions  = 65536u;
    cfg.indexer_active = true;
    sv::BatchLoop loop(fb, wire, inbox, kVocab, cfg);
    inbox.line("{\"cmd\":\"cancel\",\"req_id\":50,\"id\":50}");
    inbox.line(cmd_enq(50u, 4u, 3u));
    inbox.line(cmd_enq(51u, 10000u, 4u, 256u));
    inbox.line(cmd_enq(52u, 2u, 10u));
    check(loop.tick(), "cancel: tick 1 ok");
    check(loop.last_plan().scheduled_prefill_tokens == 258u, "hint: 256 cap + 2 short tokens");
    inbox.line("{\"cmd\":\"cancel\",\"req_id\":51,\"id\":51}");
    inbox.line("{\"cmd\":\"cancel\",\"req_id\":52,\"id\":52}");
    check(loop.tick(), "cancel: tick 2 ok");
    check(loop.scheduler().empty(), "cancel: all slots released immediately");
    int cancelled_events = 0;
    for (const std::string& f : frames) {
        if (has(f, "\"event\":\"cancelled\"")) ++cancelled_events;
    }
    check(cancelled_events == 3, "cancel: 3 v2 cancelled acks (pre-arrival, mid-prefill, mid-decode)");
}

void test_eos_release_and_drain_tail() {
    std::vector<std::string> frames;
    sv::Wire                 wire([&](const std::string& l) { frames.push_back(l); });
    sv::Inbox                inbox(wire, true);
    FakeBatch                fb;
    fb.next_tok = [](uint32_t, int32_t pos, int32_t) { return pos == 3 ? sv::kEosId : 10; };
    sc::SchedConfig cfg{};
    cfg.max_slots = 4u;
    sv::BatchLoop loop(fb, wire, inbox, kVocab, cfg);
    inbox.line(cmd_enq(70u, 2u, 10u, 0u, 2));
    do { check(loop.tick(), "eos: tick ok"); } while (!loop.scheduler().empty());
    check(has(frames.back(), "\"finish_reason\":\"stop\"") && !has(frames.back(), "\"tok\":") &&
              has(frames.back(), "\"slot_id\":2"),
          "eos: stop terminal without tok on slot 2");
    check(loop.scheduler().free_count() == 4u, "eos: slot freed");
    sc::SchedConfig dcfg{};
    dcfg.max_slots = 24u;
    sc::BatchScheduler sched(dcfg);
    for (uint64_t id = 1u; id <= 23u; ++id) {
        uint32_t sid = 0u;
        check(sched.admit(id, 2u, 10u, 0u, -1, &sid) == sc::AdmitStatus::kOk, "drain: admit");
        sched.commit_prefill(sid, 2u);
    }
    auto p23 = sched.plan_step();
    check(p23.padded_decode_bucket == 24u && p23.next_lower_bucket == 16u && !p23.zos.zero_overhead_sync,
          "drain: 23 -> bucket 24 (next 16, ZOS OFF)");
    for (uint64_t id = 17u; id <= 23u; ++id) sched.release(*sched.find_slot(id));
    auto p16 = sched.plan_step();
    check(p16.padded_decode_bucket == 16u && p16.next_lower_bucket == 8u && !p16.zos.zero_overhead_sync,
          "drain: 16 -> bucket 16 (next 8, ZOS OFF)");
    for (uint64_t id = 9u; id <= 16u; ++id) sched.release(*sched.find_slot(id));
    auto p8 = sched.plan_step();
    check(p8.padded_decode_bucket == 8u && p8.next_lower_bucket == 4u && p8.zos.zero_overhead_sync,
          "drain: 8 -> bucket 8 (next 4, ZOS ON)");
    for (uint64_t id = 2u; id <= 8u; ++id) sched.release(*sched.find_slot(id));
    auto p1 = sched.plan_step();
    check(p1.padded_decode_bucket == 1u && p1.next_lower_bucket == 0u && p1.zos.zero_overhead_sync,
          "drain: 1 -> bucket 1 (next 0, ZOS ON)");
}

void test_bounds_yoco_and_backpressure() {
    check(sc::resolve_max_positions(131072u, false, 100000u) == 512u, "bounds: indexer off caps at 512");
    check(sc::resolve_max_positions(131072u, true, 0u) == 131072u, "bounds: indexer on lifts to kv_tokens");
    check(sc::resolve_max_positions(131072u, true, 100000u) == 100000u, "bounds: override honored");
    check(sc::resolve_max_positions(4096u, true, 100000u) == 4096u, "bounds: override clamped to kv_tokens");
    sc::SchedConfig cfg{};
    cfg.max_slots      = 2u;
    cfg.max_positions  = 131072u;
    cfg.indexer_active = true;
    std::vector<std::string> frames;
    sv::Wire                 wire([&](const std::string& l) { frames.push_back(l); });
    sv::Inbox                inbox(wire, true);
    FakeBatch                fb;
    sv::BatchLoop            loop(fb, wire, inbox, kVocab, cfg);
    inbox.line(cmd_enq(1u, 10000u, 2u));
    inbox.line(cmd_enq(2u, 2u, 2u));
    inbox.line(cmd_enq(3u, 2u, 2u));
    inbox.line(cmd_enq(4u, 2u, 2u));
    check(loop.tick(), "bp: tick 1 ok");
    check(loop.pending_count() == 2u, "bp: 3rd and 4th requests queued behind 2 full slots");
    bool saw_queued = false;
    for (const std::string& f : frames) {
        if (has(f, "\"req_id\":3") && has(f, "\"queued\":true")) saw_queued = true;
    }
    check(saw_queued, "bp: queued progress heartbeat emitted for req 3");
    inbox.line("{\"cmd\":\"cancel\",\"req_id\":4,\"id\":4}");
    check(loop.tick(), "bp: cancel queued tick ok");
    check(loop.pending_count() == 1u, "bp: queued req 4 cancelled without occupying slot");
    const uint64_t expected_yoco = yoco::total_retained_kv_tokens(10000u) + yoco::total_retained_kv_tokens(2u);
    check(loop.scheduler().total_retained_kv_tokens() == expected_yoco, "yoco: retained KV matches helper");
    while (!loop.scheduler().empty() || loop.pending_count() > 0u) check(loop.tick(), "bp: drain ok");
    check(loop.completed() == 3u, "bp: 3 non-cancelled requests completed");
}

void test_simultaneous_eos_b4_and_reuse() {
    constexpr int32_t kGolden[7] = {11, 22, 33, 44, 55, 66, 77};
    std::vector<std::string> frames;
    sv::Wire                 wire([&](const std::string& l) { frames.push_back(l); });
    sv::Inbox                inbox(wire, true);
    FakeBatch                fb;
    int                      wave = 1;
    fb.next_tok                   = [&](uint32_t sid, int32_t pos, int32_t) -> int32_t {
        if (wave == 1) {
            if (pos >= 1 && pos <= 7) return kGolden[pos - 1];
            return sv::kEosId;
        }
        if (pos == 1) return 88 + static_cast<int32_t>(sid);
        if (pos == 2) return (sid == 0u || sid == 2u) ? sv::kEosId : 99;
        return sv::kEosId;
    };
    sc::SchedConfig cfg{};
    cfg.max_slots = 4u;
    sv::BatchLoop loop(fb, wire, inbox, kVocab, cfg);

    for (uint64_t id = 101u; id <= 106u; ++id) inbox.line(cmd_enq(id, 2u, 16u));

    // Tick 1: prefill 101..104 on slots 0..3 and emit token 0 (11); 105..106 stay queued.
    check(loop.tick(), "sim_eos: prefill tick ok");
    check(loop.scheduler().active_count() == 4u && loop.scheduler().free_count() == 0u,
          "sim_eos: 4 active slots, 0 free");
    check(loop.pending_count() == 2u, "sim_eos: 2 queued behind full 4 slots");
    check(fb.reset_order == std::vector<uint32_t>({0u, 1u, 2u, 3u}), "sim_eos: initial resets 0,1,2,3");

    // Ticks 2..7: 6 concurrent decode steps producing tokens 22..77 for all 4 slots.
    for (int step = 1; step < 7; ++step) {
        check(loop.tick(), "sim_eos: decode tick ok");
        check(loop.scheduler().active_count() == 4u && fb.last_bucket == 4u,
              "sim_eos: 4 active decodes in bucket 4");
        check(fb.last_decode_sids == std::vector<uint32_t>({0u, 1u, 2u, 3u}),
              "sim_eos: decode row order 0,1,2,3");
    }

    // Verify all 4 requests emitted their exact 7 content tokens before the EOS tick.
    for (uint32_t sid = 0u; sid < 4u; ++sid) {
        const std::string rid = "\"req_id\":" + std::to_string(101u + sid);
        for (int k = 0; k < 7; ++k) {
            const std::string tok = "\"tok\":" + std::to_string(kGolden[k]);
            bool              found = false;
            for (const std::string& f : frames) {
                if (has(f, "\"event\":\"token\"") && has(f, rid) && has(f, tok)) {
                    found = true;
                    break;
                }
            }
            check(found, "sim_eos: req " + std::to_string(101u + sid) + " got expected token " + std::to_string(k));
        }
    }

    // Tick 8: all 4 active slots hit EOS (1) on the exact same tick.
    const size_t before_eos = frames.size();
    check(loop.tick(), "sim_eos: simultaneous EOS tick ok");
    check(fb.last_bucket == 4u && fb.last_decode_sids == std::vector<uint32_t>({0u, 1u, 2u, 3u}),
          "sim_eos: all 4 slots stepped on EOS tick");
    std::vector<std::string> eos_done;
    uint32_t                 eos_tok_frames = 0u;
    for (size_t i = before_eos; i < frames.size(); ++i) {
        if (has(frames[i], "\"event\":\"done\"")) eos_done.push_back(frames[i]);
        if (has(frames[i], "\"event\":\"token\"")) ++eos_tok_frames;
    }
    check(eos_tok_frames == 0u, "sim_eos: no token frames emitted on simultaneous EOS tick");
    check(eos_done.size() == 4u, "sim_eos: exactly 4 done frames emitted on same tick");
    for (uint32_t sid = 0u; sid < 4u && sid < eos_done.size(); ++sid) {
        const std::string rid   = "\"req_id\":" + std::to_string(101u + sid);
        const std::string sflag = "\"slot_id\":" + std::to_string(sid);
        check(has(eos_done[sid], rid) && has(eos_done[sid], sflag) &&
                  has(eos_done[sid], "\"finish_reason\":\"stop\"") && !has(eos_done[sid], "\"tok\":"),
              "sim_eos: slot " + std::to_string(sid) + " retired in order with stop and no tok");
    }
    check(loop.scheduler().empty() && loop.scheduler().free_count() == 4u, "sim_eos: all 4 slots freed");
    check(loop.completed() == 4u && loop.pending_count() == 2u, "sim_eos: 4 completed, 2 still pending until next tick");

    // Wave 2: queued 105,106 and newly enqueued 107,108 reuse slots 0,1,2,3 in ascending order.
    wave = 2;
    fb.reset_order.clear();
    inbox.line(cmd_enq(107u, 2u, 16u));
    inbox.line(cmd_enq(108u, 2u, 16u));
    check(loop.tick(), "sim_eos: wave 2 prefill tick ok");
    check(loop.pending_count() == 0u && loop.scheduler().active_count() == 4u, "sim_eos: wave 2 filled all 4 slots");
    for (uint32_t sid = 0u; sid < 4u; ++sid) {
        const auto assigned = loop.scheduler().find_slot(105u + sid);
        check(assigned.has_value() && *assigned == sid,
              "sim_eos: req " + std::to_string(105u + sid) + " reused slot " + std::to_string(sid));
    }
    check(fb.reset_order == std::vector<uint32_t>({0u, 1u, 2u, 3u}), "sim_eos: wave 2 reset slots 0,1,2,3");

    // Partial retirement: slots 0 (105) and 2 (107) hit EOS first; 109 and 110 reuse lowest free slots 0 then 2.
    check(loop.tick(), "sim_eos: wave 2 partial EOS tick ok");
    check(loop.completed() == 6u && loop.scheduler().free_count() == 2u, "sim_eos: 2 of 4 retired");
    fb.reset_order.clear();
    inbox.line(cmd_enq(109u, 2u, 16u));
    inbox.line(cmd_enq(110u, 2u, 16u));
    check(loop.tick(), "sim_eos: partial reuse tick ok");
    check(loop.scheduler().find_slot(109u) == 0u && loop.scheduler().find_slot(110u) == 2u,
          "sim_eos: partial reuse picked lowest free slots 0 then 2");
    check(fb.reset_order == std::vector<uint32_t>({0u, 2u}), "sim_eos: partial reuse reset slots 0,2");

    while (!loop.scheduler().empty() || loop.pending_count() > 0u) check(loop.tick(), "sim_eos: drain ok");
    check(loop.completed() == 10u && loop.scheduler().free_count() == 4u, "sim_eos: all 10 requests completed");
}

} // namespace

int main() {
    test_v1_compat_and_ready();
    test_b8_concurrent_decode();
    test_b23_with_100k_chunked_prefill();
    test_cancel_and_hint();
    test_eos_release_and_drain_tail();
    test_simultaneous_eos_b4_and_reuse();
    test_bounds_yoco_and_backpressure();
    std::printf("test_dsv41_batch_sched: %d checks, %d failures\n", g_checks, g_fails);
    return g_fails == 0 ? 0 : 1;
}

