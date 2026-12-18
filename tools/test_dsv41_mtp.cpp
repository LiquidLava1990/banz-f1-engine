#include "banz_dsv41_mtp.hpp"

#include <cstdint>
#include <iostream>
#include <limits>
#include <vector>

namespace {

using namespace banz::dsv41::mtp;

int g_failures = 0;

void check_bool(bool got, bool want, const char* label) {
    if (got != want) {
        std::cerr << "FAIL [" << label << "]: got " << (got ? "true" : "false") << ", want "
                  << (want ? "true" : "false") << "\n";
        ++g_failures;
    }
}

void check_u32(uint32_t got, uint32_t want, const char* label) {
    if (got != want) {
        std::cerr << "FAIL [" << label << "]: got " << got << ", want " << want << "\n";
        ++g_failures;
    }
}

void check_i32(int32_t got, int32_t want, const char* label) {
    if (got != want) {
        std::cerr << "FAIL [" << label << "]: got " << got << ", want " << want << "\n";
        ++g_failures;
    }
}

void check_vec_i32(const std::vector<int32_t>& got, const std::vector<int32_t>& want, const char* label) {
    if (got != want) {
        std::cerr << "FAIL [" << label << "]: got {";
        for (size_t i = 0u; i < got.size(); ++i) std::cerr << (i ? ", " : "") << got[i];
        std::cerr << "}, want {";
        for (size_t i = 0u; i < want.size(); ++i) std::cerr << (i ? ", " : "") << want[i];
        std::cerr << "}\n";
        ++g_failures;
    }
}

void check_mode(MtpMode got, MtpMode want, const char* label) {
    if (got != want) {
        std::cerr << "FAIL [" << label << "]: got mode " << static_cast<unsigned>(got) << ", want "
                  << static_cast<unsigned>(want) << "\n";
        ++g_failures;
    }
}

void test_defaults_and_parse_config() {
    const MtpConfig def{};
    check_mode(def.mode, MtpMode::Off, "default_mode");
    check_u32(def.fixed_nextn, 0u, "default_fixed_nextn");
    check_u32(def.block_size, 5u, "default_block_size");
    check_i32(def.noise_token_id, 128799, "default_noise_id");
    check_u32(def.markov_rank, 256u, "default_markov_rank");
    check_u32(def.sliding_window, 128u, "default_sliding_window");
    check_u32(def.num_stages, 3u, "default_num_stages");
    check_u32(def.target_layers[0], 37u, "default_layer_0");
    check_u32(def.target_layers[1], 38u, "default_layer_1");
    check_u32(def.target_layers[2], 39u, "default_layer_2");
    check_bool(def.confidence_threshold == 0.0f, true, "default_conf_threshold");

    struct Case {
        const char* raw;
        MtpMode     mode;
        uint32_t    fixed;
        bool        ok;
        const char* label;
    };
    const Case cases[] = {
        {nullptr, MtpMode::Off, 0u, true, "parse_null"},
        {"", MtpMode::Off, 0u, true, "parse_empty"},
        {"   ", MtpMode::Off, 0u, true, "parse_spaces"},
        {"0", MtpMode::Off, 0u, true, "parse_0"},
        {"off", MtpMode::Off, 0u, true, "parse_off"},
        {"OFF", MtpMode::Off, 0u, true, "parse_OFF"},
        {" 1 ", MtpMode::Fixed, 1u, true, "parse_1_trimmed"},
        {"3", MtpMode::Fixed, 3u, true, "parse_3"},
        {"5", MtpMode::Fixed, 5u, true, "parse_5"},
        {"auto", MtpMode::Auto, 0u, true, "parse_auto"},
        {"AUTO", MtpMode::Auto, 0u, true, "parse_AUTO"},
        {" Auto\t", MtpMode::Auto, 0u, true, "parse_Auto_ws"},
        {"6", MtpMode::Off, 0u, false, "parse_6_invalid"},
        {"99", MtpMode::Off, 0u, false, "parse_99_invalid"},
        {"-1", MtpMode::Off, 0u, false, "parse_neg1_invalid"},
        {"+3", MtpMode::Off, 0u, false, "parse_plus3_invalid"},
        {"3abc", MtpMode::Off, 0u, false, "parse_trailing_invalid"},
        {"bogus", MtpMode::Off, 0u, false, "parse_bogus_invalid"},
        {"999999999999999999999999999", MtpMode::Off, 0u, false, "parse_overflow_invalid"},
    };
    for (const Case& c : cases) {
        bool            ok  = false;
        const MtpConfig got = parse_mtp_config(c.raw, &ok);
        check_mode(got.mode, c.mode, c.label);
        check_u32(got.fixed_nextn, c.fixed, c.label);
        check_bool(ok, c.ok, c.label);
    }

    // Also confirm agreement with banz::dsv41::parse_nextn_enabled on valid tokens.
    check_bool(banz::dsv41::parse_nextn_enabled("0"), false, "weights_sync_0");
    check_bool(banz::dsv41::parse_nextn_enabled("off"), false, "weights_sync_off");
    check_bool(banz::dsv41::parse_nextn_enabled("3"), true, "weights_sync_3");
    check_bool(banz::dsv41::parse_nextn_enabled("AUTO"), true, "weights_sync_auto");
    check_bool(banz::dsv41::parse_nextn_enabled("-1"), false, "weights_sync_neg1");
    check_bool(banz::dsv41::parse_nextn_enabled("bogus"), false, "weights_sync_bogus");
}

void test_choose_draft_depth() {
    MtpConfig off{};
    check_u32(choose_draft_depth(off, 1u), 0u, "depth_off_1");
    check_u32(choose_draft_depth(off, 8u), 0u, "depth_off_8");

    MtpConfig fixed{};
    fixed.mode        = MtpMode::Fixed;
    fixed.fixed_nextn = 4u;
    check_u32(choose_draft_depth(fixed, 0u), 0u, "depth_fixed_0slots");
    check_u32(choose_draft_depth(fixed, 1u), 4u, "depth_fixed_1");
    check_u32(choose_draft_depth(fixed, 32u), 4u, "depth_fixed_32");

    fixed.fixed_nextn = 9u;
    check_u32(choose_draft_depth(fixed, 2u), 5u, "depth_fixed_clamped_to_block");

    MtpConfig auto_cfg{};
    auto_cfg.mode = MtpMode::Auto;
    struct AutoCase {
        uint32_t slots;
        uint32_t want;
        const char* label;
    };
    const AutoCase cases[] = {
        {0u, 0u, "depth_auto_0"},
        {1u, 5u, "depth_auto_1"},
        {4u, 5u, "depth_auto_4"},
        {8u, 5u, "depth_auto_8"},
        {9u, 3u, "depth_auto_9"},
        {16u, 3u, "depth_auto_16"},
        {24u, 3u, "depth_auto_24"},
        {25u, 0u, "depth_auto_25"},
    };
    for (const AutoCase& c : cases) {
        check_u32(choose_draft_depth(auto_cfg, c.slots), c.want, c.label);
    }

    // Lane budget helper uses choose_draft_depth as cap and delegates to banz::spec::plan_lane_budget.
    const banz::spec::StepTimeLine unknown_line{};
    const std::vector<double>      accepts_4(4u, 0.8);
    const std::vector<uint32_t>    buckets = banz::spec::default_row_buckets();
    const auto                     plan_4  = plan_mtp_lane_budget(auto_cfg, unknown_line, accepts_4, buckets);
    check_u32(static_cast<uint32_t>(plan_4.ks.size()), 4u, "plan_4_len");
    for (uint32_t k : plan_4.ks) check_u32(k, 5u, "plan_4_cap");
    check_u32(plan_4.rows, 24u, "plan_4_rows_padded");
}

void test_build_draft_input_tokens() {
    std::vector<int32_t> out{7, 8, 9};
    build_draft_input_tokens(42, 0u, out);
    check_vec_i32(out, {}, "draft_in_d0");

    build_draft_input_tokens(42, 1u, out);
    check_vec_i32(out, {42}, "draft_in_d1");

    build_draft_input_tokens(42, 3u, out);
    check_vec_i32(out, {42, 128799, 128799}, "draft_in_d3");

    build_draft_input_tokens(42, 5u, out);
    check_vec_i32(out, {42, 128799, 128799, 128799, 128799}, "draft_in_d5");
}

void test_greedy_markov_walk() {
    // Synthetic vocab=4, rank=4.
    // Encode cycle 0 -> 1 -> 2 -> 3 -> 0 via pred[t] and succ[(t+1)%4] orthonormal basis scaled by 2.0
    // so dot(pred[prev], succ[next]) = 4.0 on the cycle edge and 0.0 elsewhere.
    constexpr uint32_t kVocab = 4u;
    constexpr uint32_t kRank  = 4u;
    const float        pred[kVocab * kRank] = {
        2.0f, 0.0f, 0.0f, 0.0f, // token 0
        0.0f, 2.0f, 0.0f, 0.0f, // token 1
        0.0f, 0.0f, 2.0f, 0.0f, // token 2
        0.0f, 0.0f, 0.0f, 2.0f, // token 3
    };
    const float succ[kVocab * kRank] = {
        0.0f, 0.0f, 0.0f, 2.0f, // favored after 3
        2.0f, 0.0f, 0.0f, 0.0f, // favored after 0
        0.0f, 2.0f, 0.0f, 0.0f, // favored after 1
        0.0f, 0.0f, 2.0f, 0.0f, // favored after 2
    };
    const banz::spec::PairTables tables{pred, succ, kRank, kVocab};

    // Unary logits alone strictly prefer token 0 (1.0 vs 0.0) on every step.
    // Markov boost (+4.0) must flip every step onto the cycle starting from anchor 0: [1, 2, 3, 0, 1].
    std::vector<float> unary(5u * kVocab, 0.0f);
    for (uint32_t s = 0u; s < 5u; ++s) unary[s * kVocab + 0u] = 1.0f;

    MtpConfig cfg{};
    cfg.block_size           = 5u;
    cfg.confidence_threshold = 0.0f;

    const auto full = greedy_markov_walk(cfg, tables, unary, 5u, 0);
    check_vec_i32(full.tokens, {1, 2, 3, 0, 1}, "walk_markov_flip_full");
    check_u32(static_cast<uint32_t>(full.q_rows.size()), 5u, "walk_q_rows_full");
    check_bool(full.stopped_on_confidence, false, "walk_no_conf_stop");
    check_bool(full.stopped_on_eos, false, "walk_no_eos_stop");

    // Confidence threshold early-stop before step 2 (prob 0.49 < 0.50).
    MtpConfig conf_cfg        = cfg;
    conf_cfg.confidence_threshold = 0.50f;
    const float probs[5]      = {0.95f, 0.60f, 0.49f, 0.99f, 0.99f};
    const auto  conf_stop     = greedy_markov_walk(conf_cfg, tables, unary, 5u, 0, probs);
    check_vec_i32(conf_stop.tokens, {1, 2}, "walk_conf_stop_tokens");
    check_bool(conf_stop.stopped_on_confidence, true, "walk_conf_stop_flag");
    check_bool(conf_stop.stopped_on_eos, false, "walk_conf_stop_no_eos");

    // EOS stop: emits EOS token (2 at step 1) and halts before step 2.
    const auto eos_stop = greedy_markov_walk(cfg, tables, unary, 5u, 0, {}, /*eos_token=*/2);
    check_vec_i32(eos_stop.tokens, {1, 2}, "walk_eos_stop_tokens");
    check_bool(eos_stop.stopped_on_eos, true, "walk_eos_stop_flag");
    check_bool(eos_stop.stopped_on_confidence, false, "walk_eos_stop_no_conf");

    // Verify tie-breaking (lowest id wins) when pair score is 0 and unary logits tie.
    const std::vector<float> tied_unary(1u * kVocab, 0.5f);
    const std::vector<float> zero_table(kVocab * kRank, 0.0f);
    const banz::spec::PairTables zero_tables{zero_table.data(), zero_table.data(), kRank, kVocab};
    const auto tied = greedy_markov_walk(cfg, zero_tables, tied_unary, 1u, 0);
    check_vec_i32(tied.tokens, {0}, "walk_tie_lowest_id");
}

std::vector<float> make_one_hot_logits(const std::vector<int32_t>& winners, uint32_t vocab) {
    std::vector<float> logits(winners.size() * static_cast<size_t>(vocab), -10.0f);
    for (size_t r = 0u; r < winners.size(); ++r) {
        if (winners[r] >= 0 && static_cast<uint32_t>(winners[r]) < vocab) {
            logits[r * static_cast<size_t>(vocab) + static_cast<size_t>(winners[r])] = 10.0f;
        }
    }
    return logits;
}

void test_verify_draft_greedy() {
    constexpr uint32_t         kVocab = 16u;
    const std::vector<int32_t> drafts{1, 2, 3, 4, 5};

    // 0 accepted: row 0 diverges (target=9).
    {
        const auto logits = make_one_hot_logits({9, 2, 3, 4, 5, 6}, kVocab);
        const auto res    = verify_draft_greedy(drafts, logits, kVocab);
        check_u32(res.num_accepted, 0u, "verify_0_num");
        check_vec_i32(res.accepted_tokens, {}, "verify_0_tokens");
        check_i32(res.bonus_token, 9, "verify_0_bonus");
        check_u32(res.rollback_count, 5u, "verify_0_rollback");
    }

    // Partial 2/5 accepted: rows 0,1 match, row 2 diverges (target=12).
    {
        const auto logits = make_one_hot_logits({1, 2, 12, 4, 5, 6}, kVocab);
        const auto res    = verify_draft_greedy(drafts, logits, kVocab);
        check_u32(res.num_accepted, 2u, "verify_2_num");
        check_vec_i32(res.accepted_tokens, {1, 2}, "verify_2_tokens");
        check_i32(res.bonus_token, 12, "verify_2_bonus");
        check_u32(res.rollback_count, 3u, "verify_2_rollback");
    }

    // Full 5/5 accepted + bonus token 15 at row 5.
    {
        const auto logits = make_one_hot_logits({1, 2, 3, 4, 5, 15}, kVocab);
        const auto res    = verify_draft_greedy(drafts, logits, kVocab);
        check_u32(res.num_accepted, 5u, "verify_5_num");
        check_vec_i32(res.accepted_tokens, {1, 2, 3, 4, 5}, "verify_5_tokens");
        check_i32(res.bonus_token, 15, "verify_5_bonus");
        check_u32(res.rollback_count, 0u, "verify_5_rollback");
    }

    // Empty draft (depth=0): single target row returns bonus token only.
    {
        const std::vector<int32_t> empty_draft{};
        const auto                 logits = make_one_hot_logits({7}, kVocab);
        const auto                 res    = verify_draft_greedy(empty_draft, logits, kVocab);
        check_u32(res.num_accepted, 0u, "verify_d0_num");
        check_vec_i32(res.accepted_tokens, {}, "verify_d0_tokens");
        check_i32(res.bonus_token, 7, "verify_d0_bonus");
        check_u32(res.rollback_count, 0u, "verify_d0_rollback");
    }

    // Invalid short logits buffer fails closed with bonus_token == -1.
    {
        const std::vector<float> short_logits(3u * kVocab, 0.0f);
        const auto               res = verify_draft_greedy(drafts, short_logits, kVocab);
        check_u32(res.num_accepted, 0u, "verify_short_num");
        check_i32(res.bonus_token, -1, "verify_short_bonus");
    }

    // Non-finite logits are ignored in greedy target selection.
    {
        std::vector<float> logits(2u * kVocab, -std::numeric_limits<float>::infinity());
        logits[0u * kVocab + 3u] = std::numeric_limits<float>::quiet_NaN();
        logits[0u * kVocab + 4u] = 1.0f;
        logits[1u * kVocab + 8u] = 2.0f;
        const std::vector<int32_t> one_draft{4};
        const auto                 res = verify_draft_greedy(one_draft, logits, kVocab);
        check_u32(res.num_accepted, 1u, "verify_nan_num");
        check_i32(res.bonus_token, 8, "verify_nan_bonus");
        check_u32(res.rollback_count, 0u, "verify_nan_rollback");
    }
}

} // namespace

int main() {
    test_defaults_and_parse_config();
    test_choose_draft_depth();
    test_build_draft_input_tokens();
    test_greedy_markov_walk();
    test_verify_draft_greedy();
    if (g_failures != 0) {
        std::cerr << "test_dsv41_mtp FAILED with " << g_failures << " failure(s)\n";
        return 1;
    }
    std::cout << "test_dsv41_mtp PASSED\n";
    return 0;
}
