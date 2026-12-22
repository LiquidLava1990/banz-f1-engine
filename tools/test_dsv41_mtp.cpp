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

void test_speculative_tree_generation_and_masks() {
    // Vocab=16, rank=4 with zero pair tables so exact unary logits directly control softmax (p1, p2).
    constexpr uint32_t           kVocab = 16u;
    constexpr uint32_t           kRank  = 4u;
    const std::vector<float>     zeros(kVocab * kRank, 0.0f);
    // Give Branch B a distinct Markov continuation by encoding succ boost on pred[10]->11->12 and pred[2]->3->4->5.
    std::vector<float> pred(kVocab * kRank, 0.0f);
    std::vector<float> succ(kVocab * kRank, 0.0f);
    // Token 10 -> 11 -> 12 -> 13 via dim 0/1/2
    pred[10u * kRank + 0u] = 2.0f; succ[11u * kRank + 0u] = 4.0f;
    pred[11u * kRank + 1u] = 2.0f; succ[12u * kRank + 1u] = 4.0f;
    pred[12u * kRank + 2u] = 2.0f; succ[13u * kRank + 2u] = 4.0f;
    const banz::spec::PairTables tables{pred.data(), succ.data(), kRank, kVocab};

    constexpr uint32_t   kIn    = 4u;
    constexpr uint32_t   kSteps = 5u;
    std::vector<int32_t> ids(kSteps * kIn, 0);
    std::vector<float>   unary(kSteps * kIn, -20.0f);

    MtpConfig cfg{};
    cfg.mode         = MtpMode::Auto;
    cfg.tree_enabled = true;
    cfg.tree_split_p = 0.65f;
    cfg.tree_min_p2  = 0.15f;

    // 1) Depth-0 split: row 0 has top1=2 (logit 1.0) and top2=10 (logit 0.7) -> p1 ~ 0.574 < 0.65, p2 ~ 0.426 >= 0.15.
    {
        ids   = {2, 10, 14, 15,
                 3, 11, 14, 15,
                 4, 12, 14, 15,
                 5, 13, 14, 15,
                 6, 14, 15, 0};
        unary = {1.0f, 0.7f, -20.0f, -20.0f,
                 5.0f, 0.0f, -20.0f, -20.0f,
                 5.0f, 0.0f, -20.0f, -20.0f,
                 5.0f, 0.0f, -20.0f, -20.0f,
                 5.0f, 0.0f, -20.0f, -20.0f};
        const DraftTree t = build_draft_tree_candidates(cfg, tables, ids.data(), unary.data(), kIn, kSteps, 1, 7u, 5u);
        check_bool(t.kind == TreeSplitKind::Depth0, true, "tree_d0_kind");
        check_bool(t.branched(), true, "tree_d0_branched");
        check_u32(t.num_nodes(), 8u, "tree_d0_nodes");
        // Verify tokens: root=1, Branch A=[2,3,4,5], Branch B=[10,11,12] (Markov boosts 10->11->12!).
        std::vector<int32_t> toks;
        for (const TreeNode& nd : t.nodes) toks.push_back(nd.token);
        check_vec_i32(toks, {1, 2, 3, 4, 5, 10, 11, 12}, "tree_d0_tokens");
        // Verify exact 8-bit ancestry masks and packed seq_meta[2] words.
        const uint8_t want_masks[8] = {0x01u, 0x03u, 0x07u, 0x0Fu, 0x1Fu, 0x21u, 0x61u, 0xE1u};
        const uint32_t want_depths[8] = {0u, 1u, 2u, 3u, 4u, 1u, 2u, 3u};
        for (uint32_t r = 0u; r < 8u; ++r) {
            check_u32(t.nodes[r].tree_mask, want_masks[r], "tree_d0_mask");
            check_u32(t.nodes[r].depth, want_depths[r], "tree_d0_depth");
            check_u32(t.meta_words[r], pack_tree_meta(r, want_masks[r]), "tree_d0_meta_word");
        }
    }

    // 2) Depth-1 split: row 0 confident (p1 > 0.99), row 1 split between top1=3 (1.0) and top2=10 (0.7).
    {
        ids   = {2,  9, 14, 15,
                 3, 10, 14, 15,
                 4, 11, 14, 15,
                 5, 12, 14, 15,
                 6, 13, 14, 15};
        unary = {8.0f, 0.0f, -20.0f, -20.0f,
                 1.0f, 0.7f, -20.0f, -20.0f,
                 5.0f, 0.0f, -20.0f, -20.0f,
                 5.0f, 0.0f, -20.0f, -20.0f,
                 5.0f, 0.0f, -20.0f, -20.0f};
        const DraftTree t = build_draft_tree_candidates(cfg, tables, ids.data(), unary.data(), kIn, kSteps, 1, 7u, 5u);
        check_bool(t.kind == TreeSplitKind::Depth1, true, "tree_d1_kind");
        check_u32(t.num_nodes(), 8u, "tree_d1_nodes");
        std::vector<int32_t> toks;
        for (const TreeNode& nd : t.nodes) toks.push_back(nd.token);
        check_vec_i32(toks, {1, 2, 3, 4, 5, 10, 11, 12}, "tree_d1_tokens");
        const uint8_t  want_masks[8]  = {0x01u, 0x03u, 0x07u, 0x0Fu, 0x1Fu, 0x23u, 0x63u, 0xE3u};
        const uint32_t want_depths[8] = {0u, 1u, 2u, 3u, 4u, 2u, 3u, 4u};
        for (uint32_t r = 0u; r < 8u; ++r) {
            check_u32(t.nodes[r].tree_mask, want_masks[r], "tree_d1_mask");
            check_u32(t.nodes[r].depth, want_depths[r], "tree_d1_depth");
        }
    }

    // 3) High-confidence linear chain: p1 > 0.99 at both depth 0 and depth 1 -> stays linear (b=6).
    {
        ids   = {2, 9, 14, 15,
                 3, 9, 14, 15,
                 4, 9, 14, 15,
                 5, 9, 14, 15,
                 6, 9, 14, 15};
        unary = {8.0f, 0.0f, -20.0f, -20.0f,
                 8.0f, 0.0f, -20.0f, -20.0f,
                 8.0f, 0.0f, -20.0f, -20.0f,
                 8.0f, 0.0f, -20.0f, -20.0f,
                 8.0f, 0.0f, -20.0f, -20.0f};
        const DraftTree t = build_draft_tree_candidates(cfg, tables, ids.data(), unary.data(), kIn, kSteps, 1, 7u, 5u);
        check_bool(t.kind == TreeSplitKind::Linear, true, "tree_lin_kind");
        check_bool(t.branched(), false, "tree_lin_not_branched");
        check_u32(t.num_nodes(), 6u, "tree_lin_nodes");
        std::vector<int32_t> toks;
        for (const TreeNode& nd : t.nodes) toks.push_back(nd.token);
        check_vec_i32(toks, {1, 2, 3, 4, 5, 6}, "tree_lin_tokens");
    }
}

void test_speculative_tree_verify_branch_a_and_b() {
    // Build explicit Depth0 8-node tree: 0(1) -> A[1(2)->2(3)->3(4)->4(5)], B[5(10)->6(11)->7(12)].
    DraftTree d0{};
    d0.kind  = TreeSplitKind::Depth0;
    d0.nodes = {
        {1, -1, 0u, 0u},  // 0: root
        {2,  0, 1u, 0u},  // 1: A0
        {3,  1, 2u, 0u},  // 2: A1
        {4,  2, 3u, 0u},  // 3: A2
        {5,  3, 4u, 0u},  // 4: A3
        {10, 0, 1u, 0u},  // 5: B0
        {11, 5, 2u, 0u},  // 6: B1
        {12, 6, 3u, 0u},  // 7: B2
    };
    compute_tree_masks(d0);

    // Case A: Branch A wins (3 drafts accepted: 2,3,4; bonus=9 at node 3) -> ZERO KV copy!
    {
        const std::vector<int32_t> target{2, 3, 4, 9, 99, 11, 12, 13};
        const TreeVerifyResult     res = verify_draft_tree_greedy_tokens(d0, target);
        check_u32(res.num_accepted, 3u, "tree_a_accepted");
        check_vec_i32(res.accepted_tokens, {2, 3, 4}, "tree_a_tokens");
        check_i32(res.bonus_token, 9, "tree_a_bonus");
        check_u32(res.rollback_count, 4u, "tree_a_rollback");
        check_bool(res.needs_kv_copy, false, "tree_a_zero_copy");
        check_u32(static_cast<uint32_t>(res.kv_copies.size()), 0u, "tree_a_copy_count");
        check_u32(static_cast<uint32_t>(res.win_nodes.size()), 4u, "tree_a_win_nodes_len");
        check_u32(res.win_nodes[3], 3u, "tree_a_win_last");
    }

    // Case B: Branch B wins all 3 drafts (10,11,12; bonus=15 at node 7) -> exact compaction moves 5->1, 6->2, 7->3!
    {
        const std::vector<int32_t> target{10, 3, 4, 5, 6, 11, 12, 15};
        const TreeVerifyResult     res = verify_draft_tree_greedy_tokens(d0, target);
        check_u32(res.num_accepted, 3u, "tree_b_accepted");
        check_vec_i32(res.accepted_tokens, {10, 11, 12}, "tree_b_tokens");
        check_i32(res.bonus_token, 15, "tree_b_bonus");
        check_u32(res.rollback_count, 4u, "tree_b_rollback");
        check_bool(res.needs_kv_copy, true, "tree_b_needs_copy");
        check_u32(static_cast<uint32_t>(res.kv_copies.size()), 3u, "tree_b_copy_count");
        if (res.kv_copies.size() == 3u) {
            check_u32(res.kv_copies[0].src_node, 5u, "tree_b_mv0_src");
            check_u32(res.kv_copies[0].dst_slot, 1u, "tree_b_mv0_dst");
            check_u32(res.kv_copies[1].src_node, 6u, "tree_b_mv1_src");
            check_u32(res.kv_copies[1].dst_slot, 2u, "tree_b_mv1_dst");
            check_u32(res.kv_copies[2].src_node, 7u, "tree_b_mv2_src");
            check_u32(res.kv_copies[2].dst_slot, 3u, "tree_b_mv2_dst");
        }
    }

    // Case C: Depth-1 split where Branch B wins -> node 0 & 1 stay contiguous, copies 5->2, 6->3, 7->4!
    {
        DraftTree d1{};
        d1.kind  = TreeSplitKind::Depth1;
        d1.nodes = {
            {1, -1, 0u, 0u},
            {2,  0, 1u, 0u},
            {3,  1, 2u, 0u},
            {4,  2, 3u, 0u},
            {5,  3, 4u, 0u},
            {10, 1, 2u, 0u},
            {11, 5, 3u, 0u},
            {12, 6, 4u, 0u},
        };
        compute_tree_masks(d1);
        const std::vector<int32_t> target{2, 10, 4, 5, 6, 11, 12, 20};
        const TreeVerifyResult     res = verify_draft_tree_greedy_tokens(d1, target);
        check_u32(res.num_accepted, 4u, "tree_d1_b_accepted");
        check_vec_i32(res.accepted_tokens, {2, 10, 11, 12}, "tree_d1_b_tokens");
        check_i32(res.bonus_token, 20, "tree_d1_b_bonus");
        check_bool(res.needs_kv_copy, true, "tree_d1_b_needs_copy");
        check_u32(static_cast<uint32_t>(res.kv_copies.size()), 3u, "tree_d1_b_copy_count");
        if (res.kv_copies.size() == 3u) {
            check_u32(res.kv_copies[0].src_node, 5u, "tree_d1_b_mv0_src");
            check_u32(res.kv_copies[0].dst_slot, 2u, "tree_d1_b_mv0_dst");
            check_u32(res.kv_copies[1].src_node, 6u, "tree_d1_b_mv1_src");
            check_u32(res.kv_copies[1].dst_slot, 3u, "tree_d1_b_mv1_dst");
            check_u32(res.kv_copies[2].src_node, 7u, "tree_d1_b_mv2_src");
            check_u32(res.kv_copies[2].dst_slot, 4u, "tree_d1_b_mv2_dst");
        }
    }

    // Case D: Sampled lossless tree verification matches greedy identically on one-hot p_rows.
    {
        std::vector<banz::spec::SparseDist> p_rows(8u);
        const int32_t                       winners[8] = {10, 3, 4, 5, 6, 11, 12, 15};
        for (size_t i = 0u; i < 8u; ++i) {
            p_rows[i].ids   = {winners[i]};
            p_rows[i].probs = {1.0};
        }
        const TreeVerifyResult res = verify_draft_tree_sampled(d0, p_rows, banz::spec::DrawKey{42u, 7u}, 100u);
        check_u32(res.num_accepted, 3u, "tree_sampled_b_accepted");
        check_vec_i32(res.accepted_tokens, {10, 11, 12}, "tree_sampled_b_tokens");
        check_i32(res.bonus_token, 15, "tree_sampled_b_bonus");
        check_bool(res.needs_kv_copy, true, "tree_sampled_b_needs_copy");
    }
}

void test_conf_gated_budget_redistribution() {
    // B=24 slots inside b=96: 12 low-confidence slots stop at k=1 (P_cum[1]=0.08 < 0.12),
    // freeing 24 rows that are redistributed to 12 high-confidence slots (P_cum >= 0.35 -> k=5), total rows == 96!
    const std::vector<float> low_cum{0.35f, 0.08f, 0.02f, 0.01f, 0.004f};
    const std::vector<float> high_cum{0.95f, 0.90f, 0.82f, 0.72f, 0.60f};
    std::vector<SlotConfBudgetInput> slots(24u);
    for (size_t i = 0u; i < 12u; ++i) slots[i] = SlotConfBudgetInput{3u, 5u, low_cum};
    for (size_t i = 12u; i < 24u; ++i) slots[i] = SlotConfBudgetInput{3u, 5u, high_cum};

    const std::vector<uint32_t> ks = redistribute_conf_gated_depths(slots, 96u, 0.12f, 0.35f);
    check_u32(static_cast<uint32_t>(ks.size()), 24u, "conf_b24_size");
    uint32_t total_rows = 24u;
    for (size_t i = 0u; i < 12u; ++i) {
        check_u32(ks[i], 1u, "conf_b24_low_pruned_to_1");
        total_rows += ks[i];
    }
    for (size_t i = 12u; i < 24u; ++i) {
        check_u32(ks[i], 5u, "conf_b24_high_promoted_to_5");
        total_rows += ks[i];
    }
    check_bool(total_rows <= 96u, true, "conf_b24_within_96");
    check_u32(total_rows, 96u, "conf_b24_exact_96");

    // Verify bucket-capped pre-draft planner keeps B=24 total draft rows <= 72 (not 120) and B=16 in b=64 <= 48!
    {
        const std::vector<uint32_t> base24(24u, 3u);
        const std::vector<uint32_t> max24(24u, 5u);
        std::vector<double>         priors24(24u, 0.5);
        for (size_t i = 0u; i < 12u; ++i) priors24[i] = 0.10;
        for (size_t i = 12u; i < 24u; ++i) priors24[i] = 0.85;
        const auto caps24 = plan_bucket_capped_draft_depths(base24, max24, priors24, 96u, true);
        uint32_t   sum24  = 0u;
        for (uint32_t d : caps24) sum24 += d;
        check_bool(sum24 <= 72u, true, "draft_cap_b24_le_72");
        check_u32(caps24[0], 1u, "draft_cap_b24_low_slot_1");
        check_u32(caps24[12], 5u, "draft_cap_b24_high_slot_5");

        const std::vector<uint32_t> base16(16u, 3u);
        const std::vector<uint32_t> max16(16u, 5u);
        const std::vector<double>   priors16(16u, 0.5);
        const auto caps16 = plan_bucket_capped_draft_depths(base16, max16, priors16, 64u, false);
        uint32_t   sum16  = 0u;
        for (uint32_t d : caps16) sum16 += d;
        check_u32(sum16, 48u, "draft_cap_b16_exact_48");
    }
}

} // namespace

int main() {
    test_defaults_and_parse_config();
    test_choose_draft_depth();
    test_build_draft_input_tokens();
    test_greedy_markov_walk();
    test_verify_draft_greedy();
    test_speculative_tree_generation_and_masks();
    test_speculative_tree_verify_branch_a_and_b();
    test_conf_gated_budget_redistribution();
    if (g_failures != 0) {
        std::cerr << "test_dsv41_mtp FAILED with " << g_failures << " failure(s)\n";
        return 1;
    }
    std::cout << "test_dsv41_mtp PASSED\n";
    return 0;
}
