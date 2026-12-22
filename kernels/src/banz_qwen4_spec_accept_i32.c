// SPDX-License-Identifier: Apache-2.0
// On-Device Greedy Speculative Accept, CoW Slot Selector & DFlash2 Metadata Writer
// (`kernels/src/banz_qwen4_spec_accept_i32.c`, Wave-3 wide-K up to blk=16).
//
// Backward-compatible dual-layout control block (`ctrl_in`):
//   - ABI v1 (`dim0 >= 28`, `dim0 < 44`, max_blk = 8):
//       [12..19] cand_ssm_slots[0..7]
//       [20..27] cand_conv_slots[0..7]
//   - ABI v2 (`dim0 >= 44`, max_blk = 16):
//       [12..27] cand_ssm_slots[0..15]
//       [28..43] cand_conv_slots[0..15]
//
// Single-TPC scalar SPU kernel (`grid = {1, 1, 1}`, `box = {1, 1, 1}`).
// Hardware Hygiene: `.text < 16 KiB`, `.rodata == 0 B`, `.tpc_metadata[4] == 0x00` (0 SFU LUTs),
// 0 VLM spills, explicit `cache_invalidate(SW_D | SW_RST_D_PREF)` on entry and `cache_flush(0)` on exit.

#define Q4_ACCEPT_ABI_VERSION    2
#define Q4_ACCEPT_MAX_BLK_V1     8
#define Q4_ACCEPT_MAX_BLK_V2     16
#define Q4_ACCEPT_FLAG_EOS       (1 << 0)
#define Q4_ACCEPT_FLAG_BUDGET    (1 << 1)

#define Q4_STOP_NONE             0
#define Q4_STOP_EOS              1
#define Q4_STOP_BUDGET           2
#define Q4_STOP_INVALID          3

static inline int q4_acc_imin(int a, int b) { return a < b ? a : b; }

static inline int5 q4_acc_c1(int x) {
  int5 c = {x, 0, 0, 0, 0};
  return c;
}

static inline int5 q4_acc_c2(int x, int y) {
  int5 c = {x, y, 0, 0, 0};
  return c;
}

static inline int q4_acc_ld(tensor t, int x) {
  return s_i32_ld_g(gen_addr(q4_acc_c1(x), t));
}

static inline void q4_acc_st(tensor t, int x, int v) {
  s_i32_st_g(gen_addr(q4_acc_c1(x), t), v);
}

static inline void q4_acc_st2(tensor t, int x, int y, int v) {
  s_i32_st_g(gen_addr(q4_acc_c2(x, y), t), v);
}

static inline int q4_acc_is_eos(int tok, int e0, int e1, int e2, int e3) {
  return ((e0 >= 0 && tok == e0) ||
          (e1 >= 0 && tok == e1) ||
          (e2 >= 0 && tok == e2) ||
          (e3 >= 0 && tok == e3))
             ? 1
             : 0;
}

// Row r's drawn token: samp_tok holds the id itself, or its rank among the row's 64 candidates.
static inline int q4_acc_tok(tensor samp_tok, tensor cand_ids, int mapped, int r) {
  const int t = q4_acc_ld(samp_tok, r);
  if (mapped == 0 || t < 0) return t;
  return (t < 64) ? s_i32_ld_g(gen_addr(q4_acc_c2(t, r), cand_ids)) : -1;
}

void main(tensor verify_ids,
          tensor samp_tok,
          tensor ctrl_in,
          tensor accept_out,
          tensor df2_meta_out,
          tensor df2_pos_out,
          tensor df2_ids_out,
          tensor df2_bonus_out,
          tensor df2_cpos_out,
          tensor dev_cow_out,
          tensor cand_ids,
          int vocab_size,
          int cand_mapped) {
  const int5 beg = get_index_space_offset();
  if (beg[0] != 0 || beg[1] != 0 || beg[2] != 0) return;

  cache_invalidate(SW_D | SW_RST_D_PREF);

  const int ctrl_dim0 = (int)get_dim_size(ctrl_in, 0);
  if (ctrl_dim0 < 28 ||
      (int)get_dim_size(accept_out, 0) < 16 ||
      (int)get_dim_size(df2_meta_out, 0) < 4 ||
      (int)get_dim_size(dev_cow_out, 0) < 4) {
    return;
  }

  const int wide_ctrl   = (ctrl_dim0 >= 44) ? 1 : 0;
  const int max_blk_cap = (wide_ctrl != 0) ? Q4_ACCEPT_MAX_BLK_V2 : Q4_ACCEPT_MAX_BLK_V1;
  const int conv_base   = (wide_ctrl != 0) ? 28 : 20;

  const int old_pos       = q4_acc_ld(ctrl_in, 0);
  const int rem_budget    = q4_acc_ld(ctrl_in, 1);
  const int eos0          = q4_acc_ld(ctrl_in, 2);
  const int eos1          = q4_acc_ld(ctrl_in, 3);
  const int eos2          = q4_acc_ld(ctrl_in, 4);
  const int eos3          = q4_acc_ld(ctrl_in, 5);
  const int cur_ssm_slot  = q4_acc_ld(ctrl_in, 6);
  const int cur_conv_slot = q4_acc_ld(ctrl_in, 7);
  const int max_kv_pos    = q4_acc_ld(ctrl_in, 8);
  const int mask_tok_id   = q4_acc_ld(ctrl_in, 9);
  const int req_blk       = q4_acc_ld(ctrl_in, 10);
  const int flags         = q4_acc_ld(ctrl_in, 11);

  int blk = q4_acc_imin(req_blk, max_blk_cap);
  blk = q4_acc_imin(blk, (int)get_dim_size(verify_ids, 0));
  blk = q4_acc_imin(blk, (int)get_dim_size(samp_tok, 0));
  blk = q4_acc_imin(blk, (int)get_dim_size(df2_meta_out, 1));
  blk = q4_acc_imin(blk, (int)get_dim_size(df2_pos_out, 0));
  blk = q4_acc_imin(blk, (int)get_dim_size(df2_ids_out, 0));
  if (blk <= 0) return;
  if (cand_mapped != 0 && ((int)get_dim_size(cand_ids, 0) < 64 || (int)get_dim_size(cand_ids, 1) < blk)) return;

  const int check_eos    = ((flags & Q4_ACCEPT_FLAG_EOS) != 0) ? 1 : 0;
  const int check_budget = ((flags & Q4_ACCEPT_FLAG_BUDGET) != 0) ? 1 : 0;
  const int vlim         = (vocab_size > 0) ? vocab_size : 248320;

  int raw_acc = 1;
#ifdef __clang__
  #pragma clang loop unroll(disable)
#endif
  for (int r = 0; r + 1 < blk; ++r) {
    const int t_tok = q4_acc_tok(samp_tok, cand_ids, cand_mapped, r);
    const int v_tok = q4_acc_ld(verify_ids, r + 1);
    if (t_tok >= 0 && t_tok < vlim && t_tok == v_tok) {
      ++raw_acc;
    } else {
      break;
    }
  }
  const int raw_bonus = q4_acc_tok(samp_tok, cand_ids, cand_mapped, raw_acc - 1);

  int acc         = 1;
  int bonus       = raw_bonus;
  int stop_reason = Q4_STOP_NONE;
  int emitted_cnt = 0;

#ifdef __clang__
  #pragma clang loop unroll(disable)
#endif
  for (int k = 1; k <= raw_acc; ++k) {
    const int tok = q4_acc_tok(samp_tok, cand_ids, cand_mapped, k - 1);
    acc         = k;
    bonus       = tok;
    emitted_cnt = k;
    if (tok < 0 || tok >= vlim) {
      stop_reason = Q4_STOP_INVALID;
      break;
    }
    if (check_eos != 0 && q4_acc_is_eos(tok, eos0, eos1, eos2, eos3) != 0) {
      stop_reason = Q4_STOP_EOS;
      break;
    }
    if (check_budget != 0 && rem_budget > 0 && emitted_cnt >= rem_budget) {
      stop_reason = Q4_STOP_BUDGET;
      break;
    }
  }

  const int new_pos = old_pos + acc;

  int sel_ssm_slot  = q4_acc_ld(ctrl_in, 12 + (acc - 1));
  int sel_conv_slot = q4_acc_ld(ctrl_in, conv_base + (acc - 1));
  if (sel_ssm_slot < 0) {
    sel_ssm_slot = cur_ssm_slot;
    stop_reason  = Q4_STOP_INVALID;
  }
  if (sel_conv_slot < 0) {
    sel_conv_slot = cur_conv_slot;
    stop_reason   = Q4_STOP_INVALID;
  }

  const int next_fits  = (new_pos >= 0 && new_pos + blk <= max_kv_pos) ? 1 : 0;
  const int next_valid = (stop_reason == Q4_STOP_NONE && next_fits != 0) ? 1 : 0;

  int safe_p = new_pos;
  if (safe_p < 0) safe_p = 0;
  if (max_kv_pos >= blk && safe_p + blk > max_kv_pos) {
    safe_p = max_kv_pos - blk;
  }
  const int safe_bonus = (bonus >= 0 && bonus < vlim) ? bonus : 0;

  q4_acc_st(accept_out, 0,  Q4_ACCEPT_ABI_VERSION);
  q4_acc_st(accept_out, 1,  acc);
  q4_acc_st(accept_out, 2,  bonus);
  q4_acc_st(accept_out, 3,  new_pos);
  q4_acc_st(accept_out, 4,  sel_ssm_slot);
  q4_acc_st(accept_out, 5,  sel_conv_slot);
  q4_acc_st(accept_out, 6,  stop_reason);
  q4_acc_st(accept_out, 7,  next_valid);
  q4_acc_st(accept_out, 8,  emitted_cnt);
  q4_acc_st(accept_out, 9,  acc);
  q4_acc_st(accept_out, 10, raw_acc);
  q4_acc_st(accept_out, 11, raw_bonus);
  q4_acc_st(accept_out, 12, 0);
  q4_acc_st(accept_out, 13, 0);
  q4_acc_st(accept_out, 14, 0);
  q4_acc_st(accept_out, 15, 0);

  q4_acc_st(dev_cow_out, 0, sel_ssm_slot);
  q4_acc_st(dev_cow_out, 1, sel_conv_slot);
  q4_acc_st(dev_cow_out, 2, new_pos);
  q4_acc_st(dev_cow_out, 3, acc);

  q4_acc_st(df2_bonus_out, 0, safe_bonus);
  q4_acc_st(df2_cpos_out,  0, safe_p);

#ifdef __clang__
  #pragma clang loop unroll(disable)
#endif
  for (int r = 0; r < blk; ++r) {
    q4_acc_st2(df2_meta_out, 0, r, safe_p + blk);
    q4_acc_st2(df2_meta_out, 1, r, safe_p + r);
    q4_acc_st2(df2_meta_out, 2, r, 0);
    q4_acc_st2(df2_meta_out, 3, r, 0);
    q4_acc_st(df2_pos_out, r, safe_p + r);
    q4_acc_st(df2_ids_out, r, (r == 0) ? safe_bonus : mask_tok_id);
  }

  cache_flush(0);
}
