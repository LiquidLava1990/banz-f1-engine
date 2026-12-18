// Banz F1 Engine: DeepSeek V4.1 Flash 1214 token-sorted sparse dispatch of one rank's routed experts, any TP.
//
// The rank owns L local expert slots (L = 384 / tp: 96 at TP4, 48 at TP8). Which global experts it owns comes from
// the pack's own placement (the TOC names of this rank's expert tensors), passed as `owner` (global id -> local slot
// or -1); the kernel never assumes e % tp. For the picks ids[k, n] and weights w[k, n] of banz_dsv4_router_f32 it
// packs every pick this rank owns into rows grouped by local slot (ascending) and, inside a slot, by token
// (ascending): the order of model.py MoE.forward's `torch.where(indices == i)` (model.py:899-901). Then
//   - the expert GEMMs run on rows seg[l] .. seg[l + 1] - 1 of slot l only (sparse: idle experts cost nothing),
//   - banz_dsv4_swiglu_q32_bf16 takes row_w as its per row route weight (the weight goes in before w2, :850-852),
//   - banz_dsv4_moe_combine_f32 mode 0 reads slot_row (-1 for picks another rank owns) and sums each token's rows
//     in ascending expert id into FP32 y before the FP32 all-reduce (:902-905).
// Rows seg[L] .. Rcap - 1 are padding: row_tok -1 and row_w 0, so a launch sized to Rcap = K * N is always safe.
//
// Tensors (dim 0 fastest):
//   0 topk_ids I32 [K, N]    1 topk_w F32 [K, N]    2 owner I32 [E]
//   3 seg      I32 [L + 1]   4 row_tok I32 [Rcap]   5 row_w F32 [Rcap]   6 slot_row I32 [K, N]
// SRFs: top_k (K), n_local (L, 1..DSP_MAX_L).
// Index space {1}: one member; scalar code with the running row of each slot in scalar local memory.

#define DSP_MAX_L 128

static __local__ int g_dsp_pos[DSP_MAX_L];

static inline int dsp_owner(tensor topk_ids, tensor owner, const int k, const int n) {
  const int5 at = {k, n, 0, 0, 0};
  const int e = s_i32_ld_g(gen_addr(at, topk_ids));
  if (e < 0 || e >= (int)get_dim_size(owner, 0)) return -1;
  const int5 oe = {e, 0, 0, 0, 0};
  return s_i32_ld_g(gen_addr(oe, owner));
}

static inline void dsp_count(tensor topk_ids, tensor owner, const int top_k, const int tokens, const int n_local) {
  for (int l = 0; l < n_local; ++l) g_dsp_pos[l] = 0;
  for (int n = 0; n < tokens; ++n) {
    for (int k = 0; k < top_k; ++k) {
      const int l = dsp_owner(topk_ids, owner, k, n);
      if (l >= 0 && l < n_local) g_dsp_pos[l] += 1;
    }
  }
}

// Exclusive prefix: seg[l] = first row of slot l, seg[L] = rows used; the running rows start at seg[l].
static inline int dsp_offsets(tensor seg, const int n_local) {
  int run = 0;
  for (int l = 0; l < n_local; ++l) {
    const int c = g_dsp_pos[l];
    const int5 at = {l, 0, 0, 0, 0};
    s_i32_st_g(gen_addr(at, seg), run);
    g_dsp_pos[l] = run;
    run += c;
  }
  const int5 last = {n_local, 0, 0, 0, 0};
  s_i32_st_g(gen_addr(last, seg), run);
  return run;
}

static inline void dsp_place(tensor topk_ids, tensor topk_w, tensor owner, tensor row_tok, tensor row_w,
                             tensor slot_row, const int top_k, const int tokens, const int n_local) {
  for (int n = 0; n < tokens; ++n) {
    for (int k = 0; k < top_k; ++k) {
      const int l = dsp_owner(topk_ids, owner, k, n);
      const int5 at = {k, n, 0, 0, 0};
      if (l < 0 || l >= n_local) {
        s_i32_st_g(gen_addr(at, slot_row), -1);
        continue;
      }
      const int row = g_dsp_pos[l];
      g_dsp_pos[l] = row + 1;
      const int5 rt = {row, 0, 0, 0, 0};
      s_i32_st_g(gen_addr(rt, row_tok), n);
      s_f32_st_g(gen_addr(rt, row_w), s_f32_ld_g(gen_addr(at, topk_w)));
      s_i32_st_g(gen_addr(at, slot_row), row);
    }
  }
}

static inline void dsp_pad(tensor row_tok, tensor row_w, const int used) {
  const int cap = (int)get_dim_size(row_tok, 0);
  for (int r = used; r < cap; ++r) {
    const int5 rt = {r, 0, 0, 0, 0};
    s_i32_st_g(gen_addr(rt, row_tok), -1);
    s_f32_st_g(gen_addr(rt, row_w), 0.0f);
  }
}

void main(tensor topk_ids, tensor topk_w, tensor owner, tensor seg, tensor row_tok, tensor row_w, tensor slot_row,
          int top_k, int n_local) {
  const int5 lo = get_index_space_offset();
  if (lo[0] != 0 || top_k < 1 || n_local < 1 || n_local > DSP_MAX_L) return;
  const int tokens = (int)get_dim_size(topk_ids, 1);
  dsp_count(topk_ids, owner, top_k, tokens, n_local);
  const int used = dsp_offsets(seg, n_local);
  dsp_place(topk_ids, topk_w, owner, row_tok, row_w, slot_row, top_k, tokens, n_local);
  dsp_pad(row_tok, row_w, used);
}
