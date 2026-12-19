// Banz F1 Engine: DeepSeek V4.1 MoE router on FP32 logits with a per-row text or image correction bias.
//
// Per row (the 1214 Gate.forward, model.py:811-829):
//   s[e] = sqrt(softplus(logits[e] * inv_temp))                       (softplus threshold 20, as torch)
//   ids = the top_k experts of s[e] + bias[e], or + bias_vl[e] on image rows
//   w[k] = s[ids[k]] / (sum_k s[ids[k]] + 1e-20) * route_scale          (renorm == 0 or top_k == 1 skips the division)
// The bias only picks experts; the weights come from the unbiased scores.
// Selection follows torch.topk on CUDA: keys rank by their radix order (SortingRadixSelect.cuh), so every NaN ties
// above +inf, and a tie at the cutoff keeps the lower id ("the first seen set", TensorTopK.cu). Non-finite values
// flow as in model.py: a NaN key is picked and makes every weight NaN; a +inf score gives weights NaN, 0, ..., 0;
// a -inf logit scores 0. Taken and padded lanes hold RT_OUT, a key no float maps to, so -inf keys stay eligible.
//
// Tensors (dim 0 fastest):
//   0 logits   F32 [E, N]  gate GEMM output in FP32 (x.float() @ W.float()^T), E <= 512
//   1 bias     F32 [E]     correction bias of text rows
//   2 bias_vl  F32 [E]     correction bias of image rows (read only for rows with is_image != 0)
//   3 is_image I32 [N]     1 inside an image span (unread when use_vl == 0)
//   4 topk_ids I32 [K, N]  selected global expert ids, K = min(top_k, E, 16)
//   5 topk_w   F32 [K, N]  routing weights
// SRFs: top_k (6), inv_temp (1.0f), route_scale (1.5f), use_vl, renorm (1)
// Index space: {N}; one member per row.
#include "tpc_math_safe.h"
#include "banz_dsv4_lanes.h"

#define RT_MAXV 8
#define RT_OUT (-2147483647 - 1)  // INT32_MIN: below the radix key of every float, -inf included
#define RT_NONE 2147483647        // INT32_MAX: no candidate id

typedef struct {
  int64 key[RT_MAXV];      // radix order of s + bias, or RT_OUT once taken or past the last expert
  float64 score[RT_MAXV];  // unbiased scores s
  int64 id;                // the expert taken last, in every lane
  float64 w;               // its unbiased score, in every lane
} rt_row;

static inline int64 rt_ids(int v) { return (int64)read_lane_id_4b_b() + v * 64; }

// CUDA's radix key of a float as a signed INT32 (SortingRadixSelect.cuh: NaN on top, sign-flipped magnitudes),
// so v_i32_max_b ranks keys exactly as torch.topk on CUDA.
static inline int64 rt_radix_key(float64 v) {
  const int64 b = (int64)v_f32_sel_eq_f32_b(v, v, v, (float64)(uint64)0x7FFFFFFFu);
  return v_i32_sel_less_i32_b(b, 0, (int64)((uint64)b ^ 0x7FFFFFFFu), b);
}

// s = sqrt(softplus(x)) with a NaN logit kept NaN (+inf gives +inf and -inf gives 0 through the helpers).
static inline float64 rt_score(float64 x) {
  const float64 s = tpc_sqrt_f32_safe(tpc_softplus_f32_safe(x, 1.0f, 20.0f));
  return v_f32_sel_eq_f32_b(x, x, s, x);
}

#ifdef __TPC__
#define RT_LD_F32(at, t) v_f32_ld_tnsr_b(at, t, 0, SW_L0CS)
static __local__ float64 g_rt_bias[RT_MAXV];
static __local__ float64 g_rt_bias_vl[RT_MAXV];
#else
#define RT_LD_F32(at, t) v_f32_ld_tnsr_b(at, t)
static float64 g_rt_bias[RT_MAXV];
static float64 g_rt_bias_vl[RT_MAXV];
#endif

static inline rt_row rt_scores(tensor logits, int image, int row, int experts, int nvec, float inv_temp) {
  rt_row r;
  for (int v = 0; v < nvec; ++v) {
    const int5 at = {v * 64, row, 0, 0, 0};
    r.score[v] = rt_score(RT_LD_F32(at, logits) * inv_temp);
    const float64 b = image ? g_rt_bias_vl[v] : g_rt_bias[v];
    r.key[v] = v_i32_sel_less_i32_b(rt_ids(v), experts, rt_radix_key(r.score[v] + b), RT_OUT);
  }
  r.id = 0;
  r.w = 0.0f;
  return r;
}

// Takes the best eligible expert (lowest id on a tie) into r.id and r.w and retires its key.
static inline rt_row rt_take(rt_row r, int nvec) {
  int64 m = r.key[0];
  for (int v = 1; v < nvec; ++v) m = v_i32_max_b(m, r.key[v]);
  m = dsv4_all_max_i32(m);
  int64 cand = RT_NONE;
  for (int v = 0; v < nvec; ++v) cand = v_i32_min_b(cand, v_i32_sel_eq_i32_b(r.key[v], m, rt_ids(v), RT_NONE));
  r.id = dsv4_all_min_i32(cand);
  float64 s = 0.0f;
  for (int v = 0; v < nvec; ++v) {
    const int64 ids = rt_ids(v);
    s = s + v_f32_sel_eq_i32_b(ids, r.id, r.score[v], 0.0f);
    r.key[v] = v_i32_sel_eq_i32_b(ids, r.id, RT_OUT, r.key[v]);
  }
  r.w = dsv4_all_add(s);
  return r;
}

static inline void rt_select(rt_row r, tensor ids_out, tensor w_out, int row, int top_k, int nvec, float scale,
                             int renorm) {
  const int64 lane = (int64)read_lane_id_4b_b();
  int64 ids = 0;
  float64 ws = 0.0f, sum = 0.0f;
  for (int k = 0; k < top_k; ++k) {
    r = rt_take(r, nvec);
    sum = sum + r.w;
    ids = v_i32_sel_eq_i32_b(lane, k, r.id, ids);
    ws = v_f32_sel_eq_i32_b(lane, k, r.w, ws);
  }
  if (renorm && top_k > 1) ws = dsv4_div(ws, sum + 1e-20f);
  ws = ws * scale;
  const int5 at = {0, row, 0, 0, 0};
  v_i32_st_tnsr_partial(at, ids_out, ids, (char)(top_k - 1), 0, 0);
  v_f32_st_tnsr_partial(at, w_out, ws, (char)(top_k - 1), 0, 0);
}

void main(tensor logits, tensor bias, tensor bias_vl, tensor is_image, tensor topk_ids, tensor topk_w, int top_k,
          float inv_temp, float route_scale, int use_vl, int renorm) {
  const int5 begin = get_index_space_offset();
  const int5 end = begin + get_index_space_size();
  const int experts = get_dim_size(logits, 0);
  const int rows = get_dim_size(logits, 1);
  const int r_end = end[0] < rows ? end[0] : rows;
  if (begin[0] >= r_end || experts <= 0) return;
  int nvec = (experts + 63) >> 6;
  if (nvec > RT_MAXV) nvec = RT_MAXV;
  for (int v = 0; v < nvec; ++v) {
    const int5 at_b = {v * 64, 0, 0, 0, 0};
    g_rt_bias[v] = v_f32_ld_tnsr_b(at_b, bias);
    if (use_vl) g_rt_bias_vl[v] = v_f32_ld_tnsr_b(at_b, bias_vl);
  }
  const int cap = experts < 16 ? experts : 16;
  const int k = top_k < 1 ? 1 : (top_k > cap ? cap : top_k);
  for (int row = begin[0]; row < r_end; ++row) {
    const int5 at_m = {row, 0, 0, 0, 0};
    const int image = use_vl ? s_i32_ld_g(gen_addr(at_m, is_image)) : 0;
    rt_select(rt_scores(logits, image, row, experts, nvec, inv_temp), topk_ids, topk_w, row, k, nvec,
              route_scale, renorm);
  }
}
