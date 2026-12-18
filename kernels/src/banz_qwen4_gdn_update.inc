// SPDX-License-Identifier: Apache-2.0
// One recurrent update for the current eight rows. Included in both loops
// so the decode specialization keeps the same arithmetic and output packing.
const float64 dec = g_md[ci];
#ifndef BANZ_GDN_TILE4
const float64 k0 = g_mk[ci], k1 = g_mk[GMEGA24_CHUNK + ci];
#endif
h0a *= dec; h0b *= dec; p0a *= dec; p0b *= dec;
h1a *= dec; h1b *= dec; p1a *= dec; p1b *= dec;
h2a *= dec; h2b *= dec; p2a *= dec; p2b *= dec;
h3a *= dec; h3b *= dec; p3a *= dec; p3b *= dec;

// --- Unrolled Pass 0: p = h @ k, d = (v - p) * beta, h += d * k, optional store ---
#ifdef BANZ_GDN_TILE4
#define BANZ_TILE4_PAIR(x) (float128){ \
    banz_tile4_dot(h0a,h0b,h1a,h1b,h2a,h2b,h3a,h3b,x,m4,m2,m1), \
    banz_tile4_dot(p0a,p0b,p1a,p1b,p2a,p2b,p3a,p3b,x,m4,m2,m1)}
const float128 rp_k = BANZ_TILE4_PAIR(tile_k);
#else
const float128 rp_k = gmega24_dot8_pair(
    h0a, h0b, h1a, h1b, h2a, h2b, h3a, h3b,
    p0a, p0b, p1a, p1b, p2a, p2b, p3a, p3b,
    k0, k1, m4, m2, m1);
#endif
const int oi = (vh << 4) + ci;
const float64 v_dg  = gmega24_bcast_dg_var(g_mv[oi], dg);
const float64 v_sw  = v_f32_mov_group_b(v_dg, 0xFFFFFFFFu, GMEGA24_SWAP_GRP, v_dg);
const float64 v_sel = (j8 != 0) ? v_sw : v_dg;
const float64 v4_a  = v_f32_shuffle_b(v_sel, m_v0123, 0, v_sel);
const float64 v4_b  = v_f32_shuffle_b(v_sel, m_v4567, 0, v_sel);
const float64 bet   = g_mb[ci];
const float64 src_a = (v4_a - rp_k.v1) * bet;
const float64 src_b = (v4_b - rp_k.v2) * bet;

#ifdef BANZ_GDN_TILE4
#define BANZ_TILE4_UPDATE(a,b,j,src) do { \
    (a) = v_f32_mac_b(tile_k[2*(j)], src, a, 0); \
    (b) = v_f32_mac_b(tile_k[2*(j)+1], src, b, 0); \
} while (0)
BANZ_TILE4_UPDATE(h0a,h0b,0,src_a);
BANZ_TILE4_UPDATE(p0a,p0b,0,src_b);
BANZ_TILE4_UPDATE(h1a,h1b,1,src_a);
BANZ_TILE4_UPDATE(p1a,p1b,1,src_b);
BANZ_TILE4_UPDATE(h2a,h2b,2,src_a);
BANZ_TILE4_UPDATE(p2a,p2b,2,src_b);
BANZ_TILE4_UPDATE(h3a,h3b,3,src_a);
BANZ_TILE4_UPDATE(p3a,p3b,3,src_b);
#undef BANZ_TILE4_UPDATE
#else
// 2-pair staggered broadcasts (4 VRFs peak instead of 8 -> 0 VRF spills, 0 RAW stalls!).
const float64 a0 = v_f32_mov_dual_group_all_b(src_a, 0xFFFFFFFFu, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), src_a);
const float64 b0 = v_f32_mov_dual_group_all_b(src_b, 0xFFFFFFFFu, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), src_b);
const float64 a1 = v_f32_mov_dual_group_all_b(src_a, 0xFFFFFFFFu, 1, 1, 1, 1, MkWrA(3, 3, 3, 3), src_a);
const float64 b1 = v_f32_mov_dual_group_all_b(src_b, 0xFFFFFFFFu, 1, 1, 1, 1, MkWrA(3, 3, 3, 3), src_b);
h0a = v_f32_mac_b(k0, a0, h0a, 0); h0b = v_f32_mac_b(k1, a0, h0b, 0);
p0a = v_f32_mac_b(k0, b0, p0a, 0); p0b = v_f32_mac_b(k1, b0, p0b, 0);
h1a = v_f32_mac_b(k0, a1, h1a, 0); h1b = v_f32_mac_b(k1, a1, h1b, 0);
p1a = v_f32_mac_b(k0, b1, p1a, 0); p1b = v_f32_mac_b(k1, b1, p1b, 0);

const float64 a2 = v_f32_mov_dual_group_all_b(src_a, 0xFFFFFFFFu, 2, 2, 2, 2, MkWrA(3, 3, 3, 3), src_a);
const float64 b2 = v_f32_mov_dual_group_all_b(src_b, 0xFFFFFFFFu, 2, 2, 2, 2, MkWrA(3, 3, 3, 3), src_b);
const float64 a3 = v_f32_mov_dual_group_all_b(src_a, 0xFFFFFFFFu, 3, 3, 3, 3, MkWrA(3, 3, 3, 3), src_a);
const float64 b3 = v_f32_mov_dual_group_all_b(src_b, 0xFFFFFFFFu, 3, 3, 3, 3, MkWrA(3, 3, 3, 3), src_b);
h2a = v_f32_mac_b(k0, a2, h2a, 0); h2b = v_f32_mac_b(k1, a2, h2b, 0);
p2a = v_f32_mac_b(k0, b2, p2a, 0); p2b = v_f32_mac_b(k1, b2, p2b, 0);
h3a = v_f32_mac_b(k0, a3, h3a, 0); h3b = v_f32_mac_b(k1, a3, h3b, 0);
p3a = v_f32_mac_b(k0, b3, p3a, 0); p3b = v_f32_mac_b(k1, b3, p3b, 0);
#endif

// Fast store: 0 wasted loop iterations on cow_mode==0/1, full -1 Lazy-Commit skip!
#ifdef BANZ_GDN_CANONICAL_STEP
{
    const int ds = slot;
#else
const int ds0 = (cow_mode != 0) ? g_mcow_gdn[ci] : ((ci + 1 == c_len) ? slot : -1);
const int ds1 = (cow_mode == 2 && (ci + 1 == c_len) && slot != ds0) ? slot : -1;
const int n_wr = (ds1 >= 0) ? 2 : 1;
#pragma clang loop unroll(disable)
for (int wj = 0; wj < n_wr; ++wj) {
  const int ds = (wj == 0) ? ds0 : ds1;
  if (ds >= 0) {
#endif
#ifdef BANZ_GDN_TILE4
    int5 cs0 = {0, rb, hv, ds, 0};
    v_f32_st_tnsr(cs0, ssm_state, h0a, 0);
    int5 cs1 = {64, rb, hv, ds, 0};
    v_f32_st_tnsr(cs1, ssm_state, h0b, 0);
    BANZ_TILE4_STORE_NEXT(ssm_state, cs0, cs1, h1a, h1b);
    BANZ_TILE4_STORE_NEXT(ssm_state, cs0, cs1, h2a, h2b);
    BANZ_TILE4_STORE_NEXT(ssm_state, cs0, cs1, h3a, h3b);
    BANZ_TILE4_STORE_NEXT(ssm_state, cs0, cs1, p0a, p0b);
    BANZ_TILE4_STORE_NEXT(ssm_state, cs0, cs1, p1a, p1b);
    BANZ_TILE4_STORE_NEXT(ssm_state, cs0, cs1, p2a, p2b);
    BANZ_TILE4_STORE_NEXT(ssm_state, cs0, cs1, p3a, p3b);
#else
    int5 cs = {0, rb, hv, ds, 0};
    v_f32_st_tnsr(cs, ssm_state, h0a, 0); cs[0] = 64;
    v_f32_st_tnsr(cs, ssm_state, h0b, 0); cs[0] = 0; cs[1] += 1;
    v_f32_st_tnsr(cs, ssm_state, h1a, 0); cs[0] = 64;
    v_f32_st_tnsr(cs, ssm_state, h1b, 0); cs[0] = 0; cs[1] += 1;
    v_f32_st_tnsr(cs, ssm_state, h2a, 0); cs[0] = 64;
    v_f32_st_tnsr(cs, ssm_state, h2b, 0); cs[0] = 0; cs[1] += 1;
    v_f32_st_tnsr(cs, ssm_state, h3a, 0); cs[0] = 64;
    v_f32_st_tnsr(cs, ssm_state, h3b, 0); cs[0] = 0; cs[1] += 1;
    v_f32_st_tnsr(cs, ssm_state, p0a, 0); cs[0] = 64;
    v_f32_st_tnsr(cs, ssm_state, p0b, 0); cs[0] = 0; cs[1] += 1;
    v_f32_st_tnsr(cs, ssm_state, p1a, 0); cs[0] = 64;
    v_f32_st_tnsr(cs, ssm_state, p1b, 0); cs[0] = 0; cs[1] += 1;
    v_f32_st_tnsr(cs, ssm_state, p2a, 0); cs[0] = 64;
    v_f32_st_tnsr(cs, ssm_state, p2b, 0); cs[0] = 0; cs[1] += 1;
    v_f32_st_tnsr(cs, ssm_state, p3a, 0); cs[0] = 64;
    v_f32_st_tnsr(cs, ssm_state, p3b, 0);
#endif
#ifndef BANZ_GDN_CANONICAL_STEP
  }
#endif
}

// --- Unrolled Pass 1: o = h @ q, 5-op predicated direct pack into g_mo[oi] ---
#ifdef BANZ_GDN_TILE4
const float128 rp_q = BANZ_TILE4_PAIR(tile_q);
#undef BANZ_TILE4_PAIR
#else
const float64 q0 = g_mq[ci], q1 = g_mq[GMEGA24_CHUNK + ci];
const float128 rp_q = gmega24_dot8_pair(
    h0a, h0b, h1a, h1b, h2a, h2b, h3a, h3b,
    p0a, p0b, p1a, p1b, p2a, p2b, p3a, p3b,
    q0, q1, m4, m2, m1);
#endif
// Merge rp_q.v1 (a0..a3 in dg0..3) and rp_q.v2 (b0..b3 in dg0..3) by lane bit 2:
// lanes 0..3/8..11 hold a_k, lanes 4..7/12..15 hold b_k. Then 4 predicated moves
// scatter [a0,a1,a2,a3,b0,b1,b2,b3] directly into lanes [rb64..rb64+7] of g_mo[oi]!
const float64 qab = v_f32_sel_less_u32_b(g8, 4u, rp_q.v1, rp_q.v2);
float64 cur_o = g_mo[oi];
cur_o = v_f32_mov_dual_group_all_vb(qab, 0xFFFFFFFFu, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), cur_o, pm0, 0);
cur_o = v_f32_mov_dual_group_all_vb(qab, 0xFFFFFFFFu, 1, 1, 1, 1, MkWrA(3, 3, 3, 3), cur_o, pm1, 0);
cur_o = v_f32_mov_dual_group_all_vb(qab, 0xFFFFFFFFu, 2, 2, 2, 2, MkWrA(3, 3, 3, 3), cur_o, pm2, 0);
cur_o = v_f32_mov_dual_group_all_vb(qab, 0xFFFFFFFFu, 3, 3, 3, 3, MkWrA(3, 3, 3, 3), cur_o, pm3, 0);
g_mo[oi] = cur_o;
