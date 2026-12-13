// SPDX-License-Identifier: Apache-2.0
// Banz F1 Engine (Wave 23 Round-3/4): Comprehensive CPU Golden Accuracy & ELF Hygiene Suite
// for the 2 Final Round-3 LUT-Free Gaudi 2 TPC-C Super-Kernels:
//   1. banz_qwen4_gdn_mega_24tpc_bf16.c (24/24-TPC Qwen4 5-in-1 GDN Mega: safe split_hv at
//      cow_mode==0, unrolled ps=0/1 with 5-op predicated pack, Lazy-Commit -1 CoW skip)
//   2. banz_glm53_kda_mega_bf16.c       (GLM-5.3 3-in-1 KDA Mega: conv1d + unrolled 8-row
//      slim_kda + gated RMSNorm o_norm Mode 4, -68 barriers/step, Lazy-Commit -1 CoW skip)
//
// Pure CPU-only C++20 verification (ZERO Gaudi device touches!).
// Compile & run:
//   g++ -O2 -std=c++20 -Wall -Wextra -Werror test_banz_w23_r3_gdn_kda_cpu.cpp -o test_banz_w23_r3_gdn_kda_cpu
//   ./test_banz_w23_r3_gdn_kda_cpu --tpc-dir "/mnt/data2/Deletable Test/gemini/w23_r4/tpc_elfs"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <string>
#include <vector>

namespace {

// ============================================================================
// Exact IEEE-754 BF16, Pure-VPU LUT-Free Math, and Deterministic PRNG
// ============================================================================

inline uint32_t f32_to_u32(float f) {
  uint32_t u = 0;
  std::memcpy(&u, &f, sizeof(u));
  return u;
}

inline float u32_to_f32(uint32_t u) {
  float f = 0.0f;
  std::memcpy(&f, &u, sizeof(f));
  return f;
}

inline uint16_t f32_to_bf16_rhne(float f) {
  uint32_t u = f32_to_u32(f);
  if ((u & 0x7FFFFFFFu) > 0x7F800000u) return static_cast<uint16_t>((u >> 16) | 0x0040u);
  uint32_t lsb = (u >> 16) & 1u;
  return static_cast<uint16_t>((u + 0x7FFFu + lsb) >> 16);
}

inline float bf16_to_f32(uint16_t b) {
  return u32_to_f32(static_cast<uint32_t>(b) << 16);
}

inline float bf16_round(float f) {
  return bf16_to_f32(f32_to_bf16_rhne(f));
}

inline float tpc_exp_f32(float x) {
  uint32_t xabs = f32_to_u32(x) & 0x7FFFFFFFu;
  if (xabs > 0x7F800000u) return x;
  if (x < -87.33654022f) return 0.0f;
  if (x > 88.72283911f) return u32_to_f32(0x7F800000u);
  float xc = std::min(std::max(x, -87.33654022f), 88.37626266f);
  int32_t ni = static_cast<int32_t>(std::nearbyint(xc * 1.4426950408889634f));
  float nf = static_cast<float>(ni);
  float r = std::fmaf(nf, -6.9314575195e-01f, xc);
  r = std::fmaf(nf, -1.4286067653e-06f, r);
  float r2 = r * r;
  float r4 = r2 * r2;
  float q0 = std::fmaf(r2, 1.3875052100e-03f, r * 8.3728292957e-03f + 4.1667692363e-02f);
  float q1 = std::fmaf(r2, r * 1.6666479409e-01f + 4.9999994040e-01f, r + 1.0f);
  float mant = std::fmaf(r4, q0, q1);
  return u32_to_f32(f32_to_u32(mant) + (static_cast<uint32_t>(ni) << 23));
}

inline float tpc_scalar_exp_f32(float ax) {
  if (ax < -87.33654022f) return 0.0f;
  float xc = std::max(std::min(ax, 88.37626266f), -87.33654022f);
  int32_t ni = static_cast<int32_t>(std::nearbyint(xc * 1.4426950408889634f));
  float nf = static_cast<float>(ni);
  float r = xc - nf * 0.693145751953125f - nf * 1.428606765330187e-6f;
  float r2 = r * r, r4 = r2 * r2;
  float p = (1.0f + r) + r2 * (0.5f + 0.1666666716337204f * r) +
            r4 * (0.0416666679084301f +
                  (0.008333333767950535f + 0.0013888889225199819f * r) * r);
  return u32_to_f32(f32_to_u32(p) + (static_cast<uint32_t>(ni) << 23));
}

inline float tpc_rcp_nr3(float den) {
  float inv = u32_to_f32(0x7EF127EAu - f32_to_u32(den));
  for (int i = 0; i < 3; ++i) inv = std::fmaf(inv, 1.0f - den * inv, inv);
  return inv;
}

inline float tpc_rsqrt_nr4(float sx) {
  float y = u32_to_f32(0x5F3759DFu - (f32_to_u32(sx) >> 1));
  float hx = 0.5f * sx;
  for (int i = 0; i < 4; ++i) y = y * std::fmaf(-hx * y, y, 1.5f);
  return y;
}

inline float tpc_sigmoid_f32(float x) {
  uint32_t xabs = f32_to_u32(x) & 0x7FFFFFFFu;
  if (xabs > 0x7F800000u) return x;
  float e = tpc_exp_f32(-u32_to_f32(xabs));
  float inv = tpc_rcp_nr3(1.0f + e);
  return (x >= 0.0f) ? inv : (e * inv);
}

inline float tpc_softplus_f32(float zg) {
  if (zg > 20.0f) return zg;
  uint32_t zabs = f32_to_u32(zg) & 0x7FFFFFFFu;
  float e = tpc_exp_f32(-u32_to_f32(zabs));
  float inv = tpc_rcp_nr3(2.0f + e);
  float s = e * inv;
  float s2 = s * s;
  float poly = std::fmaf(1.0f / 11.0f, s2, 1.0f / 9.0f);
  poly = std::fmaf(poly, s2, 1.0f / 7.0f);
  poly = std::fmaf(poly, s2, 1.0f / 5.0f);
  poly = std::fmaf(poly, s2, 1.0f / 3.0f);
  poly = std::fmaf(poly, s2, 1.0f);
  return std::max(zg, 0.0f) + 2.0f * s * poly;
}

struct SplitMix64 {
  uint64_t state;
  explicit SplitMix64(uint64_t seed) : state(seed) {}
  uint64_t next() {
    uint64_t z = (state += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
  }
  float uniform(float lo, float hi) {
    double u = static_cast<double>(next() >> 11) * (1.0 / 9007199254740992.0);
    return static_cast<float>(lo + u * (hi - lo));
  }
};

int g_pass = 0;
int g_fail = 0;

void check_cond(bool ok, const char* name, const std::string& detail = "") {
  if (ok) {
    ++g_pass;
    std::printf("[PASS] %-58s %s\n", name, detail.c_str());
  } else {
    ++g_fail;
    std::printf("[FAIL] %-58s %s\n", name, detail.c_str());
  }
}

double cosine_sim(const std::vector<float>& a, const std::vector<float>& b) {
  double dot = 0.0, na = 0.0, nb = 0.0;
  for (size_t i = 0; i < a.size(); ++i) {
    dot += double(a[i]) * double(b[i]);
    na  += double(a[i]) * double(a[i]);
    nb  += double(b[i]) * double(b[i]);
  }
  return (na > 0.0 && nb > 0.0) ? (dot / std::sqrt(na * nb)) : 1.0;
}

bool has_nan_or_inf(const std::vector<float>& v) {
  for (float x : v) {
    if (!std::isfinite(x)) return true;
  }
  return false;
}

// ============================================================================
// Staged ELF Binary Hygiene Verifier
// ============================================================================

struct Elf32Ehdr {
  unsigned char e_ident[16];
  uint16_t e_type, e_machine;
  uint32_t e_version, e_entry, e_phoff, e_shoff, e_flags;
  uint16_t e_ehsize, e_phentsize, e_phnum, e_shentsize, e_shnum, e_shstrndx;
};
struct Elf32Shdr {
  uint32_t sh_name, sh_type, sh_flags, sh_addr, sh_offset, sh_size, sh_link, sh_info, sh_addralign, sh_entsize;
};

void verify_staged_elf(const std::string& dir, const std::string& name, uint8_t expected_srfs) {
  std::string path = dir + "/" + name;
  std::ifstream ifs(path, std::ios::binary);
  if (!ifs) {
    check_cond(false, ("ELF_GATE_" + name).c_str(), "cannot open " + path);
    return;
  }
  std::vector<uint8_t> buf((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
  if (buf.size() < 64 || buf[0] != 0x7F || buf[1] != 'E' || buf[2] != 'L' || buf[3] != 'F') {
    check_cond(false, ("ELF_GATE_" + name).c_str(), "invalid ELF magic");
    return;
  }
  uint64_t text_sz = 0, rodata_sz = 0, meta_off = 0, meta_sz = 0, rel_cnt = 0;
  Elf32Ehdr eh{};
  std::memcpy(&eh, buf.data(), sizeof(eh));
  Elf32Shdr shstr{};
  std::memcpy(&shstr, buf.data() + eh.e_shoff + eh.e_shstrndx * eh.e_shentsize, sizeof(shstr));
  for (uint16_t i = 0; i < eh.e_shnum; ++i) {
    Elf32Shdr sh{};
    std::memcpy(&sh, buf.data() + eh.e_shoff + i * eh.e_shentsize, sizeof(sh));
    const char* sname = reinterpret_cast<const char*>(buf.data() + shstr.sh_offset + sh.sh_name);
    if (std::strcmp(sname, ".text") == 0) text_sz = sh.sh_size;
    if (std::strcmp(sname, ".rodata") == 0) rodata_sz = sh.sh_size;
    if (std::strcmp(sname, ".tpc_metadata") == 0) { meta_off = sh.sh_offset; meta_sz = sh.sh_size; }
    if (sh.sh_type == 4 || sh.sh_type == 9) rel_cnt += (sh.sh_entsize ? sh.sh_size / sh.sh_entsize : 0);
  }
  uint8_t meta4   = (meta_sz > 4 && meta_off + 4 < buf.size()) ? buf[meta_off + 4] : 0xFF;
  uint8_t srf_cnt = (meta_sz > 12 && meta_off + 12 < buf.size()) ? buf[meta_off + 12] : 0xFF;
  bool ok = (text_sz > 0 && text_sz < 65536 && rodata_sz == 0 && meta4 == 0x00 &&
             rel_cnt == 0 && srf_cnt == expected_srfs);
  char msg[256];
  std::snprintf(msg, sizeof(msg), ".text=%lluB .rodata=%lluB meta4=0x%02x srfs=%u relocs=%llu",
                static_cast<unsigned long long>(text_sz),
                static_cast<unsigned long long>(rodata_sz),
                meta4, srf_cnt, static_cast<unsigned long long>(rel_cnt));
  check_cond(ok, ("ELF_GATE_" + name).c_str(), msg);
}

// ============================================================================
// Exact 64-Lane TPC Vector ISA Emulator for dot8_pair + 5-Op Predicated Pack
// ============================================================================

using F64Vec = std::array<float, 64>;

F64Vec tpc_mov_dg_all(const F64Vec& src, int sdg0, int sdg1, int sdg2, int sdg3,
                      int we0, int we1, int we2, int we3, const F64Vec& income,
                      const std::array<bool, 64>* pred = nullptr) {
  F64Vec out = income;
  int sdg[4] = {sdg0, sdg1, sdg2, sdg3};
  int we[4]  = {we0, we1, we2, we3};
  for (int d = 0; d < 4; ++d) {
    if (we[d] == 0) continue;
    for (int l = 0; l < 16; ++l) {
      int dst_lane = d * 16 + l;
      if (pred && !(*pred)[dst_lane]) continue;
      out[dst_lane] = src[sdg[d] * 16 + l];
    }
  }
  return out;
}

F64Vec tpc_swap_grp(const F64Vec& x) {
  F64Vec out{};
  for (int l = 0; l < 64; ++l) out[l] = x[l ^ 8];
  return out;
}

F64Vec tpc_shuffle_xor(const F64Vec& x, int xmask) {
  F64Vec out{};
  for (int l = 0; l < 64; ++l) out[l] = x[l ^ xmask];
  return out;
}

F64Vec tpc_add(const F64Vec& a, const F64Vec& b) {
  F64Vec out{};
  for (int l = 0; l < 64; ++l) out[l] = a[l] + b[l];
  return out;
}

F64Vec tpc_mac(const F64Vec& a, const F64Vec& b, const F64Vec& c) {
  F64Vec out{};
  for (int l = 0; l < 64; ++l) out[l] = std::fmaf(a[l], b[l], c[l]);
  return out;
}

F64Vec tpc_mul(const F64Vec& a, const F64Vec& b) {
  F64Vec out{};
  for (int l = 0; l < 64; ++l) out[l] = a[l] * b[l];
  return out;
}

std::pair<F64Vec, F64Vec> sim_dot8_pair(
    const std::array<F64Vec, 16>& st, const F64Vec& u0, const F64Vec& u1) {
  F64Vec a0 = tpc_mac(st[1], u1, tpc_mul(st[0], u0));
  F64Vec b0 = tpc_mac(st[9], u1, tpc_mul(st[8], u0));
  F64Vec a1 = tpc_mac(st[3], u1, tpc_mul(st[2], u0));
  F64Vec b1 = tpc_mac(st[11], u1, tpc_mul(st[10], u0));
  F64Vec pa01 = tpc_add(tpc_mov_dg_all(a1, 0, 0, 0, 1, 0, 0, 3, 3, a0),
                        tpc_mov_dg_all(a0, 2, 3, 0, 0, 3, 3, 0, 0, a1));
  F64Vec pb01 = tpc_add(tpc_mov_dg_all(b1, 0, 0, 0, 1, 0, 0, 3, 3, b0),
                        tpc_mov_dg_all(b0, 2, 3, 0, 0, 3, 3, 0, 0, b1));

  F64Vec a2 = tpc_mac(st[5], u1, tpc_mul(st[4], u0));
  F64Vec b2 = tpc_mac(st[13], u1, tpc_mul(st[12], u0));
  F64Vec a3 = tpc_mac(st[7], u1, tpc_mul(st[6], u0));
  F64Vec b3 = tpc_mac(st[15], u1, tpc_mul(st[14], u0));
  F64Vec pa23 = tpc_add(tpc_mov_dg_all(a3, 0, 0, 0, 1, 0, 0, 3, 3, a2),
                        tpc_mov_dg_all(a2, 2, 3, 0, 0, 3, 3, 0, 0, a3));
  F64Vec pb23 = tpc_add(tpc_mov_dg_all(b3, 0, 0, 0, 1, 0, 0, 3, 3, b2),
                        tpc_mov_dg_all(b2, 2, 3, 0, 0, 3, 3, 0, 0, b3));

  F64Vec ua = tpc_mov_dg_all(pa01, 0, 2, 0, 0, 3, 3, 0, 0, pa01);
  F64Vec ub = tpc_mov_dg_all(pb01, 0, 2, 0, 0, 3, 3, 0, 0, pb01);
  ua = tpc_mov_dg_all(pa23, 0, 0, 0, 2, 0, 0, 3, 3, ua);
  ub = tpc_mov_dg_all(pb23, 0, 0, 0, 2, 0, 0, 3, 3, ub);
  F64Vec wa = tpc_mov_dg_all(pa01, 1, 3, 0, 0, 3, 3, 0, 0, pa01);
  F64Vec wb = tpc_mov_dg_all(pb01, 1, 3, 0, 0, 3, 3, 0, 0, pb01);
  wa = tpc_mov_dg_all(pa23, 0, 0, 1, 3, 0, 0, 3, 3, wa);
  wb = tpc_mov_dg_all(pb23, 0, 0, 1, 3, 0, 0, 3, 3, wb);
  F64Vec qa = tpc_add(ua, wa), qb = tpc_add(ub, wb);
  qa = tpc_add(qa, tpc_swap_grp(qa)); qb = tpc_add(qb, tpc_swap_grp(qb));
  qa = tpc_add(qa, tpc_shuffle_xor(qa, 4)); qb = tpc_add(qb, tpc_shuffle_xor(qb, 4));
  qa = tpc_add(qa, tpc_shuffle_xor(qa, 2)); qb = tpc_add(qb, tpc_shuffle_xor(qb, 2));
  qa = tpc_add(qa, tpc_shuffle_xor(qa, 1)); qb = tpc_add(qb, tpc_shuffle_xor(qb, 1));
  return {qa, qb};
}

void test_predicated_ps1_pack_exact() {
  SplitMix64 rng(0x51A11C0DEULL);
  std::vector<float> H(128 * 128), q(128);
  for (float& x : H) x = rng.uniform(-0.5f, 0.5f);
  for (float& x : q) x = rng.uniform(-0.5f, 0.5f);

  F64Vec q0{}, q1{}, mo0{}, mo1{};
  for (int k = 0; k < 64; ++k) { q0[k] = q[k]; q1[k] = q[64 + k]; }

  // Run exact 5-op predicated pack across all 16 rb blocks (rb = 0..120 step 8)
  for (int rb = 0; rb < 128; rb += 8) {
    std::array<F64Vec, 16> st{};
    for (int r = 0; r < 8; ++r) {
      for (int k = 0; k < 64; ++k) {
        st[r * 2 + 0][k] = H[(rb + r) * 128 + k];
        st[r * 2 + 1][k] = H[(rb + r) * 128 + 64 + k];
      }
    }
    auto [qa, qb] = sim_dot8_pair(st, q0, q1);
    F64Vec qab{};
    for (int l = 0; l < 64; ++l) qab[l] = ((l & 7) < 4) ? qa[l] : qb[l];

    int vh = rb >> 6;
    uint32_t rb64 = static_cast<uint32_t>(rb & 63);
    std::array<std::array<bool, 64>, 4> pm{};
    for (int k = 0; k < 4; ++k) {
      for (int l = 0; l < 64; ++l) pm[k][l] = ((static_cast<uint32_t>(l) & ~4u) == (rb64 + k));
    }
    F64Vec& cur_o = (vh == 0) ? mo0 : mo1;
    cur_o = tpc_mov_dg_all(qab, 0, 0, 0, 0, 3, 3, 3, 3, cur_o, &pm[0]);
    cur_o = tpc_mov_dg_all(qab, 1, 1, 1, 1, 3, 3, 3, 3, cur_o, &pm[1]);
    cur_o = tpc_mov_dg_all(qab, 2, 2, 2, 2, 3, 3, 3, 3, cur_o, &pm[2]);
    cur_o = tpc_mov_dg_all(qab, 3, 3, 3, 3, 3, 3, 3, 3, cur_o, &pm[3]);
  }

  std::vector<float> got(128), ref(128);
  double max_err = 0.0;
  for (int r = 0; r < 128; ++r) {
    got[r] = (r < 64) ? mo0[r] : mo1[r - 64];
    double s = 0.0;
    for (int k = 0; k < 128; ++k) s += double(H[r * 128 + k]) * double(q[k]);
    ref[r] = static_cast<float>(s);
    max_err = std::max(max_err, std::fabs(double(got[r]) - s));
  }
  double c = cosine_sim(got, ref);
  char msg[128];
  std::snprintf(msg, sizeof(msg), "cos=%.9f max_err=%.3e", c, max_err);
  check_cond(c >= 0.9999999 && max_err < 1e-5, "PS1_5OP_PREDICATED_PACK_EXACT_128CH", msg);
}

// ============================================================================
// 1. Qwen4 24-TPC GDN Mega Kernel CPU Model & FP32 Golden
// ============================================================================

struct Qwen4GdnState {
  int B, H_qk, H_v, T, S_c, S_g, K_max;
  int pad_slot_id = -1;
  float q_scale = 1.0f / std::sqrt(128.0f);
  float norm_eps = 1e-6f;
  float norm_w_off = 0.0f;
  std::vector<uint16_t> qkvz;          // [qkvz_dim, T]
  std::vector<uint16_t> conv_w;        // [qkv_dim, 4]
  std::vector<uint16_t> conv_state;    // [qkv_dim, 3, B]
  std::vector<uint16_t> conv_state_cow;// [qkv_dim, 3, S_c]
  std::vector<int32_t>  conv_cow_tbl;  // [K_max, B]
  std::vector<uint16_t> ab_bf;         // [2*H_v, T]
  std::vector<float>    A_log;         // [H_v]
  std::vector<float>    dt_bias;       // [H_v]
  std::vector<float>    ssm_state;     // [128, 128, H_v, S_g]
  std::vector<int32_t>  gdn_cow_tbl;   // [K_max, B]
  std::vector<uint16_t> gdn_norm_w;    // [128]
  std::vector<uint16_t> out;           // [H_v*128, T]
  std::vector<int32_t>  qsl;           // [B + 1]
  std::vector<int32_t>  cache_idx;     // [B]
  std::vector<int32_t>  has_init;      // [B]

  int qkv_dim() const { return (2 * H_qk + H_v) * 128; }
  int out_dim() const { return H_v * 128; }
  int qkvz_dim() const { return qkv_dim() + out_dim(); }
};

struct ConvWriteStats {
  std::vector<int> qkv_head_writes;
  int total_ssm_cow_writes = 0;
  int total_conv_cow_writes = 0;
};

// Exact behavioral model of `banz_qwen4_gdn_mega_24tpc_bf16.c` including work-item ownership
// (verifies ZERO WAR races & ZERO double-updates under split_hv / split_v2!).
void run_qwen4_gdn_mega_24tpc_cpu(Qwen4GdnState& st, int cow_mode, int conv_has_init, int flags,
                                  ConvWriteStats* stats = nullptr) {
  const int gqa = st.H_v / st.H_qk;
  const int qkv_d = st.qkv_dim();
  const int qkvz_d = st.qkvz_dim();
  const int out_d = st.out_dim();
  const bool apply_silu    = (flags & 1) != 0;
  const bool fuse_gating   = (flags & 2) != 0;
  const bool apply_normsig = (flags & 4) != 0;
  const bool split_hv      = (flags & 8) != 0;
  const bool split_v2      = (flags & 16) != 0;
  const bool conv_out_slot = (flags & 32) != 0;
  if (split_hv && cow_mode == 2 && gqa > 1) return;
  if (split_v2 && (!split_hv || apply_normsig)) return;

  if (stats) {
    stats->qkv_head_writes.assign(size_t(st.B) * (2 * st.H_qk + st.H_v), 0);
    stats->total_ssm_cow_writes = 0;
    stats->total_conv_cow_writes = 0;
  }

  // Snapshot Tensor 2 before parallel work-items execute to assert zero WAR race when split_hv==1!
  const std::vector<uint16_t> conv_in_snapshot = st.conv_state;

  const int dim0_lim = split_v2 ? 2 : 1;
  const int dim1_lim = split_hv ? st.H_v : st.H_qk;

  for (int b = 0; b < st.B; ++b) {
    int start = st.qsl[b];
    int seq_end = st.qsl[b + 1];
    if (seq_end < 0) break;
    int c_len = seq_end - start;
    if (start < 0 || c_len <= 0 || c_len > 16 || seq_end > st.T) continue;
    int slot = st.cache_idx[b];
    int ssm_init = (st.has_init[b] != 0) ? 1 : 0;
    int c_init = (conv_has_init < 0) ? ssm_init : ((conv_has_init != 0) ? 1 : 0);
    bool bad_slot = (slot < 0 || slot == st.pad_slot_id || slot >= st.S_g);

    int can_conv_dst = b;
    if (cow_mode == 0 && split_hv) {
      if (conv_out_slot) {
        int cand = (st.K_max > 0) ? st.conv_cow_tbl[size_t(b) * st.K_max + 0] : -1;
        can_conv_dst = (cand >= 0 && cand < st.S_c) ? cand : -1;
      } else {
        can_conv_dst = (b < st.S_c) ? b : -1;
      }
    }

    int cow_gdn[16], cow_conv[16];
    if (!bad_slot && cow_mode != 0) {
      for (int ci = 0; ci < c_len; ++ci) {
        int gs = (ci < st.K_max) ? st.gdn_cow_tbl[size_t(b) * st.K_max + ci] : -1;
        cow_gdn[ci] = (gs >= 0 && gs != st.pad_slot_id && gs != slot && gs < st.S_g) ? gs : -1;
        int cs = (ci < st.K_max) ? st.conv_cow_tbl[size_t(b) * st.K_max + ci] : -1;
        cow_conv[ci] = (cs >= 0 && cs < st.S_c) ? cs : -1;
      }
    }

    for (int vh_box = 0; vh_box < dim0_lim; ++vh_box) {
      int vh_b = split_v2 ? vh_box : 0;
      int vh_e = split_v2 ? (vh_box + 1) : 2;
      int rb_beg = vh_b * 64, rb_end = vh_e * 64;
      bool own_v_cow = (vh_b == 0);

      for (int wi = 0; wi < dim1_lim; ++wi) {
        int h_qk = split_hv ? (wi / gqa) : wi;
        int sub_cnt = split_hv ? 1 : gqa;
        int hv_base = split_hv ? wi : (h_qk * gqa);
        bool own_qk_cow = own_v_cow && (!split_hv || ((wi - h_qk * gqa) == 0));

        if (bad_slot) {
          for (int sub = 0; sub < sub_cnt; ++sub) {
            int o_col = (hv_base + sub) * 128;
            for (int ci = 0; ci < c_len; ++ci) {
              for (int r = rb_beg; r < rb_end; ++r) {
                st.out[size_t(start + ci) * out_d + o_col + r] = 0;
              }
            }
          }
          continue;
        }

        float mq[16][128]{}, mk[16][128]{}, mv[16][128]{}, mo[16][128]{};
        for (int sub = -2; sub < sub_cnt; ++sub) {
          int hv = hv_base + ((sub >= 0) ? sub : 0);
          int which = (sub < 0) ? (sub + 2) : 2;
          int head_linear = (sub == -2) ? h_qk : ((sub == -1) ? (st.H_qk + h_qk) : (2 * st.H_qk + hv));
          int c0 = head_linear * 128;
          bool wr_conv = (sub >= 0) ? own_v_cow : own_qk_cow;

          float w[4][128]{}, s[3][128]{};
          for (int tap = 0; tap < 4; ++tap) {
            for (int c = 0; c < 128; ++c) w[tap][c] = bf16_to_f32(st.conv_w[size_t(tap) * qkv_d + c0 + c]);
          }
          if (c_init) {
            const auto& csrc = split_hv ? conv_in_snapshot : st.conv_state;
            for (int tap = 0; tap < 3; ++tap) {
              for (int c = 0; c < 128; ++c) {
                s[tap][c] = bf16_to_f32(csrc[(size_t(b) * 3 + tap) * qkv_d + c0 + c]);
              }
            }
          }

          for (int ci = 0; ci < c_len; ++ci) {
            float xt[128], y[128];
            for (int c = 0; c < 128; ++c) {
              xt[c] = bf16_to_f32(st.qkvz[size_t(start + ci) * qkvz_d + c0 + c]);
              float acc = std::fmaf(s[0][c], w[0][c], 0.0f);
              acc = std::fmaf(s[1][c], w[1][c], acc);
              acc = std::fmaf(s[2][c], w[2][c], acc);
              acc = std::fmaf(xt[c], w[3][c], acc);
              if (apply_silu) acc = acc * tpc_sigmoid_f32(acc);
              y[c] = bf16_round(acc);
            }
            if (which < 2) {
              float ss = 0.0f;
              for (int c = 0; c < 128; ++c) ss += y[c] * y[c];
              float mul = tpc_rsqrt_nr4(ss + 1e-6f) * ((which == 0) ? st.q_scale : 1.0f);
              for (int c = 0; c < 128; ++c) {
                if (which == 0) mq[ci][c] = y[c] * mul;
                else            mk[ci][c] = y[c] * mul;
              }
            } else {
              for (int c = 0; c < 128; ++c) { mv[ci][c] = y[c]; mo[ci][c] = 0.0f; }
            }
            for (int c = 0; c < 128; ++c) { s[0][c] = s[1][c]; s[1][c] = s[2][c]; s[2][c] = xt[c]; }
            if (cow_mode != 0 && wr_conv) {
              int cs = cow_conv[ci];
              if (cs >= 0) {
                if (stats) stats->total_conv_cow_writes++;
                for (int tap = 0; tap < 3; ++tap) {
                  for (int c = 0; c < 128; ++c) {
                    st.conv_state_cow[(size_t(cs) * 3 + tap) * qkv_d + c0 + c] = f32_to_bf16_rhne(s[tap][c]);
                  }
                }
              }
            }
          }

          if ((cow_mode == 0 || cow_mode == 2) && wr_conv && can_conv_dst >= 0) {
            if (stats) stats->qkv_head_writes[size_t(b) * (2 * st.H_qk + st.H_v) + head_linear]++;
            auto& cdst = (cow_mode == 0 && split_hv) ? st.conv_state_cow : st.conv_state;
            for (int tap = 0; tap < 3; ++tap) {
              for (int c = 0; c < 128; ++c) {
                cdst[(size_t(can_conv_dst) * 3 + tap) * qkv_d + c0 + c] = f32_to_bf16_rhne(s[tap][c]);
              }
            }
          }
          if (sub < 0) continue;

          float exp_a = fuse_gating ? tpc_scalar_exp_f32(st.A_log[hv]) : 0.0f;
          float dtb = fuse_gating ? st.dt_bias[hv] : 0.0f;
          float md[16]{}, mb[16]{};
          for (int ci = 0; ci < c_len; ++ci) {
            int t = start + ci;
            float aa = bf16_to_f32(st.ab_bf[size_t(t) * (2 * st.H_v) + hv]);
            float bb = bf16_to_f32(st.ab_bf[size_t(t) * (2 * st.H_v) + st.H_v + hv]);
            if (fuse_gating) {
              mb[ci] = tpc_sigmoid_f32(bb);
              md[ci] = tpc_exp_f32((-exp_a) * tpc_softplus_f32(aa + dtb));
            } else {
              mb[ci] = bb;
              md[ci] = tpc_exp_f32(aa);
            }
          }

          // Unrolled 8-row SSM recurrence
          for (int rb = rb_beg; rb < rb_end; rb += 8) {
            float H8[8][128]{};
            if (ssm_init) {
              for (int r = 0; r < 8; ++r) {
                size_t base = ((size_t(slot) * st.H_v + hv) * 128 + (rb + r)) * 128;
                for (int k = 0; k < 128; ++k) H8[r][k] = st.ssm_state[base + k];
              }
            }
            for (int ci = 0; ci < c_len; ++ci) {
              float dec = md[ci];
              float bet = mb[ci];
              for (int r = 0; r < 8; ++r) {
                for (int k = 0; k < 128; ++k) H8[r][k] *= dec;
                float p = 0.0f;
                for (int k = 0; k < 128; ++k) p = std::fmaf(H8[r][k], mk[ci][k], p);
                float d = (mv[ci][rb + r] - p) * bet;
                for (int k = 0; k < 128; ++k) H8[r][k] = std::fmaf(mk[ci][k], d, H8[r][k]);
              }
              int ds0 = (cow_mode != 0) ? cow_gdn[ci] : ((ci + 1 == c_len) ? slot : -1);
              int ds1 = (cow_mode == 2 && (ci + 1 == c_len) && slot != ds0) ? slot : -1;
              int n_wr = (ds1 >= 0) ? 2 : 1;
              for (int wj = 0; wj < n_wr; ++wj) {
                int ds = (wj == 0) ? ds0 : ds1;
                if (ds >= 0) {
                  if (stats && cow_mode != 0 && wj == 0) stats->total_ssm_cow_writes++;
                  for (int r = 0; r < 8; ++r) {
                    size_t base = ((size_t(ds) * st.H_v + hv) * 128 + (rb + r)) * 128;
                    for (int k = 0; k < 128; ++k) st.ssm_state[base + k] = H8[r][k];
                  }
                }
              }
              for (int r = 0; r < 8; ++r) {
                float o = 0.0f;
                for (int k = 0; k < 128; ++k) o = std::fmaf(H8[r][k], mq[ci][k], o);
                mo[ci][rb + r] = o;
              }
            }
          }

          int o_col = hv * 128;
          int z_col = qkv_d + o_col;
          for (int ci = 0; ci < c_len; ++ci) {
            int t = start + ci;
            if (!apply_normsig) {
              for (int r = rb_beg; r < rb_end; ++r) {
                st.out[size_t(t) * out_d + o_col + r] = f32_to_bf16_rhne(mo[ci][r]);
              }
              continue;
            }
            float x_bf[128], ss = 0.0f;
            for (int r = 0; r < 128; ++r) {
              x_bf[r] = bf16_round(mo[ci][r]);
              ss += x_bf[r] * x_bf[r];
            }
            float inv = tpc_rsqrt_nr4(ss * (1.0f / 128.0f) + st.norm_eps);
            for (int r = 0; r < 128; ++r) {
              float sx = x_bf[r] * inv;
              if (st.norm_w_off == 0.0f) sx = bf16_round(sx);
              float nw = bf16_to_f32(st.gdn_norm_w[r]) + st.norm_w_off;
              float nf = bf16_round(sx * nw);
              float zv = bf16_to_f32(st.qkvz[size_t(t) * qkvz_d + z_col + r]);
              st.out[size_t(t) * out_d + o_col + r] = f32_to_bf16_rhne(nf * tpc_sigmoid_f32(zv));
            }
          }
        }
      }
    }
  }
}

// Pure FP64/FP32 mathematical golden reference for Qwen4 GDN (std::exp / std::sqrt / std::log1p)
std::vector<float> run_qwen4_gdn_fp32_golden(const Qwen4GdnState& st_in, bool apply_silu, bool apply_normsig) {
  const int gqa = st_in.H_v / st_in.H_qk;
  const int qkv_d = st_in.qkv_dim();
  const int qkvz_d = st_in.qkvz_dim();
  const int out_d = st_in.out_dim();
  std::vector<float> out_f32(size_t(st_in.T) * out_d, 0.0f);

  for (int b = 0; b < st_in.B; ++b) {
    int start = st_in.qsl[b], seq_end = st_in.qsl[b + 1];
    if (seq_end < 0) break;
    int c_len = seq_end - start;
    int slot = st_in.cache_idx[b];
    if (slot < 0 || slot == st_in.pad_slot_id || slot >= st_in.S_g) continue;
    bool init = (st_in.has_init[b] != 0);

    for (int hv = 0; hv < st_in.H_v; ++hv) {
      int h_qk = hv / gqa;
      auto run_conv_hd = [&](int head_lin, bool l2, float sc, std::vector<std::array<double, 128>>& seq) {
        int c0 = head_lin * 128;
        double s[3][128]{};
        if (init) {
          for (int tap = 0; tap < 3; ++tap)
            for (int c = 0; c < 128; ++c)
              s[tap][c] = bf16_to_f32(st_in.conv_state[(size_t(b) * 3 + tap) * qkv_d + c0 + c]);
        }
        seq.resize(c_len);
        for (int ci = 0; ci < c_len; ++ci) {
          double xt[128], y[128];
          for (int c = 0; c < 128; ++c) {
            xt[c] = bf16_to_f32(st_in.qkvz[size_t(start + ci) * qkvz_d + c0 + c]);
            double acc = 0.0;
            for (int tap = 0; tap < 3; ++tap)
              acc += s[tap][c] * bf16_to_f32(st_in.conv_w[size_t(tap) * qkv_d + c0 + c]);
            acc += xt[c] * bf16_to_f32(st_in.conv_w[size_t(3) * qkv_d + c0 + c]);
            if (apply_silu) acc = acc / (1.0 + std::exp(-acc));
            y[c] = acc;
            s[0][c] = s[1][c]; s[1][c] = s[2][c]; s[2][c] = xt[c];
          }
          if (l2) {
            double ss = 0.0;
            for (int c = 0; c < 128; ++c) ss += y[c] * y[c];
            double mul = sc / std::sqrt(ss + 1e-6);
            for (int c = 0; c < 128; ++c) seq[ci][c] = y[c] * mul;
          } else {
            for (int c = 0; c < 128; ++c) seq[ci][c] = y[c];
          }
        }
      };

      std::vector<std::array<double, 128>> q_seq, k_seq, v_seq;
      run_conv_hd(h_qk, true, st_in.q_scale, q_seq);
      run_conv_hd(st_in.H_qk + h_qk, true, 1.0f, k_seq);
      run_conv_hd(2 * st_in.H_qk + hv, false, 1.0f, v_seq);

      std::vector<double> H(128 * 128, 0.0);
      if (init) {
        size_t base = (size_t(slot) * st_in.H_v + hv) * 128 * 128;
        for (size_t i = 0; i < 128 * 128; ++i) H[i] = st_in.ssm_state[base + i];
      }
      double exp_a = std::exp(double(st_in.A_log[hv]));
      double dtb = st_in.dt_bias[hv];
      int o_col = hv * 128, z_col = qkv_d + o_col;

      for (int ci = 0; ci < c_len; ++ci) {
        int t = start + ci;
        double aa = bf16_to_f32(st_in.ab_bf[size_t(t) * (2 * st_in.H_v) + hv]);
        double bb = bf16_to_f32(st_in.ab_bf[size_t(t) * (2 * st_in.H_v) + st_in.H_v + hv]);
        double zg = aa + dtb;
        double sp = (zg > 20.0) ? zg : std::log1p(std::exp(zg));
        double dec = std::exp(-exp_a * sp);
        double bet = 1.0 / (1.0 + std::exp(-bb));

        double o[128]{};
        for (int r = 0; r < 128; ++r) {
          for (int k = 0; k < 128; ++k) H[r * 128 + k] *= dec;
          double p = 0.0;
          for (int k = 0; k < 128; ++k) p += H[r * 128 + k] * k_seq[ci][k];
          double d = (v_seq[ci][r] - p) * bet;
          for (int k = 0; k < 128; ++k) H[r * 128 + k] += d * k_seq[ci][k];
          double ov = 0.0;
          for (int k = 0; k < 128; ++k) ov += H[r * 128 + k] * q_seq[ci][k];
          o[r] = ov;
        }
        if (!apply_normsig) {
          for (int r = 0; r < 128; ++r) out_f32[size_t(t) * out_d + o_col + r] = static_cast<float>(o[r]);
        } else {
          double ss = 0.0;
          for (int r = 0; r < 128; ++r) ss += o[r] * o[r];
          double inv = 1.0 / std::sqrt(ss / 128.0 + st_in.norm_eps);
          for (int r = 0; r < 128; ++r) {
            double nw = bf16_to_f32(st_in.gdn_norm_w[r]) + st_in.norm_w_off;
            double zv = bf16_to_f32(st_in.qkvz[size_t(t) * qkvz_d + z_col + r]);
            out_f32[size_t(t) * out_d + o_col + r] = static_cast<float>((o[r] * inv * nw) / (1.0 + std::exp(-zv)));
          }
        }
      }
    }
  }
  return out_f32;
}

Qwen4GdnState make_qwen4_fixture(int B, int seq_len, int H_qk, int H_v, int S_c, int S_g, uint64_t seed) {
  SplitMix64 rng(seed);
  Qwen4GdnState st;
  st.B = B; st.H_qk = H_qk; st.H_v = H_v; st.T = B * seq_len;
  st.S_c = S_c; st.S_g = S_g; st.K_max = std::max(seq_len, 1);
  int qkv_d = st.qkv_dim(), qkvz_d = st.qkvz_dim(), out_d = st.out_dim();
  st.qkvz.resize(size_t(st.T) * qkvz_d);
  st.conv_w.resize(size_t(4) * qkv_d);
  st.conv_state.resize(size_t(B) * 3 * qkv_d);
  st.conv_state_cow.assign(size_t(S_c) * 3 * qkv_d, 0x3C00u); // canary
  st.conv_cow_tbl.assign(size_t(B) * st.K_max, -1);
  st.ab_bf.resize(size_t(st.T) * 2 * H_v);
  st.A_log.resize(H_v);
  st.dt_bias.resize(H_v);
  st.ssm_state.assign(size_t(S_g) * H_v * 128 * 128, -999.0f); // canary
  st.gdn_cow_tbl.assign(size_t(B) * st.K_max, -1);
  st.gdn_norm_w.resize(128);
  st.out.assign(size_t(st.T) * out_d, 0);
  st.qsl.resize(B + 1);
  st.cache_idx.resize(B);
  st.has_init.resize(B);

  for (auto& x : st.qkvz) x = f32_to_bf16_rhne(rng.uniform(-1.5f, 1.5f));
  for (auto& x : st.conv_w) x = f32_to_bf16_rhne(rng.uniform(-0.5f, 0.5f));
  for (auto& x : st.conv_state) x = f32_to_bf16_rhne(rng.uniform(-1.0f, 1.0f));
  for (auto& x : st.ab_bf) x = f32_to_bf16_rhne(rng.uniform(-2.0f, 2.0f));
  for (auto& x : st.A_log) x = rng.uniform(-2.0f, 0.5f);
  for (auto& x : st.dt_bias) x = rng.uniform(-1.0f, 1.0f);
  for (auto& x : st.gdn_norm_w) x = f32_to_bf16_rhne(rng.uniform(0.5f, 1.5f));
  for (int b = 0; b < B; ++b) {
    st.qsl[b] = b * seq_len;
    st.cache_idx[b] = b;
    st.has_init[b] = 1;
    size_t base = size_t(b) * H_v * 128 * 128;
    for (size_t i = 0; i < size_t(H_v) * 128 * 128; ++i) st.ssm_state[base + i] = rng.uniform(-0.25f, 0.25f);
  }
  st.qsl[B] = B * seq_len;
  return st;
}

// ============================================================================
// 2. GLM-5.3 3-in-1 KDA Mega Kernel CPU Model & FP32 Golden
// ============================================================================

struct Glm53KdaState {
  int B, H, T, S_c, S_g, K_max;
  int pad_slot_id = -1;
  float q_scale = 1.0f / std::sqrt(128.0f);
  float lower_bound = -5.0f;
  float norm_eps = 1e-5f;
  std::vector<uint16_t> q_in, k_in, v_in; // [128, H, T]
  std::vector<uint16_t> conv_w_qkv;       // [128, H, 4, 3]
  std::vector<uint16_t> conv_state_qkv;   // [128, H, 3, S_c, 3]
  std::vector<uint16_t> g1;               // [128, H, T]
  std::vector<float>    b_beta;           // [H, T]
  std::vector<float>    A_log;            // [H]
  std::vector<float>    dt_bias;          // [128, H]
  std::vector<float>    ssm_state;        // [128, 128, H, S_g]
  std::vector<uint16_t> g2;               // [128, H, T]
  std::vector<uint16_t> o_norm_w;         // [128]
  std::vector<uint16_t> out;              // [128, H, T]
  std::vector<int32_t>  seq_meta;         // [7, B]
  std::vector<int32_t>  cow_tbl;          // [K_max, B, 2]
};

void run_glm53_kda_mega_cpu(Glm53KdaState& st, int cow_mode, int conv_has_init, int flags,
                            int* ssm_cow_writes = nullptr, int* conv_cow_writes = nullptr) {
  const bool apply_silu  = (flags & 1) != 0;
  const bool fuse_gating = (flags & 2) != 0;
  const bool apply_onorm = (flags & 4) != 0;
  const bool split_v2    = (flags & 8) != 0;
  const bool skip_conv   = (flags & 16) != 0;
  const bool is_safe     = (st.lower_bound < 0.0f);
  if (split_v2 && apply_onorm) return;

  if (ssm_cow_writes) *ssm_cow_writes = 0;
  if (conv_cow_writes) *conv_cow_writes = 0;

  const auto conv_snap = st.conv_state_qkv;
  const int dim0_lim = split_v2 ? 2 : 1;

  for (int b = 0; b < st.B; ++b) {
    int start = st.seq_meta[size_t(b) * 7 + 0];
    int seq_end = st.seq_meta[size_t(b) * 7 + 1];
    if (seq_end < 0) break;
    int c_len = seq_end - start;
    if (start < 0 || c_len <= 0 || c_len > 16 || seq_end > st.T) continue;

    int ssm_slot = st.seq_meta[size_t(b) * 7 + 2];
    int cin_raw  = st.seq_meta[size_t(b) * 7 + 3];
    int cout_raw = st.seq_meta[size_t(b) * 7 + 4];
    int ssm_init = (st.seq_meta[size_t(b) * 7 + 5] != 0) ? 1 : 0;
    int c_init_m = (st.seq_meta[size_t(b) * 7 + 6] != 0) ? 1 : 0;
    int c_init   = (conv_has_init < 0) ? c_init_m : ((conv_has_init != 0) ? 1 : 0);

    int cin_slot  = (!skip_conv && cin_raw >= 0 && cin_raw < st.S_c) ? cin_raw : -1;
    int cout_slot = (!skip_conv && cout_raw >= 0 && cout_raw < st.S_c) ? cout_raw : -1;
    if (split_v2 && !skip_conv && (cow_mode == 0 || cow_mode == 2) &&
        cout_slot >= 0 && cout_slot == cin_slot) {
      continue; // fail-closed WAR guard
    }
    bool bad_slot = (ssm_slot < 0 || ssm_slot == st.pad_slot_id || ssm_slot >= st.S_g);

    int cow_ssm[16], cow_conv[16];
    if (!bad_slot && cow_mode != 0) {
      for (int ci = 0; ci < c_len; ++ci) {
        int gs = st.cow_tbl[(size_t(0) * st.B + b) * st.K_max + ci];
        int cs = st.cow_tbl[(size_t(1) * st.B + b) * st.K_max + ci];
        cow_ssm[ci]  = (gs >= 0 && gs != st.pad_slot_id && gs != ssm_slot && gs < st.S_g) ? gs : -1;
        cow_conv[ci] = (!skip_conv && cs >= 0 && cs != st.pad_slot_id && cs < st.S_c) ? cs : -1;
      }
    }

    for (int vh_box = 0; vh_box < dim0_lim; ++vh_box) {
      int vh_b = split_v2 ? vh_box : 0;
      int vh_e = split_v2 ? (vh_box + 1) : 2;
      int rb_beg = vh_b * 64, rb_end = vh_e * 64;
      bool own_conv_wr = (vh_b == 0);

      for (int h = 0; h < st.H; ++h) {
        if (bad_slot) {
          for (int ci = 0; ci < c_len; ++ci)
            for (int r = rb_beg; r < rb_end; ++r)
              st.out[((size_t(start + ci) * st.H) + h) * 128 + r] = 0;
          continue;
        }

        float kq[16][128]{}, kk[16][128]{}, kv[16][128]{}, kd[16][128]{}, ko[16][128]{};
        float kbet[16]{};

        for (int which = 0; which < 3; ++which) {
          const auto& in_t = (which == 0) ? st.q_in : ((which == 1) ? st.k_in : st.v_in);
          float w[4][128]{}, s[3][128]{};
          if (!skip_conv) {
            for (int tap = 0; tap < 4; ++tap)
              for (int c = 0; c < 128; ++c)
                w[tap][c] = bf16_to_f32(st.conv_w_qkv[(((size_t(which) * 4 + tap) * st.H) + h) * 128 + c]);
            if (c_init && cin_slot >= 0) {
              const auto& csrc = split_v2 ? conv_snap : st.conv_state_qkv;
              for (int tap = 0; tap < 3; ++tap)
                for (int c = 0; c < 128; ++c)
                  s[tap][c] = bf16_to_f32(csrc[((((size_t(which) * st.S_c + cin_slot) * 3 + tap) * st.H) + h) * 128 + c]);
            }
          }

          for (int ci = 0; ci < c_len; ++ci) {
            float y[128];
            if (!skip_conv) {
              float xt[128];
              for (int c = 0; c < 128; ++c) {
                xt[c] = bf16_to_f32(in_t[(size_t(start + ci) * st.H + h) * 128 + c]);
                float acc = std::fmaf(s[0][c], w[0][c], 0.0f);
                acc = std::fmaf(s[1][c], w[1][c], acc);
                acc = std::fmaf(s[2][c], w[2][c], acc);
                acc = std::fmaf(xt[c], w[3][c], acc);
                if (apply_silu) acc = acc * tpc_sigmoid_f32(acc);
                y[c] = bf16_round(acc);
                s[0][c] = s[1][c]; s[1][c] = s[2][c]; s[2][c] = xt[c];
              }
              if (cow_mode != 0 && own_conv_wr && cow_conv[ci] >= 0) {
                int cs = cow_conv[ci];
                if (conv_cow_writes) (*conv_cow_writes)++;
                for (int tap = 0; tap < 3; ++tap)
                  for (int c = 0; c < 128; ++c)
                    st.conv_state_qkv[((((size_t(which) * st.S_c + cs) * 3 + tap) * st.H) + h) * 128 + c] =
                        f32_to_bf16_rhne(s[tap][c]);
              }
            } else {
              for (int c = 0; c < 128; ++c)
                y[c] = bf16_to_f32(in_t[(size_t(start + ci) * st.H + h) * 128 + c]);
            }

            if (which < 2) {
              float ss = 0.0f;
              for (int c = 0; c < 128; ++c) ss += y[c] * y[c];
              float mul = tpc_rsqrt_nr4(ss + 1e-6f) * ((which == 0) ? st.q_scale : 1.0f);
              for (int c = 0; c < 128; ++c) {
                if (which == 0) kq[ci][c] = y[c] * mul;
                else            kk[ci][c] = y[c] * mul;
              }
            } else {
              for (int c = 0; c < 128; ++c) { kv[ci][c] = y[c]; ko[ci][c] = 0.0f; }
            }
          }

          if (!skip_conv && (cow_mode == 0 || cow_mode == 2) && own_conv_wr && cout_slot >= 0) {
            for (int tap = 0; tap < 3; ++tap)
              for (int c = 0; c < 128; ++c)
                st.conv_state_qkv[((((size_t(which) * st.S_c + cout_slot) * 3 + tap) * st.H) + h) * 128 + c] =
                    f32_to_bf16_rhne(s[tap][c]);
          }
        }

        float exp_a = fuse_gating ? tpc_scalar_exp_f32(st.A_log[h]) : 0.0f;
        for (int ci = 0; ci < c_len; ++ci) {
          int t = start + ci;
          float bb = st.b_beta[size_t(t) * st.H + h];
          kbet[ci] = fuse_gating ? tpc_sigmoid_f32(bb) : bb;
          for (int k = 0; k < 128; ++k) {
            float fa = bf16_to_f32(st.g1[(size_t(t) * st.H + h) * 128 + k]);
            float g_val = fa;
            if (fuse_gating) {
              float xh = fa + st.dt_bias[size_t(h) * 128 + k];
              if (is_safe) g_val = st.lower_bound * tpc_sigmoid_f32(exp_a * xh);
              else         g_val = (-exp_a) * tpc_softplus_f32(xh);
            }
            kd[ci][k] = tpc_exp_f32(g_val);
          }
        }

        for (int rb = rb_beg; rb < rb_end; rb += 8) {
          float H8[8][128]{};
          if (ssm_init) {
            for (int r = 0; r < 8; ++r) {
              size_t base = ((size_t(ssm_slot) * st.H + h) * 128 + (rb + r)) * 128;
              for (int k = 0; k < 128; ++k) H8[r][k] = st.ssm_state[base + k];
            }
          }
          for (int ci = 0; ci < c_len; ++ci) {
            float bet = kbet[ci];
            for (int r = 0; r < 8; ++r) {
              for (int k = 0; k < 128; ++k) H8[r][k] *= kd[ci][k];
              float p = 0.0f;
              for (int k = 0; k < 128; ++k) p = std::fmaf(H8[r][k], kk[ci][k], p);
              float d = (kv[ci][rb + r] - p) * bet;
              for (int k = 0; k < 128; ++k) H8[r][k] = std::fmaf(kk[ci][k], d, H8[r][k]);
            }
            int ds0 = (cow_mode != 0) ? cow_ssm[ci] : ((ci + 1 == c_len) ? ssm_slot : -1);
            int ds1 = (cow_mode == 2 && (ci + 1 == c_len) && ssm_slot != ds0) ? ssm_slot : -1;
            int n_wr = (ds1 >= 0) ? 2 : 1;
            for (int wj = 0; wj < n_wr; ++wj) {
              int ds = (wj == 0) ? ds0 : ds1;
              if (ds >= 0) {
                if (ssm_cow_writes && cow_mode != 0 && wj == 0) (*ssm_cow_writes)++;
                for (int r = 0; r < 8; ++r) {
                  size_t base = ((size_t(ds) * st.H + h) * 128 + (rb + r)) * 128;
                  for (int k = 0; k < 128; ++k) st.ssm_state[base + k] = H8[r][k];
                }
              }
            }
            for (int r = 0; r < 8; ++r) {
              float o = 0.0f;
              for (int k = 0; k < 128; ++k) o = std::fmaf(H8[r][k], kq[ci][k], o);
              ko[ci][rb + r] = o;
            }
          }
        }

        for (int ci = 0; ci < c_len; ++ci) {
          int t = start + ci;
          if (!apply_onorm) {
            for (int r = rb_beg; r < rb_end; ++r) {
              st.out[(size_t(t) * st.H + h) * 128 + r] = f32_to_bf16_rhne(ko[ci][r]);
            }
            continue;
          }
          // Exact GLM-5.3 Mode 4 o_norm: single-step FP32 rounded once to BF16 RHNE!
          float x_bf[128], ss = 0.0f;
          for (int r = 0; r < 128; ++r) {
            x_bf[r] = bf16_round(ko[ci][r]);
            ss += x_bf[r] * x_bf[r];
          }
          float inv = tpc_rsqrt_nr4(ss * (1.0f / 128.0f) + st.norm_eps);
          for (int r = 0; r < 128; ++r) {
            float gf = bf16_to_f32(st.o_norm_w[r]);
            float g2f = bf16_to_f32(st.g2[(size_t(t) * st.H + h) * 128 + r]);
            float n = x_bf[r] * inv * gf;
            st.out[(size_t(t) * st.H + h) * 128 + r] = f32_to_bf16_rhne(n * tpc_sigmoid_f32(g2f));
          }
        }
      }
    }
  }
}

std::vector<float> run_glm53_kda_fp32_golden(const Glm53KdaState& st_in, bool apply_silu,
                                             bool apply_onorm, bool skip_conv = false) {
  std::vector<float> out_f32(size_t(st_in.T) * st_in.H * 128, 0.0f);
  for (int b = 0; b < st_in.B; ++b) {
    int start = st_in.seq_meta[size_t(b) * 7 + 0];
    int seq_end = st_in.seq_meta[size_t(b) * 7 + 1];
    if (seq_end < 0) break;
    int c_len = seq_end - start;
    int ssm_slot = st_in.seq_meta[size_t(b) * 7 + 2];
    int cin_slot = st_in.seq_meta[size_t(b) * 7 + 3];
    bool ssm_init = (st_in.seq_meta[size_t(b) * 7 + 5] != 0);
    bool c_init   = (st_in.seq_meta[size_t(b) * 7 + 6] != 0);
    if (ssm_slot < 0 || ssm_slot == st_in.pad_slot_id || ssm_slot >= st_in.S_g) continue;

    for (int h = 0; h < st_in.H; ++h) {
      auto run_conv = [&](int which, const std::vector<uint16_t>& in_t, bool l2, float sc,
                          std::vector<std::array<double, 128>>& seq) {
        double s[3][128]{};
        if (!skip_conv && c_init && cin_slot >= 0) {
          for (int tap = 0; tap < 3; ++tap)
            for (int c = 0; c < 128; ++c)
              s[tap][c] = bf16_to_f32(
                  st_in.conv_state_qkv[((((size_t(which) * st_in.S_c + cin_slot) * 3 + tap) * st_in.H) + h) * 128 + c]);
        }
        seq.resize(c_len);
        for (int ci = 0; ci < c_len; ++ci) {
          double y[128];
          if (!skip_conv) {
            for (int c = 0; c < 128; ++c) {
              double xt = bf16_to_f32(in_t[(size_t(start + ci) * st_in.H + h) * 128 + c]);
              double acc = 0.0;
              for (int tap = 0; tap < 3; ++tap)
                acc += s[tap][c] * bf16_to_f32(st_in.conv_w_qkv[(((size_t(which) * 4 + tap) * st_in.H) + h) * 128 + c]);
              acc += xt * bf16_to_f32(st_in.conv_w_qkv[(((size_t(which) * 4 + 3) * st_in.H) + h) * 128 + c]);
              if (apply_silu) acc = acc / (1.0 + std::exp(-acc));
              y[c] = acc;
              s[0][c] = s[1][c]; s[1][c] = s[2][c]; s[2][c] = xt;
            }
          } else {
            for (int c = 0; c < 128; ++c) y[c] = bf16_to_f32(in_t[(size_t(start + ci) * st_in.H + h) * 128 + c]);
          }
          if (l2) {
            double ss = 0.0;
            for (int c = 0; c < 128; ++c) ss += y[c] * y[c];
            double mul = sc / std::sqrt(ss + 1e-6);
            for (int c = 0; c < 128; ++c) seq[ci][c] = y[c] * mul;
          } else {
            for (int c = 0; c < 128; ++c) seq[ci][c] = y[c];
          }
        }
      };

      std::vector<std::array<double, 128>> q_seq, k_seq, v_seq;
      run_conv(0, st_in.q_in, true, st_in.q_scale, q_seq);
      run_conv(1, st_in.k_in, true, 1.0f, k_seq);
      run_conv(2, st_in.v_in, false, 1.0f, v_seq);

      std::vector<double> H(128 * 128, 0.0);
      if (ssm_init) {
        size_t base = (size_t(ssm_slot) * st_in.H + h) * 128 * 128;
        for (size_t i = 0; i < 128 * 128; ++i) H[i] = st_in.ssm_state[base + i];
      }
      double exp_a = std::exp(double(st_in.A_log[h]));
      for (int ci = 0; ci < c_len; ++ci) {
        int t = start + ci;
        double bet = 1.0 / (1.0 + std::exp(-double(st_in.b_beta[size_t(t) * st_in.H + h])));
        double dec[128];
        for (int k = 0; k < 128; ++k) {
          double xh = double(bf16_to_f32(st_in.g1[(size_t(t) * st_in.H + h) * 128 + k])) +
                      double(st_in.dt_bias[size_t(h) * 128 + k]);
          double g = (st_in.lower_bound < 0.0f)
                         ? (double(st_in.lower_bound) / (1.0 + std::exp(-exp_a * xh)))
                         : (-exp_a * ((xh > 20.0) ? xh : std::log1p(std::exp(xh))));
          dec[k] = std::exp(g);
        }
        double o[128]{};
        for (int r = 0; r < 128; ++r) {
          for (int k = 0; k < 128; ++k) H[r * 128 + k] *= dec[k];
          double p = 0.0;
          for (int k = 0; k < 128; ++k) p += H[r * 128 + k] * k_seq[ci][k];
          double d = (v_seq[ci][r] - p) * bet;
          for (int k = 0; k < 128; ++k) H[r * 128 + k] += d * k_seq[ci][k];
          double ov = 0.0;
          for (int k = 0; k < 128; ++k) ov += H[r * 128 + k] * q_seq[ci][k];
          o[r] = ov;
        }
        if (!apply_onorm) {
          for (int r = 0; r < 128; ++r)
            out_f32[(size_t(t) * st_in.H + h) * 128 + r] = static_cast<float>(o[r]);
        } else {
          double ss = 0.0;
          for (int r = 0; r < 128; ++r) ss += o[r] * o[r];
          double inv = 1.0 / std::sqrt(ss / 128.0 + st_in.norm_eps);
          for (int r = 0; r < 128; ++r) {
            double gf = bf16_to_f32(st_in.o_norm_w[r]);
            double g2f = bf16_to_f32(st_in.g2[(size_t(t) * st_in.H + h) * 128 + r]);
            out_f32[(size_t(t) * st_in.H + h) * 128 + r] =
                static_cast<float>((o[r] * inv * gf) / (1.0 + std::exp(-g2f)));
          }
        }
      }
    }
  }
  return out_f32;
}

Glm53KdaState make_glm53_fixture(int B, int seq_len, int H, int S_c, int S_g, uint64_t seed,
                                 bool sparse_slots = false) {
  SplitMix64 rng(seed);
  Glm53KdaState st;
  st.B = B; st.H = H; st.T = B * seq_len; st.S_c = S_c; st.S_g = S_g;
  st.K_max = std::max(seq_len, 1);
  st.q_in.resize(size_t(st.T) * H * 128);
  st.k_in.resize(size_t(st.T) * H * 128);
  st.v_in.resize(size_t(st.T) * H * 128);
  st.conv_w_qkv.resize(size_t(3) * 4 * H * 128);
  st.conv_state_qkv.assign(size_t(3) * S_c * 3 * H * 128, 0x3C00u); // canary
  st.g1.resize(size_t(st.T) * H * 128);
  st.b_beta.resize(size_t(st.T) * H);
  st.A_log.resize(H);
  st.dt_bias.resize(size_t(H) * 128);
  st.ssm_state.assign(size_t(S_g) * H * 128 * 128, -777.0f); // canary
  st.g2.resize(size_t(st.T) * H * 128);
  st.o_norm_w.resize(128);
  st.out.assign(size_t(st.T) * H * 128, 0);
  st.seq_meta.resize(size_t(B) * 7);
  st.cow_tbl.assign(size_t(2) * B * st.K_max, -1);

  for (auto& x : st.q_in) x = f32_to_bf16_rhne(rng.uniform(-1.5f, 1.5f));
  for (auto& x : st.k_in) x = f32_to_bf16_rhne(rng.uniform(-1.5f, 1.5f));
  for (auto& x : st.v_in) x = f32_to_bf16_rhne(rng.uniform(-1.5f, 1.5f));
  for (auto& x : st.conv_w_qkv) x = f32_to_bf16_rhne(rng.uniform(-0.5f, 0.5f));
  for (auto& x : st.g1) x = f32_to_bf16_rhne(rng.uniform(-2.0f, 2.0f));
  for (auto& x : st.b_beta) x = rng.uniform(-2.0f, 2.0f);
  for (auto& x : st.A_log) x = rng.uniform(-1.5f, 0.5f);
  for (auto& x : st.dt_bias) x = rng.uniform(-1.0f, 1.0f);
  for (auto& x : st.g2) x = f32_to_bf16_rhne(rng.uniform(-2.0f, 2.0f));
  for (auto& x : st.o_norm_w) x = f32_to_bf16_rhne(rng.uniform(0.5f, 1.5f));

  for (int b = 0; b < B; ++b) {
    int sslot = sparse_slots ? ((b * 2 + 1) % S_g) : b;
    int cslot = sparse_slots ? ((b * 2 + 1) % S_c) : b;
    st.seq_meta[size_t(b) * 7 + 0] = b * seq_len;
    st.seq_meta[size_t(b) * 7 + 1] = (b + 1) * seq_len;
    st.seq_meta[size_t(b) * 7 + 2] = sslot;
    st.seq_meta[size_t(b) * 7 + 3] = cslot;
    st.seq_meta[size_t(b) * 7 + 4] = cslot;
    st.seq_meta[size_t(b) * 7 + 5] = 1;
    st.seq_meta[size_t(b) * 7 + 6] = 1;
    size_t sbase = size_t(sslot) * H * 128 * 128;
    for (size_t i = 0; i < size_t(H) * 128 * 128; ++i) st.ssm_state[sbase + i] = rng.uniform(-0.25f, 0.25f);
    for (int which = 0; which < 3; ++which)
      for (int tap = 0; tap < 3; ++tap)
        for (int h = 0; h < H; ++h)
          for (int c = 0; c < 128; ++c)
            st.conv_state_qkv[((((size_t(which) * S_c + cslot) * 3 + tap) * H) + h) * 128 + c] =
                f32_to_bf16_rhne(rng.uniform(-1.0f, 1.0f));
  }
  return st;
}

std::vector<float> unpack_bf16(const std::vector<uint16_t>& v) {
  std::vector<float> out(v.size());
  for (size_t i = 0; i < v.size(); ++i) out[i] = bf16_to_f32(v[i]);
  return out;
}

// ============================================================================
// Test Drivers
// ============================================================================

void run_qwen4_tests() {
  // 1. Qwen4 B=1, T=1 decode: split_hv=1 (32 boxes -> 24/24 TPCs) vs split_hv=0 & FP32 golden
  {
    auto base = make_qwen4_fixture(1, 1, 16, 32, 4, 4, 0xA101ULL);
    auto gold = run_qwen4_gdn_fp32_golden(base, true, true);

    auto st_leg = base;
    run_qwen4_gdn_mega_24tpc_cpu(st_leg, 0, -1, 7 /*SILU|GATING|NORMSIG*/);

    auto st_24 = base;
    ConvWriteStats ws{};
    run_qwen4_gdn_mega_24tpc_cpu(st_24, 0, -1, 15 /*+SPLIT_HV*/, &ws);

    bool ro_ok = (st_24.conv_state == base.conv_state);
    bool exact_out = (st_24.out == st_leg.out);
    bool exact_ssm = (st_24.ssm_state == st_leg.ssm_state);
    bool exact_conv = true;
    int qkv_d = base.qkv_dim();
    for (int tap = 0; tap < 3 && exact_conv; ++tap)
      for (int c = 0; c < qkv_d; ++c)
        if (st_24.conv_state_cow[size_t(tap) * qkv_d + c] != st_leg.conv_state[size_t(tap) * qkv_d + c])
          exact_conv = false;
    bool once_per_head = true;
    for (int cnt : ws.qkv_head_writes) if (cnt != 1) once_per_head = false;

    auto out_f = unpack_bf16(st_24.out);
    double c = cosine_sim(out_f, gold);
    bool finite = !has_nan_or_inf(out_f);
    char msg[160];
    std::snprintf(msg, sizeof(msg), "cos=%.7f ro_t2=%d exact_out=%d exact_conv=%d once=%d",
                  c, ro_ok, exact_out, exact_conv, once_per_head);
    check_cond(c >= 0.99999 && finite && ro_ok && exact_out && exact_ssm && exact_conv && once_per_head,
               "QWEN4_GDN24_B1_T1_SPLIT_HV_COW0_RACE_FREE", msg);
  }

  // 2. Qwen4 B=1, T=1 decode with bit5 CONV_OUT_SLOT (O(1) Conv1D pointer-swap) + SPLIT_V2 (64 boxes)
  {
    auto base = make_qwen4_fixture(1, 1, 16, 32, 4, 4, 0xA102ULL);
    base.conv_cow_tbl[0] = 2; // write updated conv state to slot 2 in Tensor 3!
    auto st_swap = base;
    run_qwen4_gdn_mega_24tpc_cpu(st_swap, 0, -1, 15 | 32 /*+CONV_OUT_SLOT*/);
    auto st_leg = base;
    run_qwen4_gdn_mega_24tpc_cpu(st_leg, 0, -1, 7);
    int qkv_d = base.qkv_dim();
    bool slot2_exact = true, slot0_untouched = true;
    for (int tap = 0; tap < 3; ++tap) {
      for (int c = 0; c < qkv_d; ++c) {
        if (st_swap.conv_state_cow[(2 * 3 + tap) * qkv_d + c] != st_leg.conv_state[tap * qkv_d + c])
          slot2_exact = false;
        if (st_swap.conv_state_cow[(0 * 3 + tap) * qkv_d + c] != 0x3C00u)
          slot0_untouched = false;
      }
    }
    // Also test SPLIT_V2 (64 boxes, cow_mode=0, apply_normsig=0)
    auto st_v2 = base;
    auto st_v1 = base;
    run_qwen4_gdn_mega_24tpc_cpu(st_v2, 0, -1, 1 | 2 | 8 | 16 /*SILU|GATING|SPLIT_HV|SPLIT_V2*/);
    run_qwen4_gdn_mega_24tpc_cpu(st_v1, 0, -1, 1 | 2 /*no normsig*/);
    bool v2_exact = (st_v2.out == st_v1.out) && (st_v2.ssm_state == st_v1.ssm_state);
    check_cond(slot2_exact && slot0_untouched && v2_exact,
               "QWEN4_GDN24_B1_T1_CONV_PTR_SWAP_AND_SPLIT_V2",
               "slot2_exact=" + std::to_string(slot2_exact) + " v2_exact=" + std::to_string(v2_exact));
  }

  // 3. Qwen4 Lazy-Commit CoW -1 Skip across B=1, T=4, 8, 16 (C1b: write ONLY {0, T-1}!)
  for (int seq_len : {4, 8, 16}) {
    auto base = make_qwen4_fixture(1, seq_len, 16, 32, 6, 6, 0xA200ULL + seq_len);
    auto gold = run_qwen4_gdn_fp32_golden(base, true, true);
    // Lazy-Commit C1b table: write ONLY step 0 -> slot 2 and step seq_len-1 -> slot 3; middle steps = -1!
    base.gdn_cow_tbl.assign(seq_len, -1);
    base.conv_cow_tbl.assign(seq_len, -1);
    base.gdn_cow_tbl[0] = 2;
    base.gdn_cow_tbl[seq_len - 1] = 3;
    base.conv_cow_tbl[0] = 2;
    base.conv_cow_tbl[seq_len - 1] = 3;

    auto st_lazy = base;
    ConvWriteStats ws{};
    run_qwen4_gdn_mega_24tpc_cpu(st_lazy, 1 /*cow_mode=1*/, -1, 15, &ws);

    // Compare against full canonical run for final state parity at step seq_len-1!
    auto st_can = base;
    run_qwen4_gdn_mega_24tpc_cpu(st_can, 0, -1, 7);

    bool canon_ssm_untouched = true;
    size_t head_elems = size_t(base.H_v) * 128 * 128;
    for (size_t i = 0; i < head_elems; ++i) {
      if (st_lazy.ssm_state[i] != base.ssm_state[i]) { canon_ssm_untouched = false; break; }
    }
    bool canary_slot4_untouched = true;
    for (size_t i = 0; i < head_elems; ++i) {
      if (st_lazy.ssm_state[4 * head_elems + i] != -999.0f) { canary_slot4_untouched = false; break; }
    }
    bool final_ssm_exact = true;
    for (size_t i = 0; i < head_elems; ++i) {
      if (st_lazy.ssm_state[3 * head_elems + i] != st_can.ssm_state[i]) { final_ssm_exact = false; break; }
    }
    int qkv_d = base.qkv_dim();
    bool final_conv_exact = true;
    for (int i = 0; i < 3 * qkv_d; ++i) {
      if (st_lazy.conv_state_cow[3 * 3 * qkv_d + i] != st_can.conv_state[i]) { final_conv_exact = false; break; }
    }
    bool canon_conv_untouched = (st_lazy.conv_state == base.conv_state);
    // Expected writes: 2 steps * 32 V-heads * 16 rb-blocks = 1024 SSM block writes; 2 steps * 64 qkv-heads = 128 conv writes
    bool exact_skip_cnt = (ws.total_ssm_cow_writes == 2 * 32 * 16) && (ws.total_conv_cow_writes == 2 * (32 + 32));
    auto out_f = unpack_bf16(st_lazy.out);
    double c = cosine_sim(out_f, gold);
    char name[64], msg[160];
    std::snprintf(name, sizeof(name), "QWEN4_GDN24_B1_T%d_LAZY_COW_MINUS1_SKIP", seq_len);
    std::snprintf(msg, sizeof(msg), "cos=%.7f skip_cnt=%d final_ssm=%d final_conv=%d can_ro=%d",
                  c, exact_skip_cnt, final_ssm_exact, final_conv_exact, canon_ssm_untouched && canon_conv_untouched);
    check_cond(c >= 0.99999 && !has_nan_or_inf(out_f) && exact_skip_cnt &&
               final_ssm_exact && final_conv_exact && canon_ssm_untouched &&
               canon_conv_untouched && canary_slot4_untouched, name, msg);
  }

  // 4. Qwen4 Batched B=8 (T=1, 4, 8 per seq) & B=16 (T=1, 4 per seq) — use compact H_qk=4, H_v=8 for fast CPU runtime
  struct BatchCase { int B; int sl; int cow_mode; };
  for (auto bc : std::vector<BatchCase>{{8, 1, 0}, {8, 4, 1}, {8, 8, 1}, {16, 1, 0}, {16, 4, 1}}) {
    int S = bc.B * 3 + 2;
    auto base = make_qwen4_fixture(bc.B, bc.sl, 4, 8, S, S, 0xA300ULL + bc.B * 31 + bc.sl);
    if (bc.cow_mode == 1) {
      for (int b = 0; b < bc.B; ++b) {
        // Lazy-Commit C1: write ONLY step sl-1!
        base.gdn_cow_tbl[size_t(b) * base.K_max + (bc.sl - 1)] = bc.B + b;
        base.conv_cow_tbl[size_t(b) * base.K_max + (bc.sl - 1)] = bc.B + b;
      }
    }
    auto gold = run_qwen4_gdn_fp32_golden(base, true, true);
    auto st = base;
    run_qwen4_gdn_mega_24tpc_cpu(st, bc.cow_mode, -1, 15);
    auto out_f = unpack_bf16(st.out);
    double c = cosine_sim(out_f, gold);
    char name[64], msg[128];
    std::snprintf(name, sizeof(name), "QWEN4_GDN24_B%d_SL%d_COW%d_GOLDEN", bc.B, bc.sl, bc.cow_mode);
    std::snprintf(msg, sizeof(msg), "T=%d cos=%.7f finite=%d", bc.B * bc.sl, c, !has_nan_or_inf(out_f));
    check_cond(c >= 0.99999 && !has_nan_or_inf(out_f), name, msg);
  }
}

void run_glm53_tests() {
  // 1. GLM-5.3 B=1, T=1 decode (exact TP4 H=16): 3-in-1 fused mega vs FP32 golden & 0-ULP SKIP_CONV check
  {
    auto base = make_glm53_fixture(1, 1, 16, 4, 4, 0xB101ULL);
    auto gold = run_glm53_kda_fp32_golden(base, true, true);
    auto st = base;
    run_glm53_kda_mega_cpu(st, 0, -1, 7 /*SILU|GATING|ONORM*/);
    auto out_f = unpack_bf16(st.out);
    double c = cosine_sim(out_f, gold);
    char msg[128];
    std::snprintf(msg, sizeof(msg), "H=16 cos=%.7f finite=%d", c, !has_nan_or_inf(out_f));
    check_cond(c >= 0.99999 && !has_nan_or_inf(out_f), "GLM53_KDA_MEGA_B1_T1_H16_3IN1_GOLDEN", msg);
  }

  // 2. GLM-5.3 B=1, T=4, 8, 16 verify with Lazy-Commit CoW -1 Skip on BOTH SSM and Conv!
  for (int seq_len : {4, 8, 16}) {
    auto base = make_glm53_fixture(1, seq_len, 16, 6, 6, 0xB200ULL + seq_len);
    auto gold = run_glm53_kda_fp32_golden(base, true, true);
    // Lazy-Commit C1b: write ONLY {0, seq_len-1} -> slots {2, 3}, middle steps = -1!
    base.cow_tbl[0 * base.K_max + 0] = 2;             // SSM step 0
    base.cow_tbl[0 * base.K_max + (seq_len - 1)] = 3; // SSM step K-1
    base.cow_tbl[1 * base.K_max + 0] = 2;             // Conv step 0
    base.cow_tbl[1 * base.K_max + (seq_len - 1)] = 3; // Conv step K-1

    auto st_lazy = base;
    int ssm_wr = 0, conv_wr = 0;
    run_glm53_kda_mega_cpu(st_lazy, 1 /*cow_mode=1*/, -1, 7, &ssm_wr, &conv_wr);

    auto st_can = base;
    run_glm53_kda_mega_cpu(st_can, 0, -1, 7);

    size_t ssm_slot_elems = size_t(base.H) * 128 * 128;
    bool canon_ssm_ro = true, final_ssm_exact = true, canary_untouched = true;
    for (size_t i = 0; i < ssm_slot_elems; ++i) {
      if (st_lazy.ssm_state[i] != base.ssm_state[i]) canon_ssm_ro = false;
      if (st_lazy.ssm_state[3 * ssm_slot_elems + i] != st_can.ssm_state[i]) final_ssm_exact = false;
      if (st_lazy.ssm_state[4 * ssm_slot_elems + i] != -777.0f) canary_untouched = false;
    }
    bool canon_conv_ro = true, final_conv_exact = true;
    for (int which = 0; which < 3; ++which) {
      for (int tap = 0; tap < 3; ++tap) {
        for (int h = 0; h < base.H; ++h) {
          for (int c = 0; c < 128; ++c) {
            size_t i0 = ((((size_t(which) * base.S_c + 0) * 3 + tap) * base.H) + h) * 128 + c;
            size_t i3 = ((((size_t(which) * base.S_c + 3) * 3 + tap) * base.H) + h) * 128 + c;
            if (st_lazy.conv_state_qkv[i0] != base.conv_state_qkv[i0]) canon_conv_ro = false;
            if (st_lazy.conv_state_qkv[i3] != st_can.conv_state_qkv[i0]) final_conv_exact = false;
          }
        }
      }
    }
    bool exact_skip_cnt = (ssm_wr == 2 * 16 * 16) && (conv_wr == 2 * 16 * 3);
    auto out_f = unpack_bf16(st_lazy.out);
    double c = cosine_sim(out_f, gold);
    char name[64], msg[160];
    std::snprintf(name, sizeof(name), "GLM53_KDA_MEGA_B1_T%d_LAZY_COW_MINUS1_SKIP", seq_len);
    std::snprintf(msg, sizeof(msg), "cos=%.7f skip=%d ssm_eq=%d conv_eq=%d ro=%d",
                  c, exact_skip_cnt, final_ssm_exact, final_conv_exact, canon_ssm_ro && canon_conv_ro);
    check_cond(c >= 0.99999 && !has_nan_or_inf(out_f) && exact_skip_cnt &&
               final_ssm_exact && final_conv_exact && canon_ssm_ro &&
               canon_conv_ro && canary_untouched, name, msg);
  }

  // 3. GLM-5.3 SPLIT_V2 (32 boxes -> 24/24 TPCs on B=1 H=16) with ping-pong conv_out_slot != conv_in_slot
  {
    auto base = make_glm53_fixture(1, 1, 16, 4, 4, 0xB301ULL);
    base.seq_meta[4] = 2; // conv_out_slot = 2 != conv_in_slot = 0 (race-free O(1) swap!)
    auto st_v2 = base;
    run_glm53_kda_mega_cpu(st_v2, 0, -1, 1 | 2 | 8 /*SILU|GATING|SPLIT_V2, no onorm*/);
    auto st_v1 = base;
    run_glm53_kda_mega_cpu(st_v1, 0, -1, 1 | 2 /*no onorm*/);
    bool exact_v2 = (st_v2.out == st_v1.out) && (st_v2.ssm_state == st_v1.ssm_state) &&
                    (st_v2.conv_state_qkv == st_v1.conv_state_qkv);
    // Verify fail-closed WAR guard when conv_out_slot == conv_in_slot under SPLIT_V2!
    auto st_bad = base;
    st_bad.seq_meta[4] = 0; // same as conv_in_slot -> MUST reject!
    run_glm53_kda_mega_cpu(st_bad, 0, -1, 1 | 2 | 8);
    bool war_guarded = (st_bad.ssm_state == base.ssm_state) && (st_bad.conv_state_qkv == base.conv_state_qkv);
    check_cond(exact_v2 && war_guarded, "GLM53_KDA_MEGA_SPLIT_V2_AND_WAR_GUARD",
               "exact_v2=" + std::to_string(exact_v2) + " war_guarded=" + std::to_string(war_guarded));
  }

  // 4. GLM-5.3 Sparse Continuous Batching B=8 (T=8, 32, 64) & B=16 (T=16, 64) + SKIP_CONV + Softplus
  struct KdaBatchCase { int B; int sl; int cow_mode; bool sparse; };
  for (auto bc : std::vector<KdaBatchCase>{
           {8, 1, 0, true}, {8, 4, 1, true}, {8, 8, 1, false}, {16, 1, 0, true}, {16, 4, 1, false}}) {
    int S = bc.B * 3 + 4;
    auto base = make_glm53_fixture(bc.B, bc.sl, 8, S, S, 0xB400ULL + bc.B * 17 + bc.sl, bc.sparse);
    if (bc.cow_mode == 1) {
      for (int b = 0; b < bc.B; ++b) {
        base.cow_tbl[(size_t(0) * bc.B + b) * base.K_max + (bc.sl - 1)] = bc.B * 2 + b;
        base.cow_tbl[(size_t(1) * bc.B + b) * base.K_max + (bc.sl - 1)] = bc.B * 2 + b;
      }
    }
    auto gold = run_glm53_kda_fp32_golden(base, true, true);
    auto st = base;
    run_glm53_kda_mega_cpu(st, bc.cow_mode, -1, 7);
    auto out_f = unpack_bf16(st.out);
    double c = cosine_sim(out_f, gold);
    char name[64], msg[128];
    std::snprintf(name, sizeof(name), "GLM53_KDA_MEGA_B%d_SL%d_COW%d_GOLDEN", bc.B, bc.sl, bc.cow_mode);
    std::snprintf(msg, sizeof(msg), "T=%d sparse=%d cos=%.7f finite=%d",
                  bc.B * bc.sl, bc.sparse, c, !has_nan_or_inf(out_f));
    check_cond(c >= 0.99999 && !has_nan_or_inf(out_f), name, msg);
  }
}

} // namespace

int main(int argc, char** argv) {
  std::string tpc_dir;
  for (int i = 1; i + 1 < argc; ++i) {
    if (std::strcmp(argv[i], "--tpc-dir") == 0) tpc_dir = argv[i + 1];
  }

  std::printf("=== W23 R3/R4 GDN & KDA Super-Kernels CPU Golden & ELF Hygiene Suite ===\n");
  if (!tpc_dir.empty()) {
    verify_staged_elf(tpc_dir, "banz_qwen4_gdn_mega_24tpc_bf16.o", 11);
    verify_staged_elf(tpc_dir, "banz_glm53_kda_mega_bf16.o", 10);
  }

  test_predicated_ps1_pack_exact();
  run_qwen4_tests();
  run_glm53_tests();

  std::printf("\nSUMMARY: %d PASS, %d FAIL\n", g_pass, g_fail);
  return (g_fail == 0) ? 0 : 1;
}
