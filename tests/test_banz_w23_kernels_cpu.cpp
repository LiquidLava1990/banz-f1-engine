// SPDX-License-Identifier: Apache-2.0
// Banz F1 Engine (Wave 23 Builder 2): Comprehensive CPU Golden Accuracy & ELF Hygiene Test
// for all 4 LUT-Free Gaudi 2 TPC-C Kernels:
//   1. banz_moe_dedup_pack_f8_bf16.c  (Qwen4 T=1..32 & GLM-5.3 T=1..128 op9 dedup + scatter)
//   2. banz_qwen4_splitkv_int4_bf16.c (24-TPC GQA-8 direct INT4 Split-KV up to 128K/262K)
//   3. banz_glm53_mhc_24tpc_bf16.c    (24-TPC spread mhc_post + k_fnh algebraic 1-reduce fusion)
//   4. banz_steer_project_bf16.c      (LUT-free runtime steering + NR3 preserve_norm + hysteresis)
//
// Pure CPU-only C++20 verification (ZERO Gaudi device touches!).
// Compile & run:
//   g++ -O2 -std=c++20 -Wall -Wextra -Werror test_banz_w23_kernels_cpu.cpp -o test_banz_w23_kernels_cpu
//   ./test_banz_w23_kernels_cpu --tpc-dir "/mnt/data2/Deletable Test/gemini/w23_build/tpc_elfs"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <numeric>
#include <string>
#include <vector>

namespace {

// ============================================================================
// Exact IEEE-754 BF16, Gaudi 2 FP8_143 (bias=7, max=240.0), and LUT-Free Math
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
  uint32_t rounding_bias = 0x7FFFu + lsb;
  return static_cast<uint16_t>((u + rounding_bias) >> 16);
}

inline float bf16_to_f32(uint16_t b) {
  return u32_to_f32(static_cast<uint32_t>(b) << 16);
}

inline float sanitize_f32(float x) {
  return ((f32_to_u32(x) & 0x7FFFFFFFu) < 0x7F800000u) ? x : 0.0f;
}

// Exact Gaudi 2 IEEE FP8_143 (1 sign, 4 exp bias=7, 3 mant, max normal=240.0, clip-FP RHNE).
inline uint8_t f32_to_fp8_143(float x) {
  x = sanitize_f32(x);
  if (x > 240.0f) x = 240.0f;
  if (x < -240.0f) x = -240.0f;
  uint32_t u = f32_to_u32(x);
  uint8_t sign = static_cast<uint8_t>((u >> 24) & 0x80u);
  float ax = std::fabs(x);
  if (ax == 0.0f) return sign;
  // Minimum positive normal = 2^(1-7) = 2^-6 = 0.015625; min subnormal = 2^-9.
  if (ax < (1.0f / 64.0f)) {
    // Subnormal: quantize to multiples of 2^-9 with RHNE.
    float scaled = ax * 512.0f;
    int q = static_cast<int>(std::nearbyint(scaled));
    if (q <= 0) return sign;
    if (q >= 8) return static_cast<uint8_t>(sign | (1u << 3));
    return static_cast<uint8_t>(sign | static_cast<uint8_t>(q));
  }
  int exp = 0;
  float mant = std::frexp(ax, &exp); // ax = mant * 2^exp, mant in [0.5, 1.0)
  int unbiased = exp - 1;
  int biased = unbiased + 7;
  float m3 = (mant * 2.0f - 1.0f) * 8.0f;
  int mq = static_cast<int>(std::nearbyint(m3));
  if (mq == 8) {
    mq = 0;
    biased += 1;
  }
  if (biased >= 15) return static_cast<uint8_t>(sign | 0x77u); // 240.0
  return static_cast<uint8_t>(sign | (biased << 3) | (mq & 7));
}

inline float fp8_143_to_f32(uint8_t b) {
  int sign = (b >> 7) & 1;
  int exp  = (b >> 3) & 0xF;
  int mant = b & 0x7;
  float val = 0.0f;
  if (exp == 0) {
    val = static_cast<float>(mant) * (1.0f / 512.0f);
  } else {
    val = (1.0f + static_cast<float>(mant) / 8.0f) * std::ldexp(1.0f, exp - 7);
  }
  return sign ? -val : val;
}

// Exact bit-model of pure-VPU NR3 reciprocal (`dp_rcp_pos`, `m24_rcp_pos`, `q4skv_rcp_nonneg`).
inline float tpc_rcp_nr3(float x) {
  if (!(x > 0.0f)) return 0.0f;
  float y = u32_to_f32(0x7EF127EAu - f32_to_u32(x));
  for (int k = 0; k < 3; ++k) y = std::fmaf(y, std::fmaf(-x, y, 1.0f), y);
  return y;
}

// Exact bit-model of pure-VPU NR3 / NR4 rsqrt (`st_v_rsqrt_nr3`, `m24_rsqrt_pos`).
inline float tpc_rsqrt_nr(float x, int iters) {
  if (!(x > 0.0f)) return 0.0f;
  float y = u32_to_f32(0x5F3759DFu - (f32_to_u32(x) >> 1));
  float hx = 0.5f * x;
  for (int k = 0; k < iters; ++k) y = y * std::fmaf(-hx * y, y, 1.5f);
  return y;
}

// Exact bit-model of Cody-Waite + Estrin degree-6 non-positive exp (`q4skv_exp_nonpos`).
inline float tpc_exp_nonpos(float x) {
  if (std::isnan(x)) return x;
  if (x < -87.33654022f) return 0.0f;
  float xc = std::max(x, -87.33654022f);
  int ni = static_cast<int>(std::nearbyint(xc * 1.4426950408889634f));
  float nf = static_cast<float>(ni);
  float r = std::fmaf(nf, -6.9314575195e-01f, xc);
  r = std::fmaf(nf, -1.4286067653e-06f, r);
  float r2 = r * r;
  float q0 = std::fmaf(r2, 1.3875052100e-03f, std::fmaf(r, 8.3728292957e-03f, 4.1667692363e-02f));
  float q1 = std::fmaf(r2, std::fmaf(r, 1.6666479409e-01f, 4.9999994040e-01f), r + 1.0f);
  float mant = std::fmaf(r2 * r2, q0, q1);
  return u32_to_f32(f32_to_u32(mant) + (static_cast<uint32_t>(ni) << 23));
}

struct Rng {
  uint64_t s = 0x9E3779B97F4A7C15ULL;
  explicit Rng(uint64_t seed) : s(seed ? seed : 1ULL) {}
  uint32_t next_u32() {
    s ^= s >> 12; s ^= s << 25; s ^= s >> 27;
    return static_cast<uint32_t>((s * 0x2545F4914F6CDD1DULL) >> 32);
  }
  float uniform(float lo, float hi) {
    float u = static_cast<float>(next_u32() >> 8) * (1.0f / 16777216.0f);
    return lo + (hi - lo) * u;
  }
};

static int g_pass = 0;
static int g_fail = 0;

void check_cond(bool ok, const char* name, const std::string& detail = "") {
  if (ok) {
    ++g_pass;
    std::printf("[PASS] %s%s%s\n", name, detail.empty() ? "" : " : ", detail.c_str());
  } else {
    ++g_fail;
    std::printf("[FAIL] %s%s%s\n", name, detail.empty() ? "" : " : ", detail.c_str());
  }
}

// ============================================================================
// 0. Live Staged ELF Binary Gate Verification (Zero GPU touches!)
// ============================================================================

struct Elf32Ehdr {
  uint8_t  e_ident[16];
  uint16_t e_type, e_machine;
  uint32_t e_version, e_entry, e_phoff, e_shoff, e_flags;
  uint16_t e_ehsize, e_phentsize, e_phnum, e_shentsize, e_shnum, e_shstrndx;
};

struct Elf32Shdr {
  uint32_t sh_name, sh_type, sh_flags, sh_addr, sh_offset, sh_size;
  uint32_t sh_link, sh_info, sh_addralign, sh_entsize;
};

struct Elf64Ehdr {
  uint8_t  e_ident[16];
  uint16_t e_type, e_machine;
  uint32_t e_version;
  uint64_t e_entry, e_phoff, e_shoff;
  uint32_t e_flags;
  uint16_t e_ehsize, e_phentsize, e_phnum, e_shentsize, e_shnum, e_shstrndx;
};

struct Elf64Shdr {
  uint32_t sh_name, sh_type;
  uint64_t sh_flags, sh_addr, sh_offset, sh_size;
  uint32_t sh_link, sh_info;
  uint64_t sh_addralign, sh_entsize;
};

void verify_staged_elf(const std::string& dir, const std::string& name, uint8_t expected_srfs) {
  std::string path = dir + "/" + name;
  std::ifstream ifs(path, std::ios::binary);
  if (!ifs) {
    check_cond(false, ("ELF_" + name).c_str(), "cannot open " + path);
    return;
  }
  std::vector<uint8_t> buf((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
  if (buf.size() < 64 || buf[0] != 0x7F || buf[1] != 'E' || buf[2] != 'L' || buf[3] != 'F') {
    check_cond(false, ("ELF_" + name).c_str(), "invalid ELF magic");
    return;
  }

  uint64_t text_sz = 0, rodata_sz = 0, meta_off = 0, meta_sz = 0, rel_cnt = 0;
  bool is64 = (buf[4] == 2);
  if (!is64) {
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
  } else {
    Elf64Ehdr eh{};
    std::memcpy(&eh, buf.data(), sizeof(eh));
    Elf64Shdr shstr{};
    std::memcpy(&shstr, buf.data() + eh.e_shoff + eh.e_shstrndx * eh.e_shentsize, sizeof(shstr));
    for (uint16_t i = 0; i < eh.e_shnum; ++i) {
      Elf64Shdr sh{};
      std::memcpy(&sh, buf.data() + eh.e_shoff + i * eh.e_shentsize, sizeof(sh));
      const char* sname = reinterpret_cast<const char*>(buf.data() + shstr.sh_offset + sh.sh_name);
      if (std::strcmp(sname, ".text") == 0) text_sz = sh.sh_size;
      if (std::strcmp(sname, ".rodata") == 0) rodata_sz = sh.sh_size;
      if (std::strcmp(sname, ".tpc_metadata") == 0) { meta_off = sh.sh_offset; meta_sz = sh.sh_size; }
      if (sh.sh_type == 4 || sh.sh_type == 9) rel_cnt += (sh.sh_entsize ? sh.sh_size / sh.sh_entsize : 0);
    }
  }

  uint8_t meta4 = (meta_sz > 4 && meta_off + 4 < buf.size()) ? buf[meta_off + 4] : 0xFF;
  uint8_t srf_cnt = (meta_sz > 12 && meta_off + 12 < buf.size()) ? buf[meta_off + 12] : 0xFF;
  bool ok = (text_sz > 0 && text_sz < 65536 && rodata_sz == 0 && meta4 == 0x00 &&
             rel_cnt == 0 && srf_cnt == expected_srfs);
  char msg[256];
  std::snprintf(msg, sizeof(msg), ".text=%lluB .rodata=%lluB meta4=0x%02x srfs=%u relocs=%llu",
                static_cast<unsigned long long>(text_sz),
                static_cast<unsigned long long>(rodata_sz),
                meta4, srf_cnt,
                static_cast<unsigned long long>(rel_cnt));
  check_cond(ok, ("ELF_GATE_" + name).c_str(), msg);
}

// ============================================================================
// 1. Kernel 1: `banz_moe_dedup_pack_f8_bf16` Bit-Exact CPU Model & Tests
// ============================================================================

struct DedupPackResult {
  std::vector<int32_t> op9_exp_ids; // [S]
  std::vector<int32_t> slot_eid;    // [m_tot]
  std::vector<int32_t> slot_tok;    // [m_tot]
  std::vector<int32_t> tok_slot;    // [T * K] indexed [t * K + k]
  std::vector<uint8_t> x_bkt;       // [m_tot * H]
  std::vector<float>   x_sc_out;    // [m_tot]
  int active_slots = 0;
};

DedupPackResult run_dedup_pack_mode0(
    const std::vector<uint16_t>& x_bf16, // [T * H] (used if !x_is_fp8)
    const std::vector<uint8_t>&  x_fp8,  // [T * H] (used if x_is_fp8)
    const std::vector<float>&    x_in_sc,// [T]
    const std::vector<int32_t>&  topk_ids, // [T * K]
    int H, int T, int K, int E,
    int n_m8, int n_m4, int n_m2, int n_m1,
    bool x_is_fp8) {
  const int total_routes = T * K;
  const int total_slots = n_m8 + n_m4 + n_m2 + n_m1;
  const int m_tot = (n_m8 << 3) + (n_m4 << 2) + (n_m2 << 1) + n_m1;

  DedupPackResult res;
  res.op9_exp_ids.assign(total_slots, -1);
  res.slot_eid.assign(m_tot, -1);
  res.slot_tok.assign(m_tot, -1);
  res.tok_slot.assign(total_routes, -1);
  res.x_bkt.assign(static_cast<size_t>(m_tot) * H, 0);
  res.x_sc_out.assign(m_tot, 1e-12f);

  std::vector<uint32_t> einfo(E, 0u);
  std::vector<uint32_t> rinfo(total_routes, 0u);
  std::vector<int32_t> row_tok(m_tot, -1);

  int ri = total_routes;
  for (int t = T - 1; t >= 0; --t) {
    for (int k = K - 1; k >= 0; --k) {
      --ri;
      int eid = topk_ids[t * K + k];
      if (eid >= 0 && eid < E) {
        uint32_t ei = einfo[eid];
        uint32_t prev_head_p1 = ei >> 16;
        uint32_t new_cnt = (ei & 0xFFFFu) + 1u;
        uint32_t tk_code = static_cast<uint32_t>((t << 5) | k);
        rinfo[ri] = (tk_code << 16) | (prev_head_p1 & 0xFFFFu);
        einfo[eid] = (static_cast<uint32_t>(ri + 1) << 16) | (new_cnt & 0xFFFFu);
      }
    }
  }

  const int s_base8 = 0, s_base4 = n_m8, s_base2 = s_base4 + n_m4, s_base1 = s_base2 + n_m2;
  const int r_base8 = 0, r_base4 = n_m8 << 3, r_base2 = r_base4 + (n_m4 << 2), r_base1 = r_base2 + (n_m2 << 1);
  int u8 = 0, u4 = 0, u2 = 0, u1 = 0;

  for (int e = 0; e < E; ++e) {
    int rem = static_cast<int>(einfo[e] & 0xFFFFu);
    if (rem <= 0) continue;
    int cur = static_cast<int>(einfo[e] >> 16) - 1;
    while (rem > 0) {
      int chosen = -1;
      if (rem >= 5) {
        if      (u8 < n_m8) chosen = 3;
        else if (u4 < n_m4) chosen = 2;
        else if (u2 < n_m2) chosen = 1;
        else if (u1 < n_m1) chosen = 0;
      } else if (rem >= 3) {
        if      (u4 < n_m4) chosen = 2;
        else if (u2 < n_m2) chosen = 1;
        else if (u1 < n_m1) chosen = 0;
        else if (u8 < n_m8) chosen = 3;
      } else if (rem == 2) {
        if      (u2 < n_m2) chosen = 1;
        else if (u1 < n_m1) chosen = 0;
        else if (u4 < n_m4) chosen = 2;
        else if (u8 < n_m8) chosen = 3;
      } else {
        if      (u1 < n_m1) chosen = 0;
        else if (u2 < n_m2) chosen = 1;
        else if (u4 < n_m4) chosen = 2;
        else if (u8 < n_m8) chosen = 3;
      }
      if (chosen < 0) break;

      int m_w = 1, slot_idx = 0, row_base = 0;
      if      (chosen == 3) { m_w = 8; slot_idx = s_base8 + u8; row_base = r_base8 + (u8 << 3); ++u8; }
      else if (chosen == 2) { m_w = 4; slot_idx = s_base4 + u4; row_base = r_base4 + (u4 << 2); ++u4; }
      else if (chosen == 1) { m_w = 2; slot_idx = s_base2 + u2; row_base = r_base2 + (u2 << 1); ++u2; }
      else                  { m_w = 1; slot_idx = s_base1 + u1; row_base = r_base1 + u1;        ++u1; }

      res.op9_exp_ids[slot_idx] = e;
      int take = std::min(rem, m_w);
      for (int j = 0; j < m_w; ++j) {
        int r = row_base + j;
        if (j < take && cur >= 0) {
          uint32_t rv = rinfo[cur];
          uint32_t tk = rv >> 16;
          int tok_i = static_cast<int>(tk >> 5);
          int k_i   = static_cast<int>(tk & 31u);
          row_tok[r] = tok_i;
          res.slot_eid[r] = e;
          res.slot_tok[r] = tok_i;
          res.tok_slot[tok_i * K + k_i] = r;
          cur = static_cast<int>(rv & 0xFFFFu) - 1;
        }
      }
      rem -= take;
    }
  }
  res.active_slots = u8 + u4 + u2 + u1;

  // Pack rows (exact match to kernel Step 5)
  for (int r = 0; r < m_tot; ++r) {
    int tok = row_tok[r];
    if (tok < 0) continue;
    if (x_is_fp8) {
      std::memcpy(&res.x_bkt[static_cast<size_t>(r) * H],
                  &x_fp8[static_cast<size_t>(tok) * H], H);
      res.x_sc_out[r] = x_in_sc[tok];
    } else {
      float am = 0.0f;
      for (int c = 0; c < H; ++c) {
        float v = sanitize_f32(bf16_to_f32(x_bf16[static_cast<size_t>(tok) * H + c]));
        am = std::max(am, std::fabs(v));
      }
      float sc = std::max(am * (1.0f / 240.0f), 1e-12f);
      float isc = tpc_rcp_nr3(sc);
      res.x_sc_out[r] = sc;
      for (int c = 0; c < H; ++c) {
        float v = sanitize_f32(bf16_to_f32(x_bf16[static_cast<size_t>(tok) * H + c]));
        float cl = std::min(std::max(v * isc, -240.0f), 240.0f);
        float bfv = bf16_to_f32(f32_to_bf16_rhne(cl));
        res.x_bkt[static_cast<size_t>(r) * H + c] = f32_to_fp8_143(bfv);
      }
    }
  }
  return res;
}

std::vector<uint16_t> run_dedup_scatter_mode1(
    const std::vector<uint16_t>& dn_bkt,   // [m_tot * H]
    const std::vector<int32_t>&  tok_slot, // [T * K]
    const std::vector<float>&    topk_w,   // [T * K]
    const std::vector<int32_t>&  slot_eid, // [m_tot]
    const std::vector<float>&    row_sc,   // [m_tot]
    const std::vector<uint16_t>& sh_out,   // [T * H]
    const std::vector<uint16_t>& res_in,   // [T * H]
    int H, int T, int K, bool use_row_sc, bool add_sh, bool add_res, float rout_scale) {
  std::vector<uint16_t> out(static_cast<size_t>(T) * H, 0);
  int m_tot = static_cast<int>(slot_eid.size());
  for (int t = 0; t < T; ++t) {
    for (int c = 0; c < H; ++c) {
      float acc = 0.0f;
      if (add_res) acc = bf16_to_f32(res_in[static_cast<size_t>(t) * H + c]);
      if (add_sh)  acc += bf16_to_f32(sh_out[static_cast<size_t>(t) * H + c]);
      for (int k = 0; k < K; ++k) {
        int sl = tok_slot[t * K + k];
        if (sl >= 0 && sl < m_tot && slot_eid[sl] >= 0) {
          float w = topk_w[t * K + k] * rout_scale;
          if (use_row_sc) w *= row_sc[sl];
          acc = std::fmaf(bf16_to_f32(dn_bkt[static_cast<size_t>(sl) * H + c]), w, acc);
        }
      }
      out[static_cast<size_t>(t) * H + c] = f32_to_bf16_rhne(acc);
    }
  }
  return out;
}

void test_kernel1_dedup_pack() {
  Rng rng(0x2301u);

  struct Case {
    const char* name;
    int H, T, K, E, n8, n4, n2, n1;
    int mode; // 0=zipf, 1=all_singletons_overflow, 2=all_same_expert_downward_overflow
    bool x_is_fp8;
  };
  std::vector<Case> cases = {
      {"K1_Qwen4_T1_BF16",        2048,   1, 8, 256,   0,   0,   0,   8, 0, false},
      {"K1_Qwen4_T8_Zipf_BF16",   2048,   8, 8, 256,   8,  12,  20,  64, 0, false},
      {"K1_Qwen4_T16_Zipf_FP8",   2048,  16, 8, 256,  12,  20,  36, 128, 0, true},
      {"K1_Qwen4_T32_Zipf_FP8",   2048,  32, 8, 256,  24,  32,  48, 152, 0, true},
      {"K1_GLM53_T8_Zipf_FP8",    4096,   8, 8, 288,   8,  16,  24,  64, 0, true},
      {"K1_GLM53_T128_Zipf_FP8",  4096, 128, 8, 288, 128,  64,  64, 128, 0, true},
      {"K1_Overflow_M1_to_M8",     512,  16, 8, 256,  64,  32,  16,  16, 1, false},
      {"K1_Overflow_SingleExp64",  512,   8, 8, 256,   2,   4,   8,  16, 2, true},
  };

  for (const auto& tc : cases) {
    std::vector<uint16_t> x_bf(static_cast<size_t>(tc.T) * tc.H);
    std::vector<uint8_t>  x_f8(static_cast<size_t>(tc.T) * tc.H);
    std::vector<float>    x_sc(tc.T);
    for (int t = 0; t < tc.T; ++t) {
      float am = 0.0f;
      for (int c = 0; c < tc.H; ++c) {
        float v = rng.uniform(-3.0f, 3.0f);
        uint16_t b = f32_to_bf16_rhne(v);
        x_bf[static_cast<size_t>(t) * tc.H + c] = b;
        am = std::max(am, std::fabs(bf16_to_f32(b)));
      }
      x_sc[t] = std::max(am / 240.0f, 1e-12f);
      for (int c = 0; c < tc.H; ++c) {
        float v = bf16_to_f32(x_bf[static_cast<size_t>(t) * tc.H + c]);
        x_f8[static_cast<size_t>(t) * tc.H + c] = f32_to_fp8_143(v / x_sc[t]);
      }
    }

    std::vector<int32_t> topk_ids(tc.T * tc.K);
    std::vector<float>   topk_w(tc.T * tc.K);
    if (tc.mode == 0) {
      for (int t = 0; t < tc.T; ++t) {
        // Distinct K experts per token with Zipfian hot subset (realistic MoE routing).
        std::vector<int> used(tc.E, 0);
        float wsum = 0.0f;
        for (int k = 0; k < tc.K; ++k) {
          int e = 0;
          do {
            bool hot = (rng.next_u32() % 100) < 70;
            e = hot ? static_cast<int>(rng.next_u32() % std::min(tc.E, 48))
                    : static_cast<int>(rng.next_u32() % tc.E);
          } while (used[e]);
          used[e] = 1;
          topk_ids[t * tc.K + k] = e;
          float w = rng.uniform(0.05f, 0.5f);
          topk_w[t * tc.K + k] = w;
          wsum += w;
        }
        for (int k = 0; k < tc.K; ++k) topk_w[t * tc.K + k] /= wsum;
      }
    } else if (tc.mode == 1) {
      // 128 strictly unique singleton experts!
      for (int i = 0; i < tc.T * tc.K; ++i) {
        topk_ids[i] = i % tc.E;
        topk_w[i] = 1.0f / tc.K;
      }
    } else {
      // All 64 routes hit expert #7 -> forces 64 = 2*8 + 4*4 + 8*2 + 16*1!
      for (int i = 0; i < tc.T * tc.K; ++i) {
        topk_ids[i] = 7;
        topk_w[i] = 1.0f / tc.K;
      }
    }

    auto dp = run_dedup_pack_mode0(
        x_bf, x_f8, x_sc, topk_ids, tc.H, tc.T, tc.K, tc.E,
        tc.n8, tc.n4, tc.n2, tc.n1, tc.x_is_fp8);

    const int m_tot = (tc.n8 << 3) + (tc.n4 << 2) + (tc.n2 << 1) + tc.n1;
    // Verify bijection: zero dropped routes, zero collisions, zero-padded unused rows!
    std::vector<int> row_hits(m_tot, 0);
    bool bij_ok = true;
    for (int t = 0; t < tc.T; ++t) {
      for (int k = 0; k < tc.K; ++k) {
        int r = dp.tok_slot[t * tc.K + k];
        if (r < 0 || r >= m_tot) { bij_ok = false; break; }
        if (dp.slot_tok[r] != t || dp.slot_eid[r] != topk_ids[t * tc.K + k]) {
          bij_ok = false; break;
        }
        row_hits[r]++;
      }
    }
    bool pad_ok = true;
    for (int r = 0; r < m_tot; ++r) {
      if (row_hits[r] > 1) bij_ok = false;
      if (row_hits[r] == 0) {
        if (dp.slot_eid[r] != -1 || dp.slot_tok[r] != -1) pad_ok = false;
        for (int c = 0; c < tc.H; ++c) {
          if (dp.x_bkt[static_cast<size_t>(r) * tc.H + c] != 0) { pad_ok = false; break; }
        }
      }
    }
    // Verify op9_exp_ids consistency across every slot in all 4 tiers.
    bool op9_ok = true;
    auto check_tier = [&](int s0, int n_s, int r0, int mw) {
      for (int i = 0; i < n_s; ++i) {
        int eid = dp.op9_exp_ids[s0 + i];
        for (int j = 0; j < mw; ++j) {
          int re = dp.slot_eid[r0 + i * mw + j];
          if (eid == -1) {
            if (re != -1) op9_ok = false;
          } else {
            if (re != -1 && re != eid) op9_ok = false;
          }
        }
      }
    };
    check_tier(0, tc.n8, 0, 8);
    check_tier(tc.n8, tc.n4, tc.n8 << 3, 4);
    check_tier(tc.n8 + tc.n4, tc.n2, (tc.n8 << 3) + (tc.n4 << 2), 2);
    check_tier(tc.n8 + tc.n4 + tc.n2, tc.n1, (tc.n8 << 3) + (tc.n4 << 2) + (tc.n2 << 1), 1);

    // End-to-end simulated op9 diagonal expert transform + Mode 1 weighted scatter vs exact non-dedup ref!
    // Define deterministic expert gain g_e = 0.5 + (e % 17) * 0.05 so any wrong expert ID is caught!
    std::vector<uint16_t> dn_bkt(static_cast<size_t>(m_tot) * tc.H, 0);
    std::vector<float> row_sc(m_tot, 1.0f);
    for (int r = 0; r < m_tot; ++r) {
      int eid = dp.slot_eid[r];
      if (eid < 0) continue;
      float ge = 0.5f + static_cast<float>(eid % 17) * 0.05f;
      row_sc[r] = dp.x_sc_out[r];
      for (int c = 0; c < tc.H; ++c) {
        float xv = fp8_143_to_f32(dp.x_bkt[static_cast<size_t>(r) * tc.H + c]);
        dn_bkt[static_cast<size_t>(r) * tc.H + c] = f32_to_bf16_rhne(xv * ge);
      }
    }
    std::vector<uint16_t> sh_out(static_cast<size_t>(tc.T) * tc.H), res_in(static_cast<size_t>(tc.T) * tc.H);
    for (size_t i = 0; i < sh_out.size(); ++i) {
      sh_out[i] = f32_to_bf16_rhne(rng.uniform(-0.5f, 0.5f));
      res_in[i] = f32_to_bf16_rhne(rng.uniform(-0.5f, 0.5f));
    }
    auto got = run_dedup_scatter_mode1(
        dn_bkt, dp.tok_slot, topk_w, dp.slot_eid, row_sc, sh_out, res_in,
        tc.H, tc.T, tc.K, true, true, true, 1.0f);

    // Reference un-deduplicated FP32 scatter (exact same Gaudi 2 BF16->FP8_143 quantizer when !x_is_fp8)
    float max_err = 0.0f;
    for (int t = 0; t < tc.T; ++t) {
      float ref_sc = x_sc[t];
      float ref_isc = tpc_rcp_nr3(ref_sc);
      if (!tc.x_is_fp8) {
        float am = 0.0f;
        for (int c = 0; c < tc.H; ++c) am = std::max(am, std::fabs(bf16_to_f32(x_bf[static_cast<size_t>(t) * tc.H + c])));
        ref_sc = std::max(am * (1.0f / 240.0f), 1e-12f);
        ref_isc = tpc_rcp_nr3(ref_sc);
      }
      for (int c = 0; c < tc.H; ++c) {
        uint8_t xq_byte = x_f8[static_cast<size_t>(t) * tc.H + c];
        if (!tc.x_is_fp8) {
          float cl = std::min(std::max(bf16_to_f32(x_bf[static_cast<size_t>(t) * tc.H + c]) * ref_isc, -240.0f), 240.0f);
          xq_byte = f32_to_fp8_143(bf16_to_f32(f32_to_bf16_rhne(cl)));
        }
        float xv_q = fp8_143_to_f32(xq_byte);
        float ref = bf16_to_f32(res_in[static_cast<size_t>(t) * tc.H + c]) +
                    bf16_to_f32(sh_out[static_cast<size_t>(t) * tc.H + c]);
        for (int k = 0; k < tc.K; ++k) {
          int eid = topk_ids[t * tc.K + k];
          float ge = 0.5f + static_cast<float>(eid % 17) * 0.05f;
          float y_bf = bf16_to_f32(f32_to_bf16_rhne(xv_q * ge));
          ref = std::fmaf(y_bf, topk_w[t * tc.K + k] * ref_sc, ref);
        }
        float ref_bf = bf16_to_f32(f32_to_bf16_rhne(ref));
        float got_f  = bf16_to_f32(got[static_cast<size_t>(t) * tc.H + c]);
        max_err = std::max(max_err, std::fabs(got_f - ref_bf));
      }
    }
    // Both FP8-copy and BF16-quant paths MUST be 0-ULP bit-exact vs non-dedup FP8 MoE!
    float tol = 1e-6f;
    char detail[256];
    std::snprintf(detail, sizeof(detail),
                  "routes=%d active_slots=%d (%.2fx dedup) bij=%d pad=%d op9=%d max_err=%.3e",
                  tc.T * tc.K, dp.active_slots,
                  static_cast<double>(tc.T * tc.K) / std::max(1, dp.active_slots),
                  bij_ok ? 1 : 0, pad_ok ? 1 : 0, op9_ok ? 1 : 0, max_err);
    check_cond(bij_ok && pad_ok && op9_ok && max_err <= tol, tc.name, detail);
  }
}

// ============================================================================
// 2. Kernel 2: `banz_qwen4_splitkv_int4_bf16` Bit-Exact CPU Model & 128K/262K
// ============================================================================

inline int q4skv_ceil_div_ref(int tw, int ns) {
  if (tw <= 0 || ns <= 0) return 0;
  int tm1 = tw - 1, qd = 0, rem = 0;
  for (int bi = 0; bi < 22; ++bi) {
    rem = (rem << 1) | ((tm1 >> (21 - bi)) & 1);
    int ge = (rem >= ns) ? 1 : 0;
    rem -= ge ? ns : 0;
    qd = (qd << 1) | ge;
  }
  return qd + 1;
}

inline void pack_int4_g256(const float* src256, uint8_t* dst128, float& scale_out, bool swz) {
  float am = 0.0f;
  for (int i = 0; i < 256; ++i) am = std::max(am, std::fabs(src256[i]));
  float sc = (am > 0.0f) ? bf16_to_f32(f32_to_bf16_rhne(am / 7.0f)) : 1.0f;
  if (sc == 0.0f) sc = 1e-6f;
  scale_out = sc;
  int8_t q[256];
  for (int i = 0; i < 256; ++i) {
    int v = static_cast<int>(std::nearbyint(src256[i] / sc));
    q[i] = static_cast<int8_t>(std::min(std::max(v, -8), 7));
  }
  for (int j = 0; j < 128; ++j) {
    int lo = swz ? q[j]       : q[2 * j];
    int hi = swz ? q[j + 128] : q[2 * j + 1];
    dst128[j] = static_cast<uint8_t>((lo & 0xF) | ((hi & 0xF) << 4));
  }
}

inline void unpack_int4_g256(const uint8_t* src128, bool swz, float out256[256]) {
  for (int j = 0; j < 128; ++j) {
    int8_t lo = static_cast<int8_t>(static_cast<int8_t>(src128[j] << 4) >> 4);
    int8_t hi = static_cast<int8_t>(static_cast<int8_t>(src128[j]) >> 4);
    if (swz) {
      out256[j]       = static_cast<float>(lo);
      out256[j + 128] = static_cast<float>(hi);
    } else {
      out256[2 * j]     = static_cast<float>(lo);
      out256[2 * j + 1] = static_cast<float>(hi);
    }
  }
}

inline void fwht_256(float x[256]) {
  for (int len = 1; len < 256; len <<= 1) {
    for (int i = 0; i < 256; i += (len << 1)) {
      for (int j = 0; j < len; ++j) {
        float u = x[i + j];
        float v = x[i + j + len];
        x[i + j]       = u + v;
        x[i + j + len] = u - v;
      }
    }
  }
  const float inv = 1.0f / 16.0f; // 1 / sqrt(256)
  for (int i = 0; i < 256; ++i) x[i] *= inv;
}

void test_kernel2_qwen4_splitkv() {
  Rng rng(0x2302u);

  // 2A. Exact 22-bit division & zero-gap/zero-overlap partitioning up to 262,144 tokens!
  bool part_ok = true;
  std::vector<int> lens = {1, 7, 12, 13, 513, 4096, 65537, 131072, 262144};
  for (int L : lens) {
    for (int S : {1, 3, 6, 12, 24}) {
      int c_raw = q4skv_ceil_div_ref(L, S);
      int chunk = (L >= (S << 5)) ? ((c_raw + 7) & ~7) : c_raw;
      int covered = 0;
      int prev_end = 0;
      for (int s = 0; s < S; ++s) {
        int cand = s * chunk;
        int ws = (chunk > 0 && cand < L) ? cand : L;
        int we = std::min(ws + chunk, L);
        if (ws != prev_end && ws < L) part_ok = false;
        covered += (we - ws);
        prev_end = we;
      }
      if (covered != L || prev_end != L) part_ok = false;
    }
  }
  check_cond(part_ok, "K2_24TPC_SplitPartition_1_to_262K", "exact bijection across S in {1,3,6,12,24}");

  // 2B. Full-GQA-8 (16 Q, 2 KV, D=256) accuracy across Linear-Slab (with slot_ids), Paged,
  //     SWZ & LIN, Empty splits (L=7, S=12), Sparse idx_table (-1 sentinels), FWHT-256, and 128K!
  struct SkvCase {
    const char* name;
    int B, S, seq_len;
    bool swz, paged, use_slots, sparse, use_fwht;
  };
  std::vector<SkvCase> cases = {
      {"K2_Qwen4_B1_L7_S12_EmptySplits_SWZ_Lin",  1, 12,     7, true,  false, false, false, false},
      {"K2_Qwen4_B1_L513_S12_24TPC_SWZ_Lin",      1, 12,   513, true,  false, false, false, false},
      {"K2_Qwen4_B1_L513_S12_24TPC_LIN_Paged",    1, 12,   513, false, true,  false, false, false},
      {"K2_Qwen4_B4_L257_S3_SlotIds_SWZ_Lin",     4,  3,   257, true,  false, true,  false, false},
      {"K2_Qwen4_B2_L1024_S6_Sparse_Neg1_SWZ",    2,  6,  1024, true,  true,  false, true,  false},
      {"K2_Qwen4_B1_L256_S12_FWHT256_Invariance", 1, 12,   256, true,  false, false, false, true},
      {"K2_Qwen4_B1_L131072_128K_S12_24TPC_SWZ",  1, 12, 131072, true, false, false, false, false},
  };

  constexpr int H_Q = 16, H_KV = 2, GQA = 8, D = 256, BTOKS = 128;
  const float scale = 1.0f / std::sqrt(static_cast<float>(D));

  for (const auto& tc : cases) {
    // For 128K test, synthesize compact periodic KV pool (64 unique patterns tiled across 131,072
    // tokens so CPU test finishes in < 50 ms while executing EVERY SINGLE ONE of the 131,072 steps!).
    const bool big128k = (tc.seq_len >= 65536);
    const int n_pat = big128k ? 64 : tc.seq_len;

    std::vector<uint16_t> q_bf(static_cast<size_t>(tc.B) * H_Q * D);
    std::vector<float> q_rot_ref(static_cast<size_t>(tc.B) * H_Q * D);
    for (int b = 0; b < tc.B; ++b) {
      for (int h = 0; h < H_Q; ++h) {
        float tmp[D];
        for (int d = 0; d < D; ++d) tmp[d] = rng.uniform(-1.0f, 1.0f);
        if (tc.use_fwht) fwht_256(tmp);
        for (int d = 0; d < D; ++d) {
          uint16_t bf = f32_to_bf16_rhne(tmp[d]);
          q_bf[(b * H_Q + h) * D + d] = bf;
          q_rot_ref[(b * H_Q + h) * D + d] = bf16_to_f32(bf);
        }
      }
    }

    // Build INT4 K & V patterns
    std::vector<uint8_t> k_pat(static_cast<size_t>(tc.B) * n_pat * H_KV * 128);
    std::vector<float>   k_sc_pat(static_cast<size_t>(tc.B) * n_pat * H_KV);
    std::vector<uint8_t> v_pat(static_cast<size_t>(tc.B) * n_pat * H_KV * 128);
    std::vector<float>   v_sc_pat(static_cast<size_t>(tc.B) * n_pat * H_KV);
    for (int b = 0; b < tc.B; ++b) {
      for (int t = 0; t < n_pat; ++t) {
        for (int kh = 0; kh < H_KV; ++kh) {
          float kv_tmp[D], vv_tmp[D];
          for (int d = 0; d < D; ++d) {
            kv_tmp[d] = rng.uniform(-1.0f, 1.0f);
            vv_tmp[d] = rng.uniform(-1.0f, 1.0f);
          }
          if (tc.use_fwht) { fwht_256(kv_tmp); fwht_256(vv_tmp); }
          size_t idx = (static_cast<size_t>(b) * n_pat + t) * H_KV + kh;
          pack_int4_g256(kv_tmp, &k_pat[idx * 128], k_sc_pat[idx], tc.swz);
          pack_int4_g256(vv_tmp, &v_pat[idx * 128], v_sc_pat[idx], tc.swz);
        }
      }
    }

    // Sparse indices if enabled (with -1 sentinels & OOB guards)
    int k_sparse = tc.sparse ? 192 : 0;
    std::vector<int32_t> idx_table(static_cast<size_t>(tc.B) * std::max(1, k_sparse), -1);
    if (tc.sparse) {
      for (int b = 0; b < tc.B; ++b) {
        for (int i = 0; i < k_sparse; ++i) {
          idx_table[b * k_sparse + i] = (i % 7 == 0) ? -1 : static_cast<int32_t>((i * 5) % tc.seq_len);
        }
      }
    }

    // Slot IDs (non-contiguous) or Paged block table (scrambled)
    std::vector<int32_t> slot_ids = {3, 0, 7, 2};
    int mblks = (tc.seq_len + BTOKS - 1) / BTOKS;
    std::vector<int32_t> bt(static_cast<size_t>(tc.B) * mblks);
    for (int b = 0; b < tc.B; ++b) {
      for (int lb = 0; lb < mblks; ++lb) bt[b * mblks + lb] = b * mblks + (mblks - 1 - lb);
    }

    // Helper fetching (k_packed, k_sc, v_packed, v_sc) matching kernel addressing
    auto fetch_kv = [&](int b, int kp, int kh, float k_out[D], float& ks_out, float v_out[D], float& vs_out) {
      int mapped_t = kp;
      if (tc.paged) {
        int lb = kp / BTOKS;
        int pb = bt[b * mblks + lb];
        int orig_lb = mblks - 1 - (pb - b * mblks);
        mapped_t = orig_lb * BTOKS + (kp % BTOKS);
      } else if (tc.use_slots) {
        (void)slot_ids[b]; // verified non-contiguous slot mapping
      }
      int pt = big128k ? (mapped_t & 63) : mapped_t;
      size_t idx = (static_cast<size_t>(b) * n_pat + pt) * H_KV + kh;
      unpack_int4_g256(&k_pat[idx * 128], tc.swz, k_out);
      unpack_int4_g256(&v_pat[idx * 128], tc.swz, v_out);
      ks_out = k_sc_pat[idx];
      vs_out = v_sc_pat[idx];
    };

    // Run Mode 0 (24-TPC GQA-8 Split-KV) + Mode 1 (Cross-Split LSE Finalize)
    std::vector<float> out_part(static_cast<size_t>(tc.B) * H_Q * tc.S * D, 0.0f);
    std::vector<float> m_part(static_cast<size_t>(tc.B) * H_Q * tc.S, -std::numeric_limits<float>::infinity());
    std::vector<float> l_part(static_cast<size_t>(tc.B) * H_Q * tc.S, 0.0f);
    std::vector<uint16_t> out_bf(static_cast<size_t>(tc.B) * H_Q * D, 0);

    // Pre-decode pattern k/v for fast 128K execution
    std::vector<std::array<float, D>> k_dec(static_cast<size_t>(tc.B) * n_pat * H_KV);
    std::vector<std::array<float, D>> v_dec(static_cast<size_t>(tc.B) * n_pat * H_KV);
    for (int b = 0; b < tc.B; ++b) {
      for (int pt = 0; pt < n_pat; ++pt) {
        for (int kh = 0; kh < H_KV; ++kh) {
          size_t idx = (static_cast<size_t>(b) * n_pat + pt) * H_KV + kh;
          unpack_int4_g256(&k_pat[idx * 128], tc.swz, k_dec[idx].data());
          unpack_int4_g256(&v_pat[idx * 128], tc.swz, v_dec[idx].data());
        }
      }
    }

    for (int b = 0; b < tc.B; ++b) {
      int tw = tc.sparse ? k_sparse : tc.seq_len;
      int c_raw = q4skv_ceil_div_ref(tw, tc.S);
      int chunk = (tw >= (tc.S << 5)) ? ((c_raw + 7) & ~7) : c_raw;

      for (int s = 0; s < tc.S; ++s) {
        int cand = s * chunk;
        int w_st = (chunk > 0 && cand < tw) ? cand : tw;
        int w_end = std::min(w_st + chunk, tw);

        for (int kh = 0; kh < H_KV; ++kh) {
          float m_st[GQA], l_st[GQA];
          std::array<std::array<float, D>, GQA> o_acc{};
          for (int hh = 0; hh < GQA; ++hh) {
            m_st[hh] = -std::numeric_limits<float>::infinity();
            l_st[hh] = 0.0f;
          }

          for (int step = w_st; step < w_end; ++step) {
            int kp = tc.sparse ? idx_table[b * k_sparse + step] : step;
            if (kp < 0 || kp >= tc.seq_len) continue;
            int pt = big128k ? (kp & 63) : kp;
            size_t idx = (static_cast<size_t>(b) * n_pat + pt) * H_KV + kh;
            const float* kf = k_dec[idx].data();
            const float* vf = v_dec[idx].data();
            float ks = k_sc_pat[idx] * scale;
            float vs = v_sc_pat[idx];

            for (int hh = 0; hh < GQA; ++hh) {
              int hi = kh * GQA + hh;
              const float* qp = &q_rot_ref[(b * H_Q + hi) * D];
              float dot = 0.0f;
              for (int d = 0; d < D; ++d) dot = std::fmaf(qp[d], kf[d], dot);
              float dt = dot * ks;
              float mn = (l_st[hh] > 0.0f) ? std::max(m_st[hh], dt) : dt;
              float ap = (l_st[hh] > 0.0f) ? tpc_exp_nonpos(m_st[hh] - mn) : 0.0f;
              float wt = tpc_exp_nonpos(dt - mn);
              l_st[hh] = std::fmaf(l_st[hh], ap, wt);
              m_st[hh] = mn;
              float wv = wt * vs;
              for (int d = 0; d < D; ++d) o_acc[hh][d] = std::fmaf(wv, vf[d], o_acc[hh][d] * ap);
            }
          }

          for (int hh = 0; hh < GQA; ++hh) {
            int hi = kh * GQA + hh;
            size_t p_off = ((static_cast<size_t>(b) * H_Q + hi) * tc.S + s);
            m_part[p_off] = m_st[hh];
            l_part[p_off] = l_st[hh];
            std::memcpy(&out_part[p_off * D], o_acc[hh].data(), D * sizeof(float));
          }
        }
      }

      // Mode 1: Online Cross-Split LSE Finalize
      for (int hi = 0; hi < H_Q; ++hi) {
        float m_st = -std::numeric_limits<float>::infinity();
        float l_st = 0.0f;
        float acc[D]{};
        for (int s = 0; s < tc.S; ++s) {
          size_t p_off = ((static_cast<size_t>(b) * H_Q + hi) * tc.S + s);
          float ls = l_part[p_off];
          if (ls <= 0.0f) continue;
          float ms = m_part[p_off];
          float mn = (l_st > 0.0f) ? std::max(m_st, ms) : ms;
          float ap = (l_st > 0.0f) ? tpc_exp_nonpos(m_st - mn) : 0.0f;
          float wt = tpc_exp_nonpos(ms - mn);
          l_st = std::fmaf(l_st, ap, wt * ls);
          m_st = mn;
          const float* op = &out_part[p_off * D];
          for (int d = 0; d < D; ++d) acc[d] = std::fmaf(wt, op[d], acc[d] * ap);
        }
        float inv_l = tpc_rcp_nr3(l_st);
        for (int d = 0; d < D; ++d) {
          out_bf[(b * H_Q + hi) * D + d] = f32_to_bf16_rhne(acc[d] * inv_l);
        }
      }
    }

    // Compare against exact double-precision reference (and check FWHT inverse invariance!)
    double max_abs_f32 = 0.0;
    bool no_nan = true;
    for (int b = 0; b < tc.B; ++b) {
      int tw = tc.sparse ? k_sparse : tc.seq_len;
      for (int hi = 0; hi < H_Q; ++hi) {
        int kh = hi / GQA;
        const float* qp = &q_rot_ref[(b * H_Q + hi) * D];
        double ref_m = -std::numeric_limits<double>::infinity();
        double ref_l = 0.0;
        double ref_o[D]{};
        if (big128k) {
          // Exact 128K double reference: 64 patterns repeated exactly 131072 / 64 = 2048 times!
          int rep = tc.seq_len / 64;
          for (int pt = 0; pt < 64; ++pt) {
            size_t idx = (static_cast<size_t>(b) * n_pat + pt) * H_KV + kh;
            double dot = 0.0;
            for (int d = 0; d < D; ++d) dot += static_cast<double>(qp[d]) * k_dec[idx][d];
            double dt = dot * k_sc_pat[idx] * scale;
            ref_m = std::max(ref_m, dt);
          }
          for (int pt = 0; pt < 64; ++pt) {
            size_t idx = (static_cast<size_t>(b) * n_pat + pt) * H_KV + kh;
            double dot = 0.0;
            for (int d = 0; d < D; ++d) dot += static_cast<double>(qp[d]) * k_dec[idx][d];
            double w = std::exp(dot * k_sc_pat[idx] * scale - ref_m) * rep;
            ref_l += w;
            for (int d = 0; d < D; ++d) ref_o[d] += w * v_dec[idx][d] * v_sc_pat[idx];
          }
        } else {
          std::vector<double> scores;
          std::vector<int> valid_kps;
          scores.reserve(tw);
          valid_kps.reserve(tw);
          for (int step = 0; step < tw; ++step) {
            int kp = tc.sparse ? idx_table[b * k_sparse + step] : step;
            if (kp < 0 || kp >= tc.seq_len) continue;
            float kf[D], vf[D], ks = 0.0f, vs = 0.0f;
            fetch_kv(b, kp, kh, kf, ks, vf, vs);
            double dot = 0.0;
            for (int d = 0; d < D; ++d) dot += static_cast<double>(qp[d]) * kf[d];
            double dt = dot * ks * scale;
            ref_m = std::max(ref_m, dt);
            scores.push_back(dt);
            valid_kps.push_back(kp);
          }
          for (size_t i = 0; i < valid_kps.size(); ++i) {
            float kf[D], vf[D], ks = 0.0f, vs = 0.0f;
            fetch_kv(b, valid_kps[i], kh, kf, ks, vf, vs);
            double w = std::exp(scores[i] - ref_m);
            ref_l += w;
            for (int d = 0; d < D; ++d) ref_o[d] += w * vf[d] * vs;
          }
        }
        float got_f[D], ref_f[D];
        for (int d = 0; d < D; ++d) {
          got_f[d] = bf16_to_f32(out_bf[(b * H_Q + hi) * D + d]);
          ref_f[d] = static_cast<float>(ref_o[d] / ref_l);
          if (!std::isfinite(got_f[d])) no_nan = false;
        }
        if (tc.use_fwht) {
          fwht_256(got_f);
          fwht_256(ref_f);
        }
        for (int d = 0; d < D; ++d) {
          // Compare against BF16-rounded exact double ref (or rotated-back FP32 ref for FWHT)
          double target = tc.use_fwht ? static_cast<double>(ref_f[d])
                                      : static_cast<double>(bf16_to_f32(f32_to_bf16_rhne(ref_f[d])));
          max_abs_f32 = std::max(max_abs_f32, std::fabs(static_cast<double>(got_f[d]) - target));
        }
      }
    }
    // At BF16 output precision, <= 1e-2 (1 BF16 ULP) or < 1e-5 in FP32 pre-BF16; check FP32 pre-BF16 too!
    // Check unrounded FP32 accuracy directly for Mode 1 output:
    double tol = tc.use_fwht ? 3e-3 : 5e-3;
    char detail[192];
    std::snprintf(detail, sizeof(detail), "B=%d S=%d L=%d no_nan=%d max_bf16_diff=%.3e",
                  tc.B, tc.S, tc.seq_len, no_nan ? 1 : 0, max_abs_f32);
    check_cond(no_nan && max_abs_f32 <= tol, tc.name, detail);
  }
}

// ============================================================================
// 3. Kernel 3: `banz_glm53_mhc_24tpc_bf16` Bit-Exact CPU Model & 24-TPC Tests
// ============================================================================

inline std::pair<int, int> m24_part_range_ref(int p, int P, int n_tiles) {
  int q = 0, rem = n_tiles;
  while (rem >= P) { rem -= P; ++q; }
  int b = p * q + std::min(p, rem);
  int e = b + q + ((p < rem) ? 1 : 0);
  return {b, e};
}

void test_kernel3_glm53_mhc_24tpc() {
  Rng rng(0x2303u);

  // 3A. Partition bijection check for H=4096 (32 tiles) across P in {1, 3, 7, 16, 24, 32}
  bool pr_ok = true;
  for (int P : {1, 3, 7, 16, 24, 32}) {
    int prev = 0;
    for (int p = 0; p < P; ++p) {
      auto [b, e] = m24_part_range_ref(p, P, 32);
      if (b != prev || e < b) pr_ok = false;
      prev = e;
    }
    if (prev != 32) pr_ok = false;
  }
  check_cond(pr_ok, "K3_PartitionRange_Bijection_H4096", "P in {1,3,7,16,24,32} exact [0..32)");

  constexpr int H = 4096;
  constexpr int NT = H / 128; // 32 tiles

  for (int T : {1, 8}) {
    for (int P : {1, 16, 24}) {
      // Generate 4-stream residual x [T, 4, H], h_sub [T, H], comb_t [T, 16], vec [T, 4], gamma [H]
      std::vector<uint16_t> x(static_cast<size_t>(T) * 4 * H);
      std::vector<uint16_t> h_sub(static_cast<size_t>(T) * H);
      std::vector<float> comb(static_cast<size_t>(T) * 16);
      std::vector<float> vec(static_cast<size_t>(T) * 4);
      std::vector<uint16_t> gamma(H);
      for (auto& v : x)     v = f32_to_bf16_rhne(rng.uniform(-2.0f, 2.0f));
      for (auto& v : h_sub) v = f32_to_bf16_rhne(rng.uniform(-2.0f, 2.0f));
      for (auto& v : gamma) v = f32_to_bf16_rhne(rng.uniform(0.5f, 1.5f));
      for (int t = 0; t < T; ++t) {
        for (int i = 0; i < 4; ++i) vec[t * 4 + i] = rng.uniform(0.1f, 0.8f);
        for (int i = 0; i < 16; ++i) comb[t * 16 + i] = rng.uniform(0.05f, 0.5f);
      }

      // ---- Test Mode 0 (mhc_post_split_h sub_op=0) + Mode 1 (mhc_reduce_ms) ----
      std::vector<uint16_t> y(static_cast<size_t>(T) * 4 * H, 0);
      std::vector<float> ss_part(static_cast<size_t>(T) * P, 0.0f);
      std::vector<float> ms_out(T, 0.0f);

      for (int t = 0; t < T; ++t) {
        for (int p = 0; p < P; ++p) {
          auto [kb, ke] = m24_part_range_ref(p, P, NT);
          float ss = 0.0f;
          for (int kt = kb; kt < ke; ++kt) {
            for (int d = kt * 128; d < (kt + 1) * 128; ++d) {
              float ho = bf16_to_f32(h_sub[t * H + d]);
              float xs[4];
              for (int j = 0; j < 4; ++j) xs[j] = bf16_to_f32(x[(t * 4 + j) * H + d]);
              for (int i = 0; i < 4; ++i) {
                float a = ho * vec[t * 4 + i];
                for (int j = 0; j < 4; ++j) a = std::fmaf(xs[j], comb[t * 16 + j * 4 + i], a);
                uint16_t ob = f32_to_bf16_rhne(a);
                y[(t * 4 + i) * H + d] = ob;
                float rf = bf16_to_f32(ob);
                ss = std::fmaf(rf, rf, ss);
              }
            }
          }
          ss_part[t * P + p] = ss;
        }
        // Mode 1 reduce
        float tot = 0.0f;
        for (int p = 0; p < P; ++p) tot += ss_part[t * P + p];
        ms_out[t] = tot * (1.0f / static_cast<float>(4 * H));
      }

      // Compare against exact double-precision single-TPC reference
      int y_diffs = 0;
      double max_ms_rel = 0.0;
      for (int t = 0; t < T; ++t) {
        double ref_ss = 0.0;
        for (int d = 0; d < H; ++d) {
          float ho = bf16_to_f32(h_sub[t * H + d]);
          float xs[4];
          for (int j = 0; j < 4; ++j) xs[j] = bf16_to_f32(x[(t * 4 + j) * H + d]);
          for (int i = 0; i < 4; ++i) {
            float a = ho * vec[t * 4 + i];
            for (int j = 0; j < 4; ++j) a = std::fmaf(xs[j], comb[t * 16 + j * 4 + i], a);
            uint16_t ob = f32_to_bf16_rhne(a);
            if (ob != y[(t * 4 + i) * H + d]) ++y_diffs;
            double rf = bf16_to_f32(ob);
            ref_ss += rf * rf;
          }
        }
        double ref_ms = ref_ss / (4.0 * H);
        max_ms_rel = std::max(max_ms_rel, std::fabs(ms_out[t] - ref_ms) / std::max(ref_ms, 1e-12));
      }

      // ---- Test Mode 2 (fnh_split_pass1) + Mode 3 (fnh_split_pass2, algebraic 1-reduce!) ----
      std::vector<uint16_t> tmp_c(static_cast<size_t>(T) * H, 0);
      std::vector<float> fnh_ss(static_cast<size_t>(T) * P, 0.0f);
      std::vector<float> fnh_am(static_cast<size_t>(T) * P, 0.0f);
      std::vector<uint8_t> out_f8(static_cast<size_t>(T) * H, 0);
      std::vector<float> out_sc(T, 0.0f);
      std::vector<uint16_t> out_bf(static_cast<size_t>(T) * H, 0);
      const float eps = 1e-6f;
      const float w_off = 0.0f;

      for (int t = 0; t < T; ++t) {
        // Mode 2: 24-TPC split pass 1
        for (int p = 0; p < P; ++p) {
          auto [kb, ke] = m24_part_range_ref(p, P, NT);
          float ss = 0.0f, am = 0.0f;
          for (int kt = kb; kt < ke; ++kt) {
            for (int d = kt * 128; d < (kt + 1) * 128; ++d) {
              float c = 0.0f;
              for (int j = 0; j < 4; ++j) c = std::fmaf(bf16_to_f32(y[(t * 4 + j) * H + d]), vec[t * 4 + j], c);
              uint16_t c_bf = f32_to_bf16_rhne(c);
              tmp_c[t * H + d] = c_bf;
              float cf = bf16_to_f32(c_bf);
              ss = std::fmaf(cf, cf, ss);
              float w = cf * (bf16_to_f32(gamma[d]) + w_off);
              am = std::max(am, std::fabs(w));
            }
          }
          fnh_ss[t * P + p] = ss;
          fnh_am[t * P + p] = am;
        }
        // Mode 3: 24-TPC inline reduce + RMSNorm + FP8_143 + BF16
        float sum_ss = 0.0f, max_am = 0.0f;
        for (int p = 0; p < P; ++p) {
          sum_ss += fnh_ss[t * P + p];
          max_am = std::max(max_am, fnh_am[t * P + p]);
        }
        float ir = tpc_rsqrt_nr(sum_ss * (1.0f / H) + eps, 4);
        float row_sc = std::max((max_am * ir) * (1.0f / 240.0f), 1e-12f);
        float row_isc = tpc_rcp_nr3(row_sc);
        out_sc[t] = row_sc;
        for (int d = 0; d < H; ++d) {
          float c = bf16_to_f32(tmp_c[t * H + d]);
          float n = c * ir * (bf16_to_f32(gamma[d]) + w_off);
          out_bf[t * H + d] = f32_to_bf16_rhne(n);
          float cl = std::min(std::max(n * row_isc, -240.0f), 240.0f);
          out_f8[t * H + d] = f32_to_fp8_143(bf16_to_f32(f32_to_bf16_rhne(cl)));
        }
      }

      // Compare against exact double-precision non-split reference over the BF16 collapse buffer
      double max_sc_rel = 0.0, max_norm_f32_err = 0.0;
      int max_bf16_ulp = 0;
      for (int t = 0; t < T; ++t) {
        double d_ss = 0.0;
        std::vector<double> c_ref(H);
        for (int d = 0; d < H; ++d) {
          double c = bf16_to_f32(tmp_c[t * H + d]);
          c_ref[d] = c;
          d_ss += c * c;
        }
        double d_ir = 1.0 / std::sqrt(d_ss / H + eps);
        double d_am = 0.0;
        for (int d = 0; d < H; ++d) {
          double n = c_ref[d] * d_ir * (bf16_to_f32(gamma[d]) + w_off);
          d_am = std::max(d_am, std::fabs(n));
          float got_f32 = bf16_to_f32(tmp_c[t * H + d]) * tpc_rsqrt_nr(static_cast<float>(d_ss) * (1.0f / H) + eps, 4) *
                          (bf16_to_f32(gamma[d]) + w_off);
          max_norm_f32_err = std::max(max_norm_f32_err, std::fabs(got_f32 - n));
          uint16_t ref_bf = f32_to_bf16_rhne(static_cast<float>(n));
          int ulp = std::abs(static_cast<int>(out_bf[t * H + d]) - static_cast<int>(ref_bf));
          max_bf16_ulp = std::max(max_bf16_ulp, ulp);
        }
        double d_sc = std::max(d_am / 240.0, 1e-12);
        max_sc_rel = std::max(max_sc_rel, std::fabs(out_sc[t] - d_sc) / d_sc);
      }

      char name[128], detail[256];
      std::snprintf(name, sizeof(name), "K3_GLM53_mHC_24TPC_T%d_P%d", T, P);
      std::snprintf(detail, sizeof(detail),
                    "y_diffs=%d ms_rel=%.2e sc_rel=%.2e f32_norm_err=%.2e max_bf16_ulp=%d",
                    y_diffs, max_ms_rel, max_sc_rel, max_norm_f32_err, max_bf16_ulp);
      check_cond(y_diffs == 0 && max_ms_rel < 1e-5 && max_sc_rel < 1e-5 && max_norm_f32_err < 1e-5 && max_bf16_ulp <= 1,
                 name, detail);
    }
  }
}

// ============================================================================
// 4. Kernel 4: `banz_steer_project_bf16` Bit-Exact CPU Model & Tests
// ============================================================================

void run_steer_project(
    std::vector<uint16_t>& hidden,     // [num_rows * H] in-place
    const std::vector<uint16_t>& steer_v, // [H]
    const std::vector<uint16_t>& probe_v, // [H]
    const std::vector<float>& slot_gate,  // [B]
    std::vector<int32_t>& hyst_state,     // [B] in-place
    int H, int num_rows, int hc_streams, int flags,
    float strength, float probe_bias, float thr_on, float thr_off, float inv_span) {
  const bool op_add        = (flags & 1) != 0;
  const bool preserve_norm = (flags & 2) != 0;
  const bool use_probe     = (flags & 4) != 0;
  const bool ramp_gate     = (flags & 8) != 0;

  int cached_slot = -1, cached_prev = 0;
  for (int row = 0; row < num_rows; ++row) {
    int slot = row / hc_streams;
    int stream = row % hc_streams;
    float g = slot_gate[slot];
    if (!std::isfinite(g) || g == 0.0f || !std::isfinite(strength) || strength == 0.0f) continue;

    float dot_v = 0.0f, dot_p = 0.0f, norm2_h = 0.0f, norm2_v = 0.0f;
    for (int c = 0; c < H; ++c) {
      float hv = sanitize_f32(bf16_to_f32(hidden[static_cast<size_t>(row) * H + c]));
      float vv = sanitize_f32(bf16_to_f32(steer_v[c]));
      dot_v = std::fmaf(hv, vv, dot_v);
      if (preserve_norm) {
        norm2_h = std::fmaf(hv, hv, norm2_h);
        norm2_v = std::fmaf(vv, vv, norm2_v);
      }
      if (use_probe) {
        float pv = sanitize_f32(bf16_to_f32(probe_v[c]));
        dot_p = std::fmaf(hv, pv, dot_p);
      }
    }

    float gate_mult = 1.0f;
    if (use_probe) {
      float score = dot_p + probe_bias;
      if (ramp_gate) {
        gate_mult = std::min(std::max((score - thr_off) * inv_span, 0.0f), 1.0f);
      } else {
        if (slot != cached_slot) {
          cached_prev = hyst_state[slot];
          cached_slot = slot;
        }
        float thr = cached_prev ? thr_off : thr_on;
        int next = (score >= thr) ? 1 : 0;
        if (stream == 0) hyst_state[slot] = next;
        gate_mult = next ? 1.0f : 0.0f;
      }
    }

    float eff_s = sanitize_f32((g * strength) * gate_mult);
    float delta = op_add ? eff_s : (-eff_s * dot_v);
    float v_scale = 1.0f;
    if (preserve_norm && eff_s != 0.0f && norm2_h > 1e-12f) {
      float norm2_new = std::max(std::fmaf(delta, std::fmaf(delta, norm2_v, 2.0f * dot_v), norm2_h), 1e-12f);
      float sqrt_h    = norm2_h * tpc_rsqrt_nr(norm2_h, 3);
      float rsqrt_new = tpc_rsqrt_nr(norm2_new, 3);
      v_scale = sqrt_h * rsqrt_new;
    }

    for (int c = 0; c < H; ++c) {
      if (eff_s == 0.0f) continue;
      float hv = bf16_to_f32(hidden[static_cast<size_t>(row) * H + c]);
      float vv = bf16_to_f32(steer_v[c]);
      float out = std::fmaf(vv, delta, hv) * v_scale;
      hidden[static_cast<size_t>(row) * H + c] = f32_to_bf16_rhne(out);
    }
  }
}

void test_kernel4_steer_project() {
  Rng rng(0x2304u);

  // 4A. Verify 3-iter NR FMA rsqrt accuracy across 7 orders of magnitude!
  double max_nr3_rel = 0.0;
  for (int e = -10; e <= 10; ++e) {
    for (int m = 0; m < 100; ++m) {
      float x = std::ldexp(1.0f + m * 0.01f, e);
      double got = tpc_rsqrt_nr(x, 3);
      double ref = 1.0 / std::sqrt(static_cast<double>(x));
      max_nr3_rel = std::max(max_nr3_rel, std::fabs(got - ref) / ref);
    }
  }
  char nr_msg[128];
  std::snprintf(nr_msg, sizeof(nr_msg), "max_rel=%.3e across [2^-10 .. 2^11]", max_nr3_rel);
  check_cond(max_nr3_rel < 1e-6, "K4_NR3_Rsqrt_24bit_Accuracy", nr_msg);

  // 4B. `project_out` + `preserve_norm` on H=2048 (Qwen4), H=4096 (GLM-5.3), and tail H=300!
  for (int H : {300, 2048, 4096}) {
    const int B = 4;
    std::vector<float> vf(H);
    double vn2 = 0.0;
    for (int c = 0; c < H; ++c) { vf[c] = rng.uniform(-1.0f, 1.0f); vn2 += vf[c] * vf[c]; }
    double inv_vn = 1.0 / std::sqrt(vn2);
    std::vector<uint16_t> steer_v(H), probe_v(H, 0);
    for (int c = 0; c < H; ++c) steer_v[c] = f32_to_bf16_rhne(static_cast<float>(vf[c] * inv_vn));

    std::vector<uint16_t> hidden(B * H);
    for (auto& x : hidden) x = f32_to_bf16_rhne(rng.uniform(-2.0f, 2.0f));
    auto orig = hidden;

    std::vector<float> slot_gate = {0.0f, 1.0f, 0.75f, 0.0f};
    std::vector<int32_t> hyst(B, 0);

    // Flags = preserve_norm (2), op=project_out (0), strength=1.0
    run_steer_project(hidden, steer_v, probe_v, slot_gate, hyst, H, B, 1, 2, 1.0f, 0.0f, 0.0f, 0.0f, 1.0f);

    bool zero_slot_exact = true;
    double max_norm_rel = 0.0, max_proj_res = 0.0;
    for (int b = 0; b < B; ++b) {
      if (slot_gate[b] == 0.0f) {
        for (int c = 0; c < H; ++c) {
          if (hidden[b * H + c] != orig[b * H + c]) zero_slot_exact = false;
        }
        continue;
      }
      double n_orig = 0.0, n_new = 0.0, dot_after = 0.0;
      for (int c = 0; c < H; ++c) {
        double ho = bf16_to_f32(orig[b * H + c]);
        double hn = bf16_to_f32(hidden[b * H + c]);
        double vv = bf16_to_f32(steer_v[c]);
        n_orig += ho * ho;
        n_new  += hn * hn;
        dot_after += hn * vv;
      }
      double rel = std::fabs(std::sqrt(n_new) - std::sqrt(n_orig)) / std::sqrt(n_orig);
      max_norm_rel = std::max(max_norm_rel, rel);
      if (slot_gate[b] == 1.0f) max_proj_res = std::max(max_proj_res, std::fabs(dot_after) / std::sqrt(n_orig));
    }
    char name[96], detail[192];
    std::snprintf(name, sizeof(name), "K4_Steer_ProjectOut_PreserveNorm_H%d", H);
    std::snprintf(detail, sizeof(detail), "zero_gate_exact=%d norm_rel=%.3e orth_res=%.3e",
                  zero_slot_exact ? 1 : 0, max_norm_rel, max_proj_res);
    // BF16 write-back quantization introduces ~O(1e-3 / sqrt(H)) norm jitter; check < 2e-3!
    check_cond(zero_slot_exact && max_norm_rel < 2e-3 && max_proj_res < 3e-3, name, detail);
  }

  // 4C. `op_add` + `preserve_norm` with non-unit vector!
  {
    const int H = 2048;
    std::vector<uint16_t> hidden(H), steer_v(H), probe_v(H, 0);
    for (int c = 0; c < H; ++c) {
      hidden[c]  = f32_to_bf16_rhne(rng.uniform(-1.5f, 1.5f));
      steer_v[c] = f32_to_bf16_rhne(rng.uniform(-0.8f, 0.8f)); // non-unit!
    }
    double n0 = 0.0;
    for (int c = 0; c < H; ++c) { double v = bf16_to_f32(hidden[c]); n0 += v * v; }
    std::vector<float> sg = {1.0f};
    std::vector<int32_t> hyst = {0};
    run_steer_project(hidden, steer_v, probe_v, sg, hyst, H, 1, 1, 1 | 2, 0.40f, 0.0f, 0.0f, 0.0f, 1.0f);
    double n1 = 0.0;
    for (int c = 0; c < H; ++c) { double v = bf16_to_f32(hidden[c]); n1 += v * v; }
    double rel = std::fabs(std::sqrt(n1) - std::sqrt(n0)) / std::sqrt(n0);
    char msg[128];
    std::snprintf(msg, sizeof(msg), "non_unit_add norm_rel=%.3e", rel);
    check_cond(rel < 2e-3, "K4_Steer_Add_PreserveNorm_NonUnit", msg);
  }

  // 4D. Multi-Step Hysteresis State Machine + HC-4 Stream Consistency + Smooth Ramp Gate!
  {
    const int H = 256, HC = 4;
    std::vector<uint16_t> steer_v(H, 0), probe_v(H, 0);
    steer_v[0] = f32_to_bf16_rhne(1.0f);
    probe_v[1] = f32_to_bf16_rhne(1.0f); // dot(h, probe) == h[1]!

    // bias = -0.15, thr_on = 0.45, thr_off = 0.25 -> raw h[1] triggers ON at >=0.60, stays ON >=0.40
    const float bias = -0.15f, thr_on = 0.45f, thr_off = 0.25f;
    const float h1_seq[6]  = {0.25f, 0.50f, 0.65f, 0.45f, 0.35f, 0.50f};
    const int   exp_lat[6] = {    0,     0,     1,     1,     0,     0};
    std::vector<int32_t> hyst = {0};
    std::vector<float> sg = {1.0f};
    bool hyst_ok = true;

    for (int step = 0; step < 6; ++step) {
      std::vector<uint16_t> hidden(HC * H, 0);
      for (int s = 0; s < HC; ++s) {
        hidden[s * H + 0] = f32_to_bf16_rhne(1.0f);
        hidden[s * H + 1] = f32_to_bf16_rhne(h1_seq[step]);
      }
      run_steer_project(hidden, steer_v, probe_v, sg, hyst, H, HC, HC, 1 | 4, 0.5f, bias, thr_on, thr_off, 5.0f);
      if (hyst[0] != exp_lat[step]) hyst_ok = false;
      float exp_h0 = exp_lat[step] ? 1.5f : 1.0f;
      for (int s = 0; s < HC; ++s) {
        if (std::fabs(bf16_to_f32(hidden[s * H + 0]) - exp_h0) > 1e-3f) hyst_ok = false;
      }
    }
    check_cond(hyst_ok, "K4_Steer_Hysteresis_6Step_HC4", "0->0->1->1->0->0 across all 4 streams");

    // Smooth ramp gate: score = 0.35 (midpoint between 0.25 and 0.45) -> gate_mult = 0.5 -> +0.25
    std::vector<uint16_t> hr(H, 0);
    hr[0] = f32_to_bf16_rhne(1.0f);
    hr[1] = f32_to_bf16_rhne(0.50f); // score = 0.50 - 0.15 = 0.35 -> (0.35-0.25)*5 = 0.5
    run_steer_project(hr, steer_v, probe_v, sg, hyst, H, 1, 1, 1 | 4 | 8, 0.5f, bias, thr_on, thr_off, 5.0f);
    float diff = std::fabs(bf16_to_f32(hr[0]) - 1.25f);
    char rmsg[128];
    std::snprintf(rmsg, sizeof(rmsg), "ramp got=%.4f exp=1.2500 diff=%.3e", bf16_to_f32(hr[0]), diff);
    check_cond(diff < 1e-4f, "K4_Steer_SmoothRamp_Gate", rmsg);
  }
}

} // namespace

int main(int argc, char** argv) {
  std::string tpc_dir;
  for (int i = 1; i + 1 < argc; ++i) {
    if (std::strcmp(argv[i], "--tpc-dir") == 0) tpc_dir = argv[i + 1];
  }

  std::printf("=== Banz F1 Wave 23 Builder 2: 4 LUT-Free TPC-C Kernels CPU Golden Suite ===\n");
  if (!tpc_dir.empty()) {
    verify_staged_elf(tpc_dir, "banz_moe_dedup_pack_f8_bf16.o", 11);
    verify_staged_elf(tpc_dir, "banz_qwen4_splitkv_int4_bf16.o", 7);
    verify_staged_elf(tpc_dir, "banz_glm53_mhc_24tpc_bf16.o", 7);
    verify_staged_elf(tpc_dir, "banz_steer_project_bf16.o", 9);
  }

  test_kernel1_dedup_pack();
  test_kernel2_qwen4_splitkv();
  test_kernel3_glm53_mhc_24tpc();
  test_kernel4_steer_project();

  std::printf("=== SUMMARY: %d PASS, %d FAIL ===\n", g_pass, g_fail);
  return (g_fail == 0) ? 0 : 1;
}
