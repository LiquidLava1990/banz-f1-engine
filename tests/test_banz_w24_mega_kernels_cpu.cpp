// SPDX-License-Identifier: Apache-2.0
// Banz F1 Engine (Wave 24 Lane M2): Comprehensive CPU Golden Accuracy & ELF Hygiene Suite
// for all 3 Wave 24 LUT-Free Gaudi 2 TPC-C Mega-Fusion & Hot Kernels:
//   1. banz_qwen4_mega_post_f8_bf16.c    (MEGA-01 + R57-05: 24/24-TPC 2-mode sh_add + hc_post +
//                                         4-stream grouped GemmaRMSNorm + BF16 + IEEE FP8_143)
//   2. banz_topk64_fast_bf16.c           (R57-06: 128-wide packed bitonic + block-max guard +
//                                         24-TPC B<24 multi-chunk Top-64)
//   3. banz_moe_router_topk_fast_bf16.c  (R57-08: 8-group pure-in-register bitonic Top-8 for
//                                         Qwen4 E=256 & GLM-5.3 E=288 + full drop-in ABI)
//
// Pure CPU-only C++20 verification (ZERO Gaudi device touches!).
// Compile & run on Gaudi:
//   g++ -O2 -std=c++20 -Wall -Wextra -Werror test_banz_w24_mega_kernels_cpu.cpp -o test_banz_w24_mega_kernels_cpu
//   ./test_banz_w24_mega_kernels_cpu --tpc-dir "/mnt/data2/Deletable Test/gemini/w24_build/tpc_elfs"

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
#include <sstream>
#include <string>
#include <utility>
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

// Exact Gaudi 2 IEEE FP8_143 (bias=7, max=240.0 -> 0x77 / 0xF7, ZERO exp==15 NaN/Inf).
inline uint8_t f32_to_fp8_143(float x) {
  x = sanitize_f32(x);
  if (x > 240.0f) x = 240.0f;
  if (x < -240.0f) x = -240.0f;
  // Mirror kernel's `q4mp_qhalf` BF16 RHNE pre-step before convert_bfloat256_to_minifloat256.
  x = bf16_to_f32(f32_to_bf16_rhne(x));
  uint32_t u = f32_to_u32(x);
  uint8_t sign = static_cast<uint8_t>((u >> 24) & 0x80u);
  float ax = std::fabs(x);
  if (ax == 0.0f) return sign;
  if (ax < (1.0f / 64.0f)) {
    float scaled = ax * 512.0f;
    int q = static_cast<int>(std::nearbyint(scaled));
    if (q <= 0) return sign;
    if (q >= 8) return static_cast<uint8_t>(sign | (1u << 3));
    return static_cast<uint8_t>(sign | static_cast<uint8_t>(q));
  }
  int exp = 0;
  float mant = std::frexp(ax, &exp);
  int unbiased = exp - 1;
  int biased = unbiased + 7;
  float m3 = (mant * 2.0f - 1.0f) * 8.0f;
  int mq = static_cast<int>(std::nearbyint(m3));
  if (mq == 8) {
    mq = 0;
    biased += 1;
  }
  if (biased >= 15) return static_cast<uint8_t>(sign | 0x77u);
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

inline float tpc_rcp_nr3(float x) {
  if (!(x > 0.0f)) return 0.0f;
  float y = u32_to_f32(0x7EF127EAu - f32_to_u32(x));
  for (int k = 0; k < 3; ++k) y = std::fmaf(y, std::fmaf(-x, y, 1.0f), y);
  return y;
}

inline float tpc_rsqrt_nr3(float x) {
  if (!(x > 0.0f)) return 0.0f;
  float y = u32_to_f32(0x5F3759DFu - (f32_to_u32(x) >> 1));
  float hx = 0.5f * x;
  for (int k = 0; k < 3; ++k) y = y * std::fmaf(-hx * y, y, 1.5f);
  return y;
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
  float r2 = r * r, r4 = r2 * r2;
  float q0 = std::fmaf(r2, 1.3875052100e-03f, r * 8.3728292957e-03f + 4.1667692363e-02f);
  float q1 = std::fmaf(r2, r * 1.6666479409e-01f + 4.9999994040e-01f, r + 1.0f);
  float mant = std::fmaf(r4, q0, q1);
  return u32_to_f32(f32_to_u32(mant) + (static_cast<uint32_t>(ni) << 23));
}

inline float tpc_sigmoid_f32(float x) {
  uint32_t xabs = f32_to_u32(x) & 0x7FFFFFFFu;
  if (xabs > 0x7F800000u) return x;
  float e = tpc_exp_f32(-u32_to_f32(xabs));
  float inv = tpc_rcp_nr3(1.0f + e);
  return (x >= 0.0f) ? inv : (e * inv);
}

inline float tpc_sqrt_softplus_f32(float x) {
  float ax = std::fabs(x);
  float e = tpc_exp_f32(-ax);
  float s = e * tpc_rcp_nr3(2.0f + e);
  float s2 = s * s;
  float poly = 1.0f / 11.0f;
  poly = std::fmaf(poly, s2, 1.0f / 9.0f);
  poly = std::fmaf(poly, s2, 1.0f / 7.0f);
  poly = std::fmaf(poly, s2, 1.0f / 5.0f);
  poly = std::fmaf(poly, s2, 1.0f / 3.0f);
  poly = std::fmaf(poly, s2, 1.0f);
  float sp = (x > 20.0f) ? x : (std::max(x, 0.0f) + 2.0f * s * poly);
  return (sp > 0.0f) ? (sp * tpc_rsqrt_nr3(sp)) : 0.0f;
}

inline uint16_t bf16_to_ord_key(uint16_t bits) {
  if ((bits & 0x7FFFu) > 0x7F80u || bits == 0xFF80u) return 0x0000u;
  if (bits == 0x8000u) bits = 0x0000u;
  return (bits & 0x8000u) ? static_cast<uint16_t>(~bits) : static_cast<uint16_t>(bits ^ 0x8000u);
}

inline uint16_t ord_key_to_bf16(uint32_t key) {
  if (key == 0u) return 0xFF80u;
  if (key >= 0x8000u) return static_cast<uint16_t>(key ^ 0x8000u);
  return static_cast<uint16_t>((key ^ 0xFFFFu) & 0xFFFFu);
}

inline uint32_t f32_to_ord_key(float val) {
  uint32_t bits = f32_to_u32(val);
  uint32_t abs_b = bits & 0x7FFFFFFFu;
  if (abs_b > 0x7F800000u || bits == 0xFF800000u) return 0u;
  uint32_t canon = (bits == 0x80000000u) ? 0u : bits;
  return (canon > 0x7FFFFFFFu) ? (canon ^ 0xFFFFFFFFu) : (canon ^ 0x80000000u);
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
  int randint(int lo, int hi_excl) {
    return lo + static_cast<int>(next() % static_cast<uint64_t>(hi_excl - lo));
  }
};

int g_pass = 0;
int g_fail = 0;

void check_cond(bool ok, const char* name, const std::string& detail = "") {
  if (ok) {
    ++g_pass;
    std::printf("[PASS] %-56s %s\n", name, detail.c_str());
  } else {
    ++g_fail;
    std::printf("[FAIL] %-56s %s\n", name, detail.c_str());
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

// ============================================================================
// Staged ELF & Assembly Hygiene Verifier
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

int count_word(const std::string& text, const std::string& word) {
  int cnt = 0;
  size_t pos = 0;
  while ((pos = text.find(word, pos)) != std::string::npos) {
    bool left_ok  = (pos == 0) || !(std::isalnum(static_cast<unsigned char>(text[pos - 1])) || text[pos - 1] == '_');
    size_t rpos   = pos + word.size();
    bool right_ok = (rpos >= text.size()) || !(std::isalnum(static_cast<unsigned char>(text[rpos])) || text[rpos] == '_');
    if (left_ok && right_ok) ++cnt;
    pos += word.size();
  }
  return cnt;
}

void verify_staged_elf(const std::string& dir, const std::string& stem, uint8_t expected_srfs) {
  std::string path = dir + "/" + stem + ".o";
  std::ifstream ifs(path, std::ios::binary);
  if (!ifs) {
    check_cond(false, ("ELF_GATE_" + stem).c_str(), "cannot open " + path);
    return;
  }
  std::vector<uint8_t> buf((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
  if (buf.size() < 64 || buf[0] != 0x7F || buf[1] != 'E' || buf[2] != 'L' || buf[3] != 'F') {
    check_cond(false, ("ELF_GATE_" + stem).c_str(), "invalid ELF magic");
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

  // Also audit staged `.s` assembly for 0 spills / 0 LUTs / 0 store L0CS if present!
  int st_l_v = 0, ld_l_v = 0, lookup = 0, fpspec = 0, st_l0cs = 0;
  bool asm_checked = false;
  std::ifstream afs(dir + "/" + stem + ".s");
  if (afs) {
    asm_checked = true;
    std::ostringstream oss;
    oss << afs.rdbuf();
    std::string asm_txt = oss.str();
    st_l_v = count_word(asm_txt, "st_l_v");
    ld_l_v = count_word(asm_txt, "ld_l_v");
    lookup = count_word(asm_txt, "lookup_1c") + count_word(asm_txt, "lookup_2c") + count_word(asm_txt, "lookup");
    fpspec = count_word(asm_txt, "calc_fp_special");
    std::istringstream iss(asm_txt);
    std::string line;
    while (std::getline(iss, line)) {
      if (line.find("st_tnsr") != std::string::npos && line.find("L0CS") != std::string::npos) {
        ++st_l0cs;
      }
    }
  }

  bool ok = (text_sz > 0 && text_sz < 65536 && rodata_sz == 0 && meta4 == 0x00 &&
             rel_cnt == 0 && srf_cnt == expected_srfs &&
             st_l_v == 0 && ld_l_v == 0 && lookup == 0 && fpspec == 0 && st_l0cs == 0);
  char msg[320];
  std::snprintf(msg, sizeof(msg),
                ".text=%lluB .rodata=%lluB meta4=0x%02x srfs=%u rel=%llu asm=%s(st_l_v=%d,ld_l_v=%d,lut=%d,l0cs=%d)",
                static_cast<unsigned long long>(text_sz),
                static_cast<unsigned long long>(rodata_sz),
                meta4, srf_cnt, static_cast<unsigned long long>(rel_cnt),
                asm_checked ? "OK" : "N/A", st_l_v, ld_l_v, lookup + fpspec, st_l0cs);
  check_cond(ok, ("ELF_GATE_" + stem).c_str(), msg);
}

// ============================================================================
// 1. Kernel 1: `banz_qwen4_mega_post_f8_bf16` Bit-Exact CPU Model & Tests
// ============================================================================

inline std::pair<int, int> q4mp_slice_range_cpu(int sp, int P_s, int n_tiles) {
  int q = 0, rem = n_tiles;
  while (rem >= P_s) { rem -= P_s; ++q; }
  int b = sp * q + std::min(sp, rem);
  int e = b + q + ((sp < rem) ? 1 : 0);
  return {b, e};
}

struct Q4MegaOut {
  std::vector<uint16_t> h_out;
  std::vector<uint16_t> h_norm_out;
  std::vector<uint8_t>  out_f8;
  std::vector<float>    out_scales;
};

Q4MegaOut run_q4mp_cpu(const std::vector<uint16_t>& h,
                       const std::vector<uint16_t>& routed_out,
                       const std::vector<uint16_t>& sh_out,
                       const std::vector<uint16_t>& mixed,
                       const std::vector<uint16_t>& sh_gate_w,
                       const std::vector<uint16_t>& raw_inj,
                       const std::vector<uint16_t>& gamma,
                       int H, int T, int P, int flags,
                       float inj_scale, float eps, float w_off) {
  const int H4 = 4 * H;
  const int n_tiles = H / 128;
  const int P_s = P / 4;
  const int sh_mode = flags & 3;
  const bool emit_bf16  = (flags & 4) != 0;
  const bool emit_f8    = (flags & 8) != 0;
  const bool blk128     = (flags & 16) != 0;
  const bool skip_stats = (flags & 32) != 0;

  Q4MegaOut out;
  out.h_out = h; // in-place safe!
  if (emit_bf16) out.h_norm_out.assign(size_t(T) * H4, 0);
  if (emit_f8) {
    out.out_f8.assign(size_t(T) * H4, 0);
    out.out_scales.assign(blk128 ? size_t(T) * (H4 / 128) : size_t(T), 0.0f);
  }
  std::vector<float> ss_part(size_t(T) * P, 0.0f);
  std::vector<float> amax_part(size_t(T) * P, 0.0f);

  // --- Mode 0: grid = {P, T, 1} ---
  for (int t = 0; t < T; ++t) {
    float sh_g = 1.0f;
    if (sh_mode == 1) {
      float dot = 0.0f;
      for (int d = 0; d < H; ++d) {
        dot += bf16_to_f32(mixed[size_t(t) * H + d]) * bf16_to_f32(sh_gate_w[d]);
      }
      sh_g = tpc_sigmoid_f32(dot);
    }
    for (int p = 0; p < P; ++p) {
      int s  = p & 3;
      int sp = p >> 2;
      auto [kt_beg, kt_end] = q4mp_slice_range_cpu(sp, P_s, n_tiles);
      float w_s = 2.0f * tpc_sigmoid_f32(bf16_to_f32(raw_inj[size_t(t) * 4 + s]) * inj_scale);
      int base_s = s * H;
      float ss = 0.0f, am = 0.0f;

      for (int kt = kt_beg; kt < kt_end; ++kt) {
        int d0 = kt * 128;
        for (int j = 0; j < 128; ++j) {
          int d = d0 + j;
          int col = base_s + d;
          float y = bf16_to_f32(routed_out[size_t(t) * H + d]);
          if (sh_mode != 0) {
            float sh = bf16_to_f32(sh_out[size_t(t) * H + d]);
            float y_raw = (sh_mode == 1) ? std::fmaf(sh_g, sh, y) : (y + sh);
            y = bf16_to_f32(f32_to_bf16_rhne(y_raw));
          }
          float hv = bf16_to_f32(h[size_t(t) * H4 + col]);
          uint16_t h_bf = f32_to_bf16_rhne(std::fmaf(y, w_s, hv));
          out.h_out[size_t(t) * H4 + col] = h_bf;
          if (!skip_stats) {
            float xf = sanitize_f32(bf16_to_f32(h_bf));
            ss += xf * xf;
            float wg = bf16_to_f32(gamma[col]) + w_off;
            am = std::max(am, std::fabs(xf * wg));
          }
        }
      }
      if (!skip_stats) {
        ss_part[size_t(t) * P + p] = ss;
        amax_part[size_t(t) * P + p] = sanitize_f32(am);
      }
    }
  }

  if (skip_stats || (!emit_bf16 && !emit_f8)) return out;

  // --- Mode 1: grid = {P, T, 1} ---
  float inv_h = tpc_rcp_nr3(static_cast<float>(H));
  float safe_eps = std::max(eps, 0.0f);
  for (int t = 0; t < T; ++t) {
    float ir[4] = {};
    float row_am = 0.0f;
    for (int s = 0; s < 4; ++s) {
      float s_ss = 0.0f, s_am = 0.0f;
      for (int p = 0; p < P; ++p) {
        if ((p & 3) == s) {
          s_ss += ss_part[size_t(t) * P + p];
          s_am = std::max(s_am, amax_part[size_t(t) * P + p]);
        }
      }
      ir[s] = sanitize_f32(tpc_rsqrt_nr3(s_ss * inv_h + safe_eps));
      row_am = std::max(row_am, sanitize_f32(s_am * ir[s]));
    }
    float row_sc  = std::max(row_am * (1.0f / 240.0f), 1e-12f);
    float row_isc = tpc_rcp_nr3(row_sc);

    for (int p = 0; p < P; ++p) {
      if (emit_f8 && !blk128 && p == 0) out.out_scales[t] = row_sc;
      int s = p & 3;
      int sp = p >> 2;
      auto [kt_beg, kt_end] = q4mp_slice_range_cpu(sp, P_s, n_tiles);
      int base_s = s * H;

      for (int kt = kt_beg; kt < kt_end; ++kt) {
        int col0 = base_s + kt * 128;
        float nbuf[128];
        float bam = 0.0f;
        for (int j = 0; j < 128; ++j) {
          int col = col0 + j;
          float xf = sanitize_f32(bf16_to_f32(out.h_out[size_t(t) * H4 + col]));
          float wf = bf16_to_f32(gamma[col]) + w_off;
          float nv = xf * ir[s] * wf;
          nbuf[j] = nv;
          if (emit_bf16) out.h_norm_out[size_t(t) * H4 + col] = f32_to_bf16_rhne(nv);
          bam = std::max(bam, std::fabs(nv));
        }
        if (emit_f8) {
          float isc = row_isc;
          if (blk128) {
            float bsc = std::max(sanitize_f32(bam) * (1.0f / 240.0f), 1e-12f);
            out.out_scales[size_t(t) * (H4 / 128) + (col0 / 128)] = bsc;
            isc = tpc_rcp_nr3(bsc);
          }
          for (int j = 0; j < 128; ++j) {
            out.out_f8[size_t(t) * H4 + col0 + j] = f32_to_fp8_143(nbuf[j] * isc);
          }
        }
      }
    }
  }
  return out;
}

void test_kernel1_qwen4_mega_post() {
  SplitMix64 rng(0x24010001ULL);
  const int H = 2048;
  const int H4 = 4 * H;
  const float inj_scale = 0.25f;
  const float eps = 1e-6f;
  const float w_off = 1.0f;

  auto run_case = [&](const char* label, int T, int P, int flags, bool inject_extremes) {
    std::vector<uint16_t> h(size_t(T) * H4), routed(size_t(T) * H), sh(size_t(T) * H),
        mixed(size_t(T) * H), sh_w(H), raw_inj(size_t(T) * 4), gamma(H4);
    for (auto& v : h) v = f32_to_bf16_rhne(rng.uniform(-2.0f, 2.0f));
    for (auto& v : routed) v = f32_to_bf16_rhne(rng.uniform(-1.5f, 1.5f));
    for (auto& v : sh) v = f32_to_bf16_rhne(rng.uniform(-1.5f, 1.5f));
    for (auto& v : mixed) v = f32_to_bf16_rhne(rng.uniform(-0.5f, 0.5f));
    for (auto& v : sh_w) v = f32_to_bf16_rhne(rng.uniform(-0.2f, 0.2f));
    for (auto& v : raw_inj) v = f32_to_bf16_rhne(rng.uniform(-3.0f, 3.0f));
    for (auto& v : gamma) v = f32_to_bf16_rhne(rng.uniform(-0.4f, 0.4f));

    if (inject_extremes) {
      // Test zero row + huge outlier + NaN sanitization -> ZERO exp==15 FP8 bytes!
      for (int c = 0; c < H4; ++c) h[c] = 0x0000u;
      for (int d = 0; d < H; ++d) { routed[d] = 0x0000u; sh[d] = 0x0000u; }
      if (T > 1) {
        h[size_t(1) * H4 + 7] = 0x7FC0u; // NaN in stream 0
        h[size_t(1) * H4 + H + 3] = f32_to_bf16_rhne(500.0f); // large outlier
      }
    }

    auto got = run_q4mp_cpu(h, routed, sh, mixed, sh_w, raw_inj, gamma, H, T, P, flags, inj_scale, eps, w_off);

    // Independent FP64 golden reference
    const int sh_mode = flags & 3;
    const bool emit_bf16 = (flags & 4) != 0;
    const bool emit_f8   = (flags & 8) != 0;
    const bool blk128    = (flags & 16) != 0;
    const bool skip_stats = (flags & 32) != 0;

    std::vector<uint16_t> ref_h_out(size_t(T) * H4);
    std::vector<float> ref_norm_f(size_t(T) * H4, 0.0f);
    std::vector<float> got_norm_f(size_t(T) * H4, 0.0f);
    std::vector<float> got_deq_f(size_t(T) * H4, 0.0f);
    int h_bit_diffs = 0;
    int fp8_nan_bytes = 0;
    double max_sc_rel = 0.0;

    for (int t = 0; t < T; ++t) {
      double sh_g = 1.0;
      if (sh_mode == 1) {
        double dot = 0.0;
        for (int d = 0; d < H; ++d) {
          dot += double(bf16_to_f32(mixed[size_t(t) * H + d])) * double(bf16_to_f32(sh_w[d]));
        }
        sh_g = 1.0 / (1.0 + std::exp(-dot));
      }
      for (int s = 0; s < 4; ++s) {
        double ri = double(bf16_to_f32(raw_inj[size_t(t) * 4 + s])) * double(inj_scale);
        double w_s = 2.0 / (1.0 + std::exp(-ri));
        double ss = 0.0;
        for (int d = 0; d < H; ++d) {
          int col = s * H + d;
          double y = double(bf16_to_f32(routed[size_t(t) * H + d]));
          if (sh_mode != 0) {
            double shv = double(bf16_to_f32(sh[size_t(t) * H + d]));
            double yr = (sh_mode == 1) ? (y + sh_g * shv) : (y + shv);
            y = double(bf16_to_f32(f32_to_bf16_rhne(static_cast<float>(yr))));
          }
          double hv = double(bf16_to_f32(h[size_t(t) * H4 + col]));
          uint16_t hbf = f32_to_bf16_rhne(static_cast<float>(hv + w_s * y));
          ref_h_out[size_t(t) * H4 + col] = hbf;
          if (!inject_extremes && got.h_out[size_t(t) * H4 + col] != hbf) {
            // Allow at most 1 ULP on BF16 boundary tie from NR3 vs FP64 exp
            int diff = std::abs(int(got.h_out[size_t(t) * H4 + col]) - int(hbf));
            if (diff > 1) ++h_bit_diffs;
          }
          double xf = double(sanitize_f32(bf16_to_f32(hbf)));
          ss += xf * xf;
        }
        double ir = 1.0 / std::sqrt(ss / double(H) + double(eps));
        for (int d = 0; d < H; ++d) {
          int col = s * H + d;
          double xf = double(sanitize_f32(bf16_to_f32(ref_h_out[size_t(t) * H4 + col])));
          double wf = double(bf16_to_f32(gamma[col])) + double(w_off);
          ref_norm_f[size_t(t) * H4 + col] = static_cast<float>(xf * ir * wf);
        }
      }

      if (!skip_stats && emit_bf16) {
        for (int c = 0; c < H4; ++c) {
          got_norm_f[size_t(t) * H4 + c] = bf16_to_f32(got.h_norm_out[size_t(t) * H4 + c]);
        }
      }
      if (!skip_stats && emit_f8) {
        if (!blk128) {
          double am = 0.0;
          for (int c = 0; c < H4; ++c) am = std::max(am, std::fabs(double(ref_norm_f[size_t(t) * H4 + c])));
          double ref_sc = std::max(am / 240.0, 1e-12);
          double rel = std::fabs(double(got.out_scales[t]) - ref_sc) / ref_sc;
          max_sc_rel = std::max(max_sc_rel, rel);
          for (int c = 0; c < H4; ++c) {
            uint8_t b = got.out_f8[size_t(t) * H4 + c];
            if ((b & 0x78u) == 0x78u) ++fp8_nan_bytes;
            got_deq_f[size_t(t) * H4 + c] = fp8_143_to_f32(b) * got.out_scales[t];
          }
        } else {
          for (int kb = 0; kb < H4 / 128; ++kb) {
            double am = 0.0;
            for (int j = 0; j < 128; ++j) {
              am = std::max(am, std::fabs(double(ref_norm_f[size_t(t) * H4 + kb * 128 + j])));
            }
            double ref_sc = std::max(am / 240.0, 1e-12);
            float gsc = got.out_scales[size_t(t) * (H4 / 128) + kb];
            double rel = std::fabs(double(gsc) - ref_sc) / ref_sc;
            max_sc_rel = std::max(max_sc_rel, rel);
            for (int j = 0; j < 128; ++j) {
              uint8_t b = got.out_f8[size_t(t) * H4 + kb * 128 + j];
              if ((b & 0x78u) == 0x78u) ++fp8_nan_bytes;
              got_deq_f[size_t(t) * H4 + kb * 128 + j] = fp8_143_to_f32(b) * gsc;
            }
          }
        }
      }
    }

    double cos_bf = (!skip_stats && emit_bf16) ? cosine_sim(ref_norm_f, got_norm_f) : 1.0;
    double cos_f8 = (!skip_stats && emit_f8)   ? cosine_sim(ref_norm_f, got_deq_f)  : 1.0;
    bool ok = (h_bit_diffs == 0 && fp8_nan_bytes == 0 && max_sc_rel < 5e-4 &&
               cos_bf >= 0.99995 && cos_f8 >= 0.998);
    char msg[256];
    std::snprintf(msg, sizeof(msg), "T=%d P=%d flags=0x%x h_diffs=%d cos_bf=%.6f cos_f8=%.6f sc_rel=%.2e nan8=%d",
                  T, P, flags, h_bit_diffs, cos_bf, cos_f8, max_sc_rel, fp8_nan_bytes);
    check_cond(ok, label, msg);
  };

  run_case("K1_QWEN4_MOE_MEGA_T1_P24_PERROW_F8_BF16", 1, 24, 1 | 4 | 8, false);
  run_case("K1_QWEN4_MOE_MEGA_T8_P24_BLK128_F8_BF16", 8, 24, 1 | 4 | 8 | 16, false);
  run_case("K1_QWEN4_ATTN_MEGA_T4_P24_PERROW_F8",    4, 24, 0 | 4 | 8, false);
  run_case("K1_QWEN4_UNGATED_SH_T2_P16_BLK128",      2, 16, 2 | 4 | 8 | 16, false);
  run_case("K1_QWEN4_L0_SKIP_STATS_PURE_POST",       2, 24, 1 | 32, false);
  run_case("K1_QWEN4_EXTREME_ZERO_NAN_FP8_SAFE",     2, 24, 1 | 4 | 8, true);

  // Partition-invariance proof: P=24 vs P=4 bit-exact `h_out` and identical FP8 scales!
  {
    const int T = 3;
    std::vector<uint16_t> h(size_t(T) * H4), routed(size_t(T) * H), sh(size_t(T) * H),
        mixed(size_t(T) * H), sh_w(H), raw_inj(size_t(T) * 4), gamma(H4);
    for (auto& v : h) v = f32_to_bf16_rhne(rng.uniform(-1.0f, 1.0f));
    for (auto& v : routed) v = f32_to_bf16_rhne(rng.uniform(-1.0f, 1.0f));
    for (auto& v : sh) v = f32_to_bf16_rhne(rng.uniform(-1.0f, 1.0f));
    for (auto& v : mixed) v = f32_to_bf16_rhne(rng.uniform(-0.5f, 0.5f));
    for (auto& v : sh_w) v = f32_to_bf16_rhne(rng.uniform(-0.2f, 0.2f));
    for (auto& v : raw_inj) v = f32_to_bf16_rhne(rng.uniform(-2.0f, 2.0f));
    for (auto& v : gamma) v = f32_to_bf16_rhne(rng.uniform(-0.3f, 0.3f));
    auto o24 = run_q4mp_cpu(h, routed, sh, mixed, sh_w, raw_inj, gamma, H, T, 24, 1 | 4 | 8, inj_scale, eps, w_off);
    auto o4  = run_q4mp_cpu(h, routed, sh, mixed, sh_w, raw_inj, gamma, H, T, 4,  1 | 4 | 8, inj_scale, eps, w_off);
    bool exact_h = (o24.h_out == o4.h_out);
    double max_sd = 0.0;
    for (int t = 0; t < T; ++t) {
      max_sd = std::max(max_sd, std::fabs(double(o24.out_scales[t]) - double(o4.out_scales[t])) / double(o4.out_scales[t]));
    }
    char msg[160];
    std::snprintf(msg, sizeof(msg), "h_out_bit_exact=%d max_scale_rel_diff=%.2e", int(exact_h), max_sd);
    check_cond(exact_h && max_sd < 1e-5, "K1_QWEN4_PARTITION_INVARIANCE_P24_VS_P4", msg);
  }
}

// ============================================================================
// 2. Kernel 2: `banz_topk64_fast_bf16` Bit-Exact CPU Model & Tests
// ============================================================================

using U32x64 = std::array<uint32_t, 64>;

inline bool tk_better(uint32_t ka, uint32_t ia, uint32_t kb, uint32_t ib) {
  return (ka > kb) || (ka == kb && ia < ib);
}

void tk_sort_pair_128(U32x64& p0, U32x64& p1) {
  for (uint32_t blk = 2u; blk <= 64u; blk <<= 1u) {
    for (uint32_t st = blk >> 1u; st >= 1u; st >>= 1u) {
      U32x64 n0 = p0, n1 = p1;
      for (uint32_t l = 0; l < 64u; ++l) {
        uint32_t pl = l ^ st;
        bool wm_asc = (((l & blk) != 0u) ^ ((l & st) != 0u));
        uint32_t lo0 = std::min(p0[l], p0[pl]), hi0 = std::max(p0[l], p0[pl]);
        uint32_t lo1 = std::min(p1[l], p1[pl]), hi1 = std::max(p1[l], p1[pl]);
        n0[l] = wm_asc ? hi0 : lo0;
        n1[l] = wm_asc ? lo1 : hi1;
      }
      p0 = n0; p1 = n1;
    }
  }
}

U32x64 tk_merge_asc_1v(U32x64 v) {
  for (uint32_t st = 32u; st >= 1u; st >>= 1u) {
    U32x64 nv = v;
    for (uint32_t l = 0; l < 64u; ++l) {
      uint32_t pl = l ^ st;
      uint32_t lo = std::min(v[l], v[pl]), hi = std::max(v[l], v[pl]);
      nv[l] = ((l & st) == 0u) ? lo : hi;
    }
    v = nv;
  }
  return v;
}

void tk_sort_asc_2v(U32x64& k, U32x64& id) {
  for (uint32_t blk = 2u; blk <= 64u; blk <<= 1u) {
    for (uint32_t st = blk >> 1u; st >= 1u; st >>= 1u) {
      U32x64 nk = k, ni = id;
      for (uint32_t l = 0; l < 64u; ++l) {
        uint32_t pl = l ^ st;
        bool cb = tk_better(k[l], id[l], k[pl], id[pl]);
        bool wb = (((l & blk) != 0u) ^ ((l & st) != 0u));
        nk[l] = (cb == wb) ? k[l]  : k[pl];
        ni[l] = (cb == wb) ? id[l] : id[pl];
      }
      k = nk; id = ni;
    }
  }
}

void tk_merge_desc_2v(U32x64& k, U32x64& id) {
  for (uint32_t st = 32u; st >= 1u; st >>= 1u) {
    U32x64 nk = k, ni = id;
    for (uint32_t l = 0; l < 64u; ++l) {
      uint32_t pl = l ^ st;
      bool cb = tk_better(k[l], id[l], k[pl], id[pl]);
      bool wb = ((l & st) == 0u);
      nk[l] = (cb == wb) ? k[l]  : k[pl];
      ni[l] = (cb == wb) ? id[l] : id[pl];
    }
    k = nk; id = ni;
  }
}

struct Topk64Res {
  std::vector<uint16_t> vals;
  std::vector<int32_t>  ids;
  uint64_t blocks_total = 0;
  uint64_t blocks_filtered = 0;
};

Topk64Res run_topk64_fast_cpu(const std::vector<uint16_t>& logits,
                              int V, int R, int C, int chunk_size, int K, int vocab_offset) {
  const uint32_t INV = 0x7FFFFFFFu;
  // Mode 0: CHUNK_SCAN
  std::vector<uint16_t> m0_vals(size_t(R) * C * K, 0xFF80u);
  std::vector<int32_t>  m0_ids(size_t(R) * C * K, -1);
  uint64_t blocks_total = 0, blocks_filtered = 0;

  for (int row = 0; row < R; ++row) {
    for (int cw = 0; cw < C; ++cw) {
      U32x64 top_k{}, top_i{};
      top_k.fill(0u); top_i.fill(INV);
      int col_begin = (int64_t(cw) * chunk_size < V) ? (cw * chunk_size) : 0;
      int col_end   = (int64_t(cw) * chunk_size < V) ? std::min(V, col_begin + chunk_size) : 0;
      int n_blocks128 = (col_end > col_begin) ? ((col_end - col_begin + 127) >> 7) : 0;

      for (int bi = 0; bi < n_blocks128; ++bi) {
        int base = col_begin + (bi << 7);
        uint32_t thresh_k = top_k[K - 1];
        U32x64 p0{}, p1{};
        bool any0 = false, any1 = false;
        for (int l = 0; l < 64; ++l) {
          int i0 = base + l;
          uint32_t k0 = (i0 < col_end) ? bf16_to_ord_key(logits[size_t(row) * V + i0]) : 0u;
          k0 = (k0 > thresh_k) ? k0 : 0u;
          if (k0 != 0u) any0 = true;
          p0[l] = (k0 == 0u) ? 0u : ((k0 << 7u) | static_cast<uint32_t>(127 - l));

          int i1 = base + 64 + l;
          uint32_t k1 = (i1 < col_end) ? bf16_to_ord_key(logits[size_t(row) * V + i1]) : 0u;
          k1 = (k1 > thresh_k) ? k1 : 0u;
          if (k1 != 0u) any1 = true;
          p1[l] = (k1 == 0u) ? 0u : ((k1 << 7u) | static_cast<uint32_t>(63 - l));
        }
        blocks_total += 2;
        if (!any0) ++blocks_filtered;
        if (!any1) ++blocks_filtered;

        tk_sort_pair_128(p0, p1);
        U32x64 mx{};
        for (int l = 0; l < 64; ++l) mx[l] = std::max(p0[l], p1[l]);
        U32x64 best64 = tk_merge_asc_1v(mx);

        for (int l = 0; l < 64; ++l) {
          uint32_t ck = best64[l] >> 7u;
          uint32_t cl = 127u - (best64[l] & 127u);
          uint32_t ci = (ck == 0u) ? INV : (static_cast<uint32_t>(base + vocab_offset) + cl);
          if (tk_better(ck, ci, top_k[l], top_i[l])) {
            top_k[l] = ck;
            top_i[l] = ci;
          }
        }
        tk_merge_desc_2v(top_k, top_i);
      }

      int out_row = row * C + cw;
      for (int k = 0; k < K; ++k) {
        m0_vals[size_t(out_row) * K + k] = ord_key_to_bf16(top_k[k]);
        m0_ids[size_t(out_row) * K + k]  = (top_k[k] == 0u) ? -1 : static_cast<int32_t>(top_i[k]);
      }
    }
  }

  if (C == 1) {
    return {m0_vals, m0_ids, blocks_total, blocks_filtered};
  }

  // Mode 1: MERGE
  Topk64Res res;
  res.vals.assign(size_t(R) * K, 0xFF80u);
  res.ids.assign(size_t(R) * K, -1);
  res.blocks_total = blocks_total;
  res.blocks_filtered = blocks_filtered;
  for (int row = 0; row < R; ++row) {
    U32x64 top_k{}, top_i{};
    top_k.fill(0u); top_i.fill(INV);
    for (int it = 0; it < C; ++it) {
      int src_row = row * C + it;
      uint32_t thresh_k = top_k[K - 1];
      U32x64 ck{}, ci{};
      for (int l = 0; l < 64; ++l) {
        if (l < K && m0_ids[size_t(src_row) * K + l] >= 0) {
          uint32_t k0 = bf16_to_ord_key(m0_vals[size_t(src_row) * K + l]);
          k0 = (k0 >= thresh_k) ? k0 : 0u;
          ck[l] = k0;
          ci[l] = (k0 == 0u) ? INV : static_cast<uint32_t>(m0_ids[size_t(src_row) * K + l]);
        } else {
          ck[l] = 0u; ci[l] = INV;
        }
      }
      tk_sort_asc_2v(ck, ci);
      for (int l = 0; l < 64; ++l) {
        if (tk_better(ck[l], ci[l], top_k[l], top_i[l])) {
          top_k[l] = ck[l];
          top_i[l] = ci[l];
        }
      }
      tk_merge_desc_2v(top_k, top_i);
    }
    for (int k = 0; k < K; ++k) {
      res.vals[size_t(row) * K + k] = ord_key_to_bf16(top_k[k]);
      res.ids[size_t(row) * K + k]  = (top_k[k] == 0u) ? -1 : static_cast<int32_t>(top_i[k]);
    }
  }
  return res;
}

std::pair<std::vector<uint16_t>, std::vector<int32_t>>
ref_topk64_oracle(const std::vector<uint16_t>& logits, int V, int R, int K, int vocab_offset) {
  std::vector<uint16_t> vals(size_t(R) * K, 0xFF80u);
  std::vector<int32_t>  ids(size_t(R) * K, -1);
  for (int row = 0; row < R; ++row) {
    std::vector<std::pair<uint16_t, int32_t>> items;
    items.reserve(V);
    for (int v = 0; v < V; ++v) {
      uint16_t k = bf16_to_ord_key(logits[size_t(row) * V + v]);
      if (k != 0u) items.push_back({k, v + vocab_offset});
    }
    int take = std::min(K, static_cast<int>(items.size()));
    std::partial_sort(items.begin(), items.begin() + take, items.end(),
                      [](const auto& a, const auto& b) {
                        return (a.first != b.first) ? (a.first > b.first) : (a.second < b.second);
                      });
    for (int i = 0; i < take; ++i) {
      vals[size_t(row) * K + i] = ord_key_to_bf16(items[i].first);
      ids[size_t(row) * K + i]  = items[i].second;
    }
  }
  return {vals, ids};
}

void test_kernel2_topk64_fast() {
  SplitMix64 rng(0x24020002ULL);

  auto verify_case = [&](const char* label, int V, int R, int C, int K, int voff,
                         const std::vector<uint16_t>& logits, bool check_skip_pct) {
    int cs = (((V + C - 1) / C + 127) / 128) * 128;
    cs = std::max(cs, 128);
    auto got = run_topk64_fast_cpu(logits, V, R, C, cs, K, voff);
    auto [ref_v, ref_i] = ref_topk64_oracle(logits, V, R, K, voff);
    int v_diffs = 0, i_diffs = 0;
    for (size_t idx = 0; idx < ref_v.size(); ++idx) {
      if (got.vals[idx] != ref_v[idx]) ++v_diffs;
      if (got.ids[idx] != ref_i[idx])  ++i_diffs;
    }
    double skip_pct = (got.blocks_total > 0)
                          ? (100.0 * double(got.blocks_filtered) / double(got.blocks_total))
                          : 0.0;
    bool ok = (v_diffs == 0 && i_diffs == 0 && (!check_skip_pct || skip_pct >= 95.0));
    char msg[256];
    std::snprintf(msg, sizeof(msg), "V=%d R=%d C=%d K=%d voff=%d diffs=(%d,%d) filtered=%.2f%%",
                  V, R, C, K, voff, v_diffs, i_diffs, skip_pct);
    check_cond(ok, label, msg);
  };

  // Test 2A: Full 248,320 vocab, B=1, 24-TPC chunking (C=24) & C=1 realistic LLM Gaussian logits
  {
    const int V = 248320;
    std::vector<uint16_t> logits(V);
    for (int i = 0; i < V; ++i) {
      // Realistic LLM logit bulk: centered Gaussian N(0, 2.0) via CLT sum of 6 uniforms
      float z = 0.0f;
      for (int k = 0; k < 6; ++k) z += rng.uniform(-1.0f, 1.0f);
      logits[i] = f32_to_bf16_rhne(z * 1.4f);
    }
    // Plant realistic top token peaks in early vocab (common tokens have low IDs in BPE!)
    for (int p = 0; p < 80; ++p) {
      logits[rng.randint(0, 2048)] = f32_to_bf16_rhne(rng.uniform(12.0f, 22.0f));
    }
    verify_case("K2_TOPK64_FULL248K_B1_C24_K64", V, 1, 24, 64, 0, logits, false);
    verify_case("K2_TOPK64_FULL248K_B1_C1_FILTER_RATE", V, 1, 1, 64, 0, logits, true);
  }

  // Test 2B: B=16 with 24-TPC chunking (C=3 -> 48 boxes = 24/24 TPCs!), V=32768, K=64
  {
    const int V = 32768, R = 16;
    std::vector<uint16_t> logits(size_t(R) * V);
    for (auto& v : logits) v = f32_to_bf16_rhne(rng.uniform(-10.0f, 10.0f));
    verify_case("K2_TOPK64_B16_C3_24TPC_SATURATED", V, R, 3, 64, 62080, logits, false);
  }

  // Test 2C: Non-128-aligned tail V=5003, K in {1, 8, 16, 64}, R=4, C=6 (24 TPCs)
  {
    const int V = 5003, R = 4;
    std::vector<uint16_t> logits(size_t(R) * V);
    for (auto& v : logits) v = f32_to_bf16_rhne(rng.uniform(-8.0f, 8.0f));
    verify_case("K2_TOPK64_UNALIGNED_TAIL_K1",  V, R, 6, 1,  0, logits, false);
    verify_case("K2_TOPK64_UNALIGNED_TAIL_K16", V, R, 6, 16, 0, logits, false);
    verify_case("K2_TOPK64_UNALIGNED_TAIL_K64", V, R, 6, 64, 0, logits, false);
  }

  // Test 2D: Adversarial — all top-64 in same lane (idx % 64 == 0), +/-0.0 ties, NaN, -Inf, +Inf, <K valid
  {
    const int V = 8192;
    std::vector<uint16_t> logits(size_t(3) * V, 0xFF80u);
    // Row 0: All top-64 at idx = 0, 64, 128, ..., 4032 (100% lane-0 collision!)
    for (int i = 0; i < V; ++i) logits[i] = f32_to_bf16_rhne(-5.0f);
    for (int j = 0; j < 64; ++j) logits[j * 64] = f32_to_bf16_rhne(10.0f + 0.1f * j);
    // Row 1: Heavy +0.0 / -0.0 ties + NaNs + -Inf + +Inf
    for (int i = 0; i < V; ++i) {
      int m = i % 5;
      uint16_t b = (m == 0) ? 0x8000u : (m == 1) ? 0x0000u : (m == 2) ? 0x7FC0u : (m == 3) ? 0xFF80u : 0xFFC1u;
      logits[V + i] = b;
    }
    logits[V + 500] = 0x7F80u; // +Inf
    logits[V + 900] = 0x7F80u; // +Inf tie -> 500 before 900
    // Row 2: Only 11 valid elements (< K=64 -> padded with -Inf, -1)
    for (int j = 0; j < 11; ++j) logits[2 * V + j * 313] = f32_to_bf16_rhne(-10.0f + j);
    verify_case("K2_TOPK64_ADVERSARIAL_COLLISION_TIES_NAN", V, 3, 8, 64, 1000, logits, false);
  }
}

// ============================================================================
// 3. Kernel 3: `banz_moe_router_topk_fast_bf16` Bit-Exact CPU Model & Tests
// ============================================================================

using F32x64 = std::array<float, 64>;

void mrf_merge_desc_cpu(U32x64& k, U32x64& id, F32x64& w, uint32_t start_st) {
  for (uint32_t st = start_st; st >= 1u; st >>= 1u) {
    U32x64 nk = k, ni = id; F32x64 nw = w;
    for (uint32_t l = 0; l < 64u; ++l) {
      uint32_t pl = l ^ st;
      bool cb = tk_better(k[l], id[l], k[pl], id[pl]);
      bool wb = ((l & st) == 0u);
      nk[l] = (cb == wb) ? k[l]  : k[pl];
      ni[l] = (cb == wb) ? id[l] : id[pl];
      nw[l] = (cb == wb) ? w[l]  : w[pl];
    }
    k = nk; id = ni; w = nw;
  }
}

void mrf_sort_blk_cpu(U32x64& k, U32x64& id, F32x64& w, uint32_t max_blk, bool dir_desc) {
  for (uint32_t blk = 2u; blk <= max_blk; blk <<= 1u) {
    for (uint32_t st = blk >> 1u; st >= 1u; st >>= 1u) {
      U32x64 nk = k, ni = id; F32x64 nw = w;
      for (uint32_t l = 0; l < 64u; ++l) {
        uint32_t pl = l ^ st;
        bool is_d = (blk == max_blk) ? dir_desc : ((l & blk) != 0u);
        bool up   = ((l & st) != 0u);
        bool cb   = tk_better(k[l], id[l], k[pl], id[pl]);
        bool wb   = (is_d != up);
        nk[l] = (cb == wb) ? k[l]  : k[pl];
        ni[l] = (cb == wb) ? id[l] : id[pl];
        nw[l] = (cb == wb) ? w[l]  : w[pl];
      }
      k = nk; id = ni; w = nw;
    }
  }
}

void mrf_collapse8_cpu(U32x64& k, U32x64& id, F32x64& w) {
  for (uint32_t st : {8u, 16u, 32u}) {
    U32x64 pk{}, pi{}; F32x64 pw{};
    for (uint32_t l = 0; l < 64u; ++l) {
      uint32_t partner_grp = (l ^ st);
      uint32_t rev_l = (partner_grp & ~7u) | ((partner_grp & 7u) ^ 7u);
      pk[l] = k[rev_l]; pi[l] = id[rev_l]; pw[l] = w[rev_l];
    }
    for (uint32_t l = 0; l < 64u; ++l) {
      if (tk_better(pk[l], pi[l], k[l], id[l])) {
        k[l] = pk[l]; id[l] = pi[l]; w[l] = pw[l];
      }
    }
    mrf_merge_desc_cpu(k, id, w, 4u);
  }
}

struct RouterRes {
  std::vector<int32_t> topk_ids;
  std::vector<float>   topk_w;
  std::vector<int32_t> hist;
};

RouterRes run_router_fast_cpu(const std::vector<uint16_t>& logits,
                              const std::vector<float>& bias,
                              int E, int N, int K, int scoring_mode,
                              int renormalize, int has_bias, float routed_scale,
                              int n_group, int topk_group) {
  const uint32_t INV = 0x7FFFFFFFu;
  const int num_chunks = (E + 63) / 64;
  const bool use_groups = (n_group > 1 && topk_group > 0 && topk_group < n_group && (E % n_group) == 0);
  const int group_size = use_groups ? (E / n_group) : E;
  const bool use_bitonic8 = (K <= 8);
  const bool fast_qwen_sm = (scoring_mode == 0 && !has_bias && renormalize && !use_groups && use_bitonic8);
  const uint32_t max_blk  = use_bitonic8 ? 8u : 64u;
  const uint32_t merge_st = use_bitonic8 ? 4u : 32u;

  RouterRes out;
  out.topk_ids.assign(size_t(N) * K, -1);
  out.topk_w.assign(size_t(N) * K, 0.0f);
  out.hist.assign(E, 0);

  auto eval_sc = [&](float x, float rmax, float isum) {
    if (scoring_mode == 0) return tpc_exp_f32(x - rmax) * isum;
    if (scoring_mode == 1) return tpc_sigmoid_f32(x);
    return tpc_sqrt_softplus_f32(x);
  };

  for (int row = 0; row < N; ++row) {
    float rmax = 0.0f, isum = 1.0f;
    if (scoring_mode == 0 && !fast_qwen_sm) {
      rmax = -std::numeric_limits<float>::infinity();
      for (int e = 0; e < E; ++e) rmax = std::max(rmax, bf16_to_f32(logits[size_t(row) * E + e]));
      float s = 0.0f;
      for (int e = 0; e < E; ++e) s += tpc_exp_f32(bf16_to_f32(logits[size_t(row) * E + e]) - rmax);
      isum = tpc_rcp_nr3(s + 1e-20f);
    }

    std::vector<int> keep_grp(use_groups ? n_group : 1, 1);
    if (use_groups) {
      std::vector<std::pair<float, int>> gsc(n_group);
      for (int g = 0; g < n_group; ++g) {
        float m1 = -std::numeric_limits<float>::infinity();
        int   i1 = -1;
        for (int e = g * group_size; e < (g + 1) * group_size; ++e) {
          float sc = eval_sc(bf16_to_f32(logits[size_t(row) * E + e]), rmax, isum);
          float kv = has_bias ? (sc + bias[e]) : sc;
          if (kv > m1) { m1 = kv; i1 = e; }
        }
        float gs = m1;
        if (group_size >= 2) {
          float m2 = -std::numeric_limits<float>::infinity();
          for (int e = g * group_size; e < (g + 1) * group_size; ++e) {
            if (e == i1) continue;
            float sc = eval_sc(bf16_to_f32(logits[size_t(row) * E + e]), rmax, isum);
            float kv = has_bias ? (sc + bias[e]) : sc;
            m2 = std::max(m2, kv);
          }
          gs += m2;
        }
        gsc[g] = {gs, g};
      }
      std::fill(keep_grp.begin(), keep_grp.end(), 0);
      std::stable_sort(gsc.begin(), gsc.end(), [](const auto& a, const auto& b) {
        return (a.first != b.first) ? (a.first > b.first) : (a.second < b.second);
      });
      for (int tg = 0; tg < topk_group; ++tg) keep_grp[gsc[tg].second] = 1;
    }

    U32x64 acc_k{}, acc_i{}; F32x64 acc_w{};
    acc_k.fill(0u); acc_i.fill(INV); acc_w.fill(0.0f);

    for (int c = 0; c < num_chunks; ++c) {
      int col = c * 64;
      int valid = std::min(64, E - col);
      U32x64 ck{}, ci{}; F32x64 cw{};
      for (int l = 0; l < 64; ++l) {
        if (l < valid) {
          int e = col + l;
          float x = bf16_to_f32(logits[size_t(row) * E + e]);
          float wv = fast_qwen_sm ? x : eval_sc(x, rmax, isum);
          float ch = fast_qwen_sm ? x : (has_bias ? (wv + bias[e]) : wv);
          uint32_t k0 = f32_to_ord_key(ch);
          if (use_groups && !keep_grp[e / group_size]) k0 = 0u;
          ck[l] = k0;
          ci[l] = (k0 == 0u) ? INV : static_cast<uint32_t>(e);
          cw[l] = wv;
        } else {
          ck[l] = 0u; ci[l] = INV; cw[l] = 0.0f;
        }
      }
      if (c == 0) {
        mrf_sort_blk_cpu(ck, ci, cw, max_blk, true);
        acc_k = ck; acc_i = ci; acc_w = cw;
      } else {
        mrf_sort_blk_cpu(ck, ci, cw, max_blk, false);
        for (int l = 0; l < 64; ++l) {
          if (tk_better(ck[l], ci[l], acc_k[l], acc_i[l])) {
            acc_k[l] = ck[l]; acc_i[l] = ci[l]; acc_w[l] = cw[l];
          }
        }
        mrf_merge_desc_cpu(acc_k, acc_i, acc_w, merge_st);
      }
    }

    if (use_bitonic8) mrf_collapse8_cpu(acc_k, acc_i, acc_w);

    std::vector<float> ow(K, 0.0f);
    for (int k = 0; k < K; ++k) {
      if (acc_k[k] != 0u) {
        out.topk_ids[size_t(row) * K + k] = static_cast<int32_t>(acc_i[k]);
        out.hist[acc_i[k]] += 1;
        ow[k] = fast_qwen_sm ? tpc_exp_f32(acc_w[k] - acc_w[0]) : acc_w[k];
      }
    }
    if (renormalize || fast_qwen_sm) {
      float s = 0.0f;
      for (int k = 0; k < K; ++k) s += ow[k];
      float scale = routed_scale * tpc_rcp_nr3(s + 1e-20f);
      for (int k = 0; k < K; ++k) out.topk_w[size_t(row) * K + k] = ow[k] * scale;
    } else {
      for (int k = 0; k < K; ++k) out.topk_w[size_t(row) * K + k] = ow[k] * routed_scale;
    }
  }
  return out;
}

RouterRes ref_router_fp64(const std::vector<uint16_t>& logits,
                          const std::vector<float>& bias,
                          int E, int N, int K, int scoring_mode,
                          int renormalize, int has_bias, float routed_scale,
                          int n_group, int topk_group) {
  RouterRes ref;
  ref.topk_ids.assign(size_t(N) * K, -1);
  ref.topk_w.assign(size_t(N) * K, 0.0f);
  ref.hist.assign(E, 0);
  const bool use_groups = (n_group > 1 && topk_group > 0 && topk_group < n_group && (E % n_group) == 0);
  const int group_size = use_groups ? (E / n_group) : E;

  for (int row = 0; row < N; ++row) {
    std::vector<double> w(E, 0.0), ch(E, -std::numeric_limits<double>::infinity());
    if (scoring_mode == 0) {
      double rmax = -std::numeric_limits<double>::infinity();
      for (int e = 0; e < E; ++e) {
        double x = bf16_to_f32(logits[size_t(row) * E + e]);
        if (!std::isnan(x)) rmax = std::max(rmax, x);
      }
      double sum = 0.0;
      for (int e = 0; e < E; ++e) {
        double x = bf16_to_f32(logits[size_t(row) * E + e]);
        w[e] = (!std::isnan(x) && !std::isinf(x)) ? std::exp(x - rmax) : 0.0;
        sum += w[e];
      }
      for (int e = 0; e < E; ++e) {
        double x = bf16_to_f32(logits[size_t(row) * E + e]);
        if (!std::isnan(x) && x != -std::numeric_limits<double>::infinity()) {
          w[e] /= (sum + 1e-20);
          ch[e] = has_bias ? (w[e] + double(bias[e])) : w[e];
        }
      }
    } else {
      for (int e = 0; e < E; ++e) {
        double x = bf16_to_f32(logits[size_t(row) * E + e]);
        if (std::isnan(x) || x == -std::numeric_limits<double>::infinity()) continue;
        if (scoring_mode == 1) {
          w[e] = 1.0 / (1.0 + std::exp(-x));
        } else {
          double sp = (x > 20.0) ? x : std::log1p(std::exp(x));
          w[e] = std::sqrt(std::max(sp, 0.0));
        }
        ch[e] = has_bias ? (w[e] + double(bias[e])) : w[e];
      }
    }

    if (use_groups) {
      std::vector<std::pair<double, int>> gsc(n_group);
      for (int g = 0; g < n_group; ++g) {
        std::vector<double> vals;
        for (int e = g * group_size; e < (g + 1) * group_size; ++e) vals.push_back(ch[e]);
        std::sort(vals.begin(), vals.end(), std::greater<double>());
        double s = vals[0] + ((group_size >= 2) ? vals[1] : 0.0);
        gsc[g] = {s, g};
      }
      std::stable_sort(gsc.begin(), gsc.end(), [](const auto& a, const auto& b) {
        return (a.first != b.first) ? (a.first > b.first) : (a.second < b.second);
      });
      std::vector<int> keep(n_group, 0);
      for (int tg = 0; tg < topk_group; ++tg) keep[gsc[tg].second] = 1;
      for (int e = 0; e < E; ++e) {
        if (!keep[e / group_size]) ch[e] = -std::numeric_limits<double>::infinity();
      }
    }

    std::vector<int> idx;
    for (int e = 0; e < E; ++e) {
      if (std::isfinite(ch[e]) || ch[e] > 0.0) idx.push_back(e);
    }
    std::stable_sort(idx.begin(), idx.end(), [&](int a, int b) {
      return (ch[a] != ch[b]) ? (ch[a] > ch[b]) : (a < b);
    });
    int take = std::min(K, static_cast<int>(idx.size()));
    double wsum = 0.0;
    for (int k = 0; k < take; ++k) {
      ref.topk_ids[size_t(row) * K + k] = idx[k];
      ref.hist[idx[k]] += 1;
      wsum += w[idx[k]];
    }
    for (int k = 0; k < take; ++k) {
      double wk = w[idx[k]];
      if (renormalize) wk = wk / (wsum + 1e-20);
      ref.topk_w[size_t(row) * K + k] = static_cast<float>(wk * double(routed_scale));
    }
  }
  return ref;
}

void test_kernel3_moe_router_fast() {
  SplitMix64 rng(0x24030003ULL);

  auto verify_router = [&](const char* label, int E, int N, int K, int sc_mode,
                           int renorm, int has_bias, float rscale, int n_grp, int tk_grp,
                           bool inject_ties) {
    std::vector<uint16_t> logits(size_t(N) * E);
    std::vector<float> bias(E, 0.0f);
    for (auto& v : logits) v = f32_to_bf16_rhne(rng.uniform(-4.0f, 4.0f));
    for (auto& b : bias) b = rng.uniform(-0.15f, 0.15f);
    if (inject_ties) {
      // Exact ties across multiple chunks + NaN + -Inf
      for (int c = 0; c < E; c += 37) logits[c] = f32_to_bf16_rhne(5.5f);
      logits[3] = 0x7FC0u; // NaN
      logits[9] = 0xFF80u; // -Inf
    }

    auto got = run_router_fast_cpu(logits, bias, E, N, K, sc_mode, renorm, has_bias, rscale, n_grp, tk_grp);
    auto ref = ref_router_fp64(logits, bias, E, N, K, sc_mode, renorm, has_bias, rscale, n_grp, tk_grp);

    int id_diffs = 0, hist_diffs = 0;
    float max_w_err = 0.0f;
    for (size_t i = 0; i < ref.topk_ids.size(); ++i) {
      if (got.topk_ids[i] != ref.topk_ids[i]) ++id_diffs;
      max_w_err = std::max(max_w_err, std::fabs(got.topk_w[i] - ref.topk_w[i]));
    }
    for (int e = 0; e < E; ++e) {
      if (got.hist[e] != ref.hist[e]) ++hist_diffs;
    }
    bool ok = (id_diffs == 0 && hist_diffs == 0 && max_w_err < 2e-5f);
    char msg[256];
    std::snprintf(msg, sizeof(msg), "E=%d N=%d K=%d mode=%d ren=%d bias=%d id_diff=%d hist_diff=%d max_w_err=%.2e",
                  E, N, K, sc_mode, renorm, has_bias, id_diffs, hist_diffs, max_w_err);
    check_cond(ok, label, msg);
  };

  verify_router("K3_QWEN4_E256_K8_SOFTMAX_B1",       256,  1,  8, 0, 1, 0, 1.0f, 0, 0, false);
  verify_router("K3_QWEN4_E256_K8_SOFTMAX_B16",      256, 16,  8, 0, 1, 0, 1.0f, 0, 0, false);
  verify_router("K3_GLM53_E288_K8_SIGMOID_BIAS_B1",  288,  1,  8, 1, 1, 1, 2.5f, 0, 0, false);
  verify_router("K3_GLM53_E288_K8_SIGMOID_BIAS_B16", 288, 16,  8, 1, 1, 1, 2.5f, 0, 0, false);
  verify_router("K3_SOFTMAX_BIAS_NORENORM_E256",     256,  4,  8, 0, 0, 1, 1.0f, 0, 0, false);
  verify_router("K3_DSV4_E384_K8_SQRTSOFTPLUS_GRP",  384,  4,  8, 2, 1, 1, 2.5f, 8, 4, false);
  verify_router("K3_GENERAL_K12_64LANE_BITONIC",     256,  4, 12, 1, 1, 1, 1.0f, 0, 0, false);
  verify_router("K3_EXACT_TIES_NAN_NEGINF_E288",     288,  2,  8, 0, 1, 0, 1.0f, 0, 0, true);
}

} // namespace

int main(int argc, char** argv) {
  std::string tpc_dir = "/mnt/data2/Deletable Test/gemini/w24_build/tpc_elfs";
  for (int i = 1; i + 1 < argc; ++i) {
    if (std::strcmp(argv[i], "--tpc-dir") == 0) tpc_dir = argv[i + 1];
  }

  std::printf("=== Wave 24 Lane M2 CPU Golden & ELF Hygiene Verification Suite ===\n");
  std::printf("Staged ELF directory: %s\n\n", tpc_dir.c_str());

  // 1. Staged ELF + ASM Hardware Hygiene Gates (when compiled TPC ELF directory is present)
  {
    std::ifstream probe(tpc_dir + "/banz_qwen4_mega_post_f8_bf16.o", std::ios::binary);
    if (probe.good()) {
      verify_staged_elf(tpc_dir, "banz_qwen4_mega_post_f8_bf16",   7);
      verify_staged_elf(tpc_dir, "banz_topk64_fast_bf16",          7);
      verify_staged_elf(tpc_dir, "banz_moe_router_topk_fast_bf16", 8);
    } else {
      std::printf("[SKIP] Staged TPC ELF dir not present on CPU-only host: %s\n", tpc_dir.c_str());
    }
  }

  // 2. Kernel 1 Golden Tests
  test_kernel1_qwen4_mega_post();

  // 3. Kernel 2 Golden Tests
  test_kernel2_topk64_fast();

  // 4. Kernel 3 Golden Tests
  test_kernel3_moe_router_fast();

  std::printf("\n=== SUMMARY: %d PASSED, %d FAILED ===\n", g_pass, g_fail);
  return (g_fail == 0) ? 0 : 1;
}
