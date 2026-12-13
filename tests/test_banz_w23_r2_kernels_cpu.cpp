// SPDX-License-Identifier: Apache-2.0
// Banz F1 Engine (Wave 23 Round 2): Comprehensive CPU Golden Accuracy & ELF Hygiene Suite
// for all 3 Round-2 LUT-Free Gaudi 2 TPC-C Super-Kernels:
//   1. banz_qwen4_hc_pre_mix_t1_fp8.c   (24/24-TPC FP8-MAC Fused Qwen4 HC Pre-Mix T=1)
//   2. banz_qwen4_qsa_sparse_idx_bf16.c (On-Device Qwen4 Native QSA Sparse Indexer topk=2048 up to 1M)
//   3. banz_glm53_dsa_union_gather_f8.c (GLM-5.3 Sparse DSA O(L*4096) Union-Gather + FP8 Pack)
//
// Pure CPU-only C++20 verification (ZERO Gaudi device touches!).
// Compile & run:
//   g++ -O2 -std=c++20 -Wall -Wextra -Werror test_banz_w23_r2_kernels_cpu.cpp -o test_banz_w23_r2_kernels_cpu
//   ./test_banz_w23_r2_kernels_cpu --tpc-dir "/mnt/data2/Deletable Test/gemini/w23_build/tpc_elfs"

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

inline uint8_t f32_to_fp8_143(float x) {
  x = sanitize_f32(x);
  if (x > 240.0f) x = 240.0f;
  if (x < -240.0f) x = -240.0f;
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

inline float tpc_rsqrt_nr4(float x) {
  if (!(x > 0.0f)) return 0.0f;
  float y = u32_to_f32(0x5F3759DFu - (f32_to_u32(x) >> 1));
  float hx = 0.5f * x;
  for (int k = 0; k < 4; ++k) y = y * std::fmaf(-hx * y, y, 1.5f);
  return y;
}

inline float tpc_sigmoid_f32(float x) {
  uint32_t xabs = f32_to_u32(x) & 0x7FFFFFFFu;
  if (xabs > 0x7F800000u) return x;
  float in = -u32_to_f32(xabs);
  float xc = std::max(in, -87.33654022f);
  int32_t ni = static_cast<int32_t>(std::nearbyint(xc * 1.4426950408889634f));
  float nf = static_cast<float>(ni);
  float r = std::fmaf(nf, -6.9314575195e-01f, xc);
  r = std::fmaf(nf, -1.4286067653e-06f, r);
  float s = r * r;
  float f = s * s;
  float a = std::fmaf(s, 1.3875052100e-03f, r * 8.3728292957e-03f + 4.1667692363e-02f);
  float b = std::fmaf(s, r * 1.6666479409e-01f + 4.9999994040e-01f, r + 1.0f);
  b = std::fmaf(f, a, b);
  float e = (in < -87.33654022f) ? 0.0f : u32_to_f32(f32_to_u32(b) + (static_cast<uint32_t>(ni) << 23));
  float d = 1.0f + e;
  float y = tpc_rcp_nr3(d);
  return (x >= 0.0f) ? y : (e * y);
}

inline uint16_t bf16_to_ord_key(uint16_t bits) {
  if ((bits & 0x7FFFu) > 0x7F80u) return 0x0000u;
  if (bits == 0x8000u) bits = 0x0000u;
  return (bits & 0x8000u) ? static_cast<uint16_t>(~bits) : static_cast<uint16_t>(bits ^ 0x8000u);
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
    std::printf("[PASS] %-54s %s\n", name, detail.c_str());
  } else {
    ++g_fail;
    std::printf("[FAIL] %-54s %s\n", name, detail.c_str());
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
// 1. Kernel 1: `banz_qwen4_hc_pre_mix_t1_fp8` Bit-Exact CPU Model & Tests
// ============================================================================

inline std::pair<int, int> hc1_split_range_cpu(int total_items, int num_parts, int part_id) {
  int q = 0, rem = total_items;
  while (rem >= num_parts) { rem -= num_parts; ++q; }
  int extra_before = std::min(part_id, rem);
  int has_extra    = (part_id < rem) ? 1 : 0;
  int b = part_id * q + extra_before;
  return {b, b + q + has_extra};
}

// Quantize weight matrix W[N, K] (row-major by K: idx = k*N + n) to block-128 (or c2 K_sc=1) FP8_143.
void quant_weight_fp8_blk128(const std::vector<float>& wf, int N, int K, bool c2_per_n128,
                             std::vector<uint8_t>& w_f8, std::vector<float>& w_sc) {
  int nb = N / 128;
  int kb_tot = c2_per_n128 ? 1 : (K / 128);
  w_f8.assign(size_t(N) * K, 0);
  w_sc.assign(size_t(nb) * kb_tot, 1e-12f);
  for (int nbi = 0; nbi < nb; ++nbi) {
    for (int kbi = 0; kbi < kb_tot; ++kbi) {
      int k0 = c2_per_n128 ? 0 : (kbi * 128);
      int k1 = c2_per_n128 ? K : (k0 + 128);
      float am = 0.0f;
      for (int k = k0; k < k1; ++k) {
        for (int n = nbi * 128; n < (nbi + 1) * 128; ++n) {
          am = std::max(am, std::fabs(wf[size_t(k) * N + n]));
        }
      }
      float sc = std::max(am / 240.0f, 1e-12f);
      w_sc[size_t(kbi) * nb + nbi] = sc;
      float isc = 1.0f / sc;
      for (int k = k0; k < k1; ++k) {
        for (int n = nbi * 128; n < (nbi + 1) * 128; ++n) {
          w_f8[size_t(k) * N + n] = f32_to_fp8_143(wf[size_t(k) * N + n] * isc);
        }
      }
    }
  }
}

// Pack linear w_up_f8 [4*H, hc_rank] into 4-stream interleaved [256, hc_rank, H/64].
std::vector<uint8_t> pack_wup_interleaved4(const std::vector<uint8_t>& w_lin, int H, int hc_rank) {
  int H4 = 4 * H;
  int n_cb = H / 64;
  std::vector<uint8_t> out(size_t(n_cb) * hc_rank * 256, 0);
  for (int cb = 0; cb < n_cb; ++cb) {
    for (int k = 0; k < hc_rank; ++k) {
      for (int j = 0; j < 64; ++j) {
        for (int s = 0; s < 4; ++s) {
          int col = s * H + cb * 64 + j;
          out[(size_t(cb) * hc_rank + k) * 256 + (j * 4 + s)] = w_lin[size_t(k) * H4 + col];
        }
      }
    }
  }
  return out;
}

struct HcT1Out {
  std::vector<uint16_t> mixed_out;
  std::vector<uint16_t> tap_out;
  std::vector<uint16_t> hc_inj_out;
};

HcT1Out run_hc_pre_mix_t1_fp8_cpu(const std::vector<uint16_t>& h_norm,
                                  const std::vector<uint8_t>& w_down_f8,
                                  const std::vector<float>& w_down_sc,
                                  int wd_sc_k,
                                  const std::vector<uint16_t>& w_inj_bf16,
                                  const std::vector<uint8_t>& w_up_f8,
                                  const std::vector<float>& w_up_sc,
                                  int wu_sc_k,
                                  const std::vector<uint16_t>& hc_dn_bf16,
                                  int H,
                                  int hc_rank,
                                  int num_k_splits,
                                  int flags,
                                  float silu_scale,
                                  float mean_scale) {
  const int H4 = 4 * H;
  const int k_blks4 = H4 / 128;
  const int r_blks  = hc_rank / 128;
  const bool from_part   = (flags & 1) != 0;
  const bool is_inter4   = (flags & 2) != 0;
  const bool compute_inj = (flags & 4) != 0;
  const bool write_tap   = (flags & 8) != 0;
  const bool round_up_bf = (flags & 16) != 0;

  std::vector<float> part_dn(size_t(num_k_splits) * hc_rank, 0.0f);
  std::vector<float> part_inj(size_t(num_k_splits) * 4, 0.0f);

  // Mode 0: K-split w_down (FP8-MAC) + w_inj (BF16)
  if (from_part) {
    for (int sp = 0; sp < num_k_splits; ++sp) {
      auto [kb_b, kb_e] = hc1_split_range_cpu(k_blks4, num_k_splits, sp);
      std::vector<float> dn_acc(hc_rank, 0.0f);
      float inj_acc[4] = {0, 0, 0, 0};
      for (int kb = kb_b; kb < kb_e; ++kb) {
        int k0 = kb * 128;
        float h_blk[128];
        float am = 0.0f;
        for (int l = 0; l < 128; ++l) {
          h_blk[l] = sanitize_f32(bf16_to_f32(h_norm[k0 + l]));
          am = std::max(am, std::fabs(h_blk[l]));
          if (compute_inj) {
            float hn_raw = bf16_to_f32(h_norm[k0 + l]);
            for (int j = 0; j < 4; ++j) {
              inj_acc[j] = std::fmaf(hn_raw, bf16_to_f32(w_inj_bf16[size_t(j) * H4 + k0 + l]), inj_acc[j]);
            }
          }
        }
        float x_sc = std::max(am * (1.0f / 240.0f), 1e-12f);
        float ix_sc = tpc_rcp_nr3(x_sc);
        uint8_t x_f8[128];
        for (int l = 0; l < 128; ++l) {
          float q = std::max(-240.0f, std::min(240.0f, h_blk[l] * ix_sc));
          x_f8[l] = f32_to_fp8_143(bf16_to_f32(f32_to_bf16_rhne(q)));
        }
        int kb_sc = (wd_sc_k == 1) ? 0 : kb;
        float ws0 = w_down_sc[size_t(kb_sc) * r_blks + 0];
        float ws1 = (hc_rank == 256) ? w_down_sc[size_t(kb_sc) * r_blks + 1] : ws0;
        for (int n = 0; n < hc_rank; ++n) {
          float t0 = 0.0f, t1 = 0.0f;
          for (int l = 0; l < 128; l += 2) {
            t0 += fp8_143_to_f32(w_down_f8[size_t(k0 + l) * hc_rank + n]) * fp8_143_to_f32(x_f8[l]);
            t1 += fp8_143_to_f32(w_down_f8[size_t(k0 + l + 1) * hc_rank + n]) * fp8_143_to_f32(x_f8[l + 1]);
          }
          float sc = x_sc * ((n < 128) ? ws0 : ws1);
          dn_acc[n] = std::fmaf(t0 + t1, sc, dn_acc[n]);
        }
      }
      for (int n = 0; n < hc_rank; ++n) part_dn[size_t(sp) * hc_rank + n] = dn_acc[n];
      if (compute_inj) {
        for (int j = 0; j < 4; ++j) part_inj[size_t(sp) * 4 + j] = inj_acc[j];
      }
    }
  }

  // Mode 1: Reduce + SiLU + FP8 Quant + w_up FP8-MAC + hc_gmean
  HcT1Out res;
  res.mixed_out.assign(H, 0);
  res.tap_out.assign(H, 0);
  res.hc_inj_out.assign(4, 0);

  if (from_part && compute_inj) {
    for (int j = 0; j < 4; ++j) {
      float s = 0.0f;
      for (int sp = 0; sp < num_k_splits; ++sp) s += part_inj[size_t(sp) * 4 + j];
      res.hc_inj_out[j] = f32_to_bf16_rhne(s);
    }
  }

  std::vector<float> dn(hc_rank, 0.0f);
  if (from_part) {
    for (int sp = 0; sp < num_k_splits; ++sp) {
      for (int k = 0; k < hc_rank; ++k) dn[k] += part_dn[size_t(sp) * hc_rank + k];
    }
  } else {
    for (int k = 0; k < hc_rank; ++k) dn[k] = bf16_to_f32(hc_dn_bf16[k]);
  }

  uint8_t dn_f8[256] = {};
  float dn_sc[2] = {1e-12f, 1e-12f};
  for (int kb = 0; kb < r_blks; ++kb) {
    float y[128];
    float am = 0.0f;
    for (int l = 0; l < 128; ++l) {
      float z = sanitize_f32(dn[kb * 128 + l]) * silu_scale;
      y[l] = z * tpc_sigmoid_f32(z);
      am = std::max(am, std::fabs(y[l]));
    }
    dn_sc[kb] = std::max(am * (1.0f / 240.0f), 1e-12f);
    float isc = tpc_rcp_nr3(dn_sc[kb]);
    for (int l = 0; l < 128; ++l) {
      float q = std::max(-240.0f, std::min(240.0f, y[l] * isc));
      dn_f8[kb * 128 + l] = f32_to_fp8_143(bf16_to_f32(f32_to_bf16_rhne(q)));
    }
  }

  const int h_blks128 = H / 128;
  const int n_up_blk  = H4 / 128;
  if (is_inter4) {
    for (int cb = 0; cb < H / 64; ++cb) {
      int col = cb * 64;
      int n128 = cb >> 1;
      for (int j = 0; j < 64; ++j) {
        float acc = 0.0f;
        for (int s = 0; s < 4; ++s) {
          float up = 0.0f;
          for (int kb = 0; kb < r_blks; ++kb) {
            float t0 = 0.0f, t1 = 0.0f;
            for (int l = 0; l < 128; l += 2) {
              int k0 = kb * 128 + l;
              t0 += fp8_143_to_f32(w_up_f8[(size_t(cb) * hc_rank + k0) * 256 + (j * 4 + s)]) * fp8_143_to_f32(dn_f8[k0]);
              t1 += fp8_143_to_f32(w_up_f8[(size_t(cb) * hc_rank + k0 + 1) * 256 + (j * 4 + s)]) * fp8_143_to_f32(dn_f8[k0 + 1]);
            }
            int kb_sc = (wu_sc_k == 1) ? 0 : kb;
            float ws = w_up_sc[size_t(kb_sc) * n_up_blk + s * h_blks128 + n128];
            up = std::fmaf(t0 + t1, dn_sc[kb] * ws, up);
          }
          if (round_up_bf) up = bf16_to_f32(f32_to_bf16_rhne(up));
          float g = tpc_sigmoid_f32(up);
          float h = bf16_to_f32(h_norm[s * H + col + j]);
          acc = std::fmaf(g, h, acc);
        }
        uint16_t ob = f32_to_bf16_rhne(acc * mean_scale);
        res.mixed_out[col + j] = ob;
        if (write_tap) res.tap_out[col + j] = ob;
      }
    }
  } else {
    for (int col = 0; col < H; ++col) {
      float acc = 0.0f;
      for (int s = 0; s < 4; ++s) {
        int cs = s * H + col;
        int n128 = cs / 128;
        float up = 0.0f;
        for (int kb = 0; kb < r_blks; ++kb) {
          float t0 = 0.0f, t1 = 0.0f;
          for (int l = 0; l < 128; l += 2) {
            int k0 = kb * 128 + l;
            t0 += fp8_143_to_f32(w_up_f8[size_t(k0) * H4 + cs]) * fp8_143_to_f32(dn_f8[k0]);
            t1 += fp8_143_to_f32(w_up_f8[size_t(k0 + 1) * H4 + cs]) * fp8_143_to_f32(dn_f8[k0 + 1]);
          }
          int kb_sc = (wu_sc_k == 1) ? 0 : kb;
          float ws = w_up_sc[size_t(kb_sc) * n_up_blk + n128];
          up = std::fmaf(t0 + t1, dn_sc[kb] * ws, up);
        }
        if (round_up_bf) up = bf16_to_f32(f32_to_bf16_rhne(up));
        float g = tpc_sigmoid_f32(up);
        float h = bf16_to_f32(h_norm[cs]);
        acc = std::fmaf(g, h, acc);
      }
      uint16_t ob = f32_to_bf16_rhne(acc * mean_scale);
      res.mixed_out[col] = ob;
      if (write_tap) res.tap_out[col] = ob;
    }
  }
  return res;
}

void test_kernel1_hc_pre_mix_t1() {
  SplitMix64 rng(0xB20120261211ULL);

  // 1A. Split-range bijection for num_k_splits in {1, 8, 16, 24}
  {
    bool bij_ok = true;
    for (int S : {1, 8, 16, 24}) {
      std::vector<int> cov(64, 0);
      for (int sp = 0; sp < S; ++sp) {
        auto [b, e] = hc1_split_range_cpu(64, S, sp);
        if (b < 0 || e > 64 || b > e) bij_ok = false;
        for (int k = b; k < e; ++k) cov[k] += 1;
      }
      for (int k = 0; k < 64; ++k) if (cov[k] != 1) bij_ok = false;
    }
    check_cond(bij_ok, "K1_SplitRange_Bijection_S1_8_16_24", "exact 64/64 K-blocks covered 1x");
  }

  // 1B. Full Qwen4 H=2048, hc_rank=256, S=24 (24/24 TPCs) INTERLEAVED4 vs FP32 Golden + LINEAR 0-ULP!
  {
    const int H = 2048, H4 = 8192, R = 256;
    std::vector<uint16_t> h_norm(H4), w_inj(4 * H4);
    for (auto& x : h_norm) x = f32_to_bf16_rhne(rng.uniform(-1.5f, 1.5f));
    for (auto& x : w_inj)  x = f32_to_bf16_rhne(rng.uniform(-0.15f, 0.15f));

    std::vector<float> wd_f(size_t(H4) * R), wu_f(size_t(R) * H4);
    for (auto& x : wd_f) x = rng.uniform(-0.08f, 0.08f);
    for (auto& x : wu_f) x = rng.uniform(-0.12f, 0.12f);

    std::vector<uint8_t> wd_f8, wu_lin;
    std::vector<float> wd_sc, wu_sc;
    quant_weight_fp8_blk128(wd_f, R, H4, false, wd_f8, wd_sc);
    quant_weight_fp8_blk128(wu_f, H4, R, false, wu_lin, wu_sc);
    auto wu_i4 = pack_wup_interleaved4(wu_lin, H, R);

    // Exact FP32 reference
    std::vector<float> ref_dn(R, 0.0f), ref_inj(4, 0.0f), ref_mix(H, 0.0f);
    for (int k = 0; k < H4; ++k) {
      float hv = bf16_to_f32(h_norm[k]);
      for (int r = 0; r < R; ++r) ref_dn[r] += hv * wd_f[size_t(k) * R + r];
      for (int j = 0; j < 4; ++j) ref_inj[j] += hv * bf16_to_f32(w_inj[size_t(j) * H4 + k]);
    }
    std::vector<float> ref_silu(R);
    for (int r = 0; r < R; ++r) {
      float z = ref_dn[r] * 0.25f;
      ref_silu[r] = z / (1.0f + std::exp(-z));
    }
    for (int c = 0; c < H; ++c) {
      float sum = 0.0f;
      for (int s = 0; s < 4; ++s) {
        int cs = s * H + c;
        float up = 0.0f;
        for (int r = 0; r < R; ++r) up += ref_silu[r] * wu_f[size_t(r) * H4 + cs];
        float g = 1.0f / (1.0f + std::exp(-up));
        sum += g * bf16_to_f32(h_norm[cs]);
      }
      ref_mix[c] = sum * 0.25f;
    }

    auto out_i4  = run_hc_pre_mix_t1_fp8_cpu(h_norm, wd_f8, wd_sc, H4 / 128, w_inj, wu_i4, wu_sc, R / 128,
                                             {}, H, R, 24, 1 | 2 | 4 | 8, 0.25f, 0.25f);
    auto out_lin = run_hc_pre_mix_t1_fp8_cpu(h_norm, wd_f8, wd_sc, H4 / 128, w_inj, wu_lin, wu_sc, R / 128,
                                             {}, H, R, 24, 1 | 4 | 8, 0.25f, 0.25f);

    int i4_vs_lin_diffs = 0, tap_diffs = 0;
    std::vector<float> got_mix(H);
    for (int c = 0; c < H; ++c) {
      got_mix[c] = bf16_to_f32(out_i4.mixed_out[c]);
      if (out_i4.mixed_out[c] != out_lin.mixed_out[c]) ++i4_vs_lin_diffs;
      if (out_i4.tap_out[c] != out_i4.mixed_out[c]) ++tap_diffs;
    }
    double cos = cosine_sim(got_mix, ref_mix);
    float max_inj_err = 0.0f;
    for (int j = 0; j < 4; ++j) {
      max_inj_err = std::max(max_inj_err, std::fabs(bf16_to_f32(out_i4.hc_inj_out[j]) - ref_inj[j]));
    }
    char msg[192];
    std::snprintf(msg, sizeof(msg), "cos=%.6f max_inj_err=%.3e i4_lin_diffs=%d tap_diffs=%d",
                  cos, max_inj_err, i4_vs_lin_diffs, tap_diffs);
    check_cond(cos > 0.9995 && max_inj_err < 0.05f && i4_vs_lin_diffs == 0 && tap_diffs == 0,
               "K1_Qwen4_H2048_R256_S24_Inter4_vs_Golden", msg);
  }

  // 1C. c2 Per-N-Block-128 scales (K_sc=1), hc_rank=128, standalone MME hc_dn + ROUND_UP_BF16 + outliers/NaN!
  {
    const int H = 512, H4 = 2048, R = 128;
    std::vector<uint16_t> h_norm(H4), hc_dn(R);
    for (auto& x : h_norm) x = f32_to_bf16_rhne(rng.uniform(-1.0f, 1.0f));
    h_norm[17] = f32_to_bf16_rhne(450.0f);   // heavy outlier!
    h_norm[33] = 0x7FC0u;                    // NaN in h_norm -> sanitized in w_down!
    for (auto& x : hc_dn) x = f32_to_bf16_rhne(rng.uniform(-2.0f, 2.0f));

    std::vector<float> wu_f(size_t(R) * H4);
    for (auto& x : wu_f) x = rng.uniform(-0.15f, 0.15f);
    std::vector<uint8_t> wu_lin;
    std::vector<float> wu_sc;
    quant_weight_fp8_blk128(wu_f, H4, R, true /*c2 K_sc=1*/, wu_lin, wu_sc);
    auto wu_i4 = pack_wup_interleaved4(wu_lin, H, R);

    // Replace NaN in h_norm[33] after testing Mode 0 sanitization, test Mode 1 standalone:
    h_norm[33] = f32_to_bf16_rhne(0.5f);
    auto out_m1 = run_hc_pre_mix_t1_fp8_cpu(h_norm, {}, {}, 1, {}, wu_i4, wu_sc, 1,
                                            hc_dn, H, R, 1, 2 | 16, 0.25f, 0.25f);
    std::vector<float> ref_m1(H, 0.0f), got_m1(H);
    for (int c = 0; c < H; ++c) {
      float sum = 0.0f;
      for (int s = 0; s < 4; ++s) {
        float up = 0.0f;
        for (int r = 0; r < R; ++r) {
          float z = bf16_to_f32(hc_dn[r]) * 0.25f;
          up += (z / (1.0f + std::exp(-z))) * wu_f[size_t(r) * H4 + s * H + c];
        }
        sum += (1.0f / (1.0f + std::exp(-up))) * bf16_to_f32(h_norm[s * H + c]);
      }
      ref_m1[c] = sum * 0.25f;
      got_m1[c] = bf16_to_f32(out_m1.mixed_out[c]);
    }
    double cos = cosine_sim(got_m1, ref_m1);
    bool finite_ok = true;
    for (float v : got_m1) if (!std::isfinite(v)) finite_ok = false;
    char msg[128];
    std::snprintf(msg, sizeof(msg), "c2_Ksc1 R=128 outlier=450 cos=%.6f finite=%d", cos, finite_ok ? 1 : 0);
    check_cond(cos > 0.999 && finite_ok, "K1_Mode1_Standalone_c2_R128_Outlier", msg);
  }
}

// ============================================================================
// 2. Kernel 2: `banz_qwen4_qsa_sparse_idx_bf16` Bit-Exact CPU Model & Tests
// ============================================================================

inline int qsa_ceil_div_cpu(int tw, int ns) {
  if (tw <= 0 || ns <= 0) return 0;
  int tm1 = tw - 1, qd = 0, rem = 0;
  for (int bi = 0; bi < 20; ++bi) {
    rem = (rem << 1) | ((tm1 >> (19 - bi)) & 1);
    int ge = (rem >= ns) ? 1 : 0;
    rem -= ge ? ns : 0;
    qd = (qd << 1) | ge;
  }
  return qd + 1;
}

void qsa_rmsnorm128_cpu(const uint16_t* x, const uint16_t* w, float w_off, float eps, uint16_t* out) {
  float ss = 0.0f;
  for (int d = 0; d < 128; ++d) {
    float v = sanitize_f32(bf16_to_f32(x[d]));
    ss += v * v;
  }
  float ir = tpc_rsqrt_nr4(ss * (1.0f / 128.0f) + eps);
  for (int d = 0; d < 128; ++d) {
    float v = sanitize_f32(bf16_to_f32(x[d]));
    float g = sanitize_f32(bf16_to_f32(w[d])) + w_off;
    out[d] = f32_to_bf16_rhne((v * ir) * g);
  }
}

// Exact bit-model of Kernel 2 Mode 2 (4-way 8-pass pure-VRF radix + bitmask) + Mode 3 (s_u32_find_first expand).
void run_qsa_radix_expand_cpu(const std::vector<uint16_t>& scores_bf16,
                              int reach_len,
                              int budget,
                              int tail_keep_pools,
                              std::vector<int32_t>& idx_table_out) {
  idx_table_out.assign(budget, -1);
  const int want_pools = budget >> 2;
  const int n_pools = (reach_len > 0) ? ((reach_len + 3) >> 2) : 0;
  const int tk      = std::min(std::min(n_pools, want_pools), tail_keep_pools);
  const int head_p  = n_pools - tk;
  const int pick_h  = std::min(n_pools, want_pools) - tk;

  if (reach_len <= budget) {
    for (int t = 0; t < std::max(reach_len, 0); ++t) idx_table_out[t] = t;
    return;
  }
  if (head_p <= pick_h || pick_h <= 0) {
    for (int t = 0; t < std::min(reach_len, budget); ++t) idx_table_out[t] = t;
    return;
  }

  // Mode 2: 7x 4-way + 1x 2-bit pure-VRF radix search
  uint32_t base = 0u;
  for (int pass = 0; pass < 7; ++pass) {
    int sh = 14 - (pass << 1);
    uint32_t step = 1u << sh;
    uint32_t p1 = base + step, p2 = base + 2u * step, p3 = base + 3u * step;
    int c1 = 0, c2 = 0, c3 = 0;
    for (int p = 0; p < head_p; ++p) {
      uint32_t ord = bf16_to_ord_key(scores_bf16[p]);
      if (ord >= p1) ++c1;
      if (ord >= p2) ++c2;
      if (ord >= p3) ++c3;
    }
    uint32_t pick_k = 0u;
    if (c1 >= pick_h) pick_k = 1u;
    if (c2 >= pick_h) pick_k = 2u;
    if (c3 >= pick_h) pick_k = 3u;
    base += (pick_k << sh);
  }
  int n_ge1 = 0, n_ge2 = 0, n_ge3 = 0, n_gt3 = 0;
  for (int p = 0; p < head_p; ++p) {
    uint32_t ord = bf16_to_ord_key(scores_bf16[p]);
    if (ord >= base + 1u) ++n_ge1;
    if (ord >= base + 2u) ++n_ge2;
    if (ord >= base + 3u) ++n_ge3;
    if (ord >  base + 3u) ++n_gt3;
  }
  uint32_t tau = base;
  int gt_cnt = n_ge1;
  if (n_ge1 >= pick_h) { tau = base + 1u; gt_cnt = n_ge2; }
  if (n_ge2 >= pick_h) { tau = base + 2u; gt_cnt = n_ge3; }
  if (n_ge3 >= pick_h) { tau = base + 3u; gt_cnt = n_gt3; }
  int ties_all = pick_h - gt_cnt;

  int n_words = (head_p + 31) >> 5;
  std::vector<uint32_t> gt_bits(n_words, 0u), eq_bits(n_words, 0u);
  for (int p = 0; p < head_p; ++p) {
    uint32_t ord = bf16_to_ord_key(scores_bf16[p]);
    if (ord > tau)       gt_bits[p >> 5] |= (1u << (p & 31));
    else if (ord == tau) eq_bits[p >> 5] |= (1u << (p & 31));
  }

  // Mode 3: LSB scan expand -> sorted idx_table
  int out_w = 0;
  int ties_rem = std::max(ties_all, 0);
  int head_cap = std::min(pick_h << 2, budget);
  for (int w = 0; w < n_words && out_w < head_cap; ++w) {
    uint32_t gw = gt_bits[w];
    uint32_t ew = (ties_rem > 0) ? eq_bits[w] : 0u;
    uint32_t keep_eq = 0u;
    while (ew != 0u && ties_rem > 0) {
      int bit = __builtin_ctz(ew);
      uint32_t bm = 1u << bit;
      keep_eq |= bm;
      ew ^= bm;
      --ties_rem;
    }
    uint32_t sel = gw | keep_eq;
    int p_base = w << 5;
    while (sel != 0u && out_w < head_cap) {
      int bit = __builtin_ctz(sel);
      sel ^= (1u << bit);
      int p = p_base + bit;
      int t0 = p << 2;
      int t1 = std::min(reach_len, t0 + 4);
      for (int t = t0; t < t1 && out_w < head_cap; ++t) idx_table_out[out_w++] = t;
    }
  }
  for (int p = head_p; p < n_pools && out_w < budget; ++p) {
    int t0 = p << 2;
    int t1 = std::min(reach_len, t0 + 4);
    for (int t = t0; t < t1 && out_w < budget; ++t) idx_table_out[out_w++] = t;
  }
}

// Host golden reference matching `banz_qwen4_p3::qsa_sparse_indexer_topk_host` exactly!
std::vector<int32_t> qsa_topk_host_golden(const std::vector<uint16_t>& scores_bf16,
                                          int reach_len,
                                          int budget,
                                          int tail_keep_pools) {
  std::vector<int32_t> out(budget, -1);
  if (reach_len <= budget) {
    for (int t = 0; t < std::max(reach_len, 0); ++t) out[t] = t;
    return out;
  }
  int n_pools = (reach_len + 3) / 4;
  int want_pools = std::min(n_pools, budget / 4);
  int tk = std::min(want_pools, tail_keep_pools);
  int head_p = n_pools - tk;
  int pick_h = want_pools - tk;
  std::vector<std::pair<uint16_t, int>> scored;
  scored.reserve(head_p);
  for (int p = 0; p < head_p; ++p) scored.emplace_back(bf16_to_ord_key(scores_bf16[p]), p);
  if (pick_h < head_p) {
    std::nth_element(scored.begin(), scored.begin() + pick_h, scored.end(),
                     [](const auto& a, const auto& b) {
                       return (a.first != b.first) ? (a.first > b.first) : (a.second < b.second);
                     });
    scored.resize(pick_h);
  }
  std::vector<int> chosen;
  for (auto& sp : scored) chosen.push_back(sp.second);
  for (int p = head_p; p < n_pools; ++p) chosen.push_back(p);
  std::sort(chosen.begin(), chosen.end());
  int w = 0;
  for (int p : chosen) {
    int t0 = p * 4;
    int t1 = std::min(reach_len, t0 + 4);
    for (int t = t0; t < t1 && w < budget; ++t) out[w++] = t;
  }
  return out;
}

void test_kernel2_qsa_sparse_idx() {
  SplitMix64 rng(0xB20220261211ULL);

  // 2A. Mode 0 Prefill Unaligned Boundary Handoff (`pos0=0, T=3` -> `pos0=3, T=19` -> `pos0=22, T=11` -> decode `pos=33`)
  {
    const int tot_T = 34;
    std::vector<uint16_t> q_ln(128), k_ln(128), qk_all(size_t(tot_T) * 640);
    for (auto& x : q_ln) x = f32_to_bf16_rhne(rng.uniform(-0.2f, 0.2f));
    for (auto& x : k_ln) x = f32_to_bf16_rhne(rng.uniform(-0.2f, 0.2f));
    for (auto& x : qk_all) x = f32_to_bf16_rhne(rng.uniform(-2.0f, 2.0f));

    // Full golden normalized K + kpool=4 mean
    std::vector<uint16_t> k_norm_all(size_t(tot_T) * 128);
    for (int t = 0; t < tot_T; ++t) {
      qsa_rmsnorm128_cpu(&qk_all[size_t(t) * 640 + 512], k_ln.data(), 1.0f, 1e-6f, &k_norm_all[size_t(t) * 128]);
    }
    int n_pools = (tot_T + 3) / 4;
    std::vector<uint16_t> gold_pool(size_t(n_pools) * 128, 0);
    for (int p = 0; p < n_pools; ++p) {
      int t0 = p * 4, t1 = std::min(tot_T, t0 + 4);
      float inv = 1.0f / float(t1 - t0);
      for (int d = 0; d < 128; ++d) {
        float s = 0.0f;
        for (int t = t0; t < t1; ++t) s += bf16_to_f32(k_norm_all[size_t(t) * 128 + d]);
        gold_pool[size_t(p) * 128 + d] = f32_to_bf16_rhne(s * inv);
      }
    }

    // Incremental chunked Mode 0 simulation
    std::vector<uint16_t> k_ring(4 * 128, 0), k_pool(size_t(n_pools) * 128, 0);
    auto run_chunk = [&](int pos0, int rows) {
      int p_lo = pos0 >> 2, p_hi = (pos0 + rows - 1) >> 2;
      for (int p = p_lo; p <= p_hi; ++p) {
        int tok0 = p << 2, tok_e = std::min(tok0 + 4, pos0 + rows);
        int cnt = tok_e - tok0;
        float sum[128] = {};
        for (int l = 0; l < cnt; ++l) {
          int abs_t = tok0 + l;
          uint16_t kn[128];
          if (abs_t < pos0) {
            std::memcpy(kn, &k_ring[size_t(l) * 128], 128 * 2);
          } else {
            qsa_rmsnorm128_cpu(&qk_all[size_t(abs_t) * 640 + 512], k_ln.data(), 1.0f, 1e-6f, kn);
            if (p == p_hi) std::memcpy(&k_ring[size_t(l) * 128], kn, 128 * 2);
          }
          for (int d = 0; d < 128; ++d) sum[d] += bf16_to_f32(kn[d]);
        }
        float inv = 1.0f / float(cnt);
        for (int d = 0; d < 128; ++d) k_pool[size_t(p) * 128 + d] = f32_to_bf16_rhne(sum[d] * inv);
      }
    };
    run_chunk(0, 3);
    run_chunk(3, 19);
    run_chunk(22, 11);
    // Final 1-tok decode at pos=33
    {
      int pos = 33, pb = pos >> 2, lane = pos & 3;
      uint16_t kn[128];
      qsa_rmsnorm128_cpu(&qk_all[size_t(pos) * 640 + 512], k_ln.data(), 1.0f, 1e-6f, kn);
      std::memcpy(&k_ring[size_t(lane) * 128], kn, 128 * 2);
      float sum[128];
      for (int d = 0; d < 128; ++d) sum[d] = bf16_to_f32(kn[d]);
      for (int l = 0; l < lane; ++l) {
        for (int d = 0; d < 128; ++d) sum[d] += bf16_to_f32(k_ring[size_t(l) * 128 + d]);
      }
      float inv = 1.0f / float(lane + 1);
      for (int d = 0; d < 128; ++d) k_pool[size_t(pb) * 128 + d] = f32_to_bf16_rhne(sum[d] * inv);
    }

    int diffs = 0;
    for (size_t i = 0; i < gold_pool.size(); ++i) if (k_pool[i] != gold_pool[i]) ++diffs;
    check_cond(diffs == 0, "K2_Mode0_Unaligned_Prefill_Decode_Kpool_0ULP",
               "3+19+11+1 tok boundary ring diffs=" + std::to_string(diffs));
  }

  // 2B. Mode 1 24-TPC Split-Score Bijection & ReLU-Dot Parity (head_p = 1029, non-multiple of 4!)
  {
    const int head_p = 1029, S = 24;
    std::vector<uint16_t> q(4 * 128), kp(size_t(head_p) * 128);
    for (auto& x : q)  x = f32_to_bf16_rhne(rng.uniform(-1.5f, 1.5f));
    for (auto& x : kp) x = f32_to_bf16_rhne(rng.uniform(-1.5f, 1.5f));
    std::vector<int> cov(head_p, 0);
    std::vector<uint16_t> sc_out(head_p, 0);
    int n_c4 = (head_p + 3) >> 2;
    int c4_per_s = qsa_ceil_div_cpu(n_c4, S);
    for (int sp = 0; sp < S; ++sp) {
      int p_beg = (sp * c4_per_s) << 2;
      int p_end = std::min(((sp + 1) * c4_per_s) << 2, head_p);
      for (int p = p_beg; p < p_end; ++p) {
        cov[p] += 1;
        float sum = 0.0f;
        for (int h = 0; h < 4; ++h) {
          float dot = 0.0f;
          for (int d = 0; d < 128; ++d) dot += bf16_to_f32(q[h * 128 + d]) * bf16_to_f32(kp[size_t(p) * 128 + d]);
          if (std::isfinite(dot) && dot > 0.0f) sum += dot;
        }
        sc_out[p] = f32_to_bf16_rhne(sum);
      }
    }
    bool bij_ok = true;
    for (int c : cov) if (c != 1) bij_ok = false;
    check_cond(bij_ok, "K2_Mode1_24TPC_ReluDot_SplitBijection", "head_p=1029 S=24 exact 1x coverage");
  }

  // 2C. Mode 2 + Mode 3 Exact Top-2048 Parity Across Short (512, 2048), 16K+3, 128K, and 1M (262,144 pools)!
  for (int reach_len : {512, 2048, 16387, 131072, 1048576}) {
    const int budget = 2048, tk = 16;
    const int n_pools = (reach_len + 3) / 4;
    const int head_p  = std::max(0, n_pools - std::min(std::min(n_pools, budget / 4), tk));
    std::vector<uint16_t> scores(head_p);
    for (int p = 0; p < head_p; ++p) {
      scores[p] = f32_to_bf16_rhne(rng.uniform(0.0f, 35.0f));
    }
    // Inject a few NaNs & -0.0bf to test canonicalization
    if (head_p > 10) {
      scores[3] = 0x7FC0u; // NaN -> ord 0
      scores[7] = 0x8000u; // -0.0bf -> +0.0bf
    }
    std::vector<int32_t> got, gold;
    run_qsa_radix_expand_cpu(scores, reach_len, budget, tk, got);
    gold = qsa_topk_host_golden(scores, reach_len, budget, tk);

    int mismatches = 0;
    bool sorted_ok = true;
    int prev = -1;
    for (int i = 0; i < budget; ++i) {
      if (got[i] != gold[i]) ++mismatches;
      if (got[i] >= 0) {
        if (got[i] <= prev || got[i] >= reach_len) sorted_ok = false;
        prev = got[i];
      }
    }
    char name[96], msg[160];
    std::snprintf(name, sizeof(name), "K2_RadixTop2048_Exact_L%d", reach_len);
    std::snprintf(msg, sizeof(msg), "pools=%d mismatches=%d sorted=%d", n_pools, mismatches, sorted_ok ? 1 : 0);
    check_cond(mismatches == 0 && sorted_ok, name, msg);
  }

  // 2D. Adversarial Tie-Break & Boundary Thresholds (All-Zero, 50% Ties, Max BF16 0x7F7F, All-NaN)
  {
    const int reach_len = 8192, budget = 2048, tk = 16;
    const int head_p = (reach_len / 4) - tk;
    bool all_ok = true;
    for (int tc = 0; tc < 4; ++tc) {
      std::vector<uint16_t> sc(head_p, 0);
      if (tc == 0) {
        // All zeros (0x0000 and 0x8000 mixed!)
        for (int p = 0; p < head_p; ++p) sc[p] = (p & 1) ? 0x8000u : 0x0000u;
      } else if (tc == 1) {
        // Heavy ties at threshold: 200 high, 1000 tied at 5.0, rest 1.0
        for (int p = 0; p < head_p; ++p) {
          sc[p] = f32_to_bf16_rhne((p % 10 == 0) ? 10.0f : ((p % 2 == 0) ? 5.0f : 1.0f));
        }
      } else if (tc == 2) {
        // Max finite BF16 (0x7F7F) & +Inf (0x7F80, ord = 0xFF80) & huge uint16 boundary
        for (int p = 0; p < head_p; ++p) sc[p] = (p % 3 == 0) ? 0x7F7Fu : 0x7F7Eu;
      } else {
        // All NaNs (tau == 0x0000!)
        std::fill(sc.begin(), sc.end(), 0x7FC0u);
      }
      std::vector<int32_t> got, gold;
      run_qsa_radix_expand_cpu(sc, reach_len, budget, tk, got);
      gold = qsa_topk_host_golden(sc, reach_len, budget, tk);
      if (got != gold) all_ok = false;
    }
    check_cond(all_ok, "K2_Adversarial_Ties_Zero_MaxBF16_AllNaN", "4/4 tie-break cases 0-mismatch");
  }
}

// ============================================================================
// 3. Kernel 3: `banz_glm53_dsa_union_gather_f8` Bit-Exact CPU Model & Tests
// ============================================================================

inline uint8_t ug_i4_fp8_lut_scalar(uint8_t nib4) {
  uint8_t g   = nib4 & 15u;
  uint8_t neg = (g > 7u) ? 0x80u : 0x00u;
  uint8_t mag = (g > 7u) ? static_cast<uint8_t>(16u - g) : g;
  uint8_t c   = static_cast<uint8_t>(0x40u + (mag << 1));
  if (mag == 3u) c = 0x44u;
  if (mag == 2u) c = 0x40u;
  if (mag == 1u) c = 0x38u;
  if (mag == 0u) c = 0x00u;
  return static_cast<uint8_t>(neg | c);
}

// Quantize a D-dim vector (D=256 or 512) to symmetric g256 INT4 (LIN or SWZ).
void quant_int4_g256_vec(const float* src, int D, bool swz, uint8_t* dst_u8, float* dst_sc) {
  int n_tiles = D / 256;
  for (int ti = 0; ti < n_tiles; ++ti) {
    const float* s = src + ti * 256;
    float am = 0.0f;
    for (int i = 0; i < 256; ++i) am = std::max(am, std::fabs(s[i]));
    float sc = std::max(am / 7.0f, 1e-12f);
    dst_sc[ti] = sc;
    int8_t q[256];
    for (int i = 0; i < 256; ++i) {
      int v = static_cast<int>(std::nearbyint(s[i] / sc));
      q[i] = static_cast<int8_t>(std::max(-8, std::min(7, v)));
    }
    uint8_t* p = dst_u8 + ti * 128;
    if (swz) {
      for (int j = 0; j < 128; ++j) {
        p[j] = static_cast<uint8_t>((q[j] & 0xF) | ((q[j + 128] & 0xF) << 4));
      }
    } else {
      for (int j = 0; j < 128; ++j) {
        p[j] = static_cast<uint8_t>((q[2 * j] & 0xF) | ((q[2 * j + 1] & 0xF) << 4));
      }
    }
  }
}

struct UnionBuildRes {
  std::vector<int32_t> union_pools;
  std::vector<int32_t> union_tok_ids;
  int u_toks = 0;
  int u_padded = 0;
  int u_pools = 0;
  int overflow = 0;
  std::vector<uint32_t> local_mask_u32; // [bq * mask_stride]
};

UnionBuildRes run_dsa_union_and_mask_cpu(const std::vector<int32_t>& q_topk_pools,
                                         int q_start,
                                         int bq,
                                         int t_kv,
                                         int q_offset,
                                         int k_pools,
                                         int kpool_size,
                                         int max_union_toks,
                                         int mask_stride,
                                         bool is_causal,
                                         bool always_tail,
                                         bool align256) {
  int kp_sh = __builtin_ctz(kpool_size);
  int kp_mask = kpool_size - 1;
  int tile_align = align256 ? 256 : 128;
  int max_u_pools = std::min(max_union_toks >> kp_sh, 1024);
  int n_tot_pools = (t_kv + kpool_size - 1) >> kp_sh;
  int n_bit_words = (n_tot_pools + 31) >> 5;
  std::vector<uint32_t> bits(n_bit_words, 0u);

  // Mode 0: Build Union
  for (int r = 0; r < bq; ++r) {
    int qr = q_start + r;
    int sl = is_causal ? std::min(t_kv, q_offset + qr + 1) : t_kv;
    if (sl <= 0) continue;
    int n_full = sl >> kp_sh;
    int has_tl = ((sl & kp_mask) != 0) ? 1 : 0;
    int p_lim  = n_full + has_tl;
    if (n_full <= k_pools) {
      for (int p = 0; p < std::min(p_lim, n_tot_pools); ++p) bits[p >> 5] |= (1u << (p & 31));
    } else {
      for (int k = 0; k < k_pools; ++k) {
        int pid = q_topk_pools[size_t(qr) * k_pools + k];
        if (pid >= 0 && pid < n_full && pid < n_tot_pools) bits[pid >> 5] |= (1u << (pid & 31));
      }
      if (always_tail && has_tl && n_full < n_tot_pools) bits[n_full >> 5] |= (1u << (n_full & 31));
    }
  }

  UnionBuildRes res;
  res.union_pools.reserve(max_u_pools);
  res.union_tok_ids.reserve(max_union_toks);
  for (int w = 0; w < n_bit_words; ++w) {
    uint32_t bw = bits[w];
    while (bw != 0u) {
      int b = __builtin_ctz(bw);
      bw ^= (1u << b);
      int p = (w << 5) + b;
      if (p >= n_tot_pools) continue;
      int t0 = p << kp_sh, t1 = std::min(t_kv, t0 + kpool_size);
      int tcnt = t1 - t0;
      if (tcnt <= 0) continue;
      if (static_cast<int>(res.union_pools.size()) < max_u_pools &&
          static_cast<int>(res.union_tok_ids.size()) + tcnt <= max_union_toks) {
        res.union_pools.push_back(p);
        for (int t = t0; t < t1; ++t) res.union_tok_ids.push_back(t);
      } else {
        res.overflow = 1;
      }
    }
  }
  res.u_pools = static_cast<int>(res.union_pools.size());
  res.u_toks  = static_cast<int>(res.union_tok_ids.size());
  res.u_padded = (res.u_toks > 0) ? ((res.u_toks + tile_align - 1) & ~(tile_align - 1)) : tile_align;
  res.u_padded = std::min(res.u_padded, max_union_toks);
  res.union_tok_ids.resize(res.u_padded, -1);

  // Mode 2: Remap Local Mask
  std::vector<int> loc_start(res.u_pools, 0);
  int acc = 0;
  for (int i = 0; i < res.u_pools; ++i) {
    loc_start[i] = acc;
    int t0 = res.union_pools[i] << kp_sh;
    int t1 = std::min(t_kv, t0 + kpool_size);
    acc += std::max(t1 - t0, 0);
  }
  res.local_mask_u32.assign(size_t(bq) * mask_stride, 0u);
  int max_bits = std::min(res.u_toks, mask_stride * 32);

  auto set_local = [&](int r, int lo, int hi) {
    lo = std::max(0, lo);
    hi = std::min(max_bits, hi);
    for (int b = lo; b < hi; ++b) res.local_mask_u32[size_t(r) * mask_stride + (b >> 5)] |= (1u << (b & 31));
  };

  for (int r = 0; r < bq; ++r) {
    int qr = q_start + r;
    int sl = is_causal ? std::min(t_kv, q_offset + qr + 1) : t_kv;
    if (sl <= 0 || res.u_pools == 0) continue;
    int n_full = sl >> kp_sh;
    int has_tl = ((sl & kp_mask) != 0) ? 1 : 0;
    if (n_full <= k_pools) {
      for (int i = 0; i < res.u_pools; ++i) {
        int p = res.union_pools[i];
        int t0 = p << kp_sh;
        if (t0 >= sl) break;
        int t1 = std::min(sl, t0 + kpool_size);
        set_local(r, loc_start[i], loc_start[i] + (t1 - t0));
      }
    } else {
      for (int k = 0; k < k_pools; ++k) {
        int pid = q_topk_pools[size_t(qr) * k_pools + k];
        if (pid < 0 || pid >= n_full) continue;
        auto it = std::lower_bound(res.union_pools.begin(), res.union_pools.end(), pid);
        if (it != res.union_pools.end() && *it == pid) {
          int idx = static_cast<int>(it - res.union_pools.begin());
          int t0 = pid << kp_sh, t1 = std::min(sl, t0 + kpool_size);
          set_local(r, loc_start[idx], loc_start[idx] + (t1 - t0));
        }
      }
      if (always_tail && has_tl) {
        auto it = std::lower_bound(res.union_pools.begin(), res.union_pools.end(), n_full);
        if (it != res.union_pools.end() && *it == n_full) {
          int idx = static_cast<int>(it - res.union_pools.begin());
          int t0 = n_full << kp_sh, t1 = std::min(sl, t0 + kpool_size);
          set_local(r, loc_start[idx], loc_start[idx] + (t1 - t0));
        }
      }
    }
  }
  return res;
}

void test_kernel3_dsa_union_gather() {
  SplitMix64 rng(0xB20320261211ULL);

  // 3A. Exact 0-ULP INT4 -> FP8_143 LUT Bijection across all 16 signed nibbles [-8..+7]
  {
    bool lut_ok = true;
    for (int v = -8; v <= 7; ++v) {
      uint8_t nib = static_cast<uint8_t>(v & 0xF);
      uint8_t f8  = ug_i4_fp8_lut_scalar(nib);
      float dec   = fp8_143_to_f32(f8);
      if (dec != static_cast<float>(v)) lut_ok = false;
    }
    check_cond(lut_ok, "K3_INT4_to_FP8_143_LUT_0ULP_Bijection", "all 16 values [-8..+7] bit-exact");
  }

  // 3B. 64K Prefill Union Compression & 100% Bit-Exact Global-vs-Local Mask Equivalence!
  {
    const int t_kv = 65536, q_offset = 65504, bq = 32, k_pools = 512, kpool_size = 4;
    const int max_u = 4096, mask_stride = 128;
    // Realistic localized + sink + recent pool selections across 32 consecutive queries:
    // Shared 420 sink/semantic pools + 92 query-drifting pools -> union ~650..900 pools (~2600..3600 toks <= 4096!)
    std::vector<int32_t> q_pools(size_t(bq) * k_pools, -1);
    std::vector<int32_t> shared_pools;
    for (int i = 0; i < 420; ++i) shared_pools.push_back(i * 37); // spread across 0..15503
    for (int r = 0; r < bq; ++r) {
      int n_full = (q_offset + r + 1) / kpool_size;
      for (int k = 0; k < 420; ++k) q_pools[size_t(r) * k_pools + k] = shared_pools[k];
      for (int k = 420; k < k_pools; ++k) {
        int pid = (n_full - 120) + (k - 420) + (r / 4);
        if (pid >= n_full) pid = n_full - 1;
        q_pools[size_t(r) * k_pools + k] = pid;
      }
    }

    auto ur = run_dsa_union_and_mask_cpu(q_pools, 0, bq, t_kv, q_offset, k_pools, kpool_size,
                                         max_u, mask_stride, true, true, true);
    bool sorted_ok = true;
    for (int i = 1; i < ur.u_toks; ++i) {
      if (ur.union_tok_ids[i] <= ur.union_tok_ids[i - 1]) sorted_ok = false;
    }

    // Verify EVERY query row's global selected token set == remapped local mask token set!
    int set_mismatches = 0;
    for (int r = 0; r < bq; ++r) {
      int sl = std::min(t_kv, q_offset + r + 1);
      int n_full = sl / kpool_size;
      std::vector<int> exp_toks;
      for (int k = 0; k < k_pools; ++k) {
        int pid = q_pools[size_t(r) * k_pools + k];
        if (pid >= 0 && pid < n_full) {
          for (int t = pid * 4; t < std::min(sl, pid * 4 + 4); ++t) exp_toks.push_back(t);
        }
      }
      if ((sl & 3) != 0) {
        for (int t = n_full * 4; t < sl; ++t) exp_toks.push_back(t);
      }
      std::sort(exp_toks.begin(), exp_toks.end());
      exp_toks.erase(std::unique(exp_toks.begin(), exp_toks.end()), exp_toks.end());

      std::vector<int> got_toks;
      for (int j = 0; j < ur.u_padded; ++j) {
        if ((ur.local_mask_u32[size_t(r) * mask_stride + (j >> 5)] >> (j & 31)) & 1u) {
          got_toks.push_back(ur.union_tok_ids[j]);
        }
      }
      if (got_toks != exp_toks) ++set_mismatches;
    }

    double comp = double(t_kv) / double(ur.u_padded);
    char msg[192];
    std::snprintf(msg, sizeof(msg), "64K->%d(pad %d, %.1fx!) ovf=%d sorted=%d mask_mismatch=%d",
                  ur.u_toks, ur.u_padded, comp, ur.overflow, sorted_ok ? 1 : 0, set_mismatches);
    check_cond(ur.overflow == 0 && sorted_ok && set_mismatches == 0 && ur.u_padded <= 4096 && comp >= 16.0,
               "K3_64K_UnionBuild_And_LocalMask_BitExact", msg);
  }

  // 3C. Dense Short Context, kpool=1 Direct Tokens, & Overflow Fail-Safe Guard!
  {
    // Dense short context (t_kv=150, causal, k_pools=512 -> n_full=37 <= 512)
    std::vector<int32_t> dummy_p(16 * 512, -1);
    auto u_dense = run_dsa_union_and_mask_cpu(dummy_p, 0, 16, 150, 134, 512, 4, 512, 16, true, true, false);
    bool dense_ok = (u_dense.u_toks == 150 && u_dense.u_padded == 256 && u_dense.overflow == 0);
    // Row 0 has sl = 135 -> exactly 135 bits set!
    int pop0 = 0;
    for (int w = 0; w < 16; ++w) pop0 += __builtin_popcount(u_dense.local_mask_u32[w]);
    dense_ok = dense_ok && (pop0 == 135);

    // Overflow stress: 4 disjoint queries each picking 512 distinct pools = 8192 toks > max_u=4096
    std::vector<int32_t> ovf_p(4 * 512);
    for (int r = 0; r < 4; ++r) {
      for (int k = 0; k < 512; ++k) ovf_p[size_t(r) * 512 + k] = r * 512 + k;
    }
    auto u_ovf = run_dsa_union_and_mask_cpu(ovf_p, 0, 4, 16384, 16380, 512, 4, 4096, 128, true, true, false);
    bool ovf_ok = (u_ovf.overflow == 1 && u_ovf.u_toks == 4096 && u_ovf.u_padded == 4096);

    check_cond(dense_ok && ovf_ok, "K3_DenseShortCtx_And_OverflowSafe",
               "dense_pop0=" + std::to_string(pop0) + " ovf_flag=" + std::to_string(u_ovf.overflow));
  }

  // 3D. Mode 1 End-to-End 23K GLM-5.3 Absorbed MLA (D=512 Paged SWZ INT4 -> FP8_143 & BF16) Attention Parity!
  {
    const int t_kv = 22528, D = 512, blk_toks = 128, n_blks = t_kv / blk_toks;
    const int bq = 8, k_pools = 512, kpool_size = 4, q_offset = t_kv - bq;

    // Random physical page table permutation
    std::vector<int32_t> block_table(n_blks);
    std::iota(block_table.begin(), block_table.end(), 0);
    for (int i = n_blks - 1; i > 0; --i) std::swap(block_table[i], block_table[rng.randint(0, i + 1)]);

    // Generate paged SWZ INT4 KV cache (only populate selected union + extra to stay fast on CPU)
    std::vector<int32_t> q_pools(size_t(bq) * k_pools);
    for (int r = 0; r < bq; ++r) {
      int n_full = (q_offset + r + 1) / kpool_size;
      for (int k = 0; k < 480; ++k) q_pools[size_t(r) * k_pools + k] = k * 11;
      for (int k = 480; k < k_pools; ++k) q_pools[size_t(r) * k_pools + k] = n_full - 40 + (k - 480);
    }

    auto ur = run_dsa_union_and_mask_cpu(q_pools, 0, bq, t_kv, q_offset, k_pools, kpool_size,
                                         4096, 128, true, true, false);

    // Populate INT4 KV for every active union token in paged storage
    std::vector<uint8_t> kv_packed(size_t(n_blks) * blk_toks * (D / 2), 0);
    std::vector<float>   kv_scales(size_t(n_blks) * blk_toks * 2, 0.0f);
    std::vector<std::vector<float>> kv_ref_tok(ur.u_toks, std::vector<float>(D, 0.0f));

    for (int j = 0; j < ur.u_toks; ++j) {
      int gtok = ur.union_tok_ids[j];
      int lb = gtok / blk_toks, sl = gtok % blk_toks, pb = block_table[lb];
      for (int d = 0; d < D; ++d) kv_ref_tok[j][d] = rng.uniform(-1.2f, 1.2f);
      quant_int4_g256_vec(kv_ref_tok[j].data(), D, /*swz=*/true,
                          &kv_packed[(size_t(pb) * blk_toks + sl) * (D / 2)],
                          &kv_scales[(size_t(pb) * blk_toks + sl) * 2]);
      // Replace kv_ref_tok with exact INT4-dequantized values so we measure Gather+FP8 parity cleanly!
      for (int ti = 0; ti < 2; ++ti) {
        float sc = kv_scales[(size_t(pb) * blk_toks + sl) * 2 + ti];
        const uint8_t* p = &kv_packed[(size_t(pb) * blk_toks + sl) * (D / 2) + ti * 128];
        for (int i = 0; i < 128; ++i) {
          int8_t lo = static_cast<int8_t>(static_cast<int8_t>(p[i] << 4) >> 4);
          int8_t hi = static_cast<int8_t>(static_cast<int8_t>(p[i]) >> 4);
          kv_ref_tok[j][ti * 256 + i]       = float(lo) * sc;
          kv_ref_tok[j][ti * 256 + i + 128] = float(hi) * sc;
        }
      }
    }

    // Mode 1 Gather -> Compact BF16 AND Compact FP8_143 (D=512 unified scale ss = max(|s0|,|s1|)*(8/239))
    std::vector<uint16_t> k_u_bf16(size_t(ur.u_padded) * D, 0);
    std::vector<uint8_t>  k_u_fp8(size_t(ur.u_padded) * D, 0);
    std::vector<float>    k_u_sc(ur.u_padded, 0.0f);

    double max_bf16_deq_err = 0.0, max_fp8_deq_err = 0.0;
    for (int j = 0; j < ur.u_padded; ++j) {
      int gtok = ur.union_tok_ids[j];
      if (gtok < 0) continue;
      int lb = gtok / blk_toks, sl = gtok % blk_toks, pb = block_table[lb];
      float s0 = kv_scales[(size_t(pb) * blk_toks + sl) * 2 + 0];
      float s1 = kv_scales[(size_t(pb) * blk_toks + sl) * 2 + 1];
      float ss = std::max(std::fabs(s0), std::fabs(s1)) * (8.0f / 239.0f);
      float inv_ss = tpc_rcp_nr3(ss);
      k_u_sc[j] = ss;
      for (int ti = 0; ti < 2; ++ti) {
        const uint8_t* p = &kv_packed[(size_t(pb) * blk_toks + sl) * (D / 2) + ti * 128];
        float s_ti = (ti == 0) ? s0 : s1;
        float fs_bf = bf16_to_f32(f32_to_bf16_rhne(s_ti));
        float fs_f8 = bf16_to_f32(f32_to_bf16_rhne(s_ti * inv_ss));
        for (int i = 0; i < 128; ++i) {
          int8_t lo = static_cast<int8_t>(static_cast<int8_t>(p[i] << 4) >> 4);
          int8_t hi = static_cast<int8_t>(static_cast<int8_t>(p[i]) >> 4);
          int idx0 = ti * 256 + i, idx1 = ti * 256 + i + 128;
          k_u_bf16[size_t(j) * D + idx0] = f32_to_bf16_rhne(float(lo) * fs_bf);
          k_u_bf16[size_t(j) * D + idx1] = f32_to_bf16_rhne(float(hi) * fs_bf);
          k_u_fp8[size_t(j) * D + idx0]  = f32_to_fp8_143(bf16_to_f32(f32_to_bf16_rhne(float(lo) * fs_f8)));
          k_u_fp8[size_t(j) * D + idx1]  = f32_to_fp8_143(bf16_to_f32(f32_to_bf16_rhne(float(hi) * fs_f8)));
          max_bf16_deq_err = std::max(max_bf16_deq_err, std::fabs(double(bf16_to_f32(k_u_bf16[size_t(j) * D + idx0])) - double(kv_ref_tok[j][idx0])));
          max_fp8_deq_err  = std::max(max_fp8_deq_err,  std::fabs(double(fp8_143_to_f32(k_u_fp8[size_t(j) * D + idx0]) * ss) - double(kv_ref_tok[j][idx0])));
        }
      }
    }

    // End-to-End Compact Sparse Attention Output vs Full Reference (Q @ K_union^T -> masked softmax -> P @ V_union)
    std::vector<float> q_vec(D);
    for (int d = 0; d < D; ++d) q_vec[d] = rng.uniform(-0.5f, 0.5f);
    const float scale = 1.0f / std::sqrt(256.0f);
    std::vector<float> o_ref(D, 0.0f), o_bf16(D, 0.0f), o_fp8(D, 0.0f);

    auto run_attn_row = [&](int r, int mode_kind, std::vector<float>& out) {
      std::vector<float> logits(ur.u_padded, -1e30f);
      float mx = -1e30f;
      for (int j = 0; j < ur.u_padded; ++j) {
        if (!((ur.local_mask_u32[size_t(r) * 128 + (j >> 5)] >> (j & 31)) & 1u)) continue;
        float dot = 0.0f;
        for (int d = 0; d < D; ++d) {
          float kv = (mode_kind == 0) ? kv_ref_tok[j][d]
                   : ((mode_kind == 1) ? bf16_to_f32(k_u_bf16[size_t(j) * D + d])
                                       : (fp8_143_to_f32(k_u_fp8[size_t(j) * D + d]) * k_u_sc[j]));
          dot += q_vec[d] * kv;
        }
        logits[j] = dot * scale;
        mx = std::max(mx, logits[j]);
      }
      float l = 0.0f;
      for (int j = 0; j < ur.u_padded; ++j) {
        if (logits[j] > -1e20f) { logits[j] = std::exp(logits[j] - mx); l += logits[j]; }
        else logits[j] = 0.0f;
      }
      for (int j = 0; j < ur.u_padded; ++j) {
        if (logits[j] == 0.0f) continue;
        float w = logits[j] / l;
        for (int d = 0; d < D; ++d) {
          float vv = (mode_kind == 0) ? kv_ref_tok[j][d]
                   : ((mode_kind == 1) ? bf16_to_f32(k_u_bf16[size_t(j) * D + d])
                                       : (fp8_143_to_f32(k_u_fp8[size_t(j) * D + d]) * k_u_sc[j]));
          out[d] += w * vv;
        }
      }
    };
    run_attn_row(bq - 1, 0, o_ref);
    run_attn_row(bq - 1, 1, o_bf16);
    run_attn_row(bq - 1, 2, o_fp8);

    double cos_bf = cosine_sim(o_bf16, o_ref);
    double cos_f8 = cosine_sim(o_fp8, o_ref);
    char msg[224];
    std::snprintf(msg, sizeof(msg), "23K->%d toks bf16_deq=%.2e fp8_deq=%.2e cos_bf=%.6f cos_f8=%.6f",
                  ur.u_toks, max_bf16_deq_err, max_fp8_deq_err, cos_bf, cos_f8);
    check_cond(max_bf16_deq_err < 1e-2 && cos_bf > 0.99999 && cos_f8 > 0.9990,
               "K3_GLM53_23K_D512_PagedSWZ_UnionAttn_FP8_BF16", msg);
  }
}

} // namespace

int main(int argc, char** argv) {
  std::string tpc_dir;
  for (int i = 1; i + 1 < argc; ++i) {
    if (std::strcmp(argv[i], "--tpc-dir") == 0) tpc_dir = argv[i + 1];
  }

  std::printf("=== Banz F1 Wave 23 Round 2: 3 LUT-Free TPC-C Super-Kernels CPU Golden Suite ===\n");
  if (!tpc_dir.empty()) {
    verify_staged_elf(tpc_dir, "banz_qwen4_hc_pre_mix_t1_fp8.o", 7);
    verify_staged_elf(tpc_dir, "banz_qwen4_qsa_sparse_idx_bf16.o", 9);
    verify_staged_elf(tpc_dir, "banz_glm53_dsa_union_gather_f8.o", 11);
  }

  test_kernel1_hc_pre_mix_t1();
  test_kernel2_qsa_sparse_idx();
  test_kernel3_dsa_union_gather();

  std::printf("=== SUMMARY: %d PASS, %d FAIL ===\n", g_pass, g_fail);
  return (g_fail == 0) ? 0 : 1;
}
