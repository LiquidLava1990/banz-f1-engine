// RoPE tables for rope_tail_bf16 (kernels/src/rope_tail_bf16.c), equal to model.py's precompute_freqs_cis
// (docs/plans/dsv41-step-driver.md step 6). The DeepSeek V4.1 1214 has two classes: window layers rotate with
// rope_theta and no YaRN, compressed layers with compress_rope_theta and YaRN (RopeTableKey of each attention node).
#pragma once

#include "banz/layer_graph.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace banz::rope {

// One table: FP32 {width, positions}, dim 0 fastest. Each 128-wide block holds 64 cosines then 64 sines of 64
// rotary pairs; the rotary_dim / 2 pairs sit right aligned in the width, so the last rotary_dim values of each head
// rotate. Lanes outside the pairs hold cos 1 and sin 0.
struct Table {
    uint32_t           width     = 0u;  // rotary_dim rounded up to 128
    uint32_t           positions = 0u;
    std::vector<float> values;          // width x positions
};

// The rotary_dim / 2 FP32 frequencies, bit for bit model.py's: its FP32 operations in its order (the YaRN ramp
// between the beta_fast and beta_slow dims when yarn.original_seq_len > 0), each power rounded once from FP64.
// Empty when the key is not valid (see build_table).
std::vector<float> frequencies(const ge::RopeTableKey& key);

// Fills `out` for positions 0 to positions - 1: angle = FP32(position) x frequency in FP32 as model.py's
// torch.outer, then cos and sin rounded once from FP64. Refuses an odd or zero rotary_dim, theta <= 0, a YaRN key
// with factor <= 0, and positions outside 1 to 2^24 (FP32 positions stay exact).
bool build_table(const ge::RopeTableKey& key, uint32_t positions, Table& out, std::string* err);

}  // namespace banz::rope
