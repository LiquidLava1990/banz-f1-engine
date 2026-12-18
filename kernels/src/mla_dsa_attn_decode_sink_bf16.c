// Banz F1 Engine: mla_dsa_attn_decode_bf16 with the DeepSeek V4.1 1214 attention sink and model.py's rounding.
// One more tensor after out_lse: attn_sink, FP32 [H_q] logits (model.py:640 attn_sink, one per local head), added
// to the softmax denominator once as exp(attn_sink[h] - m) after the last key block. The softmax follows model.py's
// sparse_attn (mla_dsv4_attend): blocks of 64 index entries, q.k scaled after the dot, BF16 probabilities for the
// PV product with the FP32 sum of the unrounded ones, and the IEEE quotient o / l. Scalars are unchanged; softcap
// and the tree mask (mode 2) fail loudly. Built from the same source, so the base ELF (no MLA_ATTN_SINK) stays
// byte identical.
#define MLA_ATTN_SINK
#include "mla_dsa_attn_decode_bf16.c"
