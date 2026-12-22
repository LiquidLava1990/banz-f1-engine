// Banz F1 Engine: mla_dsa_attn_decode_sink_bf16 over FP4 pages: k_cache and v_cache are one U8 [256, lines, 1, pages]
// view (banz_dsv41_kv_fp4.h), win_cache stays BF16. Every key reaches the VLM as the same BF16 bits, so the answers are
// the BF16 build's. 512 wide shared rows only; any other launch fails loudly.
#define MLA_ATTN_SINK
#define MLA_KV_FP4
#include "mla_dsa_attn_decode_bf16.c"
