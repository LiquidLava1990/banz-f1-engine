// Banz F1 Engine: banz_mme_prefill_flash_bf16 mode 3 (merge_finalize) with the DeepSeek V4.1 1214 attention sink.
// Same 8 tensors and 13 scalars as the base kernel. Only mode 3 is compiled in: launch it in place of the base
// kernel for the merge_finalize step; modes 0 to 2 stay on the base kernel and any other mode writes nothing.
// With PF_FLAG_SINK (1 << 16) and PF_FLAG_FINALIZE in `flags`, t6 holds FP32 [H_q] sink logits and the
// finalize adds exp(attn_sink[h] - m) to l before the normalize; without PF_FLAG_SINK the output equals the
// base kernel's mode 3 bit for bit. Built from the same source, so the base ELF stays byte identical.
#define PF_ATTN_SINK
#include "banz_mme_prefill_flash_bf16.c"
