// Banz F1 Engine: banz_dsv41_idx_k_gather_bf16 over FP4 pages: mode 0 unpacks keys_pool U8 [256, lines, 1, pages]
// (banz_dsv41_kv_fp4.h) to the same BF16 tile; mode 1 is unchanged.
#define IDX_KG_FP4
#include "../common/tpc_math_safe.h"
#include "../common/banz_dsv41_kv_fp4.h"
#include "banz_dsv41_idx_k_gather_bf16.c"
