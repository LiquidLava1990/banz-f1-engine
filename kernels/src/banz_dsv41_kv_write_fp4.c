// Banz F1 Engine: banz_dsv41_kv_write_bf16 whose compressed rows (mode 1) land in FP4 pages: dst U8 [256, lines, 1,
// pages], banz_dsv41_kv_fp4.h. The window ring (mode 0) stays BF16. Built from the same source, so the BF16 ELF does not
// change.
#define KW_FP4
#include "../common/banz_dsv41_kv_fp4.h"
#include "banz_dsv41_kv_write_bf16.c"
