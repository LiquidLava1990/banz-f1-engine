// SPDX-License-Identifier: Apache-2.0
// GLM-only build of the Split-KV attention kernel: D=512, shared latent K==V, one scale per 256, swizzled nibbles.
// The paths GLM never uses drop out, which makes room for the fast 4 token run (skv_turbo_run). Same answers,
// 3 to 5 times fewer steps. Loaded by the GLM runner when BANZ_GLM_SKV_TURBO is on.
#define SKV_NO_L0CS
#define SKV_GLM_TURBO
#include "banz_splitkv_int4_attn_bf16.c"
