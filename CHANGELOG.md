# Changelog

All notable changes to `banz-f1-engine` are documented in this file.

## [v1.0.0] - Initial Public Release

### Added
- **Full-Stack Bare-Metal Gaudi 2 Inference Engine:** Bundles the clean-room Direct-SCAL graph compiler (`engine/`), Native 182-dword MME descriptor compiler (`16/16` shapes `100%` bit-exact on silicon, zero `libSynapse.so`), Direct RoCEv2 scale-up collective engine (`compute1` ARC LBW doorbell `+3.15%` at live `C=12` TP4, `100%` bit-exact `4,864/4,864` tok), and all 82 LUT-free Gaudi 2 TPC-C kernels (`0` spills, `0` LUT ops, `rodata=0`, `meta4=0x00`).
- **C++20 Production Model Runners (`tools/`):**
  - Spec-driven Unified Runner (`banz_unified_runner.cpp`) supporting 8 shipped JSON specs and 10 synthetic frontier presets (`12/12` unified runner models validated).
  - Qwen4-35B-A3B TP1/DP4/TP2 runners (`banz_qwen4_runner.cpp`, `banz_qwen4_tp_runner.cpp`): silicon-verified `324.4 tok/s` solo decode (DFlash2 spec), `366.8 agg_wall / 558.8 agg_dec tok/s` at `B=16, T=1.0` via 24-TPC Top-64 (`3.13x` wall / `+213%`), `47.6 ms` 16K warm prefix restore, and `64K` long-context prefill/decode (`24.6s`, `156.6-161.4 tok/s` dec, `0` OOMs).
  - GLM-5.3-Flash TP4 runner (`banz_glm53_runner.cpp`): silicon-verified `128.8 tok/s` `T=0` / `93.4 tok/s` `T=1.0` solo decode (DFlash2 spec; `139.6 tok/s` single-prompt HTTP burst), `329.7 tok/s` at `C=8`, `372.2 tok/s` at `C=12, T=0`, `210.3 tok/s` at `C=12, T=1.0`, and `256K/req` context capacity.
- **Production Rust OpenAI & Anthropic HTTP/SSE Server (`server/`):** Axum-based `/v1/chat/completions`, `/v1/completions`, `/v1/messages`, `/v1/models`, `/health`, and Prometheus `/metrics` endpoints with Radix Prefix Cache (`--radix-prefix-max-mib`), optional tiered host RAM KV offload (`--host-kv-gib`), structured outputs, multi-family tool-call parsing, Bearer/`x-api-key` auth, and supervisor recovery.
- **Model Onboarding, Routing & Hardware Observability (`tools/`):** Zero-dependency `banz_forge.py` checkpoint inspector/planner, `banz_pack.py` `.bnzw` shard packer, `banz_synth_model_lab.py` zero-download synthetic frontier lab, `banz_dp4_router.py` prefix-sticky DP4 router, and `banz_vuart_watch.py` read-only VUART health monitor.
- **Documentation & Multi-Job CPU CI:** `QUICKSTART.md`, `BENCHMARKS.md`, `ARCHITECTURE.md`, `Dockerfile`, and Ubuntu 24.04 GitHub Actions CI (`.github/workflows/ci.yml`) running all 12 C++ CTest suites + standalone runner builds, Rust Cargo workspace tests, `banz_forge.py --self-test`, and `pytest tools/test_banz_synth_model_lab.py`.
- **Dual Licensing:** GNU AGPL-3.0-or-later (`LICENSE`) plus Commercial License (`COMMERCIAL_LICENSE.md`) and third-party attributions (`NOTICE`).
