// SPDX-License-Identifier: Apache-2.0
#![forbid(unsafe_code)]
use std::env;
use std::fs;
use std::process::ExitCode;
use std::sync::Arc;

use banz_f1_server::host_kv_offload::BYTES_PER_GIB;
use banz_f1_server::http_server::{
    BackendMode, ForceThinkingAction, ServerConfig, resolve_speed_levers, serve,
};
use banz_f1_server::{
    BlockDiffusionState, ContextRegime, EngramTableLayout, GaudiScheduler, JointPrefixCache,
    ModelRegistry, NvmePrefixL2Store, SpeedLevers, compute_model_topology_fingerprint, ffi,
};

fn print_usage() {
    eprintln!(
        "Usage:\n  \
         banz-f1-server                                  # self-check & exit 0\n  \
         banz-f1-server --list-models                    # list built-in model presets\n  \
         banz-f1-server --list-levers                    # print all 78 speed levers as JSON\n  \
         banz-f1-server --serve [OPTIONS]\n\n\
         Options:\n  \
           --bind <addr>                  Listen address (default: 127.0.0.1:8080)\n  \
           --backend <auto|ffi|runner>    Execution backend (default: auto)\n  \
           --runner-bin <path>            Fast runner binary speaking --serve-stdio JSONL\n  \
           --runner-args <csv>            Extra comma-separated args passed to runner binary\n  \
           --runner-startup-timeout-secs <u64> Cold weight-load ready timeout seconds (default: 300)\n  \
           --runner-watchdog-timeout-secs <u64> Post-ready silence watchdog timeout seconds (default: 30)\n  \
           --runner-prefill-timeout-secs <u64> Extended prefill first-token timeout seconds (default: 120, 0=watchdog)\n  \
           --api-key <secret>             Optional Bearer / x-api-key protecting /v1/* and /metrics (or BANZ_API_KEY)\n  \
           --allow-request-levers         Opt-in to allow per-request 'levers' overrides (default: rejected HTTP 403)\n  \
           --client-send-timeout-secs <u64> Per-request SSE client send deadline seconds (default: 30, 0=unlimited)\n  \
           --model <id>                   Model ID or alias (default: glm53_flash)\n  \
           --spec <file>                  Load & register a declarative schema_version=1 JSON spec\n  \
           --model-dir <dir>              HF checkpoint directory containing tokenizer.json / config.json\n  \
           --tokenizer <path>             Explicit path to HuggingFace tokenizer.json\n  \
           --weights <dir>                Packed .bnzw directory (manifest.json + rank{{r}}.bnzw)\n  \
           --mme-cache <file>             Optional baked MME descriptor cache (.bzf1)\n  \
           --tp <1|2|4|8>                 Tensor-parallel world size (default: 4)\n  \
           --rank <u32>                   Local tensor-parallel rank in [0, tp) (default: 0)\n  \
           --host-kv-gib <f64>            Host-RAM KV + recurrent state LRU cache GiB (alias --host-kv-cache-gib; default: 0, off)\n  \
           --prefix-disk-dir <path>       Optional NVMe L2 persistent prefix block cache directory (or BANZ_PREFIX_L2_NVME_DIR; default: off)\n  \
           --prefix-disk-max-gib <f64>    Max NVMe L2 prefix cache GiB (or BANZ_PREFIX_L2_NVME_GIB; default: 0, off)\n  \
           --radix-prefix-max-entries <n> Max cached exact-token radix checkpoints (default: 512)\n  \
           --radix-prefix-max-mib <u64>   Max tracked radix checkpoint MiB (>=1, default: 4096)\n  \
           --enable-prefix-prefill-skip   Enable exact-token radix prefix prefill skip (safe with --strict-levers)\n  \
           --no-prefix-prefill-skip       Disable radix prefix prefill skip (default)\n  \
           --prefill-budget-tokens <n>    Chunked-prefill budget on v2 enqueue (default: 0=auto [2048 solo, 1024 concurrent])\n  \
           --idle-slot-offload-secs <s>   Idle session DDR offload threshold secs (v2, default: 0=off)\n  \
           --auto-profile-lookup <path>   Optional bench_results/auto_profile_lookup.json path\n  \
           --max-context-tokens <u32>     Clamp advertised/enforced max context tokens (default: 0=spec ceiling)\n  \
           --max-batch <usize>            Override TP-tier max concurrent batch slots (e.g. 32/64 TP1, 16/24 TP4; default: tier preset)\n  \
           --min-free-hbm-gib <f64>       Minimum free HBM reserve GiB before spill/reject (default: 2.0)\n  \
           --max-repeat-window <usize>    Abort on exact N-tok/4-gram repeat loop (default: 64, 0=off)\n  \
           --boot-check-prompt-id <u32>   Optional 1-token golden boot check prompt token ID\n  \
           --boot-check-expected-tok <u32> Expected greedy token ID for 1-token boot check\n  \
           --lever <key=val>              Override one speed lever (repeatable)\n  \
           --levers <k1=v1,k2=v2>         Override multiple speed levers (CSV)\n  \
           --strict-levers                Reject experimental levers (strict production policy)\n  \
           --reasoning-effort <level>     Default reasoning effort: high|xhigh|max|low|off\n  \
           --force-thinking [mode]        Enforce thinking-always mode: reject (default) or upgrade\n  \
           --preserve-thinking            Preserve prior-turn reasoning traces across turns\n  \
           --no-preserve-thinking         Do not preserve prior-turn reasoning traces\n  \
           --clear-thinking               Clear pre-latest-user reasoning traces (GLM)\n  \
           --no-clear-thinking            Keep pre-latest-user reasoning traces (GLM default)\n  \
           --live                         Disable FFI dry-run CPU-only mode (--backend ffi only; runner manages its own cards)\n  \
           --demo                         Allow fallback hash tokenizer & synthetic demo replies"
    );
}

#[derive(Debug, PartialEq, Eq)]
enum CliAction {
    Help,
    ListModels,
    ListLevers,
    SelfCheck,
    Serve,
}

#[derive(Debug)]
struct ParsedCli {
    action: CliAction,
    explicit_model_flag: bool,
    cfg: ServerConfig,
    prefix_disk_dir: Option<String>,
    prefix_disk_max_gib: Option<f64>,
}

const MAX_PREFIX_DISK_GIB: f64 = 1_048_576.0;

fn parse_prefix_disk_max_gib_bytes(gib: f64) -> Result<u64, String> {
    if !gib.is_finite() || gib < 0.0 {
        return Err(format!(
            "invalid --prefix-disk-max-gib value {gib}; expected finite value >= 0"
        ));
    }
    if gib > MAX_PREFIX_DISK_GIB {
        return Err(format!(
            "invalid --prefix-disk-max-gib value {gib}; exceeds max {MAX_PREFIX_DISK_GIB} GiB"
        ));
    }
    if gib == 0.0 {
        return Ok(0);
    }
    Ok(((gib * (BYTES_PER_GIB as f64)).round() as u64).max(1))
}

fn next_arg<'a>(args: &'a [String], i: usize, flag: &str, hint: &str) -> Result<&'a str, String> {
    args.get(i + 1)
        .map(String::as_str)
        .ok_or_else(|| format!("{flag} requires {hint}"))
}

fn parse_force_thinking_action(raw: &str) -> Result<ForceThinkingAction, String> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "reject" => Ok(ForceThinkingAction::Reject),
        "upgrade" | "upgrade_to_default" => Ok(ForceThinkingAction::UpgradeToDefault),
        other => Err(format!(
            "invalid --force-thinking mode {other:?}; expected 'reject' or 'upgrade'"
        )),
    }
}

fn parse_csv_args(raw: &str) -> Vec<String> {
    raw.split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(ToOwned::to_owned)
        .collect()
}

fn parse_cli_args(args: &[String]) -> Result<ParsedCli, String> {
    let mut serve_mode = false;
    let mut explicit_model_flag = false;
    let mut cfg = ServerConfig::default();
    let mut prefix_disk_dir: Option<String> = None;
    let mut prefix_disk_max_gib: Option<f64> = None;

    let mut i = 0;
    while i < args.len() {
        let arg = args[i].as_str();
        if let Some(val) = arg.strip_prefix("--lever=") {
            cfg.lever_overrides.push(val.to_owned());
            i += 1;
            continue;
        }
        if let Some(val) = arg.strip_prefix("--levers=") {
            cfg.lever_overrides.push(val.to_owned());
            i += 1;
            continue;
        }
        if let Some(val) = arg.strip_prefix("--reasoning-effort=") {
            cfg.reasoning_effort = Some(val.to_owned());
            i += 1;
            continue;
        }
        if let Some(val) = arg.strip_prefix("--force-thinking=") {
            cfg.force_thinking = true;
            cfg.force_thinking_action = parse_force_thinking_action(val)?;
            i += 1;
            continue;
        }
        if let Some(val) = arg.strip_prefix("--backend=") {
            cfg.backend = BackendMode::parse_str(val)?;
            i += 1;
            continue;
        }
        if let Some(val) = arg.strip_prefix("--runner-bin=") {
            cfg.runner_bin = Some(val.to_owned());
            i += 1;
            continue;
        }
        if let Some(val) = arg.strip_prefix("--runner-args=") {
            cfg.runner_args.extend(parse_csv_args(val));
            i += 1;
            continue;
        }
        if let Some(val) = arg.strip_prefix("--runner-startup-timeout-secs=") {
            cfg.runner_startup_timeout_secs = Some(
                val.parse::<u64>()
                    .map_err(|_| format!("invalid --runner-startup-timeout-secs value {val:?}"))?,
            );
            i += 1;
            continue;
        }
        if let Some(val) = arg.strip_prefix("--runner-watchdog-timeout-secs=") {
            cfg.runner_watchdog_timeout_secs = Some(
                val.parse::<u64>()
                    .map_err(|_| format!("invalid --runner-watchdog-timeout-secs value {val:?}"))?,
            );
            i += 1;
            continue;
        }
        if let Some(val) = arg.strip_prefix("--runner-prefill-timeout-secs=") {
            cfg.runner_prefill_timeout_secs = Some(
                val.parse::<u64>()
                    .map_err(|_| format!("invalid --runner-prefill-timeout-secs value {val:?}"))?,
            );
            i += 1;
            continue;
        }
        if let Some(val) = arg.strip_prefix("--api-key=") {
            let trimmed = val.trim();
            if trimmed.is_empty() {
                return Err("--api-key must not be empty (prefer BANZ_API_KEY env var)".to_owned());
            }
            cfg.api_key = Some(trimmed.to_owned());
            i += 1;
            continue;
        }
        if let Some(val) = arg.strip_prefix("--radix-prefix-max-entries=") {
            cfg.radix_prefix_max_entries = val
                .parse::<usize>()
                .map_err(|_| format!("invalid --radix-prefix-max-entries value {val:?}"))?;
            i += 1;
            continue;
        }
        if let Some(val) = arg.strip_prefix("--radix-prefix-max-mib=") {
            let mib = val
                .parse::<u64>()
                .map_err(|_| format!("invalid --radix-prefix-max-mib value {val:?}"))?;
            if mib == 0 {
                return Err("--radix-prefix-max-mib must be >= 1 (use --radix-prefix-max-entries=0 to disable)".to_owned());
            }
            cfg.radix_prefix_max_bytes = mib.saturating_mul(1024 * 1024);
            i += 1;
            continue;
        }
        if let Some(val) = arg.strip_prefix("--prefill-budget-tokens=") {
            let tok = val
                .parse::<usize>()
                .map_err(|_| format!("invalid --prefill-budget-tokens value {val:?}"))?;
            cfg.prefill_budget_tokens = (tok > 0).then_some(tok);
            i += 1;
            continue;
        }
        if let Some(val) = arg.strip_prefix("--idle-slot-offload-secs=") {
            cfg.idle_slot_offload_secs = val
                .parse::<u64>()
                .map_err(|_| format!("invalid --idle-slot-offload-secs value {val:?}"))?;
            i += 1;
            continue;
        }
        if let Some(val) = arg.strip_prefix("--auto-profile-lookup=") {
            cfg.auto_profile_lookup_path = Some(val.to_owned());
            i += 1;
            continue;
        }
        if let Some(val) = arg.strip_prefix("--max-context-tokens=") {
            let tok = val
                .parse::<u32>()
                .map_err(|_| format!("invalid --max-context-tokens value {val:?}"))?;
            cfg.max_context_tokens = (tok > 0).then_some(tok);
            i += 1;
            continue;
        }
        if let Some(val) = arg.strip_prefix("--max-batch=") {
            let max_b = val
                .parse::<usize>()
                .map_err(|_| format!("invalid --max-batch value {val:?}"))?;
            if max_b == 0 {
                return Err("--max-batch must be >= 1".to_owned());
            }
            cfg.max_batch = Some(max_b);
            i += 1;
            continue;
        }
        if let Some(val) = arg.strip_prefix("--client-send-timeout-secs=") {
            let secs = val
                .parse::<u64>()
                .map_err(|_| format!("invalid --client-send-timeout-secs value {val:?}"))?;
            cfg.client_send_timeout = std::time::Duration::from_secs(secs);
            i += 1;
            continue;
        }
        if let Some(val) = arg
            .strip_prefix("--host-kv-gib=")
            .or_else(|| arg.strip_prefix("--host-kv-cache-gib="))
        {
            let gib = val
                .parse::<f64>()
                .map_err(|_| format!("invalid --host-kv-gib value {val:?}"))?;
            banz_f1_server::host_kv_offload::parse_host_kv_cache_gib_bytes(gib)?;
            cfg.host_kv_cache_gib = gib;
            i += 1;
            continue;
        }
        if let Some(val) = arg.strip_prefix("--prefix-disk-dir=") {
            let trimmed = val.trim();
            prefix_disk_dir = (!trimmed.is_empty()).then(|| trimmed.to_owned());
            i += 1;
            continue;
        }
        if let Some(val) = arg.strip_prefix("--prefix-disk-max-gib=") {
            let gib = val
                .parse::<f64>()
                .map_err(|_| format!("invalid --prefix-disk-max-gib value {val:?}"))?;
            parse_prefix_disk_max_gib_bytes(gib)?;
            prefix_disk_max_gib = Some(gib);
            i += 1;
            continue;
        }
        if let Some(val) = arg.strip_prefix("--min-free-hbm-gib=") {
            cfg.min_free_hbm_gib = val
                .parse::<f64>()
                .map_err(|_| format!("invalid --min-free-hbm-gib value {val:?}"))?;
            i += 1;
            continue;
        }
        if let Some(val) = arg.strip_prefix("--max-repeat-window=") {
            cfg.max_repeat_window = val
                .parse::<usize>()
                .map_err(|_| format!("invalid --max-repeat-window value {val:?}"))?;
            i += 1;
            continue;
        }
        if let Some(val) = arg.strip_prefix("--boot-check-prompt-id=") {
            cfg.boot_check_prompt_id = Some(
                val.parse::<u32>()
                    .map_err(|_| format!("invalid --boot-check-prompt-id value {val:?}"))?,
            );
            i += 1;
            continue;
        }
        if let Some(val) = arg.strip_prefix("--boot-check-expected-tok=") {
            cfg.boot_check_expected_tok = Some(
                val.parse::<u32>()
                    .map_err(|_| format!("invalid --boot-check-expected-tok value {val:?}"))?,
            );
            i += 1;
            continue;
        }
        match arg {
            "-h" | "--help" => {
                return Ok(ParsedCli {
                    action: CliAction::Help,
                    explicit_model_flag,
                    cfg,
                    prefix_disk_dir,
                    prefix_disk_max_gib,
                });
            }
            "--list-models" => {
                return Ok(ParsedCli {
                    action: CliAction::ListModels,
                    explicit_model_flag,
                    cfg,
                    prefix_disk_dir,
                    prefix_disk_max_gib,
                });
            }
            "--list-levers" => {
                return Ok(ParsedCli {
                    action: CliAction::ListLevers,
                    explicit_model_flag,
                    cfg,
                    prefix_disk_dir,
                    prefix_disk_max_gib,
                });
            }
            "--serve" => {
                serve_mode = true;
                i += 1;
            }
            "--bind" => {
                let val = next_arg(args, i, "--bind", "an address (e.g. 127.0.0.1:8080)")?;
                cfg.bind_addr = val.to_owned();
                i += 2;
            }
            "--backend" => {
                let val = next_arg(args, i, "--backend", "one of: auto, ffi, runner")?;
                cfg.backend = BackendMode::parse_str(val)?;
                i += 2;
            }
            "--runner-bin" => {
                let val = next_arg(args, i, "--runner-bin", "a runner binary path")?;
                cfg.runner_bin = Some(val.to_owned());
                i += 2;
            }
            "--runner-args" => {
                let val = next_arg(args, i, "--runner-args", "comma-separated runner arguments")?;
                cfg.runner_args.extend(parse_csv_args(val));
                i += 2;
            }
            "--runner-startup-timeout-secs" => {
                let val = next_arg(
                    args,
                    i,
                    "--runner-startup-timeout-secs",
                    "non-negative integer seconds",
                )?;
                cfg.runner_startup_timeout_secs = Some(
                    val.parse::<u64>().map_err(|_| {
                        format!("invalid --runner-startup-timeout-secs value {val:?}")
                    })?,
                );
                i += 2;
            }
            "--runner-watchdog-timeout-secs" => {
                let val = next_arg(
                    args,
                    i,
                    "--runner-watchdog-timeout-secs",
                    "non-negative integer seconds",
                )?;
                cfg.runner_watchdog_timeout_secs = Some(
                    val.parse::<u64>().map_err(|_| {
                        format!("invalid --runner-watchdog-timeout-secs value {val:?}")
                    })?,
                );
                i += 2;
            }
            "--runner-prefill-timeout-secs" => {
                let val = next_arg(
                    args,
                    i,
                    "--runner-prefill-timeout-secs",
                    "non-negative integer seconds",
                )?;
                cfg.runner_prefill_timeout_secs = Some(
                    val.parse::<u64>().map_err(|_| {
                        format!("invalid --runner-prefill-timeout-secs value {val:?}")
                    })?,
                );
                i += 2;
            }
            "--api-key" => {
                let val = next_arg(args, i, "--api-key", "a non-empty API key secret")?;
                let trimmed = val.trim();
                if trimmed.is_empty() {
                    return Err(
                        "--api-key must not be empty (prefer BANZ_API_KEY env var)".to_owned()
                    );
                }
                cfg.api_key = Some(trimmed.to_owned());
                i += 2;
            }
            "--radix-prefix-max-entries" => {
                let val = next_arg(args, i, "--radix-prefix-max-entries", "a non-negative integer")?;
                cfg.radix_prefix_max_entries = val
                    .parse::<usize>()
                    .map_err(|_| format!("invalid --radix-prefix-max-entries value {val:?}"))?;
                i += 2;
            }
            "--radix-prefix-max-mib" => {
                let val = next_arg(args, i, "--radix-prefix-max-mib", "a positive integer MiB (>= 1)")?;
                let mib = val
                    .parse::<u64>()
                    .map_err(|_| format!("invalid --radix-prefix-max-mib value {val:?}"))?;
                if mib == 0 {
                    return Err("--radix-prefix-max-mib must be >= 1 (use --radix-prefix-max-entries=0 to disable)".to_owned());
                }
                cfg.radix_prefix_max_bytes = mib.saturating_mul(1024 * 1024);
                i += 2;
            }
            "--prefill-budget-tokens" => {
                let val = next_arg(args, i, "--prefill-budget-tokens", "a non-negative token budget")?;
                let tok = val
                    .parse::<usize>()
                    .map_err(|_| format!("invalid --prefill-budget-tokens value {val:?}"))?;
                cfg.prefill_budget_tokens = (tok > 0).then_some(tok);
                i += 2;
            }
            "--idle-slot-offload-secs" => {
                let val = next_arg(args, i, "--idle-slot-offload-secs", "non-negative integer seconds")?;
                cfg.idle_slot_offload_secs = val
                    .parse::<u64>()
                    .map_err(|_| format!("invalid --idle-slot-offload-secs value {val:?}"))?;
                i += 2;
            }
            "--auto-profile-lookup" => {
                let val = next_arg(args, i, "--auto-profile-lookup", "a JSON file path")?;
                cfg.auto_profile_lookup_path = Some(val.to_owned());
                i += 2;
            }
            "--max-context-tokens" => {
                let val = next_arg(args, i, "--max-context-tokens", "a non-negative context token cap")?;
                let tok = val
                    .parse::<u32>()
                    .map_err(|_| format!("invalid --max-context-tokens value {val:?}"))?;
                cfg.max_context_tokens = (tok > 0).then_some(tok);
                i += 2;
            }
            "--allow-request-levers" => {
                cfg.allow_request_levers = true;
                i += 1;
            }
            "--client-send-timeout-secs" => {
                let val = next_arg(
                    args,
                    i,
                    "--client-send-timeout-secs",
                    "non-negative integer seconds",
                )?;
                let secs = val
                    .parse::<u64>()
                    .map_err(|_| format!("invalid --client-send-timeout-secs value {val:?}"))?;
                cfg.client_send_timeout = std::time::Duration::from_secs(secs);
                i += 2;
            }
            "--host-kv-gib" | "--host-kv-cache-gib" => {
                let val = next_arg(args, i, arg, "a non-negative float GiB")?;
                let gib = val
                    .parse::<f64>()
                    .map_err(|_| format!("invalid {arg} value {val:?}"))?;
                banz_f1_server::host_kv_offload::parse_host_kv_cache_gib_bytes(gib)?;
                cfg.host_kv_cache_gib = gib;
                i += 2;
            }
            "--prefix-disk-dir" => {
                let val = next_arg(args, i, "--prefix-disk-dir", "a directory path")?;
                let trimmed = val.trim();
                prefix_disk_dir = (!trimmed.is_empty()).then(|| trimmed.to_owned());
                i += 2;
            }
            "--prefix-disk-max-gib" => {
                let val = next_arg(args, i, "--prefix-disk-max-gib", "a non-negative float GiB")?;
                let gib = val
                    .parse::<f64>()
                    .map_err(|_| format!("invalid --prefix-disk-max-gib value {val:?}"))?;
                parse_prefix_disk_max_gib_bytes(gib)?;
                prefix_disk_max_gib = Some(gib);
                i += 2;
            }
            "--min-free-hbm-gib" => {
                let val = next_arg(args, i, "--min-free-hbm-gib", "a non-negative float GiB")?;
                cfg.min_free_hbm_gib = val
                    .parse::<f64>()
                    .map_err(|_| format!("invalid --min-free-hbm-gib value {val:?}"))?;
                i += 2;
            }
            "--max-repeat-window" => {
                let val = next_arg(args, i, "--max-repeat-window", "a non-negative integer")?;
                cfg.max_repeat_window = val
                    .parse::<usize>()
                    .map_err(|_| format!("invalid --max-repeat-window value {val:?}"))?;
                i += 2;
            }
            "--max-batch" => {
                let val = next_arg(args, i, "--max-batch", "a positive integer (1..=64)")?;
                let max_b = val
                    .parse::<usize>()
                    .map_err(|_| format!("invalid --max-batch value {val:?}"))?;
                if max_b == 0 {
                    return Err("--max-batch must be >= 1".to_owned());
                }
                cfg.max_batch = Some(max_b);
                i += 2;
            }
            "--boot-check-prompt-id" => {
                let val = next_arg(args, i, "--boot-check-prompt-id", "a u32 token ID")?;
                cfg.boot_check_prompt_id = Some(
                    val.parse::<u32>()
                        .map_err(|_| format!("invalid --boot-check-prompt-id value {val:?}"))?,
                );
                i += 2;
            }
            "--boot-check-expected-tok" => {
                let val = next_arg(args, i, "--boot-check-expected-tok", "a u32 token ID")?;
                cfg.boot_check_expected_tok = Some(
                    val.parse::<u32>()
                        .map_err(|_| format!("invalid --boot-check-expected-tok value {val:?}"))?,
                );
                i += 2;
            }
            "--model" => {
                let val = next_arg(args, i, "--model", "a model id")?;
                cfg.model_id = val.to_owned();
                explicit_model_flag = true;
                i += 2;
            }
            "--spec" => {
                let val = next_arg(args, i, "--spec", "a JSON spec file path")?;
                cfg.spec_path = Some(val.to_owned());
                i += 2;
            }
            "--tokenizer" => {
                let val = next_arg(args, i, "--tokenizer", "a path to tokenizer.json")?;
                cfg.tokenizer_path = Some(val.to_owned());
                i += 2;
            }
            "--model-dir" => {
                let val = next_arg(args, i, "--model-dir", "an HF checkpoint directory")?;
                cfg.model_dir = Some(val.to_owned());
                i += 2;
            }
            "--weights" => {
                let val = next_arg(args, i, "--weights", "a packed .bnzw directory")?;
                cfg.weights_dir = Some(val.to_owned());
                i += 2;
            }
            "--mme-cache" => {
                let val = next_arg(args, i, "--mme-cache", "a baked MME cache file")?;
                cfg.mme_cache_path = Some(val.to_owned());
                i += 2;
            }
            "--tp" => {
                let val = next_arg(args, i, "--tp", "1, 2, 4, or 8")?;
                cfg.world_size = val
                    .parse::<u32>()
                    .map_err(|_| format!("invalid --tp value {val:?}"))?;
                i += 2;
            }
            "--rank" => {
                let val = next_arg(args, i, "--rank", "a non-negative integer rank")?;
                cfg.rank = val
                    .parse::<u32>()
                    .map_err(|_| format!("invalid --rank value {val:?}"))?;
                i += 2;
            }
            "--lever" => {
                let val = next_arg(args, i, "--lever", "a 'key=val' override")?;
                if !val.contains('=') {
                    return Err(format!("flag '--lever' expects 'key=val', got {val:?}"));
                }
                cfg.lever_overrides.push(val.to_owned());
                i += 2;
            }
            "--levers" => {
                let val = next_arg(args, i, "--levers", "comma-separated 'k1=v1,k2=v2' overrides")?;
                cfg.lever_overrides.push(val.to_owned());
                i += 2;
            }
            "--strict-levers" => {
                cfg.strict_levers = true;
                i += 1;
            }
            "--enable-prefix-prefill-skip" => {
                cfg.enable_prefix_prefill_skip = true;
                i += 1;
            }
            "--no-prefix-prefill-skip" => {
                cfg.enable_prefix_prefill_skip = false;
                i += 1;
            }
            "--reasoning-effort" => {
                let val = next_arg(
                    args,
                    i,
                    "--reasoning-effort",
                    "one of: high, xhigh, max, low, off",
                )?;
                cfg.reasoning_effort = Some(val.to_owned());
                i += 2;
            }
            "--force-thinking" => {
                cfg.force_thinking = true;
                if let Some(next) = args.get(i + 1)
                    && !next.starts_with('-')
                {
                    cfg.force_thinking_action = parse_force_thinking_action(next)?;
                    i += 2;
                } else {
                    cfg.force_thinking_action = ForceThinkingAction::Reject;
                    i += 1;
                }
            }
            "--preserve-thinking" => {
                cfg.preserve_thinking = Some(true);
                i += 1;
            }
            "--no-preserve-thinking" => {
                cfg.preserve_thinking = Some(false);
                i += 1;
            }
            "--clear-thinking" => {
                cfg.clear_thinking = Some(true);
                i += 1;
            }
            "--no-clear-thinking" => {
                cfg.clear_thinking = Some(false);
                i += 1;
            }
            "--live" => {
                cfg.dry_run_cpu_only = false;
                i += 1;
            }
            "--demo" => {
                cfg.enable_demo = true;
                i += 1;
            }
            unknown => {
                return Err(format!("unknown argument {unknown:?}"));
            }
        }
    }

    Ok(ParsedCli {
        action: if serve_mode {
            CliAction::Serve
        } else {
            CliAction::SelfCheck
        },
        explicit_model_flag,
        cfg,
        prefix_disk_dir,
        prefix_disk_max_gib,
    })
}

fn run_self_check(registry: &ModelRegistry) -> ExitCode {
    let sched = GaudiScheduler::new(8, 15, true, 5_000);
    let cache = JointPrefixCache::new(512);

    // Quick verification of Block-Diffusion & Engram control-plane components
    let diff_spec = registry.get("diffusion_gemma").expect("diffusion_gemma preset");
    let diff_state = BlockDiffusionState::new(
        diff_spec.diffusion.clone().expect("diffusion config"),
        128,
    )
    .expect("init BlockDiffusionState");
    let diff_plan = diff_state.plan_next_step().expect("plan diffusion step");

    let engram_spec = registry
        .get("deepseek_v4_engram")
        .expect("deepseek_v4_engram preset");
    let engram_layout = EngramTableLayout::from_config(
        engram_spec.engram.as_ref().expect("engram config"),
        0x0000_7000_0000_0000,
    )
    .expect("init EngramTableLayout");
    let engram_plan = engram_layout.plan_step_prefetch(1, &[10, 20, 30], &[40, 50]);

    println!(
        "Banz F1 Engine (banz-f1-server 0.1.0) ready | abi=\"{}\" (v2={}) | presets={} | levers={} | TP8 DSpine K(B=1)={}, K(B=16)={} | regimes: {:?}/{:?}/{:?} | cache_entries={} | diffusion_mme_rows={} | engram_pdma_transfers={}",
        ffi::engine_version(),
        ffi::has_v2_abi(),
        registry.len(),
        SpeedLevers::catalog().len(),
        sched.select_draft_k(1),
        sched.select_draft_k(16),
        ContextRegime::classify(2_048),
        ContextRegime::classify(16_384),
        ContextRegime::classify(131_072),
        cache.len(),
        diff_plan.mme_rows,
        engram_plan.total_pdma_transfers,
    );
    ExitCode::SUCCESS
}

/// Merges optional `BANZ_API_KEY` env var into `cfg.api_key` (rejecting empty/whitespace env var,
/// NIT 1) and enforces that `--allow-request-levers` requires an API key (N-P2-A).
fn finalize_auth_config(
    cfg: &mut ServerConfig,
    env_api_key: Option<&str>,
) -> Result<(), String> {
    if cfg.api_key.is_none()
        && let Some(raw_env) = env_api_key
    {
        let trimmed = raw_env.trim();
        if trimmed.is_empty() {
            return Err("BANZ_API_KEY is set but empty; unset it to disable auth or provide a non-empty key".to_owned());
        }
        cfg.api_key = Some(trimmed.to_owned());
    }
    if cfg.allow_request_levers && cfg.api_key.is_none() {
        return Err(
            "--allow-request-levers requires --api-key or BANZ_API_KEY to be set".to_owned(),
        );
    }
    Ok(())
}

/// Resolves optional NVMe L2 prefix disk cache settings (CLI flags override env vars
/// `BANZ_PREFIX_L2_NVME_DIR` / `BANZ_PREFIX_L2_NVME_GIB`). Returns `Ok(None)` when disabled.
fn finalize_prefix_disk_config(
    cli_dir: Option<&str>,
    cli_max_gib: Option<f64>,
    env_dir: Option<&str>,
    env_max_gib: Option<&str>,
) -> Result<Option<(String, u64)>, String> {
    let resolved_dir = cli_dir
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .or_else(|| env_dir.map(str::trim).filter(|s| !s.is_empty()))
        .map(ToOwned::to_owned);

    let resolved_gib = if let Some(gib) = cli_max_gib {
        gib
    } else if let Some(raw_env) = env_max_gib.map(str::trim).filter(|s| !s.is_empty()) {
        raw_env
            .parse::<f64>()
            .map_err(|_| format!("invalid BANZ_PREFIX_L2_NVME_GIB value {raw_env:?}"))?
    } else {
        0.0
    };

    let max_bytes = parse_prefix_disk_max_gib_bytes(resolved_gib)?;
    if max_bytes == 0 {
        return Ok(None);
    }
    let Some(dir) = resolved_dir else {
        return Err(
            "--prefix-disk-max-gib (or BANZ_PREFIX_L2_NVME_GIB) > 0 requires --prefix-disk-dir or BANZ_PREFIX_L2_NVME_DIR"
                .to_owned(),
        );
    };
    Ok(Some((dir, max_bytes)))
}

fn main() -> ExitCode {
    let mut registry = ModelRegistry::with_builtin_presets();
    let args: Vec<String> = env::args().skip(1).collect();

    if args.is_empty() {
        return run_self_check(&registry);
    }

    let mut parsed = match parse_cli_args(&args) {
        Ok(p) => p,
        Err(msg) => {
            eprintln!("error: {msg}");
            print_usage();
            return ExitCode::FAILURE;
        }
    };

    match parsed.action {
        CliAction::Help => {
            print_usage();
            return ExitCode::SUCCESS;
        }
        CliAction::ListModels => {
            for spec in registry.specs() {
                println!(
                    "{:<20} family={:<38} tp={:?} eos={:?} engram={} diffusion={}",
                    spec.model_id,
                    spec.family,
                    spec.sharding.supported_tp,
                    spec.eos_token_ids,
                    spec.engram.is_some(),
                    spec.diffusion.is_some(),
                );
            }
            return ExitCode::SUCCESS;
        }
        CliAction::ListLevers => {
            println!("{}", SpeedLevers::default().to_endpoint_json());
            return ExitCode::SUCCESS;
        }
        CliAction::SelfCheck | CliAction::Serve => {}
    }

    if let Some(ref spec_path) = parsed.cfg.spec_path {
        let raw = match fs::read_to_string(spec_path) {
            Ok(s) => s,
            Err(e) => {
                eprintln!("error: failed to read --spec {spec_path:?}: {e}");
                return ExitCode::FAILURE;
            }
        };
        match registry.register_json(&raw) {
            Ok(id) => {
                if !parsed.explicit_model_flag {
                    parsed.cfg.model_id = id;
                }
            }
            Err(e) => {
                eprintln!("error: invalid --spec {spec_path:?}: {e}");
                return ExitCode::FAILURE;
            }
        }
    }

    if parsed.action == CliAction::SelfCheck {
        if !parsed.cfg.lever_overrides.is_empty() || parsed.cfg.strict_levers {
            let Some(spec) = registry.get(&parsed.cfg.model_id) else {
                eprintln!("error: unknown model_id {:?}", parsed.cfg.model_id);
                return ExitCode::FAILURE;
            };
            if let Err(e) = resolve_speed_levers(&parsed.cfg, spec) {
                eprintln!("error: {e}");
                return ExitCode::FAILURE;
            }
        }
        return run_self_check(&registry);
    }

    let env_api_key = env::var("BANZ_API_KEY").ok();
    if let Err(e) = finalize_auth_config(&mut parsed.cfg, env_api_key.as_deref()) {
        eprintln!("error: {e}");
        return ExitCode::FAILURE;
    }

    let env_prefix_dir = env::var("BANZ_PREFIX_L2_NVME_DIR").ok();
    let env_prefix_gib = env::var("BANZ_PREFIX_L2_NVME_GIB").ok();
    parsed.cfg.nvme_l2_store = match finalize_prefix_disk_config(
        parsed.prefix_disk_dir.as_deref(),
        parsed.prefix_disk_max_gib,
        env_prefix_dir.as_deref(),
        env_prefix_gib.as_deref(),
    ) {
        Ok(Some((dir, max_bytes))) => {
            let topology_tag = format!("tp{}_rank{}", parsed.cfg.world_size, parsed.cfg.rank);
            let kv_tag = registry
                .get(&parsed.cfg.model_id)
                .map(|spec| format!("{:?}", spec.attention))
                .unwrap_or_else(|| "default".to_owned());
            let fp = compute_model_topology_fingerprint(&parsed.cfg.model_id, &topology_tag, &kv_tag);
            match NvmePrefixL2Store::open(&dir, fp, max_bytes) {
                Ok(store) => {
                    let snap = store.snapshot();
                    eprintln!(
                        "banz-f1-server: NVMe L2 prefix cache ready dir={dir:?} max_bytes={} warm_entries={} warm_bytes={}",
                        snap.max_bytes, snap.warm_scanned_entries, snap.used_bytes
                    );
                    Some(Arc::new(store))
                }
                Err(e) => {
                    eprintln!("error: failed to initialize NVMe L2 prefix cache at {dir:?}: {e}");
                    return ExitCode::FAILURE;
                }
            }
        }
        Ok(None) => None,
        Err(e) => {
            eprintln!("error: {e}");
            return ExitCode::FAILURE;
        }
    };

    let rt = match tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
    {
        Ok(rt) => rt,
        Err(e) => {
            eprintln!("error: failed to start tokio runtime: {e}");
            return ExitCode::FAILURE;
        }
    };

    match rt.block_on(serve(parsed.cfg, registry)) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("error: {e}");
            ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn to_strings(items: &[&str]) -> Vec<String> {
        items.iter().map(|s| (*s).to_owned()).collect()
    }

    #[test]
    fn parses_lever_and_reasoning_cli_flags() {
        let parsed = parse_cli_args(&to_strings(&[
            "--serve",
            "--model",
            "qwen4_35b_a3b",
            "--tp",
            "1",
            "--lever",
            "kv_mode=fwht_int4",
            "--lever=skip_load_crc=on",
            "--levers",
            "drafter_mode=prompt_lookup,warm_tpc_icache=off",
            "--strict-levers",
            "--reasoning-effort",
            "xhigh",
            "--force-thinking",
            "upgrade",
            "--preserve-thinking",
            "--clear-thinking",
        ]))
        .expect("parse valid flags");

        assert_eq!(parsed.action, CliAction::Serve);
        assert!(parsed.explicit_model_flag);
        assert_eq!(parsed.cfg.model_id, "qwen4_35b_a3b");
        assert_eq!(parsed.cfg.world_size, 1);
        assert!(parsed.cfg.strict_levers);
        assert!(parsed.cfg.apply_env_levers);
        assert_eq!(
            parsed.cfg.lever_overrides,
            vec![
                "kv_mode=fwht_int4",
                "skip_load_crc=on",
                "drafter_mode=prompt_lookup,warm_tpc_icache=off",
            ]
        );
        assert_eq!(parsed.cfg.reasoning_effort.as_deref(), Some("xhigh"));
        assert!(parsed.cfg.force_thinking);
        assert_eq!(
            parsed.cfg.force_thinking_action,
            ForceThinkingAction::UpgradeToDefault
        );
        assert_eq!(parsed.cfg.preserve_thinking, Some(true));
        assert_eq!(parsed.cfg.clear_thinking, Some(true));
    }

    #[test]
    fn parses_prefix_prefill_skip_flags_with_strict_levers() {
        let default_parsed = parse_cli_args(&to_strings(&["--serve"])).expect("default parse");
        assert!(!default_parsed.cfg.enable_prefix_prefill_skip);
        assert!(!default_parsed.cfg.strict_levers);

        let enabled = parse_cli_args(&to_strings(&[
            "--serve",
            "--model",
            "glm53_flash",
            "--strict-levers",
            "--enable-prefix-prefill-skip",
        ]))
        .expect("enable prefix prefill skip with strict levers");
        assert!(enabled.cfg.strict_levers);
        assert!(enabled.cfg.enable_prefix_prefill_skip);

        let disabled = parse_cli_args(&to_strings(&[
            "--serve",
            "--enable-prefix-prefill-skip",
            "--no-prefix-prefill-skip",
        ]))
        .expect("disable prefix prefill skip override");
        assert!(!disabled.cfg.enable_prefix_prefill_skip);
    }

    #[test]
    fn parses_list_levers_and_bare_force_thinking() {
        let list = parse_cli_args(&to_strings(&["--list-levers"])).expect("list levers");
        assert_eq!(list.action, CliAction::ListLevers);

        let bare = parse_cli_args(&to_strings(&["--force-thinking", "--demo"]))
            .expect("bare force thinking");
        assert!(bare.cfg.force_thinking);
        assert_eq!(bare.cfg.force_thinking_action, ForceThinkingAction::Reject);
        assert!(bare.cfg.enable_demo);

        let reject = parse_cli_args(&to_strings(&["--force-thinking", "reject"]))
            .expect("explicit reject");
        assert_eq!(
            reject.cfg.force_thinking_action,
            ForceThinkingAction::Reject
        );

        assert!(parse_cli_args(&to_strings(&["--force-thinking", "bogus"])).is_err());
        assert!(parse_cli_args(&to_strings(&["--lever", "missing_equals"])).is_err());
    }

    #[test]
    fn parses_backend_runner_host_kv_and_guard_flags() {
        let parsed = parse_cli_args(&to_strings(&[
            "--serve",
            "--backend",
            "runner",
            "--runner-bin",
            "/usr/local/bin/banz_glm53_runner",
            "--runner-args",
            "--tp,4,--weights,/models/glm53",
            "--runner-startup-timeout-secs",
            "600",
            "--runner-watchdog-timeout-secs=45",
            "--runner-prefill-timeout-secs",
            "180",
            "--api-key= test-secret-key ",
            "--allow-request-levers",
            "--client-send-timeout-secs=15",
            "--radix-prefix-max-entries=256",
            "--radix-prefix-max-mib",
            "1024",
            "--prefill-budget-tokens=1024",
            "--idle-slot-offload-secs",
            "90",
            "--auto-profile-lookup=bench_results/auto_profile_lookup.json",
            "--host-kv-cache-gib",
            "80",
            "--min-free-hbm-gib=2.5",
            "--max-repeat-window",
            "48",
            "--boot-check-prompt-id",
            "151331",
            "--boot-check-expected-tok=42",
        ]))
        .expect("parse runner and guard flags");

        assert_eq!(parsed.action, CliAction::Serve);
        assert_eq!(parsed.cfg.backend, BackendMode::Runner);
        assert_eq!(
            parsed.cfg.runner_bin.as_deref(),
            Some("/usr/local/bin/banz_glm53_runner")
        );
        assert_eq!(
            parsed.cfg.runner_args,
            vec!["--tp", "4", "--weights", "/models/glm53"]
        );
        assert_eq!(parsed.cfg.runner_startup_timeout_secs, Some(600));
        assert_eq!(parsed.cfg.runner_watchdog_timeout_secs, Some(45));
        assert_eq!(parsed.cfg.runner_prefill_timeout_secs, Some(180));
        assert_eq!(parsed.cfg.api_key.as_deref(), Some("test-secret-key"));
        assert!(parsed.cfg.allow_request_levers);
        assert_eq!(parsed.cfg.radix_prefix_max_entries, 256);
        assert_eq!(parsed.cfg.radix_prefix_max_bytes, 1024 * 1024 * 1024);
        assert_eq!(parsed.cfg.prefill_budget_tokens, Some(1024));
        // Wave-7: omitted and `0` both resolve to `None` (auto: 2048 solo, 1024 concurrent).
        let default_pb = parse_cli_args(&to_strings(&["--serve"])).unwrap().cfg;
        assert_eq!(default_pb.prefill_budget_tokens, None);
        let auto_pb_eq = parse_cli_args(&to_strings(&["--serve", "--prefill-budget-tokens=0"]))
            .unwrap()
            .cfg;
        assert_eq!(auto_pb_eq.prefill_budget_tokens, None);
        let auto_pb_sp = parse_cli_args(&to_strings(&["--serve", "--prefill-budget-tokens", "0"]))
            .unwrap()
            .cfg;
        assert_eq!(auto_pb_sp.prefill_budget_tokens, None);
        let explicit_pb = parse_cli_args(&to_strings(&["--serve", "--prefill-budget-tokens=512"]))
            .unwrap()
            .cfg;
        assert_eq!(explicit_pb.prefill_budget_tokens, Some(512));
        // Wave-9: --max-context-tokens clamps when > 0; omitted or 0 resolves to None (spec ceiling).
        assert_eq!(default_pb.max_context_tokens, None);
        assert_eq!(
            parse_cli_args(&to_strings(&["--serve", "--max-context-tokens=0"]))
                .unwrap()
                .cfg
                .max_context_tokens,
            None
        );
        assert_eq!(
            parse_cli_args(&to_strings(&["--serve", "--max-context-tokens", "0"]))
                .unwrap()
                .cfg
                .max_context_tokens,
            None
        );
        assert_eq!(
            parse_cli_args(&to_strings(&["--serve", "--max-context-tokens=131072"]))
                .unwrap()
                .cfg
                .max_context_tokens,
            Some(131_072)
        );
        assert_eq!(
            parse_cli_args(&to_strings(&["--serve", "--max-context-tokens", "131072"]))
                .unwrap()
                .cfg
                .max_context_tokens,
            Some(131_072)
        );
        assert!(parse_cli_args(&to_strings(&["--serve", "--max-context-tokens=-1"])).is_err());
        assert_eq!(parsed.cfg.idle_slot_offload_secs, 90);
        assert_eq!(
            parsed.cfg.auto_profile_lookup_path.as_deref(),
            Some("bench_results/auto_profile_lookup.json")
        );
        assert_eq!(
            parsed.cfg.client_send_timeout,
            std::time::Duration::from_secs(15)
        );
        // P2-8 / NIT 1 / N-P2-A: empty --api-key, empty BANZ_API_KEY="", and --allow-request-levers without key fail closed.
        assert!(parse_cli_args(&to_strings(&["--serve", "--api-key="])).is_err());
        assert!(parse_cli_args(&to_strings(&["--serve", "--api-key", "   "])).is_err());
        assert!(parse_cli_args(&to_strings(&["--serve", "--radix-prefix-max-mib=0"])).is_err());
        assert!(parse_cli_args(&to_strings(&["--serve", "--radix-prefix-max-mib", "0"])).is_err());
        let mut env_cfg = parse_cli_args(&to_strings(&["--serve"])).unwrap().cfg;
        assert!(finalize_auth_config(&mut env_cfg, Some("")).is_err());
        assert!(finalize_auth_config(&mut env_cfg, Some("   ")).is_err());
        assert!(finalize_auth_config(&mut env_cfg, Some(" env-key ")).is_ok());
        assert_eq!(env_cfg.api_key.as_deref(), Some("env-key"));
        let mut lever_cfg = parse_cli_args(&to_strings(&["--serve", "--allow-request-levers"]))
            .unwrap()
            .cfg;
        assert!(finalize_auth_config(&mut lever_cfg, None).is_err());
        assert!(finalize_auth_config(&mut lever_cfg, Some("secret")).is_ok());
        assert!((parsed.cfg.host_kv_cache_gib - 80.0).abs() < 1e-9);
        assert!((parsed.cfg.min_free_hbm_gib - 2.5).abs() < 1e-9);
        assert_eq!(parsed.cfg.max_repeat_window, 48);
        assert_eq!(parsed.cfg.boot_check_prompt_id, Some(151_331));
        assert_eq!(parsed.cfg.boot_check_expected_tok, Some(42));
        assert!(parse_cli_args(&to_strings(&["--backend", "bogus"])).is_err());

        // Passing --live alongside --backend runner parses cleanly; build_http_app keeps
        // in-process FFI dry-run (tested via resolve_ffi_dry_run) to prevent EBUSY double-open.
        let live_runner = parse_cli_args(&to_strings(&[
            "--serve",
            "--live",
            "--backend",
            "runner",
            "--runner-bin",
            "/usr/local/bin/banz_qwen4_runner",
        ]))
        .expect("parse --live --backend runner");
        assert_eq!(live_runner.cfg.backend, BackendMode::Runner);
        assert!(!live_runner.cfg.dry_run_cpu_only);
        let (ffi_dry_run, warn) = banz_f1_server::http_server::resolve_ffi_dry_run(
            live_runner.cfg.dry_run_cpu_only,
            true,
        );
        assert!(ffi_dry_run);
        assert!(warn.is_some());

        let (no_live_dry_run, no_warn) =
            banz_f1_server::http_server::resolve_ffi_dry_run(parsed.cfg.dry_run_cpu_only, true);
        assert!(no_live_dry_run);
        assert!(no_warn.is_none());

        // host-kv-gib first-class alias (0 = disabled/zero-overhead, >0 validated).
        let hkv_sp = parse_cli_args(&to_strings(&["--serve", "--host-kv-gib", "64"]))
            .expect("parse --host-kv-gib 64");
        assert!((hkv_sp.cfg.host_kv_cache_gib - 64.0).abs() < 1e-9);
        let hkv_eq = parse_cli_args(&to_strings(&["--serve", "--host-kv-gib=12.5"]))
            .expect("parse --host-kv-gib=12.5");
        assert!((hkv_eq.cfg.host_kv_cache_gib - 12.5).abs() < 1e-9);
        let hkv_zero = parse_cli_args(&to_strings(&["--serve", "--host-kv-gib=0"]))
            .expect("parse --host-kv-gib=0");
        assert_eq!(hkv_zero.cfg.host_kv_cache_gib, 0.0);
        assert!(parse_cli_args(&to_strings(&["--serve", "--host-kv-gib", "-1"])).is_err());
        assert!(parse_cli_args(&to_strings(&["--serve", "--host-kv-gib=2048"])).is_err());
        assert!(parse_cli_args(&to_strings(&["--serve", "--host-kv-gib=abc"])).is_err());

        // R4-01: explicit --max-batch parsing (B=32/64 Qwen4 TP1, C=16/24 GLM-5.3 TP4).
        let mb64 = parse_cli_args(&to_strings(&["--serve", "--tp", "1", "--max-batch", "64"]))
            .expect("parse --max-batch 64");
        assert_eq!(mb64.cfg.max_batch, Some(64));
        let mb24 = parse_cli_args(&to_strings(&["--serve", "--tp", "4", "--max-batch=24"]))
            .expect("parse --max-batch=24");
        assert_eq!(mb24.cfg.max_batch, Some(24));
        assert!(parse_cli_args(&to_strings(&["--serve", "--max-batch", "0"])).is_err());
        assert!(parse_cli_args(&to_strings(&["--serve", "--max-batch=0"])).is_err());
    }

    #[test]
    fn parses_and_validates_prefix_disk_flags_and_env() {
        let def = parse_cli_args(&to_strings(&["--serve"])).expect("default parse");
        assert_eq!(def.prefix_disk_dir, None);
        assert_eq!(def.prefix_disk_max_gib, None);
        assert!(def.cfg.nvme_l2_store.is_none());
        assert_eq!(
            finalize_prefix_disk_config(None, None, None, None).unwrap(),
            None
        );

        let sp = parse_cli_args(&to_strings(&[
            "--serve",
            "--prefix-disk-dir",
            "/mnt/nvme/prefix_l2",
            "--prefix-disk-max-gib",
            "64",
        ]))
        .expect("parse space-separated prefix disk flags");
        assert_eq!(sp.prefix_disk_dir.as_deref(), Some("/mnt/nvme/prefix_l2"));
        assert_eq!(sp.prefix_disk_max_gib, Some(64.0));
        let resolved_sp = finalize_prefix_disk_config(
            sp.prefix_disk_dir.as_deref(),
            sp.prefix_disk_max_gib,
            Some("/env/ignored"),
            Some("8"),
        )
        .expect("CLI overrides env");
        assert_eq!(
            resolved_sp,
            Some(("/mnt/nvme/prefix_l2".to_owned(), 64 * BYTES_PER_GIB))
        );

        let eq = parse_cli_args(&to_strings(&[
            "--serve",
            "--prefix-disk-dir=/nvme/cache",
            "--prefix-disk-max-gib=12.5",
        ]))
        .expect("parse equals prefix disk flags");
        assert_eq!(eq.prefix_disk_dir.as_deref(), Some("/nvme/cache"));
        assert_eq!(eq.prefix_disk_max_gib, Some(12.5));

        // Env fallback when CLI flags are omitted.
        let from_env =
            finalize_prefix_disk_config(None, None, Some(" /nvme/env_l2 "), Some("16"))
                .expect("env fallback");
        assert_eq!(
            from_env,
            Some(("/nvme/env_l2".to_owned(), 16 * BYTES_PER_GIB))
        );

        // Zero budget disables even when dir is provided.
        assert_eq!(
            finalize_prefix_disk_config(Some("/nvme/cache"), Some(0.0), None, None).unwrap(),
            None
        );

        // Fail-closed validation on invalid numbers or missing dir with positive budget.
        assert!(parse_cli_args(&to_strings(&["--serve", "--prefix-disk-max-gib=-1"])).is_err());
        assert!(parse_cli_args(&to_strings(&["--serve", "--prefix-disk-max-gib", "NaN"])).is_err());
        assert!(parse_cli_args(&to_strings(&["--serve", "--prefix-disk-max-gib=abc"])).is_err());
        assert!(finalize_prefix_disk_config(None, Some(32.0), None, None).is_err());
        assert!(finalize_prefix_disk_config(None, None, None, Some("32")).is_err());
        assert!(finalize_prefix_disk_config(None, None, Some("/nvme/cache"), Some("bogus")).is_err());
    }
}
