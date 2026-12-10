#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Unit tests for Opus Deep Audit #1 fixes in tools/check_default_profile.py.

Covers:
  - P2-3: fail closed whenever any required policy-lock key is missing, null, or malformed.
  - P1-3: deploy-wrapper (`deploy/*.sh`) parser, spec/expected drift detection, prerequisite
    checks, policy-lock bypass detection, and `--binary` probe flag pass-through.
  - P1-4: explicit audit surfacing for derived BF16 KV dequant buffers (`incr_kv_deq=on`
    without `--no-kv-deq-buf`), `--strict-derived-kv`, and `--allow-derived-kv-dequant`.
  - P1-2: GLM `adaptive_spec_depth=False` & `prmoe_f8mac_grp=False` live expectations plus
    unread `runner_levers` block detection on the real repository (without mutating models/
    or deploy/).
"""
from __future__ import annotations

import json
import os
import stat
import sys
from pathlib import Path

import pytest

TOOLS_DIR = Path(__file__).resolve().parent
REPO_ROOT = TOOLS_DIR.parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import check_default_profile as cdp  # noqa: E402


def _fmt_cpp_field(rf: str, exp: object) -> str:
    if isinstance(exp, bool):
        return f"    bool {rf} = {'true' if exp else 'false'};"
    if isinstance(exp, int):
        return f"    uint32_t {rf} = {exp}u;"
    return f'    std::string {rf} = "{exp}";'


def _make_synthetic_repo(root: Path, *, with_runner_levers_reader: bool = True) -> None:
    (root / "engine" / "src").mkdir(parents=True, exist_ok=True)
    (root / "models").mkdir(parents=True, exist_ok=True)
    (root / "tools").mkdir(parents=True, exist_ok=True)
    (root / "deploy").mkdir(parents=True, exist_ok=True)

    # Copy real canonical speed_levers.cpp catalog definition cleanly (read-only).
    (root / "engine" / "src" / "speed_levers.cpp").write_text(
        (REPO_ROOT / "engine" / "src" / "speed_levers.cpp").read_text(encoding="utf-8"),
        encoding="utf-8",
        newline="\n",
    )

    qwen_levers: dict[str, object] = {
        k: exp for k, _rf, exp, _grp, _chk in cdp.QWEN4_EXPECTED_LEVERS
    }
    qwen_levers.update(
        {
            "sub4_weight_unpack": "off",
            "fp6_weight_unpack": "off",
            "enforce_4bit_kv_policy": True,
            "dynamic_edma_wd_ctxt": False,
            "kv_mode": "int4",
            "preserve_thinking": True,
            "reasoning_effort": "high",
            "drafter_mode": "dflash2",
            "cascade_prefix_attn": True,
            "fused_hc_pre_mix": False,
        }
    )
    qwen_spec = {
        "schema_version": 1,
        "model_id": "qwen4-35b-a3b",
        "kv_cache": {"dtype": "int4_symmetric_group32", "block_tokens": 128},
        "levers": qwen_levers,
        "runner_levers": {
            "mme_moe_scale_mode": "sram_bf16",
            "swz_f8": False,
            "prmoe_f8mac": True,
        },
    }
    (root / "models" / "qwen4_35b_a3b.json").write_text(
        json.dumps(qwen_spec, indent=2), encoding="utf-8", newline="\n"
    )

    qwen_fields = "\n".join(
        _fmt_cpp_field(rf, exp)
        for _k, rf, exp, _g, _c in cdp.QWEN4_EXPECTED_LEVERS
        if rf
    )
    reader_stub = 'const char* kKey = "runner_levers";\n' if with_runner_levers_reader else ""
    qwen_cpp = (
        f"{reader_stub}"
        "struct EngineLevers {\n"
        f"{qwen_fields}\n"
        "    bool preserve_thinking = true;\n"
        "    banz::Sub4WeightUnpack sub4_weight_unpack = banz::Sub4WeightUnpack::Off;\n"
        "    banz::Fp6WeightUnpack fp6_weight_unpack = banz::Fp6WeightUnpack::Off;\n"
        "};\n"
    )
    (root / "tools" / "banz_qwen4_runner.cpp").write_text(qwen_cpp, encoding="utf-8", newline="\n")
    (root / "tools" / "banz_qwen4_tp_runner.cpp").write_text(qwen_cpp, encoding="utf-8", newline="\n")

    glm_levers: dict[str, object] = {
        k: exp for k, _rf, exp, _grp, _chk in cdp.GLM53_EXPECTED_LEVERS
    }
    glm_levers.update(
        {
            "sub4_weight_unpack": "off",
            "fp6_weight_unpack": "off",
            "enforce_4bit_kv_policy": True,
            "dynamic_edma_wd_ctxt": False,
            "kv_mode": "int4",
            "preserve_thinking": True,
            "reasoning_effort": "high",
            "drafter_mode": "dflash2",
            "direct_scaleup_nic": False,
        }
    )
    glm_spec = {
        "schema_version": 1,
        "model_id": "glm-5.3-flash",
        "kv_cache": {"dtype": "int4_symmetric_group32", "block_tokens": 128},
        "levers": glm_levers,
    }
    (root / "models" / "glm53_flash.json").write_text(
        json.dumps(glm_spec, indent=2), encoding="utf-8", newline="\n"
    )
    glm_fields = "\n".join(
        _fmt_cpp_field(rf, exp)
        for _k, rf, exp, _g, _c in cdp.GLM53_EXPECTED_LEVERS
        if rf
    )
    glm_cpp = (
        "struct EngineLevers {\n"
        f"{glm_fields}\n"
        "    bool clear_thinking = false;\n"
        "};\n"
    )
    (root / "tools" / "banz_glm53_runner.cpp").write_text(glm_cpp, encoding="utf-8", newline="\n")


def _write_fake_runner(tmp_path: Path, name: str, py_code: str) -> Path:
    py_file = tmp_path / f"{name}.py"
    py_file.write_text(py_code, encoding="utf-8", newline="\n")
    if os.name == "nt":
        cmd = tmp_path / f"{name}.cmd"
        cmd.write_text(f'@echo off\r\n"{sys.executable}" "{py_file}" %*\r\n', encoding="utf-8")
        return cmd
    sh = tmp_path / name
    sh.write_text(f'#!/bin/sh\nexec "{sys.executable}" "{py_file}" "$@"\n', encoding="utf-8", newline="\n")
    sh.chmod(sh.stat().st_mode | stat.S_IXUSR)
    return sh


def test_p2_3_missing_required_policy_lock_keys_fail_closed(tmp_path: Path):
    """Deleting ANY required policy-lock key MUST fail closed (strict_pass=False, rc=1)."""
    _make_synthetic_repo(tmp_path)
    # Baseline without deploy wrappers passes strictly.
    assert cdp.main(["--repo-root", str(tmp_path), "--strict", "--format", "json"]) == 0

    spec_p = tmp_path / "models" / "qwen4_35b_a3b.json"
    orig = json.loads(spec_p.read_text(encoding="utf-8"))

    required_lever_keys = (
        "sub4_weight_unpack",
        "fp6_weight_unpack",
        "enforce_4bit_kv_policy",
        "kv_mode",
        "dynamic_edma_wd_ctxt",
        "preserve_thinking",
        "reasoning_effort",
    )
    for key in required_lever_keys:
        mut = json.loads(json.dumps(orig))
        del mut["levers"][key]
        spec_p.write_text(json.dumps(mut), encoding="utf-8", newline="\n")
        rep = cdp.run_default_profile_check(tmp_path, ["qwen4_35b_a3b"])
        assert rep["summary"]["strict_pass"] is False, f"missing levers.{key} must fail strict"
        assert rep["summary"]["policy_locks_failed"] >= 1, f"missing levers.{key} must fail lock"
        failed_obs = [lk["observed"] for lk in rep["policy_locks"] if not lk["ok"]]
        assert any("MISSING" in obs for obs in failed_obs), (key, failed_obs)
        assert cdp.main(
            ["--repo-root", str(tmp_path), "--models", "qwen4_35b_a3b", "--strict", "--format", "json"]
        ) == 1

    # Missing kv_cache.dtype fails closed.
    mut = json.loads(json.dumps(orig))
    del mut["kv_cache"]["dtype"]
    spec_p.write_text(json.dumps(mut), encoding="utf-8", newline="\n")
    rep_kv = cdp.run_default_profile_check(tmp_path, ["qwen4_35b_a3b"])
    assert rep_kv["summary"]["policy_locks_failed"] >= 1

    # Null override inside runner_levers fails closed.
    for rkey in ("enforce_4bit_kv_policy", "dynamic_edma_wd_ctxt", "preserve_thinking", "clear_thinking"):
        mut = json.loads(json.dumps(orig))
        mut["runner_levers"][rkey] = None
        spec_p.write_text(json.dumps(mut), encoding="utf-8", newline="\n")
        rep_rn = cdp.run_default_profile_check(tmp_path, ["qwen4_35b_a3b"])
        assert rep_rn["summary"]["policy_locks_failed"] >= 1, f"null runner_levers.{rkey} must fail"

    # Malformed non-dict runner_levers fails closed.
    mut = json.loads(json.dumps(orig))
    mut["runner_levers"] = ["bad"]
    spec_p.write_text(json.dumps(mut), encoding="utf-8", newline="\n")
    rep_bad_rl = cdp.run_default_profile_check(tmp_path, ["qwen4_35b_a3b"])
    assert rep_bad_rl["summary"]["policy_locks_failed"] >= 1


def test_p1_3_deploy_wrapper_parity_and_binary_flag_passthrough(tmp_path: Path):
    """Wrapper parser resolves env defaults, catches drift, and forwards flags to --binary."""
    _make_synthetic_repo(tmp_path)

    # Explicit --check-deploy-wrappers fails closed when wrapper file is absent.
    rc_missing = cdp.main(
        [
            "--repo-root",
            str(tmp_path),
            "--models",
            "qwen4_35b_a3b",
            "--check-deploy-wrappers",
            "--strict",
            "--format",
            "json",
        ]
    )
    assert rc_missing == 1

    wrap_p = tmp_path / "deploy" / "qwen4_nodea_runner_wrap.sh"
    wrap_p.write_text(
        "#!/usr/bin/env bash\n"
        "set -euo pipefail\n"
        'MOD="${BANZ_QWEN4_MODULE:?must set}"\n'
        'DRAFTER="${BANZ_QWEN4_DRAFTER:-dflash2}"\n'
        'ADAPT="${BANZ_ADAPT:-on}"\n'
        "exec /opt/bin/banz_qwen4_runner \\\n"
        '  --module "${MOD}" \\\n'
        "  --moe-scale-mode sram_bf16 \\\n"
        "  --prefill-chunk 1024 \\\n"
        "  --no-kv-deq-buf \\\n"
        "  --lever cascade_prefix_attn=on \\\n"
        '  --lever drafter_mode="${DRAFTER}" \\\n'
        '  --lever adaptive_spec_depth="${ADAPT}" \\\n'
        "  --lever fused_hc_pre_mix=off \\\n"
        '  "$@"\n',
        encoding="utf-8",
        newline="\n",
    )
    parsed = cdp.parse_deploy_wrapper(wrap_p)
    assert parsed.binary == "/opt/bin/banz_qwen4_runner"
    assert parsed.cli_flags["no_kv_deq_buf"] is True
    assert parsed.cli_flags["prefill_chunk"] == 1024
    assert parsed.cli_flags["moe_scale_mode"] == "sram_bf16"
    assert parsed.levers["drafter_mode"] == "dflash2"
    assert parsed.levers["adaptive_spec_depth"] is True
    assert "--no-kv-deq-buf" in parsed.binary_probe_args
    assert "--lever" in parsed.binary_probe_args
    assert "adaptive_spec_depth=on" in parsed.binary_probe_args

    # Matching wrapper passes strictly with 0 KV warnings.
    rep_ok = cdp.run_default_profile_check(tmp_path, ["qwen4_35b_a3b"])
    assert rep_ok["summary"]["strict_pass"] is True, rep_ok
    assert rep_ok["summary"]["wrapper_checks_failed"] == 0
    assert rep_ok["summary"]["kv_policy_warnings"] == 0

    # Binary probe receives forwarded wrapper `--lever` flags!
    argv_dump = tmp_path / "seen_argv.json"
    fake_bin = _write_fake_runner(
        tmp_path,
        "banz_qwen4_runner",
        f"""
import json, sys
open({str(argv_dump)!r}, "w", encoding="utf-8").write(json.dumps(sys.argv[1:]))
out = {{
    "levers": {{
        "prepared_chain": True,
        "enable_epoch_snapshot": True,
        "mme_prefill_flash_attn": True,
        "slim_decode_swiglu_elf": True,
        "slim_decode_splitkv_short": True,
        "adaptive_spec_depth": True,
        "prompt_lookup_spec": True,
        "decode_compact_elfs": True,
        "fused_hc_post_norm": True,
        "prmoe_swz_f8": False,
        "prmoe_f8mac": True,
        "prmoe_fp8_act": True,
        "splitkv_int4_inline": True,
        "qo_side_fwht": True,
        "sub4_weight_unpack": "off",
        "fp6_weight_unpack": "off",
        "enforce_4bit_kv_policy": True,
        "dynamic_edma_wd_ctxt": False,
        "preserve_thinking": True,
        "reasoning_effort": "high",
    }}
}}
print(json.dumps(out))
""",
    )
    rep_bin = cdp.run_default_profile_check(
        tmp_path, ["qwen4_35b_a3b"], binaries={"qwen4_35b_a3b": [fake_bin]}
    )
    assert rep_bin["summary"]["strict_pass"] is True, rep_bin["binary_checks"]
    seen_argv = json.loads(argv_dump.read_text(encoding="utf-8"))
    assert "--no-kv-deq-buf" in seen_argv
    assert "--moe-scale-mode" in seen_argv and "sram_bf16" in seen_argv
    assert "--prefill-chunk" in seen_argv and "1024" in seen_argv
    assert "cascade_prefix_attn=on" in seen_argv
    assert "drafter_mode=dflash2" in seen_argv

    # --no-wrapper-binary-args suppresses forwarding cleanly.
    argv_dump.unlink()
    rc_nofwd = cdp.main(
        [
            "--repo-root",
            str(tmp_path),
            "--models",
            "qwen4_35b_a3b",
            "--binary",
            f"qwen4_35b_a3b={fake_bin}",
            "--no-wrapper-binary-args",
            "--strict",
            "--format",
            "json",
        ]
    )
    assert rc_nofwd == 0
    seen_nofwd = json.loads(argv_dump.read_text(encoding="utf-8"))
    assert "cascade_prefix_attn=on" not in seen_nofwd

    # Drifting wrapper (`cascade_prefix_attn=off`, lossy `--moe-scale-mode c2`, dead
    # `c5_shared_m64_verify=on` without `--tpc-dir`, policy bypass `kv_mode=bf16`) caught!
    wrap_p.write_text(
        "#!/usr/bin/env bash\n"
        "exec /opt/bin/banz_qwen4_runner \\\n"
        "  --moe-scale-mode c2 \\\n"
        "  --lever cascade_prefix_attn=off \\\n"
        "  --lever c5_shared_m64_verify=on \\\n"
        "  --lever fused_hc_pre_mix=on \\\n"
        "  --lever kv_mode=bf16 \\\n"
        '  "$@"\n',
        encoding="utf-8",
        newline="\n",
    )
    rep_drift = cdp.run_default_profile_check(tmp_path, ["qwen4_35b_a3b"])
    assert rep_drift["summary"]["strict_pass"] is False
    failed_items = {wc["item"] for wc in rep_drift["wrapper_checks"] if not wc["ok"]}
    assert {
        "--moe-scale-mode",
        "--lever cascade_prefix_attn",
        "--lever c5_shared_m64_verify",
        "--lever fused_hc_pre_mix",
    } <= failed_items
    assert any(
        (not lk["ok"]) and lk["scope"].startswith("wrapper:") and "kv_mode" in lk["lock_name"]
        for lk in rep_drift["policy_locks"]
    )
    # --no-check-deploy-wrappers opts out cleanly.
    assert (
        cdp.main(
            [
                "--repo-root",
                str(tmp_path),
                "--models",
                "qwen4_35b_a3b",
                "--no-check-deploy-wrappers",
                "--strict",
                "--format",
                "json",
            ]
        )
        == 0
    )


def test_p1_4_derived_bf16_kv_dequant_buffer_audit_warning_strict_and_waiver(tmp_path: Path):
    """Derived BF16 KV dequant buffer (`incr_kv_deq=on` without `--no-kv-deq-buf`) is surfaced."""
    _make_synthetic_repo(tmp_path)
    wrap_p = tmp_path / "deploy" / "qwen4_nodea_runner_wrap.sh"
    wrap_p.write_text(
        "#!/usr/bin/env bash\n"
        "exec /opt/bin/banz_qwen4_runner \\\n"
        "  --moe-scale-mode sram_bf16 \\\n"
        "  --prefill-chunk 1024 \\\n"
        "  --lever incr_kv_deq=on \\\n"
        '  "$@"\n',
        encoding="utf-8",
        newline="\n",
    )
    # Default mode: visible WARNING at 20.0 b/e effective total, rendered in Markdown.
    rep_warn = cdp.run_default_profile_check(tmp_path, ["qwen4_35b_a3b"])
    assert rep_warn["summary"]["kv_policy_warnings"] == 1
    assert rep_warn["summary"]["audit_warnings_failed"] == 0
    kv_item = rep_warn["kv_policy_audit"][0]
    assert kv_item["code"] == "kv_4bit_policy:derived_bf16_dequant_buffer"
    assert kv_item["severity"] == "WARNING"
    assert kv_item["effective_kv_bits"] == 20.0
    md = cdp.render_markdown(rep_warn)
    assert "derived_bf16_dequant_buffer" in md and "20.0" in md

    # --strict-derived-kv promotes unwaived derived BF16 dequant buffer to strict FAIL (rc=1).
    rc_strict_kv = cdp.main(
        [
            "--repo-root",
            str(tmp_path),
            "--models",
            "qwen4_35b_a3b",
            "--strict-derived-kv",
            "--strict",
            "--format",
            "json",
        ]
    )
    assert rc_strict_kv == 1

    # --allow-derived-kv-dequant records explicit owner waiver cleanly.
    rep_waived = cdp.run_default_profile_check(
        tmp_path, ["qwen4_35b_a3b"], allow_derived_kv_dequant=True
    )
    assert rep_waived["summary"]["kv_policy_warnings"] == 0
    assert rep_waived["summary"]["strict_pass"] is True
    assert rep_waived["kv_policy_audit"][0]["severity"] == "WAIVED"
    assert rep_waived["kv_policy_audit"][0]["waived"] is True

    # Contradictory incr_kv_deq=on + --no-kv-deq-buf also emits a visible WARNING.
    wrap_p.write_text(
        "#!/usr/bin/env bash\n"
        "exec /opt/bin/banz_qwen4_runner --no-kv-deq-buf --lever incr_kv_deq=on\n",
        encoding="utf-8",
        newline="\n",
    )
    rep_contra = cdp.run_default_profile_check(tmp_path, ["qwen4_35b_a3b"])
    assert rep_contra["kv_policy_audit"][0]["code"] == (
        "kv_4bit_policy:contradictory_incr_kv_deq_and_no_deq_buf"
    )


def test_p1_2_unread_runner_levers_detector_and_real_repo_mismatches(tmp_path: Path):
    """Verify synthetic unread runner_levers detection + real-repo Audit #1 P1-2, P1-3, P1-4."""
    # 1) Deterministic synthetic proof: non-empty runner_levers without a C++ parser FAILS
    #    (even if a comment mentions "runner_levers"!).
    unread_repo = tmp_path / "unread"
    _make_synthetic_repo(unread_repo, with_runner_levers_reader=False)
    qcpp = unread_repo / "tools" / "banz_qwen4_runner.cpp"
    qcpp.write_text('// TODO: parse "runner_levers"\n' + qcpp.read_text(encoding="utf-8"), encoding="utf-8", newline="\n")
    rep_un = cdp.run_default_profile_check(unread_repo, ["qwen4_35b_a3b"])
    assert rep_un["summary"]["strict_pass"] is False
    un_gaps = {c["lever"] for c in rep_un["profile_checks"] if not c["ok"]}
    assert "__runner_levers_reader__" in un_gaps

    # With a real C++ `"runner_levers"` string literal, __runner_levers_reader__ passes cleanly.
    read_repo = tmp_path / "readable"
    _make_synthetic_repo(read_repo, with_runner_levers_reader=True)
    rep_rd = cdp.run_default_profile_check(read_repo, ["qwen4_35b_a3b"])
    assert rep_rd["summary"]["strict_pass"] is True

    # Deterministic synthetic P1-2 contradiction: GLM levers.prmoe_grp8_decode=False vs runner_levers.prmoe_f8mac_grp=True.
    contra_repo = tmp_path / "contra_glm"
    _make_synthetic_repo(contra_repo)
    gcpp = contra_repo / "tools" / "banz_glm53_runner.cpp"
    gcpp.write_text('const char* kKey = "runner_levers";\n' + gcpp.read_text(encoding="utf-8"), encoding="utf-8", newline="\n")
    gsp = contra_repo / "models" / "glm53_flash.json"
    gs = json.loads(gsp.read_text(encoding="utf-8"))
    gs["levers"].pop("prmoe_f8mac_grp", None)
    gs["levers"]["prmoe_grp8_decode"] = False
    gs["runner_levers"] = {"prmoe_f8mac_grp": True}
    gsp.write_text(json.dumps(gs), encoding="utf-8", newline="\n")
    rep_cg = cdp.run_default_profile_check(contra_repo, ["glm53_flash"])
    cg_gaps = {c["lever"]: c for c in rep_cg["profile_checks"] if not c["ok"]}
    assert "prmoe_f8mac_grp" in cg_gaps
    assert "runner_levers.prmoe_f8mac_grp=True" in cg_gaps["prmoe_f8mac_grp"]["reason"]

    # 2) Reconciled real repo: 25/25 policy locks, 40/40 deploy wrapper parity (incl. Wave-5/6/7/8), 0 spec JSON diffs!
    glm_exp = {k: exp for k, _rf, exp, _g, _c in cdp.GLM53_EXPECTED_LEVERS}
    assert glm_exp["adaptive_spec_depth"] is False
    assert glm_exp["prmoe_f8mac_grp"] is False

    rep = cdp.run_default_profile_check(REPO_ROOT, ["glm53_flash", "qwen4_35b_a3b"])
    assert rep["summary"]["policy_locks_total"] == 25
    assert rep["summary"]["policy_locks_failed"] == 0
    assert rep["summary"]["wrapper_checks_total"] == 70
    assert rep["summary"]["wrapper_checks_failed"] == 0, rep["wrapper_checks"]
    wmap = {(c["model"], c["item"]): c["wrapper_value"] for c in rep["wrapper_checks"]}
    assert wmap[("glm53_flash", "--lever prefill_interleave_slice")] == 1024
    assert wmap[("glm53_flash", "--lever dsa_mme_prefill")] is True
    assert wmap[("glm53_flash", "--lever dsa_mme_skip_empty")] is False
    assert wmap[("glm53_flash", "--lever prmoe_gu_swiglu_fp8")] is True
    assert wmap[("glm53_flash", "--lever kda_wy_hilo_fp32")] is False
    assert wmap[("glm53_flash", "--lever kda_wy_shared_tmpl")] is False
    assert wmap[("glm53_flash", "--lever kda_wy_f32_io")] is False
    assert wmap[("glm53_flash", "--lever df2_draft_fused_kernel")] is True
    assert wmap[("glm53_flash", "--lever system_prefix_checkpoint")] is True
    assert wmap[("glm53_flash", "--lever batch16_qabs_oabs_mme")] is True
    assert wmap[("glm53_flash", "--lever mhc_sink_norm_f8")] is False
    assert wmap[("qwen4_35b_a3b", "--prefill-chunk")] == 0
    assert wmap[("qwen4_35b_a3b", "--lever prefill_fa_bf16_shadow")] is True
    assert wmap[("qwen4_35b_a3b", "--lever prefill_chunk_2048")] is True
    assert wmap[("qwen4_35b_a3b", "--lever prmoe_gu_swiglu_fp8")] is True
    assert wmap[("qwen4_35b_a3b", "--lever df2_draft_fused_kernel")] is True
    assert wmap[("qwen4_35b_a3b", "--lever df2_draft_fused_norm")] is False
    assert wmap[("qwen4_35b_a3b", "--lever df2_early_ov_fused")] is True
    assert wmap[("qwen4_35b_a3b", "--lever hc_pre_mix_t8")] is False
    assert wmap[("qwen4_35b_a3b", "--lever df2_topk_merge_oncard")] is False
    assert wmap[("qwen4_35b_a3b", "--lever prefill_fused_ops")] is False
    assert wmap[("qwen4_35b_a3b", "--lever prefill_pool_trim")] is False
    assert wmap[("qwen4_35b_a3b", "--lever system_prefix_checkpoint")] is True

    # Synthetic regression guard: `--prefill-chunk 0` MUST fail unless `prefill_chunk_2048=on`.
    pc0_bad = tmp_path / "pc0_bad.sh"
    pc0_bad.write_text(
        "#!/usr/bin/env bash\nexec /bin/banz_qwen4_runner --prefill-chunk 0 --lever mme_prefill_flash_attn=on\n",
        encoding="utf-8",
        newline="\n",
    )
    qspec = json.loads((REPO_ROOT / "models" / "qwen4_35b_a3b.json").read_text(encoding="utf-8"))
    pc0_checks, _, _ = cdp._evaluate_deploy_wrapper(
        "qwen4_35b_a3b",
        cdp.parse_deploy_wrapper(pc0_bad),
        qspec,
        cdp.QWEN4_EXPECTED_LEVERS,
    )
    pc0_row = next(c for c in pc0_checks if c.item == "--prefill-chunk")
    assert pc0_row.ok is False and "prefill_chunk_2048=on" in pc0_row.reason, pc0_row

    # Every model-spec JSON value matches canonical expected live defaults.
    for chk in rep["profile_checks"]:
        assert type(chk["spec_value"]) is type(chk["expected"]) and chk["spec_value"] == chk["expected"], chk
        assert "runner_levers." not in chk["reason"], chk

    # Qwen4 passes --strict 100% (0 profile gaps, 0 wrapper drifts).
    qwen_gaps = [c for c in rep["profile_checks"] if c["model"] == "qwen4_35b_a3b" and not c["ok"]]
    assert qwen_gaps == []
    assert cdp.main(["--repo-root", str(REPO_ROOT), "--models", "qwen4_35b_a3b", "--strict", "--format", "json"]) == 0

    # Any remaining GLM profile gap may ONLY come from untouched C++ struct defaults (until GLM runner flips them).
    for c in rep["profile_checks"]:
        if c["model"] == "glm53_flash" and not c["ok"]:
            assert c["lever"] in ("adaptive_spec_depth", "prmoe_f8mac_grp"), c
            assert "banz_glm53_runner.cpp." in c["reason"], c

    # Wave-9 strict mode removes global --allow-experimental from GLM wrapper; remaining 3 audit warnings stay visible.
    warn_codes = {(w["model"], w["code"]) for w in rep["audit_warnings"]}
    assert ("qwen4_35b_a3b", "kv_4bit_policy:derived_bf16_dequant_buffer") in warn_codes
    assert ("glm53_flash", "deploy:global_allow_experimental") not in warn_codes
    assert ("glm53_flash", "deploy:spec_slots_below_max_seqs") in warn_codes
    assert ("qwen4_35b_a3b", "deploy:skip_crc") in warn_codes
