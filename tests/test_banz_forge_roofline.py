from copy import deepcopy
import json
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import banz_forge as forge


def small_spec():
    return {
        "architecture": {"num_hidden_layers": 2, "hidden_size": 8, "vocab_size": 16},
        "dimensions": {
            "attention": {"num_attention_heads": 2, "num_key_value_heads": 1, "head_dim": 4},
            "ffn": {"dense_intermediate_size": 12, "moe": {
                "n_routed_experts": 8, "num_experts_per_tok": 2,
                "moe_intermediate_size": 4, "expert_weight_dtype": "F8_E4M3",
            }},
        },
        "layer_schedule": {"ffn_moe_layers": [1]},
    }


def test_weight_traffic_and_engine_floors():
    roof = forge.analyze_spec_roofline(small_spec())
    assert roof["dense_bytes_per_layer"] == [384 + 576, 384 + 256]
    assert roof["bytes_per_routed_expert"] == 96
    for b, distinct in ((1, 2), (8, 8), (24, 8)):
        row = roof["batches"][str(b)]
        total = 1600 + 256 + b * 16 + distinct * 96
        assert row["bytes_per_step"] == total
        assert row["floor_a_us"] == pytest.approx(total / 2_450_000)
        assert row["floor_b_us"] == max(row["engine_us"], row["scheduler_us"]) > 0
        assert row["mme_ops"] + row["tpc_ops"] == roof["estimated_launch_count"]
        assert row["rows_per_expert"] == b * 2 / distinct
        assert row["moe_regime"] == ("tpc_mac" if b == 1 else "grouped_mme")


def test_dense_and_incomplete_specs():
    spec = small_spec()
    spec["layer_schedule"]["ffn_moe_layers"] = []
    roof = forge.analyze_spec_roofline(spec)
    assert roof["bytes_per_routed_expert"] == 0
    assert roof["batches"]["24"]["moe_regime"] == "dense"
    assert not forge.analyze_spec_roofline({})["available"]
    with pytest.raises(ValueError):
        forge.check_launch_budget(forge.analyze_spec_roofline({}), 1)


def test_launch_regression_gate():
    roof = forge.analyze_spec_roofline(small_spec())
    cap = roof["launch_count_budget"]
    forge.check_launch_budget(roof, cap)
    for count in (cap + 1, 0, -1, True, 1.5):
        with pytest.raises(ValueError):
            forge.check_launch_budget(roof, count)


def test_all_spec_plans_and_parity_gate(tmp_path, capsys):
    path = ROOT / "models" / "qwen4_35b_a3b.json"
    spec = forge.forge_layouts.load_spec(path)
    roof = forge.analyze_spec_roofline(spec)
    plan = forge.recommend_lever_profile(spec, tp=1)
    assert plan["roofline"] == forge.build_mme_plan(spec, [1])["roofline"] == roof
    assert forge.build_turbo_plan(spec, tp=1)["roofline"] == roof
    assert forge.compute_fp4_weight_plan(spec)["roofline"] == roof
    key = "BANZ_QWEN4_DIRECT_DECODE"
    assert not plan["direct_defaults"]["enabled"]
    assert f"export {key}=" not in plan["deploy_wrapper_sh"]
    receipt = {**plan["direct_defaults"], "passed": True, "compared_tokens": 8,
               "mismatches": 0, "launch_count": roof["estimated_launch_count"]}
    for bad in ({"tp": 4}, {"mismatches": 1}, {"passed": False}, {"compared_tokens": 0},
                {"runner": "other"}, {"spec_sha256": ""}, {"launch_count": roof["launch_count_budget"] + 1}):
        with pytest.raises(ValueError):
            forge.apply_direct_defaults(spec, deepcopy(plan), {**receipt, **bad})
    args = ["lever-plan", str(path), "--tp", "1", "--json"]
    assert forge.main(args + ["--direct-defaults"]) != 0
    assert forge.main(args + ["--launch-count", str(roof["launch_count_budget"] + 1)]) != 0
    capsys.readouterr()
    proof = tmp_path / "parity.json"
    proof.write_text(json.dumps(receipt), encoding="utf-8")
    assert forge.main(args + ["--direct-defaults", "--parity-receipt", str(proof)]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["env_locks"][key] == "1"
    assert f'export {key}="${{{key}:-1}}"' in result["deploy_wrapper_sh"]
    assert forge.DAY1_DSV41_ENV_LEVERS[key]["default"] == "0"
