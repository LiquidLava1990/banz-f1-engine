"""Launch ABI contract: each literal TPC launch in the GLM and the Qwen runner passes the tensors its kernel's main()
takes (by mode where the kernel has a mode SRF) and no more scalars than it declares.

Found 12-16 by builder B8: the native MTP drafter wrote its KV with 4 tensors to the 3-tensor INT4 KV quant kernel,
so the slot table took the packed-output slot and the packed pool took the scale slot.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

TOOLS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS_DIR))

import banz_launch_abi as abi  # noqa: E402

GLM_RUNNER = TOOLS_DIR / "banz_glm53_runner.cpp"
QWEN_RUNNER = TOOLS_DIR / "banz_qwen4_runner.cpp"
KERNEL_DIRS = [TOOLS_DIR.parent / "kernels" / "src", TOOLS_DIR.parent / "tpc_kernels"]
MS_POST = "tensor a, tensor b, tensor c, tensor d, tensor e, tensor ms_out, int mode, int mix"
TABLE_LOAD = '{&k_one, "STEM.o"}'


def _scan(tmp_path: Path, launch: str, signature: str, stem: str = "k_one",
          load: str = TABLE_LOAD) -> tuple[list[str], abi.Coverage]:
    (tmp_path / f"{stem}.c").write_text(f"void main({signature}) {{}}\n", encoding="utf-8")
    runner = tmp_path / "runner.cpp"
    runner.write_text(f"void load() {{ {load.replace('STEM', stem)}; }}\nvoid f() {{ auto p = {launch}; }}\n",
                      encoding="utf-8")
    return abi.launch_abi_scan(runner, [tmp_path])


def _launch(tensors: int, srfs: str = "0u, 0u", fn: str = "make_tpc") -> str:
    return f"{fn}(k_one, {{" + ", ".join(f"t{i}" for i in range(tensors)) + f"}}, {{{srfs}}}, {{1u, 1u, 1u}})"


@pytest.mark.parametrize("runner", [GLM_RUNNER, QWEN_RUNNER], ids=["glm53", "qwen4"])
def test_runner_launches_match_kernel_signatures(runner: Path) -> None:
    findings, coverage = abi.launch_abi_scan(runner, KERNEL_DIRS)
    assert coverage.checked >= 150, f"only {coverage} launches matched a kernel signature: the scan lost the load table"
    assert findings == []


def test_glm53_kv_quant_launch_is_built_in_one_place() -> None:
    src = abi.blank_comments_and_literals(GLM_RUNNER.read_text(encoding="utf-8", errors="replace"))
    sites = [launch.line for launch in abi.literal_launches(src) if launch.kernel_var == "k_kv_quant"]
    assert len(sites) == 1, f"k_kv_quant launches written out at lines {sites}: build them with make_kv_quant_run"


def test_extra_tensor_is_named(tmp_path: Path) -> None:
    findings, coverage = _scan(tmp_path, "make_tpc(k_one, {mk(a, 1), mk(s), mk(p), mk(q)}, {2u, B}, {1u, 1u, 1u})",
                               "tensor in, tensor packed, tensor scales, int tiles, int tokens")
    assert coverage.checked == 1
    assert len(findings) == 1 and "passes 4 tensors" in findings[0] and "takes 3" in findings[0]


SINK_MAIN = "tensor a, tensor b,\n#ifdef SINK\n tensor s, tensor w, tensor r,\n#endif\n float scale, int mode"


def test_ifdef_parameters_follow_the_base_build(tmp_path: Path) -> None:
    """The runners load the base ELF (no -D defines): an #ifdef body of main() is not its ABI (e2 C3e6b, P8's sink
    tensors made the regex count 10 tensors for mla_dsa_attn_decode_bf16, whose base takes 8)."""
    findings, coverage = _scan(tmp_path, _launch(2), SINK_MAIN)
    assert (findings, coverage.checked) == ([], 1)
    findings, _ = _scan(tmp_path, _launch(5), SINK_MAIN)
    assert len(findings) == 1 and "passes 5 tensors" in findings[0] and "takes 2" in findings[0]


def test_ifndef_and_else_bodies_follow_the_base_build(tmp_path: Path) -> None:
    signature = "tensor a,\n#ifndef SINK\n tensor b, tensor c,\n#else\n tensor d,\n#endif\n int mode"
    findings, coverage = _scan(tmp_path, _launch(3, "0u"), signature)
    assert (findings, coverage.checked) == ([], 1)


def test_nested_brackets_comments_and_strings_count_once(tmp_path: Path) -> None:
    launch = ('make_tpc(k_one, {mk(a, {1, 2}), /* x, y */ mk(b, "u, (v"), // c, d\n mk(c)}, {1u}, '
              '{1u, 1u, 1u})')
    findings, coverage = _scan(tmp_path, launch, "tensor x, // in, (out\n tensor y, tensor z, int n")
    assert (findings, coverage.checked) == ([], 1)


@pytest.mark.parametrize("mode,tensors,ok", [
    ("3u", 6, True), ("3u", 5, False), ("(uint32_t)3", 5, False), ("0u", 5, True), ("2", 6, True),
    ("0u", 4, False), ("1u", 7, False), ("mode_var", 5, True), ("mode_var", 6, True), ("mode_var", 4, False),
])
def test_mode_srf_decides_the_tensor_count(tmp_path: Path, mode: str, tensors: int, ok: bool) -> None:
    findings, coverage = _scan(tmp_path, _launch(tensors, f"{mode}, 0u"), MS_POST, stem="mhc_ms_post_bf16")
    assert coverage.checked == 1 and (findings == []) == ok, findings
    if not ok and mode.endswith(("3", "3u")):
        assert "mode 3 takes 6" in findings[0]


def test_more_scalars_than_main_declares_is_named(tmp_path: Path) -> None:
    findings, coverage = _scan(tmp_path, _launch(2, "1u, 2u, 3u"), "tensor a, tensor b, int x, float y")
    assert coverage.checked == 1
    assert len(findings) == 1 and "passes 3 scalars, main() takes 2" in findings[0]


@pytest.mark.parametrize("load", [
    TABLE_LOAD,
    '{&k_one, qwen4_tpc_dir + "/STEM.o", "STEM"}',
    'add_opt(&k_one, dir + "/STEM.o", "STEM", &has)',
    'add_opt_multi(&k_one, "", "STEM.o", "STEM", &has)',
    'add_opt_multi(&k_one, p3_override_path, "STEM.o", "STEM", &has)',
], ids=["glm_table", "qwen_table", "add_opt", "add_opt_multi", "add_opt_multi_override"])
def test_runner_load_forms_bind_the_kernel(tmp_path: Path, load: str) -> None:
    findings, coverage = _scan(tmp_path, _launch(4, "0u", fn="make_tpc_params"), "tensor a, tensor b, tensor c, int n",
                               load=load)
    assert coverage.checked == 1 and len(findings) == 1 and "passes 4 tensors" in findings[0]


def test_coverage_counts_what_the_scan_could_not_check(tmp_path: Path) -> None:
    one = _launch(1, "0u")
    launch = f"{one}; auto q = make_tpc(k_one, list, {{0u}}, g); auto r = {one.replace('k_one', 'k_two')}"
    findings, coverage = _scan(tmp_path, launch, "tensor a, int n")
    assert findings == []
    assert coverage == abi.Coverage(checked=1, skipped_not_literal=1, skipped_unknown_kernel=1)
