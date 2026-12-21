#!/usr/bin/env python3
"""Unit and integration tests for tools/banz_limbo_gate.py."""

from __future__ import annotations

import datetime as dt
import json
from pathlib import Path
import sys

import pytest

TOOLS_DIR = Path(__file__).resolve().parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import banz_limbo_gate as gate  # noqa: E402


def _write(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def _make_clean_repo(root: Path) -> Path:
    """Create a minimal synthetic banz-f1 repo with zero limbo items."""
    # 1. TPC kernel wired via CMakeLists.txt + layouts + engine/src
    _write(root / "kernels" / "src" / "banz_live_kern.c", "void main(void) {}\n")
    _write(
        root / "CMakeLists.txt",
        "banz_decode_object(banz_live_kern)\n",
    )
    _write(
        root / "engine" / "src" / "kernel_arg_layouts.inc",
        'static const LayoutRow kGeneratedLayouts[] = {\n'
        '    {"banz_live_kern", "kernels/src/banz_live_kern.c:1", "", ""},\n'
        '};\n',
    )
    _write(
        root / "engine" / "src" / "driver.cpp",
        '#include <cstdlib>\n'
        'void run() {\n'
        '    const char* k = "banz_live_kern";\n'
        '    const char* v = std::getenv("BANZ_LIVE_FLAG");\n'
        '    (void)k; (void)v;\n'
        '}\n',
    )

    # 2. Rust server modules wired via lib.rs + http_server.rs/main.rs
    _write(
        root / "server" / "src" / "lib.rs",
        "pub mod http_server;\n"
        "pub mod runner_bridge;\n"
        "pub mod wired_mod;\n"
        "#[cfg(test)]\n"
        "mod unit_hook_tests;\n",
    )
    _write(
        root / "server" / "src" / "main.rs",
        "use banz_f1_server::http_server;\n"
        "fn main() { http_server::serve(); }\n",
    )
    _write(
        root / "server" / "src" / "http_server.rs",
        "use crate::runner_bridge;\n"
        "use crate::wired_mod;\n"
        "pub fn serve() { runner_bridge::ping(); wired_mod::go(); }\n",
    )
    _write(
        root / "server" / "src" / "runner_bridge.rs",
        "pub fn ping() {}\n",
    )
    _write(
        root / "server" / "src" / "wired_mod.rs",
        "pub fn go() {}\n",
    )
    _write(
        root / "server" / "src" / "unit_hook_tests.rs",
        "#[test] fn ok() {}\n",
    )

    # 3. C++ runner driver headers (direct + transitive)
    _write(
        root / "tools" / "banz_dsv41_runner.cpp",
        '#include "banz_dsv41_session.hpp"\n'
        'int main() { return 0; }\n',
    )
    _write(
        root / "tools" / "banz_dsv41_session.hpp",
        '#include "banz_dsv41_helper.hpp"\n',
    )
    _write(
        root / "tools" / "banz_dsv41_helper.hpp",
        '#include "banz_dsv41_leaf.hpp"\n',
    )
    _write(
        root / "tools" / "banz_dsv41_leaf.hpp",
        "inline int leaf() { return 1; }\n",
    )

    # 4. Env levers tracked in deploy/*/best_config.env and tools/banz_forge.py
    _write(
        root / "deploy" / "dsv41" / "best_config.env",
        'export BANZ_LIVE_FLAG="${BANZ_LIVE_FLAG:-1}"\n',
    )
    _write(
        root / "tools" / "banz_forge.py",
        'TRACKED = ["BANZ_FORGE_FLAG"]\n',
    )
    return root


# ---------------------------------------------------------------------------
# Category 1: TPC Kernels
# ---------------------------------------------------------------------------


def test_tpc_kernels_classification_and_variants(tmp_path: Path) -> None:
    repo = _make_clean_repo(tmp_path)

    # Variant-backed live kernel (compiled via banz_decode_variant, called by alias)
    _write(repo / "kernels" / "src" / "banz_variant_src.c", "void main(void) {}\n")
    # Forge-backed live kernel
    _write(repo / "kernels" / "src" / "banz_forge_only_live.c", "void main(void) {}\n")
    # Registered in CMake + layouts, mentioned ONLY in a C++ comment -> REGISTERED_ONLY
    _write(repo / "kernels" / "src" / "banz_comment_only.c", "void main(void) {}\n")
    # Called in C++ and built, but missing kernel_arg_layouts.inc -> REGISTERED_ONLY
    _write(repo / "kernels" / "src" / "banz_no_layout.c", "void main(void) {}\n")
    # Completely unreferenced -> ORPHAN_LIMBO
    _write(repo / "kernels" / "src" / "banz_total_orphan.c", "void main(void) {}\n")

    _write(
        repo / "CMakeLists.txt",
        "banz_decode_object(banz_live_kern)\n"
        "banz_decode_variant(banz_variant_alias banz_variant_src -DFOO=1)\n"
        "banz_decode_object(banz_comment_only)\n"
        "banz_decode_object(banz_no_layout)\n",
    )
    _write(
        repo / "tools" / "banz_forge.py",
        'KERNELS = ["banz_forge_only_live"]\n',
    )
    _write(
        repo / "engine" / "src" / "kernel_arg_layouts.inc",
        'static const LayoutRow kGeneratedLayouts[] = {\n'
        '    {"banz_live_kern", "kernels/src/banz_live_kern.c:1", "", ""},\n'
        '    {"banz_variant_src", "kernels/src/banz_variant_src.c:1", "", ""},\n'
        '    {"banz_forge_only_live", "kernels/src/banz_forge_only_live.c:1", "", ""},\n'
        '    {"banz_comment_only", "kernels/src/banz_comment_only.c:1", "", ""},\n'
        '};\n',
    )
    _write(
        repo / "tools" / "banz_qwen4_runner.cpp",
        "// banz_comment_only is NOT called here\n"
        'const char* a = "banz_variant_alias";\n'
        'const char* b = "banz_forge_only_live";\n'
        'const char* c = "banz_no_layout";\n',
    )

    report = gate.run_audit(repo, use_quarantine=False)
    by_name = {i["name"]: i for i in report["categories"]["tpc_kernels"]}

    assert by_name["banz_live_kern"]["status"] == "WIRED_LIVE"
    assert by_name["banz_variant_src"]["status"] == "WIRED_LIVE"
    assert by_name["banz_variant_src"]["matched_aliases"] == ["banz_variant_alias"]
    assert by_name["banz_forge_only_live"]["status"] == "WIRED_LIVE"
    assert by_name["banz_forge_only_live"]["in_forge"] is True
    assert by_name["banz_forge_only_live"]["in_cmake"] is False

    assert by_name["banz_comment_only"]["status"] == "REGISTERED_ONLY"
    assert by_name["banz_comment_only"]["in_cpp"] is False
    assert by_name["banz_no_layout"]["status"] == "REGISTERED_ONLY"
    assert "kernel_arg_layouts.inc" in by_name["banz_no_layout"]["missing"]
    assert by_name["banz_total_orphan"]["status"] == "ORPHAN_LIMBO"

    tk = report["summary"]["tpc_kernels"]
    assert tk["wired_live"] == 3
    assert tk["registered_only"] == 2
    assert tk["orphan_limbo"] == 1
    assert tk["unexempted_limbo"] == 3


# ---------------------------------------------------------------------------
# Category 2: Rust Server Modules
# ---------------------------------------------------------------------------


def test_rust_modules_classification(tmp_path: Path) -> None:
    repo = _make_clean_repo(tmp_path)

    # Re-exported in lib.rs AND imported via re-exported symbol in main.rs -> WIRED_LIVE
    _write(repo / "server" / "src" / "reexported_live.rs", "pub struct LiveSym;\n")
    # Declared and re-exported in lib.rs, NEVER referenced in entrypoints -> LIB_ONLY_LIMBO
    _write(repo / "server" / "src" / "lib_only_dead.rs", "pub struct DeadSym;\n")
    # Referenced ONLY inside #[cfg(test)] mod tests of http_server.rs -> LIB_ONLY_LIMBO
    _write(repo / "server" / "src" / "test_only_ref.rs", "pub fn helper() {}\n")
    # Declared via `mod bin_unused;` in main.rs, never used -> LIB_ONLY_LIMBO
    _write(repo / "server" / "src" / "bin_unused.rs", "pub fn unused() {}\n")
    # Never declared in lib.rs or main.rs -> ORPHAN_LIMBO
    _write(repo / "server" / "src" / "orphan_mod.rs", "pub fn ghost() {}\n")

    _write(
        repo / "server" / "src" / "lib.rs",
        "pub mod http_server;\n"
        "pub mod runner_bridge;\n"
        "pub mod wired_mod;\n"
        "pub mod reexported_live;\n"
        "pub mod lib_only_dead;\n"
        "pub mod test_only_ref;\n"
        "pub use reexported_live::{LiveSym};\n"
        "pub use lib_only_dead::{DeadSym};\n"
        "#[cfg(test)]\n"
        "mod unit_hook_tests;\n",
    )
    _write(
        repo / "server" / "src" / "main.rs",
        "mod bin_unused;\n"
        "use banz_f1_server::http_server;\n"
        "use banz_f1_server::LiveSym;\n"
        "fn main() { let _ = LiveSym; http_server::serve(); }\n",
    )
    _write(
        repo / "server" / "src" / "http_server.rs",
        "use crate::runner_bridge;\n"
        "use crate::wired_mod;\n"
        "pub fn serve() { runner_bridge::ping(); wired_mod::go(); }\n"
        "#[cfg(test)]\n"
        "mod tests {\n"
        "    use crate::test_only_ref;\n"
        "    #[test] fn t() { test_only_ref::helper(); }\n"
        "}\n",
    )

    report = gate.run_audit(repo, use_quarantine=False)
    by_name = {i["name"]: i for i in report["categories"]["rust_modules"]}

    assert by_name["lib"]["status"] == "WIRED_LIVE"
    assert by_name["main"]["status"] == "WIRED_LIVE"
    assert by_name["http_server"]["status"] == "WIRED_LIVE"
    assert by_name["runner_bridge"]["status"] == "WIRED_LIVE"
    assert by_name["wired_mod"]["status"] == "WIRED_LIVE"
    assert by_name["unit_hook_tests"]["status"] == "WIRED_LIVE"
    assert by_name["unit_hook_tests"]["role"] == "cfg_test_module"
    assert by_name["reexported_live"]["status"] == "WIRED_LIVE"
    assert by_name["reexported_live"]["reexport_refs"] == ["main.rs"]

    assert by_name["lib_only_dead"]["status"] == "LIB_ONLY_LIMBO"
    assert by_name["test_only_ref"]["status"] == "LIB_ONLY_LIMBO"
    assert by_name["bin_unused"]["status"] == "LIB_ONLY_LIMBO"
    assert by_name["orphan_mod"]["status"] == "ORPHAN_LIMBO"

    rm = report["summary"]["rust_modules"]
    assert rm["lib_only_limbo"] == 3
    assert rm["orphan_limbo"] == 1
    assert rm["unexempted_limbo"] == 4


# ---------------------------------------------------------------------------
# Category 3: C++ Runner Driver Headers
# ---------------------------------------------------------------------------


def test_cpp_driver_headers_transitive_and_orphan(tmp_path: Path) -> None:
    repo = _make_clean_repo(tmp_path)

    # Commented-out include in runner must NOT wire it.
    _write(repo / "tools" / "banz_commented_hdr.hpp", "inline int c() { return 0; }\n")
    # Included only by a test file -> ORPHAN_LIMBO with auxiliary_refs recorded.
    _write(repo / "tools" / "banz_test_only_hdr.hpp", "inline int t() { return 0; }\n")
    _write(
        repo / "tests" / "test_hdr.cpp",
        '#include "banz_test_only_hdr.hpp"\n',
    )
    _write(
        repo / "tools" / "banz_glm53_runner.cpp",
        '// #include "banz_commented_hdr.hpp"\n'
        "int main() { return 0; }\n",
    )

    report = gate.run_audit(repo, use_quarantine=False)
    by_name = {i["name"]: i for i in report["categories"]["cpp_driver_headers"]}

    assert by_name["banz_dsv41_session.hpp"]["status"] == "WIRED_LIVE"
    assert by_name["banz_dsv41_session.hpp"]["include_depth"] == 0
    assert by_name["banz_dsv41_helper.hpp"]["status"] == "WIRED_LIVE"
    assert by_name["banz_dsv41_helper.hpp"]["include_depth"] == 1
    assert by_name["banz_dsv41_leaf.hpp"]["status"] == "WIRED_LIVE"
    assert by_name["banz_dsv41_leaf.hpp"]["include_depth"] == 2

    assert by_name["banz_commented_hdr.hpp"]["status"] == "ORPHAN_LIMBO"
    assert by_name["banz_test_only_hdr.hpp"]["status"] == "ORPHAN_LIMBO"
    assert by_name["banz_test_only_hdr.hpp"]["auxiliary_refs"] == ["tests/test_hdr.cpp"]


# ---------------------------------------------------------------------------
# Category 4: BANZ_* Env Levers
# ---------------------------------------------------------------------------


def test_env_levers_classification_and_comments(tmp_path: Path) -> None:
    repo = _make_clean_repo(tmp_path)

    _write(
        repo / "tools" / "banz_glm53_runner.cpp",
        '#include <cstdlib>\n'
        'void cfg() {\n'
        '    (void)std::getenv("BANZ_LIVE_FLAG");\n'
        '    (void)banz_glm53_p3::read_bool_env_flag("BANZ_FORGE_FLAG", false);\n'
        '    (void)std::getenv("BANZ_STRAY_LEVER");\n'
        '    (void)banz_glm53_p3::read_u32_env_flag("BANZ_COMMENTED_DEPLOY", 0);\n'
        '    (void)std::getenv("BANZ_COMMENTED_FORGE");\n'
        '    // (void)std::getenv("BANZ_COMMENTED_OUT");\n'
        '}\n',
    )
    _write(
        repo / "deploy" / "dsv41" / "best_config.env",
        '# export BANZ_COMMENTED_DEPLOY=1\n'
        'export BANZ_LIVE_FLAG="${BANZ_LIVE_FLAG:-1}"\n',
    )
    _write(
        repo / "tools" / "banz_forge.py",
        '# BANZ_COMMENTED_FORGE is only in a comment\n'
        'OPT_IN = ["BANZ_FORGE_FLAG"]\n',
    )

    report = gate.run_audit(repo, use_quarantine=False)
    by_name = {i["name"]: i for i in report["categories"]["env_levers"]}

    assert "BANZ_COMMENTED_OUT" not in by_name
    assert by_name["BANZ_LIVE_FLAG"]["status"] == "LIVE_ON"
    assert by_name["BANZ_FORGE_FLAG"]["status"] == "FORGE_TRACKED_OPT_IN"
    assert by_name["BANZ_FORGE_FLAG"]["via_helper"] is True
    assert by_name["BANZ_STRAY_LEVER"]["status"] == "UNTRACKED_LIMBO"
    assert by_name["BANZ_COMMENTED_DEPLOY"]["status"] == "UNTRACKED_LIMBO"
    assert by_name["BANZ_COMMENTED_FORGE"]["status"] == "UNTRACKED_LIMBO"

    # --getenv-only skips wrapper helpers
    report_getenv = gate.run_audit(repo, use_quarantine=False, getenv_only=True)
    names_getenv = {i["name"] for i in report_getenv["categories"]["env_levers"]}
    assert "BANZ_FORGE_FLAG" not in names_getenv
    assert "BANZ_COMMENTED_DEPLOY" not in names_getenv
    assert "BANZ_STRAY_LEVER" in names_getenv


# ---------------------------------------------------------------------------
# Category 5: Quarantine & --strict CLI exit codes
# ---------------------------------------------------------------------------


def test_clean_repo_passes_strict(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    repo = _make_clean_repo(tmp_path)
    rc = gate.main(["--repo", str(repo), "--strict", "--today", "2026-12-19"])
    out = capsys.readouterr().out
    assert rc == 0
    assert "PASS" in out


def test_quarantine_valid_boundary_and_expiry(tmp_path: Path) -> None:
    repo = _make_clean_repo(tmp_path)

    # Introduce one limbo item in each of the 4 categories
    _write(repo / "kernels" / "src" / "banz_q_orphan.c", "void main(void) {}\n")
    _write(repo / "server" / "src" / "q_orphan.rs", "pub fn x() {}\n")
    _write(repo / "tools" / "banz_q_orphan.hpp", "inline int x() { return 0; }\n")
    _write(
        repo / "tools" / "banz_dsv41_runner.cpp",
        '#include "banz_dsv41_session.hpp"\n'
        '#include <cstdlib>\n'
        'int main() { (void)std::getenv("BANZ_Q_LEVER"); return 0; }\n',
    )

    # Without quarantine: --strict fails (exit 1), non-strict exits 0
    assert gate.main(["--repo", str(repo), "--strict", "--today", "2026-12-19"]) == 1
    assert gate.main(["--repo", str(repo), "--today", "2026-12-19"]) == 0

    # Add dated quarantine covering all 4 (including bare env name & Windows backslash normalization)
    q_file = repo / "tools" / "limbo_quarantine.json"
    _write(
        q_file,
        json.dumps(
            {
                "schema_version": 1,
                "entries": [
                    {
                        "path": "kernels\\src\\banz_q_orphan.c",
                        "reason": "Staged for next kernel wave",
                        "expires": "2026-12-31",
                    },
                    {
                        "path": "server/src/q_orphan.rs",
                        "reason": "Pending HTTP route hookup",
                        "expires": "2026-12-31",
                    },
                    {
                        "path": "tools/banz_q_orphan.hpp",
                        "reason": "Pending runner integration",
                        "expires": "2026-12-31",
                    },
                    {
                        "path": "BANZ_Q_LEVER",
                        "reason": "Diagnostic flag",
                        "expires": "2026-12-31",
                    },
                ],
            },
            indent=2,
        ),
    )

    # On or before expiry date (boundary inclusive): --strict PASSES
    assert gate.main(["--repo", str(repo), "--strict", "--today", "2026-12-31"]) == 0

    # One day after expiry date: --strict FAILS and reports all 4 expired
    report_exp = gate.run_audit(repo, today=dt.date(2027, 1, 1))
    assert report_exp["passed_strict"] is False
    assert report_exp["summary"]["totals"]["expired_quarantine"] == 4
    assert report_exp["summary"]["totals"]["unexempted_limbo"] == 4
    assert gate.main(["--repo", str(repo), "--strict", "--today", "2027-01-01"]) == 1

    # Adding a brand-new un-quarantined item while existing quarantine is valid MUST fail --strict
    _write(repo / "kernels" / "src" / "banz_new_unlisted.c", "void main(void) {}\n")
    assert gate.main(["--repo", str(repo), "--strict", "--today", "2026-12-19"]) == 1


def test_expired_quarantine_for_wired_item_still_fails_strict(tmp_path: Path) -> None:
    repo = _make_clean_repo(tmp_path)
    _write(
        repo / "tools" / "limbo_quarantine.json",
        json.dumps(
            {
                "entries": [
                    {
                        "path": "kernels/src/banz_live_kern.c",
                        "reason": "Old temporary exemption",
                        "expires": "2026-01-01",
                    }
                ]
            }
        ),
    )
    report = gate.run_audit(repo, today=dt.date(2026, 12, 19))
    assert report["passed_strict"] is False
    assert report["summary"]["totals"]["expired_quarantine"] == 1
    assert gate.main(["--repo", str(repo), "--strict", "--today", "2026-12-19"]) == 1


def test_malformed_quarantine_fails_strict(tmp_path: Path) -> None:
    repo = _make_clean_repo(tmp_path)
    _write(
        repo / "tools" / "limbo_quarantine.json",
        json.dumps(
            {
                "entries": [
                    {"path": "kernels/src/x.c", "reason": "", "expires": "2027-01-01"},
                    {"path": "kernels/src/y.c", "reason": "ok", "expires": "not-a-date"},
                ]
            }
        ),
    )
    report = gate.run_audit(repo, today=dt.date(2026, 12, 19))
    assert report["passed_strict"] is False
    assert report["summary"]["totals"]["quarantine_errors"] == 2
    assert gate.main(["--repo", str(repo), "--strict", "--today", "2026-12-19"]) == 1


def test_json_output_and_json_out_file(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    repo = _make_clean_repo(tmp_path)
    json_out = tmp_path / "audit_out.json"
    rc = gate.main(
        [
            "--repo",
            str(repo),
            "--json",
            "--json-out",
            str(json_out),
            "--today",
            "2026-12-19",
        ]
    )
    assert rc == 0
    stdout_doc = json.loads(capsys.readouterr().out)
    file_doc = json.loads(json_out.read_text(encoding="utf-8"))
    assert stdout_doc["schema_version"] == 1
    assert stdout_doc["passed_strict"] is True
    assert file_doc["summary"] == stdout_doc["summary"]


# ---------------------------------------------------------------------------
# Live Repository Smoke Test
# ---------------------------------------------------------------------------


def test_live_banz_f1_repo_smoke() -> None:
    repo_root = TOOLS_DIR.parent
    report = gate.run_audit(repo_root, use_quarantine=False)
    s = report["summary"]

    assert report["schema_version"] == 1
    assert report["elapsed_ms"] < 5000.0
    assert s["tpc_kernels"]["total"] > 0
    assert s["rust_modules"]["total"] > 0
    assert s["cpp_driver_headers"]["total"] > 0
    assert s["env_levers"]["total"] > 0
    # Server Rust modules should currently have zero limbo items.
    assert s["rust_modules"]["limbo_total"] == 0
