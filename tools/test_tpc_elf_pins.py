"""scripts/tpc_elf_pins.sh: listed TPC ELFs stay at a pinned build while their source change waits for a card A/B.

The B9b kernel main split (12-16) rewrote mla_dsa_attn_decode_bf16.c and banz_mme_prefill_flash_bf16.c. GLM and Qwen
load those ELFs from build/tpc_elfs, so the bulk ELF build keeps the pre-split ELFs (kernels/elf_pins) until a card
A/B and C840 show no loss.
"""
import hashlib
import subprocess
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
SCRIPT = REPO / "scripts" / "tpc_elf_pins.sh"
PINNED = b"\x7fELF pre-split build"
COMPILED = b"\x7fELF split build"


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def make_root(tmp: Path, recorded: str) -> Path:
    pins = tmp / "root" / "kernels" / "elf_pins"
    pins.mkdir(parents=True)
    (pins / "k_demo.o").write_bytes(PINNED)
    (pins / "PINS.tsv").write_text("# kernel\tsha256\theld change\trelease\n"
                                   f"k_demo\t{recorded}\tdemo split\tcard A/B\n")
    return tmp / "root"


def make_elf_dir(tmp: Path) -> Path:
    elfs = tmp / "tpc_elfs"
    elfs.mkdir()
    (elfs / "k_demo.o").write_bytes(COMPILED)
    (elfs / "other.o").write_bytes(b"other")
    return elfs


def run(*args: Path | str) -> subprocess.CompletedProcess:
    return subprocess.run(["bash", str(SCRIPT), *map(str, args)], capture_output=True, text=True, check=False)


def test_apply_puts_the_pinned_build_over_the_compiled_elf(tmp_path: Path) -> None:
    root, elfs = make_root(tmp_path, sha(PINNED)), make_elf_dir(tmp_path)
    res = run(root, elfs)
    assert res.returncode == 0, res.stderr
    assert (elfs / "k_demo.o").read_bytes() == PINNED
    assert (elfs / "other.o").read_bytes() == b"other"
    assert "[TPC_ELF_PINNED] k_demo.o" in res.stdout and "card A/B" in res.stdout


def test_a_changed_pinned_elf_fails_before_anything_is_copied(tmp_path: Path) -> None:
    root, elfs = make_root(tmp_path, sha(b"another build")), make_elf_dir(tmp_path)
    res = run(root, elfs)
    assert res.returncode == 1
    assert "[TPC_ELF_FAIL] kernels/elf_pins/k_demo.o" in res.stderr
    assert (elfs / "k_demo.o").read_bytes() == COMPILED


def test_check_refuses_a_dir_without_the_pinned_build(tmp_path: Path) -> None:
    root, elfs = make_root(tmp_path, sha(PINNED)), make_elf_dir(tmp_path)
    res = run("--check", root, elfs)
    assert res.returncode == 1
    assert "[TPC_ELF_UNPINNED]" in res.stderr and "k_demo.o" in res.stderr
    assert run(root, elfs).returncode == 0
    assert run("--check", root, elfs).returncode == 0


def test_a_tree_without_pins_is_left_alone(tmp_path: Path) -> None:
    (tmp_path / "root").mkdir()
    elfs = make_elf_dir(tmp_path)
    res = run(tmp_path / "root", elfs)
    assert res.returncode == 0 and res.stdout == ""
    assert (elfs / "k_demo.o").read_bytes() == COMPILED


def test_repo_pins_name_real_kernels_and_match_their_elfs() -> None:
    rows = [line.split("\t") for line in (REPO / "kernels" / "elf_pins" / "PINS.tsv").read_text().splitlines()
            if line and not line.startswith("#")]
    assert rows, "no pin rows: delete kernels/elf_pins and the build hook together once the last pin is released"
    for kernel, recorded, held, release in rows:
        assert (REPO / "kernels" / "src" / f"{kernel}.c").is_file(), kernel
        assert sha((REPO / "kernels" / "elf_pins" / f"{kernel}.o").read_bytes()) == recorded, kernel
        assert held.strip() and release.strip(), kernel


def test_the_bulk_elf_build_applies_the_pins_after_compiling() -> None:
    text = (REPO / "scripts" / "build_on_gaudi.sh").read_text()
    hook = text.find("scripts/tpc_elf_pins.sh")
    assert hook > text.find('-o "build/tpc_elfs/${base}.o"') > 0, "pins must run after the compile loop"
    assert hook < text.find("TOTAL_TPC_ELFS="), "pins must run inside the ELF build step"
