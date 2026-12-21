"""Tests of engram_resident.py on small tables (the serve copy of the 1214 engram host table).

python3 -I -m pytest -q -p no:cacheprovider --basetemp LANE_DIR test_engram_resident.py
"""

import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import engram_resident as er  # noqa: E402

MIB = 1 << 20
BIG = 1 << 50


def make_src(root, size=3 * MIB + 4097, seed=7):
    src = root / "src"
    src.mkdir(exist_ok=True)
    data = bytes((i * seed + (i >> 12)) & 0xFF for i in range(size))
    (src / er.TABLE).write_bytes(data)
    (src / er.TABLES).write_bytes(b"BZEG0001 tables" * 10)
    return src, data


def stage(src, dst, **kw):
    args = dict(threads=3, floor=0, available=BIG, tmpfs_free=BIG, every=0.0)
    args.update(kw)
    return er.stage(str(src), str(dst), **args)


def test_stage_copies_table_tables_and_stamp(tmp_path, capfd):
    src, data = make_src(tmp_path)
    dst = tmp_path / "shm"
    assert stage(src, dst) == "copied"
    assert (dst / er.TABLE).read_bytes() == data
    assert (dst / er.TABLES).read_bytes() == (src / er.TABLES).read_bytes()
    assert (dst / er.STAMP).is_file()
    assert not (dst / (er.TABLE + ".partial")).exists()
    assert "stage copy" in capfd.readouterr().err


def test_second_stage_reuses_without_copy(tmp_path, capfd):
    src, _ = make_src(tmp_path)
    dst = tmp_path / "shm"
    stage(src, dst)
    before = os.stat(dst / er.TABLE).st_mtime_ns
    assert stage(src, dst, available=0, tmpfs_free=0, floor=BIG) == "reused"
    assert os.stat(dst / er.TABLE).st_mtime_ns == before
    assert "reused" in capfd.readouterr().err


def test_changed_source_is_staged_again(tmp_path):
    src, _ = make_src(tmp_path)
    dst = tmp_path / "shm"
    stage(src, dst)
    _, data2 = make_src(tmp_path, size=2 * MIB + 11, seed=13)
    assert stage(src, dst) == "copied"
    assert (dst / er.TABLE).read_bytes() == data2


def test_corrupt_copy_is_staged_again(tmp_path):
    src, data = make_src(tmp_path)
    dst = tmp_path / "shm"
    stage(src, dst)
    with open(dst / er.TABLE, "r+b") as f:
        f.seek(len(data) - 1)
        f.write(bytes([data[-1] ^ 0xFF]))
    assert stage(src, dst) == "copied"
    assert (dst / er.TABLE).read_bytes() == data


def test_refuses_under_the_memory_floor(tmp_path):
    src, data = make_src(tmp_path)
    dst = tmp_path / "shm"
    with pytest.raises(er.Refused, match="floor"):
        stage(src, dst, available=len(data) + 10, floor=11)
    assert not (dst / er.TABLE).exists()


def test_refuses_when_the_tmpfs_is_too_small(tmp_path):
    src, data = make_src(tmp_path)
    with pytest.raises(er.Refused, match="tmpfs"):
        stage(src, tmp_path / "shm", tmpfs_free=len(data) - 1)


def test_refuses_a_missing_source(tmp_path):
    with pytest.raises(er.Refused, match="missing"):
        stage(tmp_path / "nope", tmp_path / "shm")


def test_stale_partial_copy_is_replaced(tmp_path):
    src, data = make_src(tmp_path)
    dst = tmp_path / "shm"
    dst.mkdir()
    (dst / (er.TABLE + ".partial")).write_bytes(b"half")
    assert stage(src, dst) == "copied"
    assert (dst / er.TABLE).read_bytes() == data
    assert not (dst / (er.TABLE + ".partial")).exists()


def test_hold_locks_and_reports_resident(tmp_path, capfd):
    src, data = make_src(tmp_path, size=2 * MIB + 5)
    rc = er.hold(str(src / er.TABLE), threads=2, once=True, every=0.0)
    out, err = capfd.readouterr()
    assert rc == 0
    assert out.startswith("resident %d " % len(data))
    assert "hold lock" in err


def test_hold_refuses_under_the_memory_floor(tmp_path):
    src, data = make_src(tmp_path)
    with pytest.raises(er.Refused, match="floor"):
        er.hold(str(src / er.TABLE), threads=1, once=True, floor=11, available=len(data) + 10)


def test_hold_passes_the_floor_with_room(tmp_path, capfd):
    src, data = make_src(tmp_path, size=MIB)
    assert er.hold(str(src / er.TABLE), threads=1, once=True, floor=10, available=len(data) + 10) == 0
    assert capfd.readouterr().out.startswith("resident %d " % len(data))


def test_hold_refuses_a_missing_table(tmp_path):
    with pytest.raises(er.Refused, match="missing"):
        er.hold(str(tmp_path / "none.bin"), threads=1, once=True)


def test_cli_refusal_exits_2(tmp_path, capfd):
    assert er.main(["hold", str(tmp_path / "none.bin"), "--once"]) == 2
    assert "REFUSED" in capfd.readouterr().err
