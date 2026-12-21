"""Keeps the DeepSeek V4.1 Flash 1214 engram host table (188.83 GiB) resident in host RAM for serving.

python3 -I engram_resident.py stage SRC_DIR DST_DIR [--threads N] [--floor-gib G]
    One RAM copy: copies engram_host_table.bin and engram_hash_tables.bin from SRC_DIR into DST_DIR (a tmpfs,
    /dev/shm/banz-dsv41-engram), unless DST_DIR already holds a verified copy (stamp: source path, size, mtime,
    the tables' sha256 and a 64 block sampled sha256 that the copy must match). Refuses when the copy would
    leave less than the floor of host MemAvailable or does not fit the tmpfs. The disk original stays.
python3 -I engram_resident.py hold TABLE [--threads N] [--once] [--floor-gib G]
    Maps TABLE read only and mlocks it chunk by chunk (pages read in and pinned), prints "resident BYTES SECS"
    on stdout once all of it is resident, then stays until SIGTERM or its parent exits (--once returns after
    the lock, for measurement). The container needs --ulimit memlock=-1:-1 and no memory limit under the table.
python3 -I engram_resident.py drop FILE
    Drops FILE's clean page cache (posix_fadvise DONTNEED), for cold boot measurements.

Progress goes to stderr every few seconds (the server's runner startup watchdog counts stderr lines).
"""

import argparse
import ctypes
import hashlib
import json
import os
import signal
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

TABLE = "engram_host_table.bin"
TABLES = "engram_hash_tables.bin"
STAMP = "engram_stage.json"
GIB = 1 << 30
COPY_BLOCK = 64 << 20
LOCK_CHUNK = 1 << 30
SAMPLE_BLOCKS = 64
SAMPLE_BYTES = 1 << 20
PROT_READ = 1
MAP_SHARED = 1
MADV_WILLNEED = 3
PR_SET_PDEATHSIG = 1


class Refused(Exception):
    """A check failed; the message names what to fix."""


def log(msg):
    sys.stderr.write("engram resident: %s\n" % msg)
    sys.stderr.flush()


class Progress:
    """Thread safe byte counter that logs at most every `every` seconds, and always at the end."""

    def __init__(self, what, total, every):
        self.what, self.total, self.every = what, total, every
        self.done = 0
        self.t0 = self.last = time.monotonic()
        self.lock = threading.Lock()

    def add(self, n):
        with self.lock:
            self.done += n
            now = time.monotonic()
            if now - self.last < self.every and self.done < self.total:
                return
            self.last = now
        self.report()

    def report(self):
        secs = max(time.monotonic() - self.t0, 1e-9)
        log("%s %.1f of %.1f GiB (%d%%), %.2f GB/s, %.1f s" % (
            self.what, self.done / GIB, self.total / GIB, 100 * self.done // max(self.total, 1),
            self.done / secs / 1e9, secs))

    def seconds(self):
        return time.monotonic() - self.t0


def mem_available(path="/proc/meminfo"):
    with open(path) as f:
        for line in f:
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) * 1024
    raise Refused("no MemAvailable line in %s" % path)


def tmpfs_free_bytes(path):
    st = os.statvfs(path)
    return st.f_bavail * st.f_frsize


def check_room(need, available, floor, tmpfs_free):
    if tmpfs_free < need:
        raise Refused("the tmpfs has %.1f GiB free, the table needs %.1f GiB; free it or use mode lock" % (
            tmpfs_free / GIB, need / GIB))
    if available - need < floor:
        raise Refused("the copy would leave %.1f GiB of host MemAvailable, under the floor of %.1f GiB "
                      "(Qwen and the OS); free host memory first" %((available - need) / GIB, floor / GIB))


def sample_offsets(size):
    if size <= SAMPLE_BLOCKS * SAMPLE_BYTES:
        return list(range(0, size, SAMPLE_BYTES))
    return [i * (size - SAMPLE_BYTES) // (SAMPLE_BLOCKS - 1) for i in range(SAMPLE_BLOCKS)]


def sample_digest(path, size):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for off in sample_offsets(size):
            f.seek(off)
            h.update(f.read(SAMPLE_BYTES))
    return h.hexdigest()


def file_sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(SAMPLE_BYTES), b""):
            h.update(chunk)
    return h.hexdigest()


def source_stamp(src_dir):
    src, tables = os.path.join(src_dir, TABLE), os.path.join(src_dir, TABLES)
    if not (os.path.isfile(src) and os.path.isfile(tables)):
        raise Refused("%s or %s is missing in %s (the engram pack folder)" % (TABLE, TABLES, src_dir))
    st = os.stat(src)
    return {"source": os.path.realpath(src), "size": st.st_size, "mtime_ns": st.st_mtime_ns,
            "sample_sha256": sample_digest(src, st.st_size), "tables_sha256": file_sha256(tables)}


def staged_matches(dst_dir, want):
    try:
        with open(os.path.join(dst_dir, STAMP)) as f:
            have = json.load(f)
    except (OSError, ValueError):
        return False
    table = os.path.join(dst_dir, TABLE)
    if have != want or not os.path.isfile(table) or os.path.getsize(table) != want["size"]:
        return False
    if file_sha256(os.path.join(dst_dir, TABLES)) != want["tables_sha256"]:
        return False
    return sample_digest(table, want["size"]) == want["sample_sha256"]


def clear_stage(dst_dir):
    """Removes this tool's own files from DST_DIR (stamp first, so a half state never looks staged)."""
    for name in (STAMP, TABLE, TABLE + ".partial", TABLES):
        path = os.path.join(dst_dir, name)
        if os.path.lexists(path):
            os.unlink(path)


def copy_block(sfd, dfd, off, size):
    n = min(COPY_BLOCK, size - off)
    buf = os.pread(sfd, n, off)
    if len(buf) != n:
        raise Refused("short read at byte %d of the source (%d of %d)" % (off, len(buf), n))
    if os.pwrite(dfd, buf, off) != n:
        raise Refused("short write at byte %d of the copy; is the tmpfs full?" % off)
    os.posix_fadvise(sfd, off, n, os.POSIX_FADV_DONTNEED)
    return n


def copy_table(src, dst, size, threads, every):
    part = dst + ".partial"
    prog = Progress("stage copy", size, every)
    sfd = os.open(src, os.O_RDONLY)
    dfd = os.open(part, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644)
    try:
        os.ftruncate(dfd, size)
        with ThreadPoolExecutor(max(1, threads)) as ex:
            for n in ex.map(lambda off: copy_block(sfd, dfd, off, size), range(0, size, COPY_BLOCK)):
                prog.add(n)
    finally:
        os.close(sfd)
        os.close(dfd)
    os.rename(part, dst)
    return prog.seconds()


def write_stamp(dst_dir, want):
    path = os.path.join(dst_dir, STAMP)
    with open(path + ".partial", "w") as f:
        json.dump(want, f, indent=1, sort_keys=True)
    os.rename(path + ".partial", path)


def stage(src_dir, dst_dir, threads=8, floor=150 * GIB, available=None, tmpfs_free=None, every=5.0):
    """Returns "reused" or "copied"; raises Refused with the reason otherwise."""
    want = source_stamp(src_dir)
    if staged_matches(dst_dir, want):
        log("reused the verified copy in %s (%.1f GiB), no copy" % (dst_dir, want["size"] / GIB))
        return "reused"
    os.makedirs(dst_dir, exist_ok=True)
    clear_stage(dst_dir)
    avail = mem_available() if available is None else available
    free = tmpfs_free_bytes(dst_dir) if tmpfs_free is None else tmpfs_free
    check_room(want["size"], avail, floor, free)
    log("stage copy of %s (%.1f GiB) into %s, %d threads" % (want["source"], want["size"] / GIB, dst_dir, threads))
    secs = copy_table(want["source"], os.path.join(dst_dir, TABLE), want["size"], threads, every)
    with open(os.path.join(src_dir, TABLES), "rb") as f, open(os.path.join(dst_dir, TABLES), "wb") as g:
        g.write(f.read())
    if not staged_matches_after_copy(dst_dir, want):
        clear_stage(dst_dir)
        raise Refused("the copy in %s does not match the source's sampled sha256; staged nothing" % dst_dir)
    write_stamp(dst_dir, want)
    log("staged %.1f GiB in %.1f s (%.2f GB/s)" % (want["size"] / GIB, secs, want["size"] / max(secs, 1e-9) / 1e9))
    return "copied"


def staged_matches_after_copy(dst_dir, want):
    table = os.path.join(dst_dir, TABLE)
    return (file_sha256(os.path.join(dst_dir, TABLES)) == want["tables_sha256"]
            and sample_digest(table, want["size"]) == want["sample_sha256"])


def load_libc():
    libc = ctypes.CDLL(None, use_errno=True)
    libc.mmap.restype = ctypes.c_void_p
    libc.mmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_long]
    libc.mlock.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
    libc.madvise.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
    return libc


def map_file(libc, path, size):
    fd = os.open(path, os.O_RDONLY)
    try:
        p = libc.mmap(None, size, PROT_READ, MAP_SHARED, fd, 0)
    finally:
        os.close(fd)
    if p is None or p == ctypes.c_void_p(-1).value:
        raise Refused("mmap of %s failed: %s" % (path, os.strerror(ctypes.get_errno())))
    return p


def lock_span(libc, addr, n):
    libc.madvise(addr, n, MADV_WILLNEED)
    if libc.mlock(addr, n) != 0:
        raise Refused("mlock of %d bytes failed: %s (run the container with --ulimit memlock=-1:-1 and no memory "
                      "limit under the table)" % (n, os.strerror(ctypes.get_errno())))
    return n


def lock_all(libc, base, size, threads, every):
    prog = Progress("hold lock", size, every)
    spans = [(base + off, min(LOCK_CHUNK, size - off)) for off in range(0, size, LOCK_CHUNK)]
    with ThreadPoolExecutor(max(1, threads)) as ex:
        for n in ex.map(lambda s: lock_span(libc, s[0], s[1]), spans):
            prog.add(n)
    return prog.seconds()


def hold(path, threads=8, once=False, every=5.0, floor=None, available=None):
    """Pins PATH in RAM; prints "resident BYTES SECS" on stdout when done. Returns 0 (or never, unless once).

    `floor` (lock mode, the disk file's page cache): refuse when pinning would leave less host MemAvailable. Not
    for a staged tmpfs copy, whose pages already left MemAvailable when stage checked the floor."""
    if not os.path.isfile(path) or os.path.getsize(path) == 0:
        raise Refused("table %s is missing or empty" % path)
    size = os.path.getsize(path)
    if floor is not None:
        check_room(size, mem_available() if available is None else available, floor, size)
    libc = load_libc()
    if not once:
        libc.prctl(PR_SET_PDEATHSIG, signal.SIGTERM, 0, 0, 0)
    log("hold lock of %s (%.1f GiB), %d threads" % (path, size / GIB, threads))
    secs = lock_all(libc, map_file(libc, path, size), size, threads, every)
    log("resident: %.2f GiB locked in %.1f s" % (size / GIB, secs))
    sys.stdout.write("resident %d %.1f\n" % (size, secs))
    sys.stdout.flush()
    if once:
        return 0
    while os.getppid() != 1:
        signal.pause()
    return 0


def drop(path):
    fd = os.open(path, os.O_RDONLY)
    try:
        os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
    finally:
        os.close(fd)
    log("dropped the clean page cache of %s" % path)
    return 0


def parse(argv):
    ap = argparse.ArgumentParser(prog="engram_resident.py")
    sub = ap.add_subparsers(dest="cmd", required=True)
    st = sub.add_parser("stage")
    st.add_argument("src_dir")
    st.add_argument("dst_dir")
    st.add_argument("--threads", type=int, default=8)
    st.add_argument("--floor-gib", type=float, default=150.0)
    ho = sub.add_parser("hold")
    ho.add_argument("table")
    ho.add_argument("--threads", type=int, default=8)
    ho.add_argument("--once", action="store_true")
    ho.add_argument("--floor-gib", type=float, default=None)
    dr = sub.add_parser("drop")
    dr.add_argument("file")
    return ap.parse_args(argv)


def run(a):
    if a.cmd == "stage":
        stage(a.src_dir, a.dst_dir, threads=a.threads, floor=int(a.floor_gib * GIB))
        return 0
    if a.cmd == "hold":
        floor = None if a.floor_gib is None else int(a.floor_gib * GIB)
        return hold(a.table, threads=a.threads, once=a.once, floor=floor)
    return drop(a.file)


def main(argv):
    a = parse(argv)
    try:
        return run(a)
    except (Refused, OSError) as exc:
        sys.stderr.write("REFUSED: engram resident %s: %s\n" % (a.cmd, exc))
        return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
