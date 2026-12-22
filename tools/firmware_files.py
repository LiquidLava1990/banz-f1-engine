"""Collect file-level firmware evidence around one isolated Gaudi runner."""
import ctypes
import hashlib
import json
import os
from pathlib import Path
import struct
import subprocess
import sys


def firmware_paths():
    roots = os.environ.get("HABANA_SCAL_BIN_PATH", "").split(";")
    roots.append("/opt/habanalabs/engines_fw")
    return sorted({f.resolve() for root in roots if root
                   for f in Path(root).glob("*.bin") if f.is_file()})


def run(command):
    libc = ctypes.CDLL(None, use_errno=True)
    fd = libc.inotify_init1(os.O_NONBLOCK | os.O_CLOEXEC)
    if fd < 0:
        raise OSError(ctypes.get_errno(), "cannot initialize firmware watch")
    watches = {}
    for path in firmware_paths():
        wd = libc.inotify_add_watch(fd, os.fsencode(path), 0x21)
        if wd < 0:
            raise OSError(ctypes.get_errno(), f"cannot watch {path}")
        watches[wd] = path
    if not watches:
        raise RuntimeError("no firmware files found")
    if not command:
        raise ValueError("runner command must not be empty")
    status = subprocess.run([command[0], *command[1:]], check=False).returncode
    seen = {}
    while True:
        try:
            data = os.read(fd, 65536)
        except BlockingIOError:
            break
        offset = 0
        while offset < len(data):
            wd, mask, _, length = struct.unpack_from("iIII", data, offset)
            offset += 16 + length
            if mask & 0x4000:
                raise RuntimeError("firmware event queue overflow")
            path = watches[wd]
            seen[path] = seen.get(path, 0) | mask
    os.close(fd)
    # Hash after closing the watch so our own reads never count.
    for path, mask in sorted(seen.items()):
        print("FW_FILE", json.dumps(dict(name=path.name, path=str(path), opened=bool(mask & 32),
              accessed=bool(mask & 1), sha256=hashlib.sha256(path.read_bytes()).hexdigest())))
    return status


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit("expected runner command")
    sys.exit(run(sys.argv[1:]))
