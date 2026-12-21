"""Pack tool dtype table: DeepSeek V4.1 FP4 experts carry F8_E8M0 block scales (1 byte each), so --inspect and --pack
must size them instead of stopping. Use: python3 -B tools/test_banz_pack_dtypes.py"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import banz_pack  # noqa: E402


def main() -> int:
    failures = []
    for dtype, size in (("F8_E8M0", 1), ("F8_E4M3", 1), ("BF16", 2), ("F32", 4)):
        try:
            got = banz_pack.dtype_bytes(dtype)
        except ValueError as err:
            failures.append(f"{dtype}: {err}")
            continue
        if got != size:
            failures.append(f"{dtype}: {got} bytes, want {size}")
    try:
        banz_pack.dtype_bytes("F4_UNKNOWN")
        failures.append("an unknown dtype must still be refused")
    except ValueError:
        pass
    for line in failures:
        print(f"FAIL: {line}")
    print("test_banz_pack_dtypes: " + ("PASS" if not failures else f"{len(failures)} FAILED"))
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
