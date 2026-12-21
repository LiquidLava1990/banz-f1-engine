"""Check Qwen4 top-8 fixed routing captures against warm silicon runs.

Arguments are the normal, shared and disjoint capture logs, then the timing log.
Run batchu 1/8/16/32 for 64 steps in each capture. In the timing run reload
normal, shared, disjoint, disjoint, shared, normal and repeat all four batches.
Shared and disjoint are test images only. Never compare their token quality
or use their weight counts as the ordinary model's useful-byte numerator.
"""
import json
import sys
from pathlib import Path

BATCHES = (1, 8, 16, 32)


def require(ok, detail):
    if not ok:
        raise ValueError(detail)


def expected(batch, stride, layers):
    digest = 14695981039346656037
    for _ in range(layers):
        for row in range(batch):
            for lane in range(8):
                digest = ((digest ^ (row * stride + lane)) * 1099511628211) % (1 << 64)
    unique = 8 * layers * (batch if stride else 1)
    pairs = 0 if stride else 8 * layers * (batch // 2)
    return unique, pairs, digest


def records(lines, label):
    return [json.loads(line[len(label) + 1:]) for line in lines if line.startswith(label + " ")]


def tokens(lines, batches):
    rows = records(lines, "BANZ_BATCH_TOKENS")
    require([(r["batch"], r["steps"]) for r in rows] == [(b, 64) for b in batches],
            "missing or out-of-order token records")
    return [r["tok_fnv64"] for r in rows]


def check_capture(lines, stride):
    samples = [tuple(map(int, line.split(",")[1:])) for line in lines
               if line.startswith("ROUTE_SAMPLE,")]
    require(len(samples) == 66 * len(BATCHES), "incomplete route capture")
    for b in BATCHES:
        suffix = expected(b, stride, 40)
        rows = [r for r in samples if r[1] == b]
        require(rows == [(0, b, step, 40, *suffix) for step in range(1, 67)],
                f"route mismatch at batch {b}, stride {stride}")
        print("stride", stride, "batch", b, "steps", len(rows), "unique/pairs/hash", *suffix)


def main(paths):
    require(len(paths) == 4, "expected normal, shared, disjoint and timing logs")
    logs = [Path(p).read_text().splitlines() for p in paths]
    for lines in logs:
        require(not any("ROUTE_ERROR" in l or "VA-GUARD" in l for l in lines),
                "route or address error")
    check_capture(logs[1], 0)
    check_capture(logs[2], 8)
    refs = [tokens(lines, BATCHES) for lines in logs[:3]]
    require(refs[1][0] == refs[2][0], "single-row routes must coincide")
    order = (0, 1, 2, 2, 1, 0)
    timing = logs[3]
    runs = [r for r in records(timing, "BANZ_BENCH_JSON") if r["tag"].endswith("_warm")]
    reloads = records(timing, "BANZ_RELOAD_JSON")
    require(len(reloads) == 6 and all(r["ok"] for r in reloads), "invalid image reload")
    codes = [r["code_hash"] for r in reloads]
    require(len(set(codes)) == 3 and codes == codes[::-1], "image order mismatch")
    hashes = tokens(timing, BATCHES * 6)
    require(hashes == [h for i in order for h in refs[i]], "warm token mismatch")
    require(len(runs) == len(hashes), "warm result count mismatch")
    for i, r in enumerate(runs):
        require(r["steps"] == 64 and r["batch"] == BATCHES[i % 4] and r["step_ms"] > 0,
                "invalid warm timing")
        print(order[i // 4], r["batch"], r["step_ms"], hashes[i], codes[i // 4])
    for j, b in enumerate(BATCHES):
        print("mean_ms normal shared disjoint", b,
              *[round((runs[i*4+j]["step_ms"] + runs[(5-i)*4+j]["step_ms"])/2, 4)
                for i in range(3)])


if __name__ == "__main__":
    main(sys.argv[1:])
