"""First-serve smoke: python3 -I smoke_dsv41.py BASE_URL MODEL_NAME [LANES...]   (default lanes 1 4 8)

For each lane count, that many concurrent streamed chats (half OpenAI, half Anthropic, the odd ones
with thinking on) must all pass the strict SSE checker. Prints TTFT and decode tok/s per round.
Exit 0 only when every stream of every round passes.
"""

import http.client
import json
import os
import sys
import threading
import time
import urllib.error

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dsv41_client import stream
from sse_check import StreamError

PROMPTS = ["Write four sentences about the history of the transistor.",
           "Explain what a hash map is, in about 80 words.",
           "List six prime numbers and say why each is prime.",
           "Describe a sunrise over the ocean in five sentences."]


def one(base, model, lane, out):
    shape = "openai" if lane % 2 == 0 else "anthropic"
    try:
        res, ttft, total = stream(base, shape, model, PROMPTS[lane % len(PROMPTS)], thinking=lane % 4 == 3,
                                  max_tokens=384)
        out[lane] = ("ok", shape, ttft, total, res.output_tokens)
    except (
        StreamError,
        urllib.error.URLError,
        http.client.HTTPException,
        json.JSONDecodeError,
        OSError,
        TimeoutError,
        ValueError,
        KeyError,
        RuntimeError,
    ) as exc:  # every failure is reported per lane, never swallowed
        out[lane] = ("FAIL", shape, 0.0, 0.0, "%s: %s" % (type(exc).__name__, exc))


def round_of(base, model, lanes):
    out = {}
    threads = [threading.Thread(target=one, args=(base, model, i, out)) for i in range(lanes)]
    t0 = time.monotonic()
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    wall = time.monotonic() - t0
    bad = [(i, r) for i, r in sorted(out.items()) if r[0] != "ok"]
    good = [r for r in out.values() if r[0] == "ok"]
    toks = sum(r[4] for r in good)
    ttft = max((r[2] for r in good), default=0.0)
    print("lanes %d: %d ok, %d failed, %d output tokens, wall %.1f s, %.1f tok/s, worst TTFT %.2f s"
          % (lanes, len(good), len(bad), toks, wall, toks / wall if wall else 0.0, ttft))
    for i, r in bad:
        print("  lane %d %s: %s" % (i, r[1], r[4]))
    return not bad


def main(argv):
    if len(argv) < 3:
        raise SystemExit("usage: smoke_dsv41.py BASE_URL MODEL_NAME [LANES...]")
    lanes = [int(x) for x in argv[3:]] or [1, 4, 8]
    ok = all([round_of(argv[1].rstrip("/"), argv[2], n) for n in lanes])
    print("smoke_dsv41: %s" % ("PASS" if ok else "FAIL"))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv))
