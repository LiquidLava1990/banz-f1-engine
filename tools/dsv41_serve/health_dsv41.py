"""Health and known-answer checks for the 1214 server:
python3 -I health_dsv41.py BASE_URL MODEL_NAME [--wait-ready SECS]

Checks /health, /ready (200 only once the runner said ready, which it does after the engram table is resident;
--wait-ready polls it first, up to SECS), /v1/models naming MODEL_NAME, then on both APIs: an arithmetic known
answer (chat mode), the same with thinking on (reasoning must stream), and a forced-looking tool call that must come
back as a get_weather call with city Paris. Every stream goes through the strict SSE checker.
Exit 0 only when every check passes.
"""

import json
import os
import sys
import time
import urllib.error

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dsv41_client import get_json, stream
from sse_check import StreamError

READY_CHECK = "GET /ready 200 (runner ready, engram table resident)"

ARITH = "What is 17 * 23? Reply with the number only."
TOOL = "Use the get_weather tool to get the current weather in Paris. Do not answer without calling it."


def known_answers(base, model, shape):
    out = []
    res, _, _ = stream(base, shape, model, ARITH)
    out.append(("%s arithmetic 391" % shape, "391" in res.text, res.text[:80]))
    res, _, _ = stream(base, shape, model, ARITH, thinking=True, max_tokens=1024)
    out.append(("%s thinking streams reasoning" % shape, bool(res.reasoning) and "391" in res.text,
                "reasoning %d chars, text %r" % (len(res.reasoning), res.text[:60])))
    res, _, _ = stream(base, shape, model, TOOL, tools=True)
    names = [(c["name"], str(c["input"].get("city", ""))) for c in res.tool_calls]
    ok = any(n == "get_weather" and "paris" in city.lower() for n, city in names)
    out.append(("%s tool call get_weather(Paris)" % shape, ok, "calls %r stop %s" % (names, res.stop_reason)))
    return out


def ready_state(base):
    """(code, body) of GET /ready: 503 not_ready while the runner starts (engram residency, weights), then 200."""
    try:
        return get_json(base, "/ready")
    except urllib.error.HTTPError as exc:
        return exc.code, json.loads(exc.read() or b"{}")


def wait_ready(base, secs, poll=5.0):
    """Polls /ready until 200 (True) or `secs` pass (False); the residency progress is in the server log."""
    deadline = time.monotonic() + secs
    while True:
        code, body = ready_state(base)
        if code == 200:
            return True
        if time.monotonic() >= deadline:
            return False
        print("waiting for /ready: %s %s (runner starting; engram residency progress is in the server log)" % (
            code, body.get("status")), flush=True)
        time.sleep(poll)


def endpoint_checks(base, model):
    status, _ = get_json(base, "/health")
    out = [("GET /health 200", status == 200, str(status))]
    code, body = ready_state(base)
    out.append((READY_CHECK, code == 200, "%s %s" % (code, body.get("status"))))
    _, models = get_json(base, "/v1/models")
    ids = [m.get("id") for m in models.get("data", [])]
    out.append(("/v1/models lists %s" % model, model in ids, str(ids)))
    return out


def main(argv):
    if len(argv) not in (3, 5) or (len(argv) == 5 and argv[3] != "--wait-ready"):
        raise SystemExit("usage: health_dsv41.py BASE_URL MODEL_NAME [--wait-ready SECS]")
    base, model = argv[1].rstrip("/"), argv[2]
    try:
        if len(argv) == 5 and not wait_ready(base, float(argv[4])):
            print("FAIL %s within %s s (the runner log shows how far the engram residency got)" % (READY_CHECK,
                                                                                                    argv[4]))
            return 1
        results = endpoint_checks(base, model)
    except (OSError, ValueError) as exc:
        print("FAIL server reachable at %s  (%s: %s)" % (base, type(exc).__name__, exc))
        return 1
    for shape in ("openai", "anthropic"):
        try:
            results += known_answers(base, model, shape)
        except (StreamError, OSError) as exc:
            results.append(("%s streams" % shape, False, "%s: %s" % (type(exc).__name__, exc)))
    for name, ok, detail in results:
        print("%s %s  (%s)" % ("PASS" if ok else "FAIL", name, detail))
    failed = sum(1 for _, ok, _ in results if not ok)
    print("health_dsv41: %d checks, %d failed" % (len(results), failed))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
