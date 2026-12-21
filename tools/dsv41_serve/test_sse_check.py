"""Self-test of sse_check: python3 -I test_sse_check.py (also collected by pytest)."""

import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sse_check import StreamError, check_anthropic, check_openai


def a_ev(name, obj):
    return ["event: %s" % name, "data: %s" % json.dumps(obj), ""]


def anthropic_ok(usage=None, tail=True):
    lines = a_ev("message_start", {"type": "message_start", "message": {"usage": {"input_tokens": 9}}})
    lines += a_ev("content_block_start", {"index": 0, "content_block": {"type": "text", "text": ""}})
    lines += a_ev("content_block_delta", {"index": 0, "delta": {"type": "text_delta", "text": "391"}})
    lines += a_ev("content_block_stop", {"index": 0})
    lines += a_ev("content_block_start", {"index": 1, "content_block": {"type": "tool_use", "name": "get_weather"}})
    lines += a_ev("content_block_delta", {"index": 1, "delta": {"type": "input_json_delta", "partial_json": "{\"city\": \"Paris\"}"}})
    lines += a_ev("content_block_stop", {"index": 1})
    lines += a_ev("message_delta", {"delta": {"stop_reason": "tool_use"}, "usage": usage or {"output_tokens": 5}})
    return lines + (a_ev("message_stop", {"type": "message_stop"}) if tail else [])


def o_chunk(obj):
    return ["data: %s" % json.dumps(obj), ""]


def openai_ok(usage=True, done=True):
    lines = o_chunk({"choices": [{"index": 0, "delta": {"content": "39"}}]})
    lines += o_chunk({"choices": [{"index": 0, "delta": {"content": "1"}, "finish_reason": "stop"}]})
    if usage:
        lines += o_chunk({"choices": [], "usage": {"prompt_tokens": 9, "completion_tokens": 2}})
    return lines + (["data: [DONE]", ""] if done else [])


def raises(fn, lines, text):
    try:
        fn(lines)
    except StreamError as exc:
        assert text in str(exc), (text, str(exc))
        return
    raise AssertionError("no StreamError for %s" % text)


def test_good_streams_parse():
    res = check_anthropic(anthropic_ok())
    assert (res.text, res.output_tokens, res.input_tokens) == ("391", 5, 9)
    assert res.tool_calls == [{"name": "get_weather", "input": {"city": "Paris"}}]
    res = check_openai(openai_ok())
    assert (res.text, res.stop_reason, res.output_tokens) == ("391", "stop", 2)


def test_bad_streams_are_rejected():
    raises(check_anthropic, anthropic_ok(tail=False), "message_stop")
    raises(check_anthropic, anthropic_ok(usage={"output_tokens": "5"}), "output_tokens")
    err = anthropic_ok()
    err[-3:-3] = a_ev("error", {"type": "error", "error": {"type": "overloaded_error"}})
    raises(check_anthropic, err, "in-stream error")
    raises(check_openai, openai_ok(usage=False), "usage")
    raises(check_openai, openai_ok(done=False), "[DONE]")
    bad = openai_ok()
    bad[0:0] = o_chunk({"error": {"message": "runner died"}})
    raises(check_openai, bad, "in-stream error")


if __name__ == "__main__":
    test_good_streams_parse()
    test_bad_streams_are_rejected()
    print("test_sse_check: 2 tests passed")
    sys.exit(0)
