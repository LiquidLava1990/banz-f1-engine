"""Strict SSE stream checker for the Anthropic Messages and OpenAI chat streams.

Anthropic: message_start first, message_stop last, balanced content blocks, a final message_delta with
stop_reason and integer usage.output_tokens, and no error event anywhere.
OpenAI: every chunk is JSON without "error", one finish_reason, a terminal usage chunk with integer
prompt_tokens and completion_tokens, and a closing [DONE].
Library use: check_anthropic(lines) / check_openai(lines) return a StreamResult or raise StreamError.
"""

import json
from dataclasses import dataclass, field


class StreamError(Exception):
    pass


@dataclass
class StreamResult:
    text: str = ""
    reasoning: str = ""
    tool_calls: list = field(default_factory=list)
    stop_reason: str = ""
    output_tokens: int = 0
    input_tokens: int = 0


def sse_events(lines):
    """(event, data) pairs from raw SSE lines; data is the joined data: lines of one event."""
    event, data = None, []
    for raw in lines:
        line = raw.decode("utf-8") if isinstance(raw, bytes) else raw
        line = line.rstrip("\r\n")
        if not line:
            if data:
                yield event, "\n".join(data)
            event, data = None, []
        elif line.startswith("event:"):
            event = line[6:].strip()
        elif line.startswith("data:"):
            data.append(line[5:].lstrip())
    if data:
        yield event, "\n".join(data)


def _json(data, where):
    try:
        return json.loads(data)
    except ValueError as exc:
        raise StreamError("%s: data is not JSON: %r" % (where, data[:120])) from exc


def _is_int(v):
    return isinstance(v, int) and not isinstance(v, bool) and v >= 0


def _anthropic_delta(res, blocks, obj):
    delta = obj.get("delta", {})
    kind = delta.get("type")
    if kind == "text_delta":
        res.text += delta.get("text", "")
    elif kind == "thinking_delta":
        res.reasoning += delta.get("thinking", "")
    elif kind == "input_json_delta":
        blocks[obj.get("index")]["input"] += delta.get("partial_json", "")


def _anthropic_event(res, blocks, name, obj):
    if name == "error" or obj.get("type") == "error":
        raise StreamError("in-stream error: %s" % json.dumps(obj)[:300])
    if name == "content_block_start":
        block = dict(obj.get("content_block", {}), input="")
        blocks[obj.get("index")] = block
    elif name == "content_block_delta":
        if obj.get("index") not in blocks:
            raise StreamError("delta for unopened block %r" % obj.get("index"))
        _anthropic_delta(res, blocks, obj)
    elif name == "content_block_stop":
        block = blocks.pop(obj.get("index"), None)
        if block is None:
            raise StreamError("stop for unopened block %r" % obj.get("index"))
        if block.get("type") == "tool_use":
            res.tool_calls.append({"name": block.get("name"), "input": _json(block["input"] or "{}", "tool input")})
    elif name == "message_delta":
        res.stop_reason = obj.get("delta", {}).get("stop_reason") or ""
        usage = obj.get("usage") or {}
        if not _is_int(usage.get("output_tokens")):
            raise StreamError("message_delta usage.output_tokens is not a non-negative integer: %r" % usage)
        res.output_tokens = usage["output_tokens"]


def check_anthropic(lines):
    events = list(sse_events(lines))
    if not events or events[0][0] != "message_start":
        raise StreamError("first event must be message_start, got %r" % (events[0][0] if events else None))
    if events[-1][0] != "message_stop":
        raise StreamError("stream did not end with message_stop (last %r)" % events[-1][0])
    res, blocks = StreamResult(), {}
    start = _json(events[0][1], "message_start")
    res.input_tokens = (start.get("message", {}).get("usage") or {}).get("input_tokens", 0)
    for name, data in events:
        if name == "ping":
            continue
        _anthropic_event(res, blocks, name, _json(data, name))
    if blocks:
        raise StreamError("content blocks never stopped: %r" % sorted(blocks))
    if not res.stop_reason:
        raise StreamError("no message_delta with a stop_reason")
    return res


def _openai_chunk(res, calls, obj):
    if "error" in obj:
        raise StreamError("in-stream error: %s" % json.dumps(obj)[:300])
    for choice in obj.get("choices") or []:
        delta = choice.get("delta") or {}
        res.text += delta.get("content") or ""
        res.reasoning += delta.get("reasoning_content") or delta.get("reasoning") or ""
        for tc in delta.get("tool_calls") or []:
            slot = calls.setdefault(tc.get("index", 0), {"name": "", "arguments": ""})
            fn = tc.get("function") or {}
            slot["name"] += fn.get("name") or ""
            slot["arguments"] += fn.get("arguments") or ""
        if choice.get("finish_reason"):
            if res.stop_reason:
                raise StreamError("finish_reason sent twice")
            res.stop_reason = choice["finish_reason"]
    usage = obj.get("usage")
    if usage:
        if not (_is_int(usage.get("prompt_tokens")) and _is_int(usage.get("completion_tokens"))):
            raise StreamError("usage tokens are not non-negative integers: %r" % usage)
        res.input_tokens, res.output_tokens = usage["prompt_tokens"], usage["completion_tokens"]


def check_openai(lines):
    events = list(sse_events(lines))
    if not events or events[-1][1] != "[DONE]":
        raise StreamError("stream did not end with data: [DONE]")
    res, calls, saw_usage = StreamResult(), {}, False
    for name, data in events[:-1]:
        if name == "error":
            raise StreamError("in-stream error event: %s" % data[:300])
        obj = _json(data, "chunk")
        saw_usage = saw_usage or bool(obj.get("usage"))
        _openai_chunk(res, calls, obj)
    if not res.stop_reason:
        raise StreamError("no chunk carried a finish_reason")
    if not saw_usage:
        raise StreamError("no terminal usage chunk (send stream_options.include_usage)")
    res.tool_calls = [{"name": c["name"], "input": _json(c["arguments"] or "{}", "tool arguments")}
                      for _, c in sorted(calls.items())]
    return res
