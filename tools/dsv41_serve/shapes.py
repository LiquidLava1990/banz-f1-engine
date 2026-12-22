"""Conversation patterns and the Anthropic Messages mapping for the golden cases."""

from cases import BASH, SEARCH, TEXTS, WEATHER, anthropic_tool, call

TINY_PNG = ("iVBORw0KGgoAAAANSUhEUgAAAAIAAAACCAIAAAD91JpzAAAAFklEQVR4nGP4z8DAwMDAxMDAwMDAAAANHQEDasKb6QAAAABJRU5ErkJggg==")


def t(i):
    return TEXTS[i % len(TEXTS)]


def p_single(i):
    return [{"role": "user", "content": t(i)}], []


def p_system(i):
    sys_msg = {"role": "system", "content": "You are terse. Case %d." % i}
    user_msg = {"role": "user", "content": t(i + 1)}
    return [sys_msg, user_msg], []


def p_history(i):
    return [{"role": "user", "content": t(i)},
            {"role": "assistant", "content": "Answer %d." % i, "reasoning_content": "thought %d" % i},
            {"role": "user", "content": t(i + 3)}], []


def p_tools_only(i):
    return [{"role": "system", "content": "Use tools when useful."}, {"role": "user", "content": t(i)}], [WEATHER, SEARCH]


def p_tool_round(i):
    c = call("call_a%d" % i, "get_weather", {"city": "Paris", "days": i % 5 + 1})
    return [{"role": "user", "content": "Weather in Paris?"},
            {"role": "assistant", "content": "", "reasoning_content": "need tool", "tool_calls": [c]},
            {"role": "tool", "tool_call_id": c["id"], "content": "{\"temp\": 21, \"sky\": \"clear\"}"}], [WEATHER]


def p_parallel(i):
    a = call("call_x%d" % i, "search", {"q": "gaudi 2", "top": 3, "filters": ["news", "docs"]})
    b = call("call_y%d" % i, "Bash", {"command": "ls \"/mnt/data2/Deletable Test\"", "timeout": 30})
    return [{"role": "system", "content": "Agent."}, {"role": "user", "content": t(i)},
            {"role": "assistant", "content": "Running both.", "tool_calls": [a, b]},
            {"role": "tool", "tool_call_id": b["id"], "content": "p3_dsv41_serve"},
            {"role": "tool", "tool_call_id": a["id"], "content": "3 results"},
            {"role": "user", "content": "Now summarize."}], [SEARCH, BASH]


def p_mid_system(i):
    return [{"role": "user", "content": t(i)}, {"role": "assistant", "content": "ok", "reasoning_content": "r"},
            {"role": "system", "content": "New rule: answer in French."}], []


def p_image(i):
    blocks = [{"type": "text", "text": "What is in this picture?"},
              {"type": "image_url", "image_url": {"url": "data:image/png;base64," + TINY_PNG}}]
    if i % 2:
        blocks = blocks[::-1]
    return [{"role": "user", "content": blocks}], []


PATTERNS = [p_single, p_system, p_history, p_tools_only, p_tool_round, p_parallel, p_mid_system, p_single,
            p_system, p_history, p_image]


def a_user_blocks(content):
    if isinstance(content, str):
        return content
    out = []
    for b in content:
        if b["type"] == "text":
            out.append({"type": "text", "text": b["text"]})
        else:
            data = b["image_url"]["url"].split(",", 1)[1]
            out.append({"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": data}})
    return out


def a_assistant(m):
    blocks = []
    if m.get("reasoning_content"):
        blocks.append({"type": "thinking", "thinking": m["reasoning_content"], "signature": "sig"})
    if m.get("content"):
        blocks.append({"type": "text", "text": m["content"]})
    for c in m.get("tool_calls", []):
        blocks.append({"type": "tool_use", "id": c["id"], "name": c["function"]["name"],
                       "input": c["function"]["arguments"]})
    return {"role": "assistant", "content": blocks}


def a_messages(msgs):
    out = []
    for m in msgs:
        if m["role"] == "assistant":
            out.append(a_assistant(m))
        elif m["role"] == "tool":
            block = {"type": "tool_result", "tool_use_id": m["tool_call_id"], "content": m["content"]}
            if out and out[-1]["role"] == "user" and isinstance(out[-1]["content"], list):
                out[-1]["content"].append(block)
            else:
                out.append({"role": "user", "content": [block]})
        elif out and out[-1]["role"] == "user" and isinstance(out[-1]["content"], list):
            out[-1]["content"].append({"type": "text", "text": m["content"]})
        else:
            out.append({"role": "user", "content": a_user_blocks(m["content"])})
    return out


def anthropic_body(msgs, tools, kwargs):
    """None when the Messages API cannot express the case (a mid-chat system message)."""
    if any(m["role"] == "system" for m in msgs[1:]):
        return None
    payload = {"model": "deepseek-v4.1-flash", "max_tokens": 16, "messages": None}
    rest = msgs
    if msgs and msgs[0]["role"] == "system":
        payload["system"] = msgs[0]["content"]
        rest = msgs[1:]
    payload["messages"] = a_messages(rest)
    if kwargs["thinking_mode"] == "thinking":
        payload["thinking"] = {"type": "enabled", "budget_tokens": 32000}
    else:
        payload["thinking"] = {"type": "disabled"}
    if tools:
        payload["tools"] = [anthropic_tool(x) for x in tools]
    return payload
