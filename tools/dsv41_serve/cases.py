"""Fifty varied DeepSeek V4.1 1214 conversations, each in the HF form plus the OpenAI and Anthropic wire shapes.

Every case is a dict: name, kwargs (chat template kwargs given to HF), hf (messages and tools for HF),
openai (a /v1/chat/completions body) and anthropic (a /v1/messages body, or None when the shape cannot say it).
"""

import json

WEATHER = {"name": "get_weather", "description": "Weather for a city.",
           "parameters": {"type": "object", "properties": {"city": {"type": "string"}, "days": {"type": "integer"}},
                          "required": ["city"]}}
SEARCH = {"name": "search", "description": "Search the web.",
          "parameters": {"type": "object", "properties": {"q": {"type": "string"}, "top": {"type": "number"},
                                                          "filters": {"type": "array", "items": {"type": "string"}}}}}
BASH = {"name": "Bash", "description": "Run a shell command. Quote paths with spaces.",
        "parameters": {"type": "object", "properties": {"command": {"type": "string"}, "timeout": {"type": "number"}},
                       "required": ["command"]}}

TEXTS = [
    "hi", "What is 17 * 23?", "Write a haiku about Gaudi cards.", "東京の天気は？", "Explain MLA attention in 2 lines.",
    "Fix this: def f(x):\n    return x +", "emoji test 🦀🚀 and tabs\tinside", "  leading and trailing spaces  ",
    "Line one\n\nLine three\n", "Numbers 1234567 and 3.14159 and -42", "Quote \"this\" and 'that' and `code`",
    "<think>literal tags</think> stay text", "Ünïcödé façade naïve", "A very long question " * 12,
    "Summarize: the quick brown fox jumps over the lazy dog.", "List 3 primes.", "json please: {\"a\": [1, 2]}",
    "Mixed 中文 English 日本語 한국어", "Markdown | table |\n|---|---|\n| a | b |", "Why is the sky blue?",
]

EFFORTS = [None, "low", "high", "max", 30, 100, "medium", "minimal", "xhigh"]


def tool_wrap(tool):
    return {"type": "function", "function": tool}


def anthropic_tool(tool):
    return {"name": tool["name"], "description": tool["description"], "input_schema": tool["parameters"]}


def call(cid, name, args):
    return {"id": cid, "type": "function", "function": {"name": name, "arguments": args}}


def wire_call(c):
    return {"id": c["id"], "type": "function",
            "function": {"name": c["function"]["name"], "arguments": json.dumps(c["function"]["arguments"])}}


def kw(thinking, effort):
    out = {"thinking_mode": "thinking" if thinking else "chat"}
    if effort is not None:
        out["reasoning_effort"] = effort
    return out


def openai_body(hf_msgs, tools, kwargs):
    msgs = []
    for m in hf_msgs:
        w = dict(m)
        if "tool_calls" in w:
            w["tool_calls"] = [wire_call(c) for c in w["tool_calls"]]
        msgs.append(w)
    body = {"model": "deepseek-v4.1-flash", "messages": msgs, "max_tokens": 16,
            "chat_template_kwargs": {"thinking_mode": kwargs["thinking_mode"]}}
    if "reasoning_effort" in kwargs:
        effort = kwargs["reasoning_effort"]
        if isinstance(effort, str):
            body["reasoning_effort"] = effort
        else:
            body["chat_template_kwargs"]["reasoning_effort"] = effort
    if tools:
        body["tools"] = [tool_wrap(t) for t in tools]
    return body
