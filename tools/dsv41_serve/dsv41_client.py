"""Small HTTP client for the 1214 server checks: streamed Anthropic and OpenAI requests, checked strictly."""

import json
import os
import sys
import time
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sse_check import check_anthropic, check_openai

WEATHER_TOOL = {"name": "get_weather", "description": "Current weather for a city.",
                "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}


def _post(url, body, timeout):
    req = urllib.request.Request(url, data=json.dumps(body).encode(), method="POST",
                                 headers={"content-type": "application/json", "x-api-key": "local",
                                          "anthropic-version": "2023-06-01"})
    return urllib.request.urlopen(req, timeout=timeout)


def get_json(base, path, timeout=10):
    with urllib.request.urlopen(base + path, timeout=timeout) as resp:
        return resp.status, json.loads(resp.read() or b"{}")


def timed_lines(resp, marks):
    for line in resp:
        if "first" not in marks and line.strip() and b"delta" in line:
            marks["first"] = time.monotonic()
        yield line


def stream(base, shape, model, prompt, tools=False, thinking=False, max_tokens=256, timeout=600):
    """One streamed request; returns (StreamResult, ttft_s, total_s). Raises StreamError on a bad stream."""
    msgs = [{"role": "user", "content": prompt}]
    if shape == "anthropic":
        body = {"model": model, "max_tokens": max_tokens, "stream": True, "messages": msgs, "temperature": 0,
                "thinking": {"type": "enabled", "budget_tokens": 1024} if thinking else {"type": "disabled"}}
        if tools:
            body["tools"] = [{"name": WEATHER_TOOL["name"], "description": WEATHER_TOOL["description"],
                              "input_schema": WEATHER_TOOL["parameters"]}]
        path, check = "/v1/messages", check_anthropic
    else:
        body = {"model": model, "max_tokens": max_tokens, "stream": True, "messages": msgs, "temperature": 0,
                "stream_options": {"include_usage": True},
                "chat_template_kwargs": {"thinking_mode": "thinking" if thinking else "chat"}}
        if tools:
            body["tools"] = [{"type": "function", "function": WEATHER_TOOL}]
        path, check = "/v1/chat/completions", check_openai
    t0, marks = time.monotonic(), {}
    with _post(base + path, body, timeout) as resp:
        result = check(timed_lines(resp, marks))
    end = time.monotonic()
    return result, marks.get("first", end) - t0, end - t0
