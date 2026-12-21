"""Render 53 varied 1214 conversations with the HF tokenizer and chat template; write golden JSONL.

Usage: python3 -I gen_golden.py MODEL_DIR OUT_JSONL   (PYTHONPATH must hold transformers and this folder)
"""

import json
import sys

from cases import EFFORTS, openai_body
from shapes import PATTERNS, anthropic_body

DEFAULT_CASES = (7, 29, 40)
BASE_CASES = 50
# Every 9th base slot is a chat case, so max and medium never render an effort there; these appended cases
# send them (and ultra) in thinking mode.
EXTRA_EFFORTS = ("max", "medium", "ultra")


def kwargs_for(i):
    if i in DEFAULT_CASES:
        return {}
    if i >= BASE_CASES:
        return {"thinking_mode": "thinking", "reasoning_effort": EXTRA_EFFORTS[i - BASE_CASES]}
    out = {"thinking_mode": "chat" if i % 3 == 0 else "thinking"}
    effort = EFFORTS[i % len(EFFORTS)]
    if effort is not None:
        out["reasoning_effort"] = effort
    return out


def wire_bodies(msgs, tools, kwargs):
    if not kwargs:
        body = openai_body(msgs, tools, {"thinking_mode": "thinking"})
        body.pop("chat_template_kwargs")
        a_body = anthropic_body(msgs, tools, {"thinking_mode": "thinking"})
        if a_body is not None:
            a_body.pop("thinking")
        return body, a_body
    return openai_body(msgs, tools, kwargs), anthropic_body(msgs, tools, kwargs)


# DeepSeek's official effort table (api-docs.deepseek.com/guides/thinking_mode, checked 12-17): the served
# effort names map to these 1214 budgets, which differ from the HF template's own table for minimal,
# medium and xhigh, so HF renders the mapped integer.
EFFORT_TABLE = {"minimal": 50, "low": 50, "medium": 75, "high": 75, "xhigh": 75, "max": 100, "ultra": 100}


def render(tok, msgs, tools, kwargs):
    kwargs = dict(kwargs)
    if kwargs.get("reasoning_effort") in EFFORT_TABLE:
        kwargs["reasoning_effort"] = EFFORT_TABLE[kwargs["reasoning_effort"]]
    hf_tools = [{"type": "function", "function": x} for x in tools] or None
    text = tok.apply_chat_template(msgs, tools=hf_tools, add_generation_prompt=True, tokenize=False, **kwargs)
    return text, tok.encode(text, add_special_tokens=False)


def build_case(i, tok):
    """The Messages API has no effort field, so its expectation renders without reasoning_effort."""
    pattern = PATTERNS[i % len(PATTERNS)]
    msgs, tools = pattern(i)
    kwargs = kwargs_for(i)
    text, ids = render(tok, msgs, tools, kwargs)
    a_kwargs = {k: v for k, v in kwargs.items() if k != "reasoning_effort"}
    openai, _ = wire_bodies(msgs, tools, kwargs)
    _, anthropic = wire_bodies(msgs, tools, a_kwargs)
    case = {"name": "c%02d_%s" % (i, pattern.__name__), "kwargs": kwargs, "image": pattern.__name__ == "p_image",
            "text": text, "ids": ids, "openai": openai, "anthropic": anthropic}
    if anthropic is not None:
        case["anthropic_text"], case["anthropic_ids"] = render(tok, msgs, tools, a_kwargs)
    return case


def main(argv):
    from transformers import AutoTokenizer

    if len(argv) != 3:
        raise SystemExit("usage: gen_golden.py MODEL_DIR OUT_JSONL")
    tok = AutoTokenizer.from_pretrained(argv[1])
    cases = [build_case(i, tok) for i in range(BASE_CASES + len(EXTRA_EFFORTS))]
    with open(argv[2], "w", encoding="utf-8") as out:
        for case in cases:
            out.write(json.dumps(case, ensure_ascii=False) + "\n")
    anth = sum(1 for c in cases if c["anthropic"] is not None)
    print("wrote %d cases (%d with an anthropic shape, %d image) to %s"
          % (len(cases), anth, sum(c["image"] for c in cases), argv[2]))


if __name__ == "__main__":
    main(sys.argv)
