#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Secret isolation soak of the DeepSeek V4.1 host KV tier: many chats, each with its own secret, taking turns in random
order so most of them are evicted and come back from host RAM. A reply that holds another chat's secret, or lacks its own,
fails the run."""
import argparse
import base64
import json
import random
import threading
import time
import urllib.request
from typing import Any, Dict, List


class Chat:
    """One conversation with a secret at a random depth of a long first message, behind an image when `image` is a data URL."""

    def __init__(self, index: int, words: int, image: str) -> None:
        self.secret = f"{random.choice('BCDFGHJKLM')}{random.randrange(10**7, 10**8)}"
        filler = [f"w{random.randrange(5000)}" for _ in range(words)]
        filler.insert(random.randrange(len(filler)), f"\nThe code of chat {index} is {self.secret}.\n")
        text = {"type": "text", "text": " ".join(filler)}
        parts = [{"type": "image_url", "image_url": {"url": image}}, text] if image else [text]
        self.messages: List[Dict[str, Any]] = [{"role": "user", "content": parts}]
        self.lock = threading.Lock()


def ask(url: str, model: str, messages: List[Dict[str, Any]], timeout: float) -> str:
    body = {"model": model, "messages": messages, "max_tokens": 200, "temperature": 0}
    req = urllib.request.Request(url + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        reply: Dict[str, Any] = json.load(resp)["choices"][0]["message"]
    return (reply.get("reasoning_content") or "") + (reply.get("content") or "")


def worker(args: argparse.Namespace, chats: List[Chat], stop: float, tally: Dict[str, int], guard: threading.Lock) -> None:
    while time.time() < stop:
        chat = random.choice(chats)
        if not chat.lock.acquire(blocking=False):
            continue
        hang_up = random.random() < args.cancel_share
        try:
            question = {"role": "user", "content": f"Turn {len(chat.messages)}: what is the code? Reply with the code only."}
            text = ask(args.url, args.model, chat.messages + [question], random.uniform(0.2, 3.0) if hang_up else 900.0)
            found = {"turns": 1, "foreign": sum(c.secret in text for c in chats if c is not chat), "lost": int(chat.secret not in text)}
            chat.messages += [question, {"role": "assistant", "content": chat.secret}]
        except OSError as exc:
            found = {"cancelled": 1} if hang_up else {"errors": 1}
            if not hang_up:
                print(f"error: {exc}")
        finally:
            chat.lock.release()
        with guard:
            for key, n in found.items():
                tally[key] += n


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--url", default="http://127.0.0.1:18275")
    p.add_argument("--model", default="deepseek-v4.1-flash")
    p.add_argument("--chats", type=int, default=48)
    p.add_argument("--users", type=int, default=8)
    p.add_argument("--hours", type=float, default=2.0)
    p.add_argument("--min-words", type=int, default=1000)
    p.add_argument("--max-words", type=int, default=45000)
    p.add_argument("--cancel-share", type=float, default=0.05, help="turns whose client hangs up early")
    p.add_argument("--image", default="", help="a PNG that every fourth chat starts with")
    args = p.parse_args()
    image = ""
    if args.image:
        with open(args.image, "rb") as f:
            image = "data:image/png;base64," + base64.b64encode(f.read()).decode()
    chats = [Chat(i, random.randint(args.min_words, args.max_words), image if i % 4 == 0 else "") for i in range(args.chats)]
    tally = {"turns": 0, "foreign": 0, "lost": 0, "errors": 0, "cancelled": 0}
    guard, stop = threading.Lock(), time.time() + args.hours * 3600
    threads = [threading.Thread(target=worker, args=(args, chats, stop, tally, guard)) for _ in range(args.users)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    print(json.dumps(tally))
    return 1 if tally["foreign"] or tally["lost"] or tally["errors"] or not tally["turns"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
