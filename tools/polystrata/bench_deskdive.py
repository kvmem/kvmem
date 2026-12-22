#!/usr/bin/env python3
"""Replay synthetic DeskDive tool turns against a running KVMem vision server."""
from __future__ import annotations

import argparse
import base64
import io
import json
import random
import time
import urllib.error
import urllib.request

from PIL import Image, ImageDraw, ImageFont


INSPECT = {"type": "function", "function": {
    "name": "inspect", "description": "Inspect the next screen",
    "parameters": {"type": "object", "properties": {}, "required": []},
}}


def screen(code, label="Current item"):
    board = Image.new("RGB", (1024, 576), "#eef2f7")
    pen = ImageDraw.Draw(board)
    pen.rectangle((0, 0, 1024, 88), fill="#143461")
    pen.text((45, 22), f"Inventory  /  {label}", font=ImageFont.truetype("DejaVuSans.ttf", 34), fill="white")
    pen.rectangle((200, 187, 824, 468), fill="white")
    pen.text((512, 320), code, anchor="mm", font=ImageFont.truetype("DejaVuSans-Bold.ttf", 130), fill="#0e2d48")
    data = io.BytesIO()
    board.save(data, "JPEG", quality=85)
    return {"type": "image_url", "image_url": {
        "url": "data:image/jpeg;base64," + base64.b64encode(data.getvalue()).decode("ascii")}}


def replay(args, mode, codes, frames):
    messages, rows = [], []
    for step, image in enumerate(frames):
        final = step == len(frames) - 1
        text = ""
        if step == 0:
            text = ("Remember the first item's four digits. Call inspect with no arguments on each "
                    "screen until I ask for the numbers. Do not say or write the numbers yet.")
        elif final:
            text = ("Read the first and the current screenshots. Reply with ONLY the initial four digits "
                    "and the current four digits separated by a space. If missing, use unknown.")
        if args.probe is not None:
            if step == 0:
                text = ("Remember each record's four digits. Call inspect with no arguments on each "
                        "screen until I ask for the numbers. Do not say or write the numbers yet.")
            elif final:
                text = (f"Look back at Record {args.probe}. Reply with ONLY its four digits and the current "
                        "record's four digits separated by a space. If missing, use unknown.")
                if args.reference:
                    text = f"@screen:{args.probe} " + text
        parts = [{"type": "text", "text": text}] if text else []
        messages.append({"role": "user", "content": parts + [image]})
        body = {"model": args.model, "messages": messages, "tools": [INSPECT], "temperature": 0,
                "tool_choice": "none" if final else {"type": "function", "function": {"name": "inspect"}},
                "max_tokens": 64, "chat_template_kwargs": {"enable_thinking": False}}
        if mode == "memory":
            body["prompt_cache_key"] = "kvmem-deskdive-v1"
        wire = json.dumps(body).encode()
        request = urllib.request.Request(args.url.rstrip("/") + "/chat/completions", data=wire,
                                         headers={"Content-Type": "application/json"})
        start = time.monotonic()
        try:
            with urllib.request.urlopen(request, timeout=120) as response:
                reply = json.load(response)
        except urllib.error.HTTPError as exc:
            raise RuntimeError(exc.read(1024).decode(errors="replace")) from exc
        elapsed = round((time.monotonic() - start) * 1000)
        usage = reply["usage"]
        row = {"step": step + 1, "request_bytes": len(wire), "elapsed_ms": elapsed,
               "prompt": usage["prompt_tokens"], "cached": usage["prompt_tokens_details"]["cached_tokens"]}
        row["uncached"] = row["prompt"] - row["cached"]
        if mode == "memory":
            row.update(usage["deskdive"])
        rows.append(row)
        choice = reply["choices"][0]
        answer = choice["message"]
        if final:
            break
        calls = answer.get("tool_calls", [])
        if (choice["finish_reason"] != "tool_calls" or len(calls) != 1 or answer.get("content")
                or calls[0]["function"]["name"] != "inspect" or json.loads(calls[0]["function"]["arguments"])):
            raise RuntimeError(f"unexpected action or text at step {step + 1}: {choice!r}")
        if mode != "full":
            messages[-1]["content"] = text or "[prior screenshot omitted]"
        messages.extend([{"role": "assistant", "content": "", "tool_calls": calls},
                         {"role": "tool", "tool_call_id": calls[0]["id"], "content": '{"status":"executed"}'}])
    expected = f"{codes[(args.probe or 1) - 1]} {codes[-1]}"
    actual = (answer.get("content") or "").strip()
    totals = {key: sum(r[key] for r in rows) for key in ("prompt", "cached", "uncached", "request_bytes", "elapsed_ms")}
    return {"mode": mode, "seed": args.seed, "probe": args.probe, "reference": args.reference,
            "expected": expected, "answer": actual, "correct": actual == expected,
            **totals, "steps": rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:18200/v1")
    parser.add_argument("--model", default="kvmem-polystrata-qwen4")
    parser.add_argument("--modes", nargs="+", choices=("omit", "full", "memory"), default=["omit", "full", "memory"])
    parser.add_argument("--steps", type=int, default=12)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--probe", type=int, help="use distinct labeled screens and query this earlier record (1-based)")
    parser.add_argument("--reference", action="store_true", help="also prefix the final question with @screen:N")
    args = parser.parse_args()
    if not 3 <= args.steps <= 32:
        parser.error("choose 3..32 steps and size the server context for the full replay")
    if args.probe is not None and not 1 <= args.probe < args.steps:
        parser.error("--probe must refer to a record before the last one")
    if args.reference and args.probe is None:
        parser.error("--reference requires --probe")
    # Repeat every other observation. The final one always changes.
    values = iter(random.Random(args.seed).sample(range(1000, 10000), args.steps))
    codes = []
    for i in range(args.steps):
        repeat = args.probe is None and i % 2 and i < args.steps - 1
        codes.append(codes[-1] if repeat else str(next(values)))
    frames = [screen(code, f"Record {i + 1}") if args.probe else screen(code) for i, code in enumerate(codes)]
    for mode in args.modes:
        print(json.dumps(replay(args, mode, codes, frames)), flush=True)


if __name__ == "__main__":
    main()
