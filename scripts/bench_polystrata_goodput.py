"""Single-session Qwen4 tool turns. Save stdout as JSONL and engine stderr separately.

KVMEM_POLY_TOOL_REFRESH=prefill KVMEM_POLY_TOOL_REFRESH_MIN_SWAP=1 KVMEM_ASYNC_CAPTURE=1 \
python3 bench_polystrata_goodput.py --tokenizer "$TOKENIZER" --length 65536 --turns 5 \
  --append 4096 --tokens 512 -- "$ENGINE" --model "$MODEL" --max-context 114688 \
  --prompt-batch 256 --kv q8_0 --kvmem-budget 32768 --kvmem-gen-reserve 16384 \
  --kvmem-block-tokens 32 --kvmem-host-mib 4096 --kvmem-history-reuse --kvmem-mtp \
  --window 3 --lookup 0 --threads 12 --vram-reserve-mib 256 --ram-experts-mib -1 --serve

Each measured turn extends actual generated IDs. Like vLLM's steady_report.py,
goodput counts only new input + actual output of passing turns. This synthetic
closed loop has no tool sleeps. Its window runs from the first measured GEN
through the last DONE. The client-supplied closing marker earns no token credit.
"""
import argparse
import hashlib
import json
import subprocess
import time

from tokenizers import Tokenizer


def emit(row):
    print(json.dumps(row), flush=True)


def block(tokenizer, size, turn):
    def ids(text):
        return tokenizer.encode(text, add_special_tokens=False).ids

    prefix = ids(("\n" if turn > 0 else "") + "<|im_start|>user\n" +
                 ("<tool_response>\n" if turn > 0 else "") + f"Warehouse audit {turn}.\n")
    suffix = ids(("\n</tool_response>" if turn > 0 else "") +
                 "\nList the first 80 entries in this batch, including room and count. "
                 "Use one numbered sentence per entry.<|im_end|>\n<|im_start|>assistant\n")
    body = ids("".join(f"Entry {i} is in room {(i * 31 + turn) % 97}, count {i * 7 % 169}.\n"
                       for i in range(size // 10 + 1)))
    take = size - len(prefix) - len(suffix)
    if not 0 <= take <= len(body):
        raise ValueError(f"cannot construct {size}-token block")
    return prefix + body[:take] + suffix


def request(engine, prompt, limit, row):
    # Explicit empty Query selects the tool-refresh path instead of a full prompt Query.
    row["started"] = time.perf_counter()
    print(f"GEN {limit} temperature=0 seed=17 query_begin=0 query_end=0 " +
          ",".join(map(str, prompt)), file=engine.stdin, flush=True)
    output = []
    for line in engine.stdout:
        parts = line.split()
        if not parts:
            continue
        if parts[0] == "ERR":
            raise RuntimeError(line.strip())
        if parts[0] == "T":
            if not output:
                row["first_token"] = time.perf_counter()
            output.append(int(parts[1]))
        if parts[0] != "DONE":
            continue
        row["ended"] = time.perf_counter()
        if not output or len(output) != int(parts[1]) or int(parts[2]) != len(prompt):
            raise RuntimeError(f"unexpected token counts: {line.strip()}")
        extra = dict(x.split("=", 1) for x in parts[16:] if "=" in x)
        ttft = 1000 * (row["first_token"] - row["started"])
        tpot = 1000 * (row["ended"] - row["first_token"]) / (len(output) - 1) if len(output) >= 16 else None
        row.update(output_tokens=len(output), finish=parts[5], cached_tokens=int(parts[8]),
                   cache_source=extra.get("cache_source"), prompt_ms=float(parts[3]), decode_ms=float(parts[4]),
                   accepted=int(parts[6]), offered=int(parts[7]), ttft_ms=ttft, tpot_ms=tpot,
                   sha256=hashlib.sha256(json.dumps(output).encode()).hexdigest(),
                   **{k: float(v) for k, v in extra.items() if k.endswith("_ms")})
        if row["finish"] not in ("stop", "length") or len(output) > limit:
            raise RuntimeError(f"unexpected completion: {line.strip()}")
        row.update(status="ok", slo_met=ttft <= 10000 and (tpot is None or tpot <= 100))
        return output
    raise RuntimeError("engine closed before DONE")


def report(rows, error):
    turns = [r for r in rows if r["kind"] == "turn"]
    ok = [r for r in turns if r["status"] == "ok"]
    good = [r for r in ok if r["slo_met"]]
    seconds = turns[-1]["ended"] - turns[0]["started"] if turns else 0
    pct = 100 * len(good) / len(ok) if ok else None

    def rate(selected):
        return sum(r["new_tokens"] + r["output_tokens"] for r in selected) / seconds if seconds else None

    emit(dict(kind="summary", status="error" if error else "ok", error=error, turns=len(turns),
              successful=len(ok), failed=len(turns) - len(ok), window_s=seconds, slo_pct=pct,
              slo_met=not error and pct is not None and pct >= 90, goodput_tps=rate(good),
              thru_tps=rate(ok), reused_turns=sum(r["cached_tokens"] > 0 for r in ok),
              new_tokens=sum(r["new_tokens"] for r in ok), output_tokens=sum(r["output_tokens"] for r in ok)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokenizer", required=True)
    parser.add_argument("--length", type=int, default=65536)
    parser.add_argument("--turns", type=int, default=5)
    parser.add_argument("--append", type=int, default=4096)
    parser.add_argument("--tokens", type=int, default=512)
    parser.add_argument("--prepare-tokens", type=int, default=32)
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if args.command[:1] != ["--"] or not {"--serve", "--kvmem-history-reuse"} <= set(args.command):
        parser.error("pass -- ENGINE ... --kvmem-history-reuse --serve")
    if min(args.length, args.turns, args.append, args.tokens, args.prepare_tokens) < 1:
        parser.error("lengths and turn count must be positive")
    tokenizer = Tokenizer.from_file(args.tokenizer)
    close = tokenizer.token_to_id("<|im_end|>")
    if close is None:
        parser.error("expected a Qwen tokenizer with <|im_end|>")
    tasks = [("warmup", -1, 512, 32), ("prepare", 0, args.length, args.prepare_tokens)]
    tasks.extend(("turn", i, args.append, args.tokens) for i in range(1, args.turns + 1))
    inputs = [block(tokenizer, size, turn) for _, turn, size, _ in tasks]
    rows, history, error = [], [], None
    try:
        with subprocess.Popen(args.command[1:], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True) as engine:
            try:
                if not any(line.startswith("READY ") for line in engine.stdout):
                    raise RuntimeError("engine failed to initialize")
                for (kind, turn, size, limit), added in zip(tasks, inputs):
                    marker = [close] if kind == "turn" and history[-1] != close else []
                    prompt = history + marker + added
                    row = dict(kind=kind, turn=turn, segment=0, new_tokens=size, delimiter_tokens=len(marker),
                               prompt_tokens=len(prompt), max_tokens=limit)
                    rows.append(row)
                    try:
                        output = request(engine, prompt, limit, row)
                    except Exception as exc:
                        row.update(status="error", error=str(exc), ended=time.perf_counter())
                        raise
                    finally:
                        emit(row)
                    if kind != "warmup":
                        history = prompt + output
            finally:
                if engine.poll() is None:
                    try:
                        print("QUIT", file=engine.stdin, flush=True)
                    except BrokenPipeError:
                        pass
        if engine.returncode:
            raise RuntimeError(f"engine exited with code {engine.returncode}")
    except (OSError, RuntimeError, ValueError, IndexError) as exc:
        error = str(exc)
    report(rows, error)
    return int(error is not None)


if __name__ == "__main__":
    raise SystemExit(main())
