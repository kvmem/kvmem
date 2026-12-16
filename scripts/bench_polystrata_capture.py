"""Run repeatable synthetic Qwen4 requests via strata-poly's --serve protocol.

Pass the full engine command (including --serve) after --. Logs from the
engine go to stderr. Pipe stdout to a JSONL file for paired comparisons.
"""
import argparse
import hashlib
import json
import subprocess

from tokenizers import Tokenizer


def prompt(tokenizer, length, run):
    def encode(text):
        return tokenizer.encode(text, add_special_tokens=False).ids

    prefix = encode(f"<|im_start|>user\nAudit {run}. The following is a list of warehouse entries.\n")
    body = encode("".join(
        f"Entry {i} is stored in room {(i * 31 + run) % 97} with a count of {i * 7 % 169}.\n"
        for i in range(length // 10 + 1)))
    suffix = encode("\nProduce a numbered list with the first fifty entries, giving their rooms and counts. "
                    "Write one complete sentence per entry.<|im_end|>\n<|im_start|>assistant\n")
    ids = prefix + body[:length - len(prefix) - len(suffix)] + suffix
    if len(ids) != length:
        raise ValueError("prompt length out of range")
    return ids, len(suffix)


def generate(process, ids, query, limit):
    query_keys = f"query_begin={len(ids) - query} query_end={len(ids)} " if query else "query_begin=0 query_end=0 "
    print(f"GEN {limit} temperature=0 seed=17 {query_keys}" + ",".join(map(str, ids)),
          file=process.stdin, flush=True)
    tokens = []
    for line in process.stdout:
        parts = line.split()
        if not parts:
            continue
        if parts[0] == "T":
            tokens.append(int(parts[1]))
        if parts[0] == "ERR":
            raise RuntimeError(line)
        if parts[0] == "DONE":
            if int(parts[1]) != len(tokens) or len(ids) != int(parts[2]) or int(parts[8]):
                raise RuntimeError(f"unexpected counts or prefix reuse: {line}")
            timings = {key: float(value) for key, value in (
                field.split("=", 1) for field in parts[16:] if "_ms=" in field)}
            return dict(prompt=len(ids), generated=len(tokens), prompt_ms=float(parts[3]),
                        decode_ms=float(parts[4]), accepted=int(parts[6]), offered=int(parts[7]),
                        sha256=hashlib.sha256(json.dumps(tokens).encode()).hexdigest(), **timings)
    raise RuntimeError("engine ended before DONE")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokenizer", required=True)
    parser.add_argument("--length", type=int, default=6144)
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--tokens", type=int, default=256)
    parser.add_argument("--no-query", action="store_true",
                        help="Explicit zero-length query, for the engine tool-refresh path")
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if len(args.command) < 2 or args.command[0] != "--":
        parser.error("specify -- followed by the engine command, including --serve")
    if args.repeat < 1 or args.tokens < 1 or args.length < 1:
        parser.error("repeat, tokens and length must be positive")
    tokenizer = Tokenizer.from_file(args.tokenizer)
    with subprocess.Popen(args.command[1:], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True) as p:
        try:
            for line in p.stdout:
                if line.startswith("READY "):
                    break
            else:
                raise RuntimeError("engine failed to initialize")
            for index in range(args.repeat + 1):
                ids, query = prompt(tokenizer, args.length if index else 512, index)
                sample = generate(p, ids, query if index and not args.no_query else 0,
                                  args.tokens if index else 32)
                print(json.dumps(dict(run=index, **sample)), flush=True)
        finally:
            if p.poll() is None:
                try:
                    print("QUIT", file=p.stdin, flush=True)
                except BrokenPipeError:
                    pass
    if p.returncode:
        raise SystemExit(p.returncode)


if __name__ == "__main__":
    main()
