"""Paired Qwen4 history recall. Only prepare and report require tokenizers.

python3 bench_polystrata_recall.py prepare --tokenizer "$TOKENIZER" --inputs recall.json
python3 bench_polystrata_recall.py run --inputs recall.json --model "$MODEL" > recall.jsonl
python3 bench_polystrata_recall.py report --tokenizer "$TOKENIZER" --inputs recall.json recall.jsonl

One GEN prefill per engine. Each question branches at the same document boundary
so even a wrong answer cannot change either engine's next prompt.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import random
import subprocess


HISTORY = 65536
LIMIT = 16


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def prepare(args):
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(str(args.tokenizer))

    def ids(text):
        return tok.encode(text, add_special_tokens=False).ids

    # Qwen4 chat_template.jinja with enable_thinking=False.
    history = ids("<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n"
                  "<|im_start|>user\nWarehouse inspection records. Use only these records.\n")
    end = ids("End of records.\n\n")
    questions = []
    projects = ["Atlas", "Boreal", "Juniper", "Ivory", "Orchid", "Zephyr"]
    codes = random.Random(17).sample(range(10000000, 100000000), len(projects))
    line = 0
    for name, code, pct in zip(projects, codes, [6, 22, 39, 57, 76, 96]):
        while len(history) < HISTORY * pct // 100:
            line += 1
            history.extend(ids(f"Record {line}: Project Cedar-{line} was inspected in warehouse "
                               f"{line % 97} on 2031-04-{line % 28 + 1:02d}, serial REF-{line:05d}.\n"))
        questions.append(dict(name=name, offset=len(history), expected=str(code),
                              query=ids(f"What is the eight-digit inspection code for Project {name}? "
                                        "Reply only with the eight digits.")))
        history.extend(ids(f"The eight-digit inspection code for Project {name} is {code}.\n"))
    while True:
        line += 1
        row = ids(f"Record {line}: Project Cedar-{line} passed inspection, serial REF-{line:05d}.\n")
        if len(history) + len(row) + len(end) > HISTORY:
            break
        history.extend(row)
    history.extend(ids("\n") * (HISTORY - len(history) - len(end)) + end)
    text = tok.decode(history, skip_special_tokens=False)
    eos = [tok.token_to_id(x) for x in ("<|im_end|>", "<|endoftext|>")]
    if len(history) != HISTORY or None in eos or any(text.count(q["expected"]) != 1 for q in questions):
        raise ValueError("invalid Qwen4 document or tokenizer")
    data = dict(history=history, questions=questions, tokenizer_sha256=sha(args.tokenizer),
                suffix=ids("<|im_end|>\n<|im_start|>assistant\n<think></think>"), eos=eos)
    args.inputs.write_text(json.dumps(data))


def request(proc, data, question):
    ids = data["history"]
    if question is None:
        options = "0 prefill=1 query_begin=0 query_end=0"
    else:
        ids = ids + question["query"] + data["suffix"]
        end = HISTORY + len(question["query"])
        options = f"{LIMIT} turn_at={HISTORY} query_begin={HISTORY} query_end={end}"
    print(f"GEN {options} temperature=0 seed=17 " + ",".join(map(str, ids)), file=proc.stdin, flush=True)
    tokens = []
    for line in proc.stdout:
        p = line.split()
        if not p:
            continue
        if p[0] in ("ERR", "SERR"):
            raise RuntimeError(line)
        if p[0] == "T":
            tokens.append(int(p[1]))
        if p[0] != "DONE":
            continue
        if (int(p[1]) != len(tokens) or int(p[2]) != len(ids) or p[5] not in ("length", "stop")
                or not 0 <= int(p[8]) <= len(ids) or bool(tokens) != bool(question) or len(tokens) > LIMIT):
            raise RuntimeError("unexpected completion " + line)
        extra = dict(x.split("=", 1) for x in p[16:] if "=" in x)
        return dict(tokens=tokens, finish=p[5], prompt_tokens=len(ids), cached_tokens=int(p[8]),
                    read_tokens=int(p[14]), cache_source=extra.get("cache_source"), prompt_ms=float(p[3]),
                    recall_ms=float(extra["kvmem_recall_ms"]) if "kvmem_recall_ms" in extra else None)
    raise RuntimeError("worker exited before DONE")


def run(args):
    data = json.loads(args.inputs.read_text())
    if len(data["history"]) != HISTORY:
        raise ValueError("expected 65536 history tokens")
    for variant, binary in (("native", args.native), ("kvmem", args.managed)):
        if args.only and args.only != variant:
            continue
        cmd = [binary, "--model", args.model, "--max-context", "81920",
               "--batch", "0", "--prompt-batch", "256", "--kv", "q8_0",
               "--window", "3" if args.mtp else "1", "--lookup", "0", "--threads", "12",
               "--vram-reserve-mib", "256", "--ram-experts-mib", "-1", "--cpu-share", "0",
               "--eos-ids", ",".join(map(str, data["eos"])), "--serve"]
        if not args.mtp:
            cmd.append("--no-draft")
        if variant == "kvmem":
            cmd += ["--kvmem-budget", "32768", "--kvmem-gen-reserve", "16384",
                    "--kvmem-block-tokens", "32", "--kvmem-host-mib", "4096", "--kvmem-history-reuse"]
            if args.mtp:
                cmd.append("--kvmem-mtp")
        env = dict(os.environ, STRATA_POLY_FULL_GRAPH="0")
        with subprocess.Popen(cmd, text=True, stdin=subprocess.PIPE, stdout=subprocess.PIPE, env=env) as proc:
            try:
                if not any(line.startswith("READY ") for line in proc.stdout):
                    raise RuntimeError("worker initialization failed")
                prefill = request(proc, data, None)
                results = [request(proc, data, q) for q in data["questions"]]
                print("QUIT", file=proc.stdin, flush=True)
                proc.stdout.read()
                if proc.wait():
                    raise RuntimeError("worker exited with error")
            finally:
                if proc.poll() is None:
                    proc.kill()
            print(json.dumps(dict(variant=variant, command=cmd, inputs_sha256=sha(args.inputs),
                                  prefill=prefill, questions=results)), flush=True)


def report(args):
    from tokenizers import Tokenizer
    data = json.loads(args.inputs.read_text())
    if sha(args.tokenizer) != data["tokenizer_sha256"]:
        raise ValueError("wrong tokenizer")
    tok = Tokenizer.from_file(str(args.tokenizer))
    rows = []
    for path in args.logs:
        for line in path.read_text().splitlines():
            row = json.loads(line)
            answers = row["questions"]
            if row["inputs_sha256"] != sha(args.inputs) or len(answers) != len(data["questions"]):
                raise ValueError("wrong inputs or incomplete results")
            for question, answer in zip(data["questions"], answers):
                tokens = answer["tokens"]
                if tokens and tokens[-1] in data["eos"]:
                    tokens = tokens[:-1]
                text = tok.decode(tokens, skip_special_tokens=False).strip()
                answer.update(name=question["name"], offset=question["offset"], expected=question["expected"],
                              actual=text, exact=text == question["expected"])
            hits = sum(a["exact"] for a in answers)
            full = sum(a["cached_tokens"] >= HISTORY for a in answers)
            cached = sum(min(HISTORY, a["cached_tokens"]) for a in answers)
            row.update(hits=hits, total=len(answers), exact_pct=100 * hits / len(answers),
                       full_reuse_count=full, history_reuse_pct=100 * cached / (HISTORY * len(answers)),
                       read_after_prefill=sum(a["read_tokens"] for a in answers))
            rows.append(row)
    if not rows:
        raise ValueError("no runs")
    print(json.dumps(rows, ensure_ascii=False, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(required=True)
    for action in (prepare, run, report):
        sub = commands.add_parser(action.__name__)
        sub.set_defaults(action=action)
        sub.add_argument("--inputs", type=Path, required=True)
        if action is run:
            sub.add_argument("--native", default="./native-strata-poly")
            sub.add_argument("--managed", default="./cont-strata-poly")
            sub.add_argument("--model", required=True)
            sub.add_argument("--only", choices=["native", "kvmem"])
            sub.add_argument("--mtp", action="store_true")
        else:
            sub.add_argument("--tokenizer", type=Path, required=True)
        if action is report:
            sub.add_argument("logs", type=Path, nargs="+")
    args = parser.parse_args()
    args.action(args)


if __name__ == "__main__":
    main()
