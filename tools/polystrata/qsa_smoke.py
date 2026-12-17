"""Single-owner Qwen4 worker replay. The tool result is a fixed synthetic response."""
import argparse
from contextlib import nullcontext
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time


def make_fixture(tokenizer, needle=False):
    from transformers import AutoTokenizer

    path = Path(tokenizer)
    tok = AutoTokenizer.from_pretrained(path.parent if path.is_file() else path, local_files_only=True)
    tool = dict(name="warehouse_lookup", description="Get the current warehouse access word.",
                parameters={"type": "object", "properties": {}, "required": []})
    arguments = {}
    query = ("\nCall the warehouse_lookup tool with no arguments to get the current warehouse access word. "
             "After the tool responds, reply with the access word only.")
    if needle:
        arguments = {"code": "VIOLET"}
        tool["parameters"] = {"type": "object", "properties": {"code": {"type": "string"}}, "required": ["code"]}
        query = ("\nFind the warehouse lookup code for the special shipment AURORA in the report. "
                 "Call warehouse_lookup with that code. After the tool responds, reply with the access word only.")
    call = dict(type="function", function={"name": tool["name"], "arguments": arguments})
    marker = "__KVMEM_HISTORY__"
    messages = [{"role": "user", "content": marker}]

    def render():
        return tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                       enable_thinking=False, tools=[tool])

    def encode(text):
        return tok.encode(text, add_special_tokens=False)

    question = render()
    before, trailer = question.split(marker)
    messages.append({"role": "assistant", "content": "", "tool_calls": [call]})
    messages.append({"role": "tool", "content": "The access word is ORCHID. Return exactly ORCHID without punctuation."})
    continuation = render()
    if not continuation.startswith(question):
        raise ValueError("the Qwen4 template did not retain the request prefix")
    expected, after = continuation[len(question):].split("<|im_end|>", 1)
    return dict(answer=encode("ORCHID"), end=encode("<|im_end|>"), call=encode(expected),
                prefix=encode(before + "Warehouse report follows.\n"),
                body=encode("".join(f"Entry {i} is in room {31*i%97}, count {i*7%169}.\n" for i in range(257))),
                query=encode(query),
                needle=encode("\nSpecial shipment AURORA. Its warehouse lookup code is VIOLET.\n") if needle else [],
                trailer=encode(trailer), tool=encode(after), plain=encode("\nContinue the previous answer.\n"))


def request(proc, kind, prompt, span, limit, tool=False):
    key = " tool_result=1" if tool else ""
    start = time.monotonic()
    print(f"GEN {limit} temperature=0 seed=17 query_begin={span[0]} query_end={span[1]}{key} " +
          ",".join(map(str, prompt)), file=proc.stdin, flush=True)
    output = []
    for line in proc.stdout:
        if line.startswith("ERR"):
            raise RuntimeError(line.strip())
        if line.startswith("T "):
            if not output:
                ttft = (time.monotonic() - start) * 1000
            output.append(int(line.split()[1]))
        if line.startswith("DONE "):
            p = line.split()
            if not output or len(output) != int(p[1]) or int(p[2]) != len(prompt):
                raise RuntimeError("unexpected length " + line)
            print(json.dumps(dict(kind=kind, prompt=len(prompt), cached=int(p[8]), ttft_ms=round(ttft, 2),
                                  prompt_ms=float(p[3]), decode_ms=float(p[4]), output=output,
                                  sha256=hashlib.sha256(json.dumps(output).encode()).hexdigest())), flush=True)
            return prompt + output
    raise RuntimeError("worker stopped during " + kind)


def check_log(path, rows, parked, mtp=False):
    records = {}
    for line in path.read_text(errors="replace").splitlines():
        if line.startswith("KVMEM_"):
            kind, *items = line.split()
            records.setdefault(kind, []).append(dict(x.split("=", 1) for x in items if "=" in x))
    profile = records["KVMEM_INDEXER"][0]
    layers = int(profile["layers"])
    if (profile["query"], profile["prefill"], int(profile["decode_rows"])) != ("qsa_indexer", "indexer_raw", rows):
        raise AssertionError("unexpected profile " + str(profile))
    live = [r for r in records.get("KVMEM_LAYER_Q", []) if r.get("source") == "qsa_indexer"]
    if not layers or len({r["layer"] for r in live}) != layers:
        raise AssertionError("incomplete native layer coverage")
    if not any(int(r["positive_pages"]) for r in records.get("KVMEM_INDEXER_PRESSURE", [])):
        raise AssertionError("no raw evidence at prefill pressure")
    if mtp:
        windows = [(int(r["offered"]), int(r["accepted"])) for r in records.get("KVMEM_MTP", [])]
        if not any(accepted for _, accepted in windows) or not all(0 <= a <= n for n, a in windows):
            raise AssertionError("no verified MTP draft tokens " + str(windows))
        # Qwen4's private draft KV shares the first target's IDs. It
        # contributes extra planes to that transfer and no extra Q score.
        transfers = [r for r in records["KVMEM_LAYER_TRANSFER"] if r["event"] == "query"]
        planes = {int(r["layer"]): int(r["planes"]) for r in transfers}
        if (len(planes) != layers or len(planes) < 2 or
                planes[min(planes)] <= max(planes[k] for k in planes if k != min(planes))):
            raise AssertionError("missing first-layer draft planes " + str(planes))
        print(json.dumps({"mtp_offered": sum(n for n, _ in windows),
                          "mtp_accepted": sum(a for _, a in windows)}))
    gap = records.get("KVMEM_TOOL_GAP", [])
    if not rows and gap:
        raise AssertionError("disabled worker performed tool-time work")
    if rows:
        hits = [r for r in gap if r.get("hit") == "1"]
        if len(hits) != 1 or (hits[0].get("parked") == "1") != parked:
            raise AssertionError("expected exactly one matching tool restore " + str(gap))
        requests = records["KVMEM_LAYER_REUSE"]
        if len(requests) != 3 + int(parked) or hits[0]["frontier"] != requests[-2]["resume"]:
            raise AssertionError("restored a different turn")
        for event in ("launched", "ready"):
            if not any(r.get(event) == "1" and r.get("frontier") == hits[0]["frontier"] for r in gap):
                raise AssertionError("missing " + event + " for restored history")
    print(json.dumps({"validated_layers": layers, "decode_rows": rows, "parked": parked}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokenizer", help="local Qwen4 tokenizer directory with a chat template")
    parser.add_argument("--needle", action="store_true",
                        help="include a required tool argument halfway through history")
    parser.add_argument("--fixture", type=Path, required=True)
    parser.add_argument("--worker-log", type=Path,
                        help="save stderr and check native QSA, Pressure and tool events")
    parser.add_argument("--history", type=int, default=65536)
    parser.add_argument("--park", action="store_true")
    parser.add_argument("--gap", type=float, default=1.)
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if args.tokenizer:
        args.fixture.write_text(json.dumps(make_fixture(args.tokenizer, args.needle)))
    elif args.needle:
        parser.error("--needle requires --tokenizer when creating a fixture")
    if not args.command:
        return
    data = json.loads(args.fixture.read_text())
    prefix = data["prefix"] + data["body"] * (1 + args.history // len(data["body"]))
    if data.get("needle"):
        at = args.history // 2
        if at < len(data["prefix"]) or at + len(data["needle"]) > args.history:
            parser.error("not enough history for the needle")
        prefix[at:at+len(data["needle"])] = data["needle"]
    prompt = prefix[:args.history] + data["query"] + data["trailer"]
    span = (args.history, args.history + len(data["query"]))
    if args.command[0] != "--" or len(args.command) < 2:
        parser.error("supply the worker command after --")
    log = args.worker_log.open("w") if args.worker_log else nullcontext()
    mtp = "--kvmem-mtp" in args.command
    env = os.environ.copy()
    if mtp and args.worker_log:
        env["KVMEM_POLY_DECODE_METRICS"] = "1"
    with log as stderr, subprocess.Popen(args.command[1:], text=True, stdin=subprocess.PIPE,
                                         stdout=subprocess.PIPE, stderr=stderr, env=env) as worker:
        try:
            if not any(line.startswith("READY ") for line in worker.stdout):
                raise RuntimeError("worker initialization failed")
            history = request(worker, "query", prompt, span, max(32, len(data["call"]) + 1))
            emitted = history[len(prompt):]
            if emitted[-1:] == data["end"]:
                emitted = emitted[:-1]
            if emitted != data["call"]:
                raise AssertionError("expected the warehouse_lookup tool call, got " + str(emitted))
            print(json.dumps({"exact_tool_call": True}), flush=True)
            if args.park:
                request(worker, "interloper", data["plain"] + data["trailer"], (0, 0), 3)
            time.sleep(args.gap)
            if history[-1:] != data["end"]:
                history += data["end"]
            prompt = history + data["tool"]
            history = request(worker, "tool", prompt, (0, 0), 16, True)
            result = history[len(prompt):]
            if result[-1:] == data["end"]:
                result = result[:-1]
            print(json.dumps({"exact_tool_answer": result == data["answer"]}), flush=True)
            request(worker, "plain", history + data["plain"], (0, 0), 4)
            if result != data["answer"]:
                raise AssertionError("unexpected tool answer " + str(result))
        finally:
            if worker.poll() is None:
                print("QUIT", file=worker.stdin, flush=True)
    if worker.returncode:
        raise RuntimeError("worker exited with " + str(worker.returncode))
    if args.worker_log:
        flag = "--kvmem-layerwise-decode-query-rows"
        rows = int(args.command[args.command.index(flag)+1]) if flag in args.command else 0
        check_log(args.worker_log, rows, args.park, mtp)


if __name__ == "__main__":
    main()
