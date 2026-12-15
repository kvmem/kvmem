"""Paired Qwen4 throughput using the raw PolyStrata engine protocol.

Use 'prepare' next to bench_polystrata_capture.py on a tokenizer host, then
'run' with the prepared JSON and two binaries on the same single GPU.
No model loading or warm-up time is charged to requests.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import time


def digest(value):
    return hashlib.sha256(json.dumps(value).encode()).hexdigest()


def prepare(args):
    from tokenizers import Tokenizer
    from bench_polystrata_capture import prompt

    tokenizer = Tokenizer.from_file(args.tokenizer)
    data = {}
    for length, count in ((256, 80), (4096, 32), (65536, 6)):
        rows = []
        for i in range(count):
            ids, _ = prompt(tokenizer, length - 1, i)
            # Distinct first positions avoid accidental prefix hits across slots.
            ids.insert(0, 15 + i)
            rows.append(ids)
        data[length] = rows
    args.inputs.write_text(json.dumps(data))


def single(proc, ids, limit, managed, mtp):
    query = "query_begin=0 query_end=0 " if managed else ""
    command = f"GEN {limit} temperature=0 seed=17 {query}" + ",".join(map(str, ids))
    output = []
    windows = []
    start = time.perf_counter()
    print(command, file=proc.stdin, flush=True)
    for line in proc.stdout:
        parts = line.split()
        if not parts:
            continue
        if parts[0] in ("ERR", "SERR"):
            raise RuntimeError(line)
        if parts[0] == "T":
            if not output:
                first = time.perf_counter()
            output.append(int(parts[1]))
        if parts[0] == "TTRACE":
            trace = json.loads(line.split(" ", 1)[1])
            if trace["kind"] == "decode_window":
                windows.append(dict(dur_ms=trace["dur_ms"], tokens=trace["tokens"]))
        if parts[0] == "DONE":
            end = time.perf_counter()
            if (int(parts[1]) != limit or len(output) != limit or int(parts[2]) != len(ids)
                    or parts[5] != "length" or (int(parts[7]) > 0) != mtp or int(parts[8])):
                raise RuntimeError("unexpected counts, reuse or drafts " + line)
            timing = {k: float(v) for k, v in (x.split("=") for x in parts if "_ms=" in x)}
            timing["prompt_ms"] = float(parts[3])
            return dict(wall_ms=(end - start) * 1000, decode_ms=(end - first) * 1000,
                        ttft_ms=[(first - start) * 1000], admissions=[timing], windows=windows,
                        outputs=[digest(output)], prompts=[digest(ids)],
                        accepted=int(parts[6]), offered=int(parts[7]))
    raise RuntimeError("engine exited mid-request")


def request(proc, prompts, limit, managed, args):
    if args.solo:
        return single(proc, prompts[0], limit, managed, args.mtp)
    count = len(prompts)
    query = "query_begin=0 query_end=0 " if managed else ""
    commands = "".join(
        f"BGEN {i} {limit} temperature=0 seed=17 {query}" + ",".join(map(str, ids)) + "\n"
        for i, ids in enumerate(prompts))
    outputs = [[] for _ in prompts]
    admissions, done, windows, ttft = [], set(), [], []
    traced = 0
    start_counts = []
    finished_ms = [None] * count
    start = time.perf_counter()
    proc.stdin.write(commands)
    proc.stdin.flush()
    for line in proc.stdout:
        parts = line.split()
        if not parts:
            continue
        event = parts[0]
        if event in ("ERR", "SERR"):
            raise RuntimeError(line)
        if event == "T":
            ttft.append((time.perf_counter() - start) * 1e3)
            first = int(parts[1])
        if event == "DONE":
            if (parts[1:3] != ["1", str(len(prompts[0]))] or int(parts[8]) or int(parts[7])):
                raise RuntimeError("unexpected admission counts, reuse or drafts " + line)
            timing = {k: float(v) for k, v in (x.split("=") for x in parts if "_ms=" in x)}
            timing["prompt_ms"] = float(parts[3])
        if event == "BADM":
            idx = int(parts[1])
            if int(parts[2]) != 1 or outputs[idx] or idx != len(admissions):
                raise RuntimeError(line)
            outputs[idx].append(first)
            admissions.append(timing)
            if len(admissions) == count:
                decode_start = time.perf_counter()
                start_counts = [len(x) for x in outputs]
        if event == "BT":
            outputs[int(parts[1])].append(int(parts[2]))
        if event == "BDONE":
            if int(parts[2]) != limit or parts[3] != "length":
                raise RuntimeError(line)
            slot = int(parts[1])
            if slot in done:
                raise RuntimeError("duplicate completion " + line)
            done.add(slot)
            finished_ms[slot] = (time.perf_counter() - start) * 1000
            if len(done) == count:
                end = time.perf_counter()
        if event == "TTRACE":
            trace = json.loads(line.split(" ", 1)[1])
            if trace["kind"] == "decode_window" and trace.get("batch"):
                if trace["drafts_offered"] or trace["steps"] <= 0:
                    raise RuntimeError(line)
                traced += trace["tokens"]
                fields = ("dur_ms", "steps", "active_slots", "tokens",
                          "gpu_experts", "cpu_experts", "swapped_experts")
                windows.append({k: trace[k] for k in fields})
                if len(done) == count and traced >= count * (limit - 1):
                    break
    else:
        raise RuntimeError("engine exited mid-batch")
    if ([len(x) for x in outputs] != [limit] * count or len(ttft) != count or
            traced != count * (limit - 1)):
        raise RuntimeError(f"unmatched batch {start_counts} {traced} {len(ttft)}")
    if args.interleaved:
        # The engine decodes active slots between chunks of the next prefill.
        # Only the traced decode windows separate that work from prefill.
        decode_ms = sum(w["dur_ms"] for w in windows)
    else:
        if start_counts != [1] * count or any(
                w["active_slots"] != count or w["tokens"] != count * w["steps"] for w in windows):
            raise RuntimeError(f"partial batch {start_counts}")
        decode_ms = (end - decode_start) * 1000
    return dict(wall_ms=(end - start) * 1000, decode_ms=decode_ms, finished_ms=finished_ms,
                interleaved=args.interleaved, tokens_at_last_admission=start_counts,
                ttft_ms=ttft, admissions=admissions, windows=windows,
                outputs=[digest(ids) for ids in outputs], prompts=[digest(ids) for ids in prompts],
                first_tokens=[seq[:16] for seq in outputs])


def measure(args, data, variant, batch, experts, sweep):
    managed = variant != "native"
    binary = args.managed if variant == "kvmem" else (args.baseline_kvmem or args.native)
    command = [binary, "--model", args.model, "--batch", str(0 if args.solo else batch),
               "--max-context", str(max(49152, args.prompt + args.tokens)),
               "--kv-whole", "--prompt-batch", "256", "--kv", "q8_0", "--window", "1",
               "--no-draft", "--lookup", "0", "--threads", "12", "--vram-reserve-mib", str(args.reserve_mib),
               "--ram-experts-mib", "-1", "--serve", "--trace-events",
               "--eos-ids", "2147483647", "--cpu-share", "0"]
    if args.auto:
        command.remove("--kv-whole")
    if args.mtp:
        command.remove("--no-draft")
        command[command.index("--window") + 1] = "3"
        if managed:
            command.append("--kvmem-mtp")
    env = os.environ.copy()
    if managed:
        env.pop("STRATA_KVMEM_LAZY_KV", None)
    if experts:
        env["STRATA_GPU_EXPERTS"] = str(experts)
    else:
        env.pop("STRATA_GPU_EXPERTS", None)
    if managed:
        command.extend(["--kvmem-budget", "32768", "--kvmem-gen-reserve", "16384",
                        "--kvmem-block-tokens", "32", "--kvmem-host-mib", "4096"])
        env.update(KVMEM_POLY_TOOL_REFRESH="prefill", KVMEM_POLY_TOOL_REFRESH_MIN_SWAP="1",
                   KVMEM_POLY_STORAGE_METRICS="1", KVMEM_ASYNC_CAPTURE="1")
    with tempfile.TemporaryFile(mode="w+t") as log:
        with subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                              stderr=log, env=env, text=True) as proc:
            try:
                for line in proc.stdout:
                    if line.startswith("READY "):
                        break
                else:
                    raise RuntimeError("engine initialization failed")
                request(proc, data["256"][:batch], 48, managed, args)
                offset = (sweep + int(args.prompt == 256)) * batch
                prompts = data[str(args.prompt)][offset:offset + batch]
                if len(prompts) != batch:
                    raise ValueError("too few prompts")
                sample = request(proc, prompts, args.tokens, managed, args)
                if not args.solo and len(sample["windows"]) < 3:
                    raise RuntimeError("too short for steady-state windows")
                print("QUIT", file=proc.stdin, flush=True)
                proc.stdout.read()
                if proc.wait():
                    raise RuntimeError("engine returned an error")
            except BaseException:
                proc.kill()
                proc.wait()
                log.seek(0)
                print(log.read()[-3000:], file=sys.stderr)
                raise
        log.seek(0)
        logs = log.read()
    cache = re.search(r"cache set (\d+) experts fnv (\w+)", logs)
    loaded = re.search(r"loaded in [\d.]+ s; (\d+) of (\d+) routed experts", logs)
    if not loaded or (experts and (not cache or int(cache[1]) != experts or int(loaded[1]) != experts)):
        raise RuntimeError("unexpected expert allocation " + logs[:900])
    lines = [x for x in logs.splitlines() if x.startswith((
        "KVMEM_QUERY ", "KVMEM_NATIVE_IO ", "KVMEM_ASYNC_SPILL ", "KVMEM_AUX ", "KVMEM_LEDGER ",
        "KVMEM_RESIDENCY "))]
    return dict(variant=variant, batch=batch, sweep=sweep, experts=int(loaded[1]),
                fnv=cache[2] if cache else None, prompt=args.prompt, tokens=args.tokens,
                command=command, logs=lines, full_graph=env.get("STRATA_POLY_FULL_GRAPH"),
                step_halves=env.get("STRATA_POLY_STEP_HALVES"),
                cpus=sorted(os.sched_getaffinity(0)), **sample)


def run(args):
    data = json.loads(args.inputs.read_text())
    if args.interleaved and args.solo:
        raise ValueError("--interleaved requires batch mode")
    if args.mtp and not args.solo:
        raise ValueError("MTP requires --solo")
    if str(args.prompt) not in data:
        raise ValueError("requested prompt length not in the prepared inputs")
    if args.repeats < 1 or args.tokens < 2:
        raise ValueError("need at least one paired trial and two output tokens")
    for spec in args.groups:
        batch, experts = map(int, spec.split(":"))
        if batch < 1 or batch > 16 or experts < 0:
            raise ValueError("invalid batch or expert count")
        if args.auto:
            experts = 0
        elif experts == 0:
            raise ValueError("a fixed comparison needs a positive number of experts")
        if args.solo and batch != 1:
            raise ValueError("solo mode requires concurrency 1")
        if (args.repeats + int(args.prompt == 256)) * batch > len(data[str(args.prompt)]):
            raise ValueError("too few prompts for the requested trials")
        for sweep in range(args.repeats):
            pair = []
            reference = "baseline" if args.baseline_kvmem else "native"
            for variant in ([reference, "kvmem"] if sweep % 2 == 0 else ["kvmem", reference]):
                row = measure(args, data, variant, batch, experts, sweep)
                print(json.dumps(row), flush=True)
                pair.append(row)
            if pair[0]["prompts"] != pair[1]["prompts"] or pair[0]["fnv"] != pair[1]["fnv"]:
                raise RuntimeError("input or expert mismatch")


def summarize(rows):
    """Aggregate paired trials by elapsed time, retaining mismatches."""
    groups = {}
    for r in rows:
        cmd = r["command"]
        mode = "solo" if cmd[cmd.index("--batch") + 1] == "0" else "batch"
        if r.get("interleaved"):
            mode = "interleaved"
        allocation = "auto" if "--kv-whole" not in cmd else "fixed"
        key = (mode, allocation, r["prompt"], r["tokens"], r["batch"],
               cmd[cmd.index("--window") + 1], r.get("step_halves"))
        trials = groups.setdefault(key, {})
        pair = trials.setdefault(r["sweep"], {})
        if r["variant"] in pair:
            raise ValueError("duplicate trial")
        pair[r["variant"]] = r

    summary = []
    for (mode, allocation, prompt_len, tokens, count, window, halves), trials in groups.items():
        matches = 0
        reference = "baseline" if "baseline" in next(iter(trials.values())) else "native"
        for pair in trials.values():
            a, b = pair[reference], pair["kvmem"]
            if (a["prompts"] != b["prompts"] or a["fnv"] != b["fnv"]
                    or a.get("cpus") != b.get("cpus") or a["full_graph"] != b["full_graph"]):
                raise ValueError("unmatched pair")
            matches += sum(x == y for x, y in zip(a["outputs"], b["outputs"]))
        result = dict(mode=mode, allocation=allocation, prompt=prompt_len, tokens=tokens,
                      batch=count, window=int(window), step_halves=halves, matches=matches,
                      requests=count * len(trials))
        for variant in (reference, "kvmem"):
            samples = [p[variant] for p in trials.values()]
            windows = [w for s in samples for w in s["windows"][1:-1]]
            n = len(samples) * count
            metrics = dict(
                loaded_experts=[s["experts"] for s in samples],
                e2e_tps=1000 * n * tokens / sum(s["wall_ms"] for s in samples),
                decode_tps=1000 * n * (tokens - 1) / sum(s["decode_ms"] for s in samples),
                ttft_ms=sum(sum(s["ttft_ms"]) for s in samples) / n,
                prompt_ms=sum(a["prompt_ms"] for s in samples for a in s["admissions"]) / n,
                kvmem_ms=sum(a.get("kvmem_ms", 0) for s in samples for a in s["admissions"]) / n,
            )
            # Each slot finishes no later than the last BDONE, so this is a
            # conservative per-request upper bound even with staggered admission.
            latencies = [(t, (end - t) / (tokens - 1)) for s in samples
                         for t, end in zip(s["ttft_ms"], s.get("finished_ms", [s["wall_ms"]] * count))]
            worst = max(tpot for _, tpot in latencies)
            metrics["tpot_upper_ms"] = worst
            metrics["max_ttft_ms"] = max(max(s["ttft_ms"]) for s in samples)
            # Staggered admissions can leave only some slots within the TTFT
            # limit. Count them when the TPOT bound proves each one qualifies.
            eligible = [tpot for t, tpot in latencies if t <= 10000]
            if tokens < 16 or all(t <= 100 for t in eligible) or all("finished_ms" in s for s in samples):
                good = sum(tokens < 16 or t <= 100 for t in eligible)
                metrics["good_requests"] = good
                metrics["goodput_tps"] = (1000 * good * (prompt_len + tokens)
                                          / sum(s["wall_ms"] for s in samples))
            if mode == "batch":
                metrics["steady_tps"] = (1000 * sum(w["tokens"] for w in windows)
                                         / sum(w["dur_ms"] for w in windows))
            result[variant] = metrics
        for key in ("e2e_tps", "decode_tps", "steady_tps"):
            if key in result[reference]:
                result[key + "_delta_pct"] = 100 * (result["kvmem"][key] / result[reference][key] - 1)
        if mode != "interleaved":
            result["extra_ms_per_step"] = 1000 * count * (
                1 / result["kvmem"]["decode_tps"] - 1 / result[reference]["decode_tps"])
        summary.append(result)
    return summary


def report(args):
    rows = []
    for path in args.logs:
        with path.open() as source:
            rows.extend(json.loads(line) for line in source if line.strip())
    print(json.dumps(dict(summary=summarize(rows), runs=rows), indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(required=True)
    prep = commands.add_parser("prepare")
    prep.add_argument("--tokenizer", required=True)
    prep.add_argument("--inputs", type=Path, required=True)
    prep.set_defaults(action=prepare)
    test = commands.add_parser("run")
    test.add_argument("--inputs", type=Path, required=True)
    ref = test.add_mutually_exclusive_group()
    ref.add_argument("--native", default="./native-strata-poly")
    ref.add_argument("--baseline-kvmem", help="Compare against another KVMem build instead of native")
    test.add_argument("--managed", default="./cont-strata-poly")
    test.add_argument("--model", required=True)
    test.add_argument("--auto", action="store_true",
                      help="Use each engine's own KV allocation and automatic expert placement")
    test.add_argument("--interleaved", action="store_true",
                      help="Allow partial batches and measure decode from traced windows")
    test.add_argument("--mtp", action="store_true", help="Enable window-3 MTP with --solo")
    test.add_argument("--solo", action="store_true", help="Use the non-batch GEN path for C=1")
    test.add_argument("--reserve-mib", type=int, default=256)
    test.add_argument("--prompt", type=int, default=256)
    test.add_argument("--tokens", type=int, default=384)
    test.add_argument("--repeats", type=int, default=2)
    test.add_argument("--groups", nargs="+", default=["1:10240", "2:9900", "4:9150", "8:7700"])
    test.set_defaults(action=run)
    summary = commands.add_parser("report", help="Aggregate JSONL run files")
    summary.add_argument("logs", type=Path, nargs="+")
    summary.set_defaults(action=report)
    args = parser.parse_args()
    args.action(args)


if __name__ == "__main__":
    main()
