"""Multi-session PolyStrata tool turns with real continuations, common raw BGEN protocol."""
import argparse
import hashlib
import json
import os
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import subprocess
import sys
import time


def digest(value):
    return hashlib.sha256(json.dumps(value).encode()).hexdigest()


def emit(**data):
    print(json.dumps(data), flush=True)


def recall_inputs(tok, close):
    """Independent 64K histories. The same project has different codes per slot."""
    import random

    def ids(text):
        return tok.encode(text, add_special_tokens=False).ids

    def answer(code):
        tokens = ids(str(code)) + [close]
        if len(tokens) != 9:
            raise ValueError("expected a Qwen tokenizer with single-digit tokens")
        return tokens

    projects = ("Atlas", "Boreal", "Juniper", "Ivory", "Orchid")
    codes = iter(random.Random(317).sample(range(10000000, 100000000), 24))
    chat = "<|im_end|>\n<|im_start|>assistant\n<think></think>"
    filler = ids("".join(f"Record {i} shows a routine inspection at station {i % 101}.\n"
                         for i in range(6000)))
    if len(filler) < 65536:
        raise ValueError("inspection text is too short")
    rows, probes = [], []
    for slot in range(4):
        header = (f"<|im_start|>system\nReasoning effort is set to off.\nWarehouse {slot}.<|im_end|>\n"
                  "<|im_start|>user\nRemember the inspection codes for later questions.\n")
        ready = next(codes)
        history = ids(header)
        questions, turns = [], []
        for i, depth in enumerate((6, 22, 39, 57, 96)):
            name = projects[(slot+i) % len(projects)]
            code = next(codes)
            at = 65536 * depth // 100
            history.extend(filler[len(history):at])
            history.extend(ids(f"\nThe eight-digit inspection code for Project {name} is {code}.\n"))
            questions.append(dict(project=name, offset=at, expected=str(code), ids=answer(code)))
            start = ids(f"\n<|im_start|>user\n<tool_response>\nWarehouse {slot} update {i}.\n")
            end = ids("\n</tool_response>\n" +
                      f"What is the eight-digit inspection code for Project {name}? "
                      "Reply only with the eight digits." + chat)
            turns.append(start + filler[4096*i:4096*i+1024-len(start)-len(end)] + end)
        suffix = ids(f"\nEnd of records. To acknowledge, reply with only the eight digits {ready}." + chat)
        history.extend(filler[len(history):65536-len(suffix)])
        history.extend(suffix)
        text = tok.decode(history, skip_special_tokens=False)
        if (len(history) != 65536 or any(len(x) != 1024 for x in turns)
                or any(text.count(q["expected"]) != 1 for q in questions)):
            raise ValueError("invalid history or ambiguous answer")
        # Ask out of document order, once per code. Earlier answers do not
        # contain the target of any later turn.
        order = (2, 0, 4, 1, 3)
        warm = ids(f"Probe warmup {slot}.")
        warm.extend(filler[:256-len(warm)])
        rows.append([warm, history] + [turns[i] for i in order])
        probes.append([dict(project="setup", expected=str(ready), ids=answer(ready))]
                      + [questions[i] for i in order])
    return dict(rows=rows, close=close, probes=probes)


def prepare(args):
    from tokenizers import Tokenizer
    from bench_polystrata_goodput import block

    tokenizer = Tokenizer.from_file(args.tokenizer)
    close = tokenizer.token_to_id("<|im_end|>")
    if close is None:
        raise ValueError("expected a Qwen tokenizer")
    if args.recall:
        if (args.batch, args.history, args.turns, args.append) != (4, 65536, 5, 1024):
            raise ValueError("the recall probe uses the default four sessions and five turns")
        args.inputs.write_text(json.dumps(recall_inputs(tokenizer, close)))
        return
    rows = []
    for slot in range(args.batch):
        # Independent histories from the first token. The continuation is a tool turn.
        def start(length, turn):
            prefix = tokenizer.encode(f"Session {slot}, archive {turn}.\n", add_special_tokens=False).ids
            return prefix + block(tokenizer, length - len(prefix), 0)
        rows.append([start(256, -1), start(args.history, 0)] +
                    [block(tokenizer, args.append, k + 1 + slot * args.turns) for k in range(args.turns)])
    args.inputs.write_text(json.dumps(dict(close=close, rows=rows)))


def wave(engine, writer, prompts, limit, managed):
    if limit < 2:
        raise ValueError("TPOT requires at least two generated tokens")
    batch = len(prompts)
    query = "query_begin=0 query_end=0 canonical_end={n} " if managed else ""
    payload = "".join(f"BGEN {i} {limit} temperature=0 seed=17 {query.format(n=len(p))}" + ",".join(map(str, p)) + "\n"
                      for i, p in enumerate(prompts))
    outputs = [[] for _ in prompts]
    admitted = []
    first = row = None
    finished = set()
    counters = dict(cpu_experts=0, gpu_experts=0, swapped_experts=0, steps=0, tokens=0, dur_ms=0)
    # The full prompt can exceed the pipe capacity. Read while writing.
    start = time.perf_counter()
    def feed():
        engine.stdin.write(payload)
        engine.stdin.flush()
    pending = writer.submit(feed)
    for line in engine.stdout:
        words = line.split()
        if not words:
            continue
        kind = words[0]
        if kind in ("ERR", "SERR"):
            raise RuntimeError(line.strip())
        if kind == "T":
            if first is not None or len(admitted) == batch:
                raise RuntimeError("unexpected first token " + line)
            first_ms = (time.perf_counter() - start) * 1000
            first = int(words[1])
        elif kind == "DONE":
            n = len(admitted)
            if (first is None or row is not None or int(words[1]) != 1 or int(words[2]) != len(prompts[n]) or
                    int(words[7]) or int(words[8]) + int(words[14]) != len(prompts[n])):
                raise RuntimeError("invalid admission " + line)
            extra = dict(x.split("=", 1) for x in words[16:] if "=" in x)
            row = dict(slot=n, prompt=len(prompts[n]), ttft_ms=first_ms, cached=int(words[8]),
                       read=int(words[14]), prompt_ms=float(words[3]), source=extra.get("cache_source"),
                       **{k:float(v) for k,v in extra.items() if k.endswith("_ms")})
        elif kind == "BADM":
            if row is None or words[1:3] != [str(len(admitted)), "1"]:
                raise RuntimeError(line.strip())
            outputs[len(admitted)].append(first)
            admitted.append(row)
            first = row = None
        elif kind == "BT":
            slot = int(words[1])
            if not 0 <= slot < len(admitted) or slot in finished:
                raise RuntimeError("unexpected decode token " + line)
            outputs[slot].append(int(words[2]))
        elif kind == "BDONE":
            slot = int(words[1])
            if (not 0 <= slot < len(admitted) or slot in finished or
                    words[2:4] != [str(limit), "length"] or len(outputs[slot]) != limit):
                raise RuntimeError("truncated or duplicate result " + line)
            finished.add(slot)
            last = time.perf_counter()
            a = admitted[slot]
            a["finished_ms"] = (last - start) * 1000
            a["tpot_ms"] = (a["finished_ms"] - a["ttft_ms"]) / (limit - 1)
            a["slo"] = a["ttft_ms"] <= 10000 and a["tpot_ms"] <= 100
            a["output_hash"] = digest(outputs[slot])
        elif kind == "TTRACE":
            event = json.loads(line.split(" ", 1)[1])
            if event["kind"] != "decode_window" or not event.get("batch"):
                continue
            for k in counters:
                counters[k] += event[k]
            if len(finished) == batch and counters["tokens"] == (limit - 1) * batch:
                pending.result()
                return start, last, outputs, admitted, counters
    raise RuntimeError("engine closed during a request")


def run(args):
    data = json.loads(args.inputs.read_text())
    probes = data.get("probes")
    if probes and args.tokens != 9:
        raise ValueError("use --tokens 9 for recall probes (eight digits and an end marker)")
    histories = [[] for _ in data["rows"]]
    batch = len(histories)
    if batch < 1 or len(data["rows"][0]) < 3 or len(set(map(len, data["rows"]))) != 1:
        raise ValueError("incomplete sessions")
    managed = args.variant != "native"
    command = [args.binary, "--model", args.model, "--batch", str(batch), "--max-context", str(args.context),
               "--prompt-batch", "256", "--kv", "q8_0", "--window", "1", "--no-draft", "--lookup", "0",
               "--threads", "12", "--vram-reserve-mib", "256", "--ram-experts-mib", "-1", "--cpu-share", "0",
               "--serve", "--trace-events", "--eos-ids", "2147483647"]
    env = os.environ.copy()
    for key in ("STRATA_GPU_EXPERTS", "STRATA_FREEZE_EXPERTS", "STRATA_KVMEM_LAZY_KV"):
        env.pop(key, None)
    env["STRATA_POLY_FULL_GRAPH"] = "0"
    if managed:
        command.extend(["--kvmem-budget", "32768", "--kvmem-gen-reserve", "16384", "--kvmem-block-tokens",
                        "32", "--kvmem-history-reuse", "--kvmem-sessions", str(batch + 1),
                        "--kvmem-host-mib", str(args.host_mib)])
        if args.verify_transfers:
            command.append("--kvmem-verify-transfers")
        env.update(KVMEM_POLY_TOOL_REFRESH="prefill", KVMEM_POLY_TOOL_REFRESH_MIN_SWAP="1",
                   KVMEM_POLY_STORAGE_METRICS="1", KVMEM_ASYNC_CAPTURE="1")
    emit(kind="config", variant=args.variant, command=command, batch=batch, tokens=args.tokens,
         inputs_sha256=hashlib.sha256(args.inputs.read_bytes()).hexdigest(),
         binary_sha256=hashlib.sha256(Path(args.binary).read_bytes()).hexdigest(),
         cpus=sorted(os.sched_getaffinity(0)),
         options={k:env[k] for k in env if k in ("KVMEM_POLY_DIRECT_SLOTS", "KVMEM_POLY_COMPACT_STEP",
                                                  "KVMEM_POLY_RETAIN_VIEW", "KVMEM_POLY_PACK_RESTORE",
                                                  "KVMEM_POLY_WIDE_COMPACT", "KVMEM_POLY_INPLACE_D2D",
                                                  "KVMEM_ASYNC_CAPTURE", "KVMEM_POLY_TOOL_REFRESH",
                                                  "KVMEM_POLY_TOOL_REFRESH_MIN_SWAP", "STRATA_POLY_FULL_GRAPH")})
    measured = []
    good = 0
    total = 0
    launch = time.perf_counter()
    with ThreadPoolExecutor(1) as writer, subprocess.Popen(command, stdin=subprocess.PIPE,
             stdout=subprocess.PIPE, stderr=sys.stderr, text=True, env=env) as engine:
        try:
            if not any(line.startswith("READY ") for line in engine.stdout):
                raise RuntimeError("engine initialization failed")
            ready_s = time.perf_counter() - launch
            for turn, blocks in enumerate(zip(*data["rows"]), start=-1):
                limit = args.tokens if turn > 0 or (turn == 0 and probes) else 32
                prompts = [h + ([data["close"]] if h and h[-1] != data["close"] else []) + x
                           for h, x in zip(histories, blocks)]
                start, end, outputs, rows, trace = wave(engine, writer, prompts, limit, managed)
                for i, r in enumerate(rows):
                    r.update(expected_cache=max(len(histories[i])-1, 0), new_tokens=len(blocks[i]))
                    if probes and turn >= 0:
                        probe = probes[i][turn]
                        r.update(probe=probe, output_ids=outputs[i], exact=outputs[i] == probe["ids"])
                    if turn > 0:
                        measured.append(r)
                        total += len(blocks[i]) + limit
                        if r["slo"]:
                            good += len(blocks[i]) + limit
                if turn == 1:
                    begin = start
                if turn >= 0:
                    histories = [p + o for p, o in zip(prompts, outputs)]
                startup = {"startup_s": ready_s} if turn == -1 else {}
                emit(kind="wave", turn=turn, wall_s=end-start, trace=trace, rows=rows, **startup)
            elapsed = end - begin
            print("QUIT", file=engine.stdin, flush=True)
            engine.stdout.read()
            if engine.wait() != 0:
                raise RuntimeError("engine failed at shutdown")
        finally:
            if engine.poll() is None:
                engine.kill()
                engine.wait()
    emit(kind="summary", variant=args.variant, wall_s=elapsed, requests=len(measured),
         good=sum(r["slo"] for r in measured), goodput_tps=good/elapsed, thru_tps=total/elapsed,
         output_tps=len(measured)*args.tokens/elapsed, reuse=sum(r["cached"] for r in measured),
         full_reuse=sum(r["cached"] == r["expected_cache"] for r in measured),
         cold_restarts=sum(r["cached"] == 0 for r in measured))


def runs(paths):
    for path in paths:
        config = None
        for line in path.read_text().splitlines():
            item = json.loads(line)
            kind = item["kind"]
            if kind == "config" and config is None:
                config, waves = item, []
            elif kind == "wave" and config is not None:
                if item["turn"] != len(waves) - 1 or len(item["rows"]) != config["batch"]:
                    raise ValueError(f"{path} has missing, repeated or partial waves")
                waves.append(item)
            elif kind == "summary" and config is not None:
                if item["variant"] != config["variant"] or len(waves) < 3:
                    raise ValueError(f"{path} has unmatched config and summary")
                yield dict(config=config, waves=waves, summary=item)
                config = None
            else:
                raise ValueError(f"{path} has an incomplete measurement")
        if config is not None:
            raise ValueError(f"{path} ends without a summary")


def summarize(group):
    rows = [r for run in group for wave in run["waves"][2:] for r in wave["rows"]]
    elapsed = sum(run["summary"]["wall_s"] for run in group)
    traces = [w["trace"] for run in group for w in run["waves"][2:]]
    tokens = group[0]["config"]["tokens"]
    good = [r for r in rows if r["ttft_ms"] <= 10000 and r["tpot_ms"] <= 100]
    if not rows or elapsed <= 0:
        raise ValueError("empty run")
    def percentile(metric):
        return sorted(r[metric] for r in rows)[(95 * len(rows) - 1) // 100]
    quality = {}
    if all("startup_s" in run["waves"][0] for run in group):
        quality["mean_startup_s"] = sum(run["waves"][0]["startup_s"] for run in group)/len(group)
    if any("exact" in r for r in rows):
        if not all("exact" in r for r in rows):
            raise ValueError("mixed recall and performance rows")
        quality.update(recall_hits=sum(r["exact"] for r in rows), recall_total=len(rows))
    return dict(**quality, runs=len(group), requests=len(rows), good=len(good), slo_pct=100*len(good)/len(rows),
                goodput_tps=sum(r["new_tokens"]+tokens for r in good)/elapsed,
                output_tps=tokens*len(rows)/elapsed, wall_s=elapsed,
                mean_history_setup_s=sum(run["waves"][1]["wall_s"] for run in group)/len(group),
                full_reuse=sum(r["cached"]==r["expected_cache"] for r in rows),
                cold_restarts=sum(r["cached"]==0 for r in rows),
                ttft_p95_ms=percentile("ttft_ms"), tpot_p95_ms=percentile("tpot_ms"),
                mean_kvmem_ms=sum(r.get("kvmem_ms",0) for r in rows)/len(rows),
                cpu_experts=sum(t["cpu_experts"] for t in traces),
                swapped_experts=sum(t["swapped_experts"] for t in traces),
                decode_s=sum(t["dur_ms"] for t in traces)/1000)


def probe_signature(run):
    """Verify answers from the generated tokens, including the setup acknowledgement."""
    rows = [row for wave in run["waves"][1:] for row in wave["rows"]]
    if not any({"probe", "output_ids", "exact"} & row.keys() for row in rows):
        return None
    for i, row in enumerate(rows):
        if (row.get("slot") != i % run["config"]["batch"] or
                not {"probe", "output_ids", "exact"} <= row.keys() or
                len(row["output_ids"]) != run["config"]["tokens"] or
                digest(row["output_ids"]) != row.get("output_hash") or
                row["exact"] is not (row["output_ids"] == row["probe"]["ids"])):
            raise ValueError("inconsistent recall result")
    return json.dumps([row["probe"] for row in rows], sort_keys=True)


def storage_counters(run, path):
    """Align tool refreshes to prompt frontiers. Only applied swaps count."""
    lines = path.read_text().splitlines()

    def metrics(prefix):
        return [dict(pair.split("=", 1) for pair in line.split() if "=" in pair)
                for line in lines if line.startswith(prefix + " ")]

    queries = [q for q in metrics("KVMEM_QUERY") if q.get("source") == "tool_refresh"]
    transfers = metrics("KVMEM_NATIVE_IO")
    storage = metrics("KVMEM_STORAGE")
    rows = [row for wave in run["waves"] for row in wave["rows"]]
    start = 2 * run["config"]["batch"]
    if (len(transfers) != len(rows) or len(storage) != len(rows) or
            [int(q["frontier"]) for q in queries] != [r["prompt"] - 1 for r in rows]):
        raise ValueError(f"{path} does not match the session admissions")
    swaps = []
    for q in queries[start:]:
        if q["recall"] not in ("0", "1"):
            raise ValueError("invalid recall flag")
        swaps.append([int(q["swapped_in"]), int(q["swapped_out"])] if q["recall"] == "1" else [0, 0])
    h2d = [int(t["view_h2d_bytes"]) for t in transfers]
    if h2d != sorted(h2d):
        raise ValueError("non-monotonic transfer counters")
    return dict(swap_pairs=swaps, swap_in=sum(i for i, _ in swaps), swap_out=sum(j for _, j in swaps),
                retained_views=len(metrics("KVMEM_VIEW_REUSE")), view_h2d_bytes=h2d[-1]-h2d[start-1],
                h2d_at_end_of_setup=h2d[start-1], h2d_at_last_admission=h2d[-1],
                early_archive=[int(m["early"]) for m in metrics("KVMEM_ASYNC_SPILL")],
                errors=max(int(s["errors"]) for s in storage))


def compare(records, reference, candidate):
    groups = {v:[r for r in records if r["config"]["variant"] == v] for v in (reference, candidate)}
    if reference == candidate or not groups[reference] or len(groups[reference]) != len(groups[candidate]):
        raise ValueError("need equal numbers of reference and candidate runs")
    common = set()
    for variant, group in groups.items():
        configs = [r["config"] for r in group]
        if len({(cfg["binary_sha256"], tuple(cfg["command"][1:]),
                 json.dumps(cfg.get("options", {}), sort_keys=True)) for cfg in configs}) != 1:
            raise ValueError(f"mixed builds or settings for {variant}")
        for run in group:
            cfg = run["config"]
            cmd = cfg["command"][1:]
            if "--serve" not in cmd:
                raise ValueError("missing engine serving options")
            # run() appends the managed-only arguments after the shared flags
            # (including --trace-events and --eos-ids). Two managed builds
            # must also agree on the budget, host tier and verification mode.
            if "native" in groups and variant != "native" and "--kvmem-budget" in cmd:
                start = cmd.index("--kvmem-budget")
                if any(x.startswith("--") and not x.startswith("--kvmem-") for x in cmd[start:]):
                    raise ValueError("unexpected shared option after KVMem options")
                cmd = cmd[:start]
            signature = (cfg["inputs_sha256"], cfg["batch"], cfg["tokens"], tuple(cfg["cpus"]),
                         tuple(cmd), cfg.get("options", {}).get("STRATA_POLY_FULL_GRAPH"), len(run["waves"]),
                         probe_signature(run))
            common.add(signature)
            for w in run["waves"][2:]:
                if w["trace"]["tokens"] != cfg["batch"]*(cfg["tokens"]-1):
                    raise ValueError("incomplete decode counter")
    if len(common) != 1:
        raise ValueError("inputs, devices or engine options differ")
    scores = {v:summarize(g) for v,g in groups.items()}
    deltas = {}
    for metric in ("goodput_tps", "output_tps"):
        base = scores[reference][metric]
        deltas[metric] = 100*(scores[candidate][metric]/base-1) if base > 0 else None
    return dict(summary=scores, delta_pct=deltas, runs=records)


def report(args):
    result = compare(list(runs(args.logs)), args.reference, args.candidate)
    if args.candidate_log:
        managed = [r for r in result["runs"] if r["config"]["variant"] == args.candidate]
        if len(managed) != len(args.candidate_log):
            raise ValueError("need one stderr log per candidate run in run order")
        result["io"] = [storage_counters(r, path) for r, path in zip(managed, args.candidate_log)]
    print(json.dumps(result, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(required=True)
    prep = subs.add_parser("prepare")
    prep.add_argument("--inputs", required=True, type=Path)
    prep.add_argument("--tokenizer", required=True)
    for k, n in (("history",65536),("append",1024),("turns",5),("batch",4)):
        prep.add_argument("--"+k, type=int, default=n)
    prep.add_argument("--recall", action="store_true",
                      help="prepare separate multi-turn code probes for run --tokens 9")
    prep.set_defaults(action=prepare)
    test = subs.add_parser("run")
    test.add_argument("--inputs", required=True, type=Path)
    test.add_argument("--binary", required=True)
    test.add_argument("--model", required=True)
    test.add_argument("--variant", required=True)
    test.add_argument("--tokens", default=512, type=int)
    test.add_argument("--verify-transfers", action="store_true")
    test.add_argument("--host-mib", default=8192, type=int)
    test.add_argument("--context", default=81920, type=int)
    test.set_defaults(action=run)
    summary = subs.add_parser("report")
    summary.add_argument("logs", nargs="+", type=Path)
    summary.add_argument("--reference", default="native")
    summary.add_argument("--candidate", default="kvmem")
    summary.add_argument("--candidate-log", action="append", type=Path,
                         help="KVMem stderr for tool refresh and storage metrics, once per candidate run")
    summary.set_defaults(action=report)
    args = parser.parse_args()
    args.action(args)


if __name__ == "__main__":
    main()
