"""Eight closed-loop local tool agents. Run in a fresh output directory per worker.
Only local, trusted launcher plans are supported. See --help for the options.
"""
import argparse
import concurrent.futures
import hashlib
import json
import math
import os
from pathlib import Path
import re
import runpy
import socket
import sqlite3
import subprocess
import sys
import threading
import time
import urllib.request
import urllib.error
from collections import Counter

now = time.perf_counter
N = 8


def dump(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf8")


def tool(name, description, fields):
    return dict(type="function", function=dict(name=name, description=description, parameters=dict(
        type="object", properties={k: dict(type=v) for k, v in fields.items()},
        required=list(fields), additionalProperties=False)))


TOOLS = [
    tool("lookup", "Look up a shipment by reference. Returns the bin ID.", {"reference": "string"}),
    tool("inspect_bin", "Read the bin's SKU and available units from inventory.", {"bin_id": "string"}),
    tool("file_report", "Save the verified shipment report. Use the exact database values.",
         {"reference": "string", "sku": "string", "units": "integer"}),
]


class Depot:
    def __init__(self, root, i):
        self.root = root / f"agent{i}"
        self.root.mkdir()
        self.db = sqlite3.connect(self.root / "depot.db", check_same_thread=False)
        self.db.execute("CREATE TABLE stock(ref TEXT PRIMARY KEY, bin TEXT UNIQUE, sku TEXT, units INTEGER)")
        self.rows = []
        for j in range(512):
            code = hashlib.sha256(f"stock-v1-{i}-{j}".encode()).hexdigest().upper()
            self.rows.append((f"S{i}{j:03d}", "B" + code[:5], "K" + code[6:11], int(code[-4:], 16) % 900 + 100))
        self.db.executemany("INSERT INTO stock VALUES (?,?,?,?)", self.rows)
        self.db.commit()

    def messages(self, j):
        ref = self.rows[j][0]
        return [dict(role="user", content=(
            f"Audit shipment {ref}. Use lookup, then inspect_bin, then file_report. "
            "Make one tool call at a time. Copy values exactly. After successful filing reply with the reference, "
            "SKU and units on one line. No explanations."))]

    def execute(self, j, call):
        ref, bin_id, sku, units = self.rows[j]
        try:
            fn = call["function"]
            name = fn["name"]
            args = json.loads(fn["arguments"]) if isinstance(fn["arguments"], str) else fn["arguments"]
            if not isinstance(args, dict):
                raise ValueError("expected object")
            if name == "lookup" and args == dict(reference=ref):
                b, = self.db.execute("SELECT bin FROM stock WHERE ref=?", (ref,)).fetchone()
                return dict(bin_id=b)
            if name == "inspect_bin" and args == dict(bin_id=bin_id):
                sku, qty = self.db.execute("SELECT sku,units FROM stock WHERE bin=?", (bin_id,)).fetchone()
                return dict(sku=sku, units=qty)
            if name == "file_report" and args == dict(reference=ref, sku=sku, units=units) and type(args["units"]) is int:
                dest = self.root / (ref + ".json")
                dump(dest, args)
                return dict(filed=json.loads(dest.read_bytes()) == args)
            return dict(error="Incorrect tool name or field values. Check shipment and bin data.")
        except (ValueError, TypeError, KeyError) as exc:
            return dict(error=str(exc))

    def passed(self, j, text):
        ref, _, sku, units = self.rows[j]
        dest = self.root / (ref + ".json")
        return (dest.is_file() and json.loads(dest.read_bytes()) == dict(reference=ref, sku=sku, units=units)
                and all(v in text for v in (ref, sku, str(units))))


def serve(args):
    # Observe native frames at the same pipe boundary on both arms. The worker,
    # server response, and client accounting remain unchanged.
    path, server, *argv = args
    with open(path, "w", encoding="utf8", buffering=1) as log:
        class Frames:
            def __init__(self, stream):
                self.stream = stream

            def __getattr__(self, attr):
                return getattr(self.stream, attr)

            def __iter__(self):
                for line in self.stream:
                    if line.startswith(("T ", "BT ", "BDONE ", "BERR ", "ERR ", "TTRACE ")):
                        log.write(f"{now():.7f} {line}")
                    yield line

        class WorkerProcess(subprocess.Popen):
            def __init__(self, cmd, *a, **kw):
                super().__init__(cmd, *a, **kw)
                if isinstance(cmd, (tuple, list)) and "--serve" in cmd and self.stdout is not None:
                    self.stdout = Frames(self.stdout)

        subprocess.Popen = WorkerProcess
        sys.argv = [server, *argv]
        sys.path.insert(0, str(Path(server).resolve().parent))
        runpy.run_path(server, run_name="__main__")


def summarize(root, start, seconds, events):
    complete = [x for x in events if x["event"] == "response"]
    calls = [x for x in events if x["event"] == "tool"]
    tasks = [x for x in events if x["event"] == "task"]
    nout = sum(x["tokens"] for x in complete)
    native = offered = accepted = decoded = ends = errors = 0
    windows = []
    for line in (root / "frames.txt").read_text(encoding="utf8").splitlines():
        stamp, frame = line.split(" ", 1)
        if not start <= float(stamp) < start + seconds:
            continue
        if frame.startswith("TTRACE "):
            trace = json.loads(frame[7:])
            if trace.get("kind") == "decode_window" and trace.get("batch") and trace.get("steps"):
                windows.append(trace)
            continue
        if frame.startswith(("BT ", "T ")):
            native += 1
        elif frame.startswith("BDONE "):
            ends += 1
            decoded += max(0, int(frame.split()[2])-1)
            spec = re.search(r"drafts=(\d+):(\d+)", frame)
            if spec:
                offered += int(spec[1])
                accepted += int(spec[2])
        else:
            errors += 1
    def percentiles(values):
        return [sorted(values)[math.ceil(q*len(values))-1] for q in (.5, .95)] if values else []
    steps = sum(w["steps"] for w in windows)
    trace_sums = {k: round(sum(w.get(k, 0) for w in windows), 3) for k in
                  ("tokens", "steps", "dur_ms", "cpu_ms", "cpu_experts", "gpu_experts", "swapped_experts",
                   "htod_bytes", "drafts_offered", "drafts_accepted")}
    trace_sums["max_slots"] = max((w["active_slots"] for w in windows), default=0)
    trace_sums["cpu_ms_per_step"] = trace_sums["cpu_ms"]/steps if steps else None
    trace_sums["tokens_per_step"] = trace_sums["tokens"]/steps if steps else None
    return dict(start=start, seconds=seconds, batch_decode_windows=trace_sums, responses=len(complete), completed_tokens=nout,
                completed_tps=nout/seconds, native_frames=native, native_tps=native/seconds,
                bdone=ends, offered=offered, accepted=accepted, decoded_excluding_admission=decoded,
                # Estimate only. A terminal matched draft can omit its bonus.
                effective_length=decoded/(decoded-accepted) if decoded > accepted else None,
                calls=len(calls), tool_errors=sum("error" in x["result"] for x in calls),
                call_types=dict(Counter(x["name"] for x in calls)),
                task_pass=sum(x["passed"] for x in tasks), task_done=len(tasks),
                open_requests=sum(x["event"] == "request" for x in events)-len(complete)
                              -sum(x["event"]=="error" for x in events),
                http_errors=sum(x["event"]=="error" for x in events), native_errors=errors,
                truncated=sum(x["finish"]=="length" for x in complete),
                prompts=sum(x["prompt"] for x in complete),
                request_ms_p50_p95=percentiles([x["ms"] for x in complete]),
                tool_ms_p50_p95=percentiles([x["ms"] for x in calls]),
                prompt_ms_p50_p95=percentiles([x["timings"]["prompt_ms"] for x in complete
                                               if "prompt_ms" in x["timings"]]),
                by_agent=[sum(x["agent"] == i for x in complete) for i in range(N)])


def bench(opt):
    plan = json.loads(opt.plan.read_text(encoding="utf-8-sig"))
    root = opt.out.resolve()
    root.mkdir(parents=True, exist_ok=False)
    server, *args = plan["argv"][1:]
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    assert args[args.index("--host")+1] == "127.0.0.1"
    args = args[:args.index("--")]
    for k, v in dict(port=port, context=16384, budget=4096, reserve=1024, prefill=512,
                     host_mib=3072, retained_sessions=9, vram_reserve_mib=768).items():
        args[args.index("--"+k.replace("_","-"))+1] = str(v)
    if opt.worker:
        args[args.index("--worker")+1] = str(opt.worker.resolve())
    args += ["--log", str(root/"native.log"), "--", "--threads", str(opt.threads), "--ple-direct",
             "--stage-mib", "256", "--expert-swaps", str(opt.swaps), "--ram-experts-mib", "-1"]
    env = dict(os.environ)
    env.update(plan["environment"])
    env.update(STRATA_TRACE_EVENTS="1", STRATA_POLY_MIRROR="0", KVMEM_POLY_BATCH_DF2_METRICS="1",
               KVMEM_POLY_SESSION_METRICS="1", KVMEM_POLY_DECODE_METRICS="1", PYTHONUTF8="1")
    worker = Path(args[args.index("--worker")+1])
    dump(root/"config.json", dict(args=args, environment=plan["environment"],
                                  sha256=hashlib.sha256(worker.read_bytes()).hexdigest()))
    depots = [Depot(root, i) for i in range(N)]
    url = f"http://127.0.0.1:{port}"
    def request(path, body=None):
        data = None if body is None else json.dumps(body).encode()
        req = urllib.request.Request(url+path, data, {"Content-Type":"application/json"})
        try:
            with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(
                    req, timeout=opt.seconds+180 if data else 3) as resp:
                return json.load(resp)
        except urllib.error.HTTPError as exc:
            raise RuntimeError(f"{exc.code} {exc.read()[:512]}") from exc

    def chat(messages):
        return request("/v1/chat/completions", dict(model=model, messages=messages, tools=TOOLS,
                       temperature=0, max_tokens=160, stream=False))

    def agent(i):
        depot = depots[i]
        j, turn = 1, 0
        messages = depot.messages(j)
        barrier.wait()
        def emit(event, **kw):
            elapsed = now()-start
            if elapsed >= opt.seconds:
                return False
            row = dict(t=elapsed, agent=i, job=j, turn=turn, event=event, **kw)
            with lock:
                events.append(row)
                log.write(json.dumps(row, ensure_ascii=False)+"\n")
            return True
        while emit("request"):
            t = now()
            try:
                resp = chat(messages)
                choice = resp["choices"][0]
                msg = choice["message"]
                u = resp["usage"]
                if not emit("response", ms=(now()-t)*1000, finish=choice["finish_reason"],
                            tokens=u["completion_tokens"], prompt=u["prompt_tokens"],
                            message=msg, timings=resp.get("timings") or {}):
                    break
            except Exception as exc:
                emit("error", detail=repr(exc))
                break
            calls = msg.get("tool_calls") or []
            messages.append(msg)
            for c in calls:
                if now() >= end:
                    return
                t = now()
                result = depot.execute(j, c)
                if not emit("tool", name=c["function"]["name"], result=result, ms=(now()-t)*1000):
                    return
                messages.append(dict(role="tool", tool_call_id=c["id"], name=c["function"]["name"],
                                     content=json.dumps(result)))
            turn += 1
            if not calls or turn >= 7:
                emit("task", passed=depot.passed(j, msg.get("content") or ""))
                j, turn = j+1, 0
                messages = depot.messages(j)

    cmd = [sys.executable, "-u", str(Path(__file__).resolve()), "_serve", str(root/"frames.txt"), server, *args]
    with (root/"server.log").open("w", encoding="utf8") as stdout, \
         (root/"events.jsonl").open("w", encoding="utf8", buffering=1) as log:
        proc = subprocess.Popen(cmd, env=env, stdout=stdout, stderr=subprocess.STDOUT)
        try:
            for _ in range(300):
                if proc.poll() is not None:
                    raise RuntimeError("server failed, see server.log")
                try:
                    if request("/health"):
                        break
                except (OSError, RuntimeError):
                    time.sleep(.5)
            props = request("/props")["kvmem"]
            dump(root/"props.json", props)
            df = "--draft-method" in args and args[args.index("--draft-method")+1]=="dflash2"
            assert props["max_active_requests"] == N and bool(props["batch_dflash2"]) == df
            assert bool(props["batch_mtp"]) != df and bool(props["dflash2"]) == df
            model = request("/v1/models")["data"][0]["id"]
            print(root.name, "warmup", time.strftime("%H:%M:%S"), flush=True)
            with concurrent.futures.ThreadPoolExecutor(max_workers=N) as pool:
                warm = list(pool.map(lambda depot: chat(depot.messages(0)), depots))
                dump(root/"warm.json", warm)
                assert all(r["choices"][0]["message"].get("tool_calls") for r in warm), "no tool call in warmup"
                assert "BT " in (root/"frames.txt").read_text(encoding="utf8")
                events, lock = [], threading.Lock()
                barrier = threading.Barrier(N+1)
                jobs = [pool.submit(agent,i) for i in range(N)]
                with (root/"native.log").open("rb") as native:
                    native.seek(0, 2)
                    log_begin = native.tell()
                start = now()
                end = start+opt.seconds
                barrier.wait()
                dump(root/"window.json", dict(start=start, end=end, seconds=opt.seconds))
                print("start", time.strftime("%H:%M:%S"), flush=True)
                while now() < end:
                    time.sleep(min(30, max(0, end-now())))
                    print(round(now()-start, 2), Counter(x["event"] for x in list(events)), flush=True)
                log_end = (root/"native.log").stat().st_size
                dump(root/"log_offsets.json", dict(begin=log_begin, end=log_end))
                for job in jobs:
                    job.result()
            report = summarize(root, start, opt.seconds, events)
            dump(root/"summary.json", report)
            print(json.dumps(report), flush=True)
        finally:
            if proc.poll() is None:
                proc.terminate()
                proc.wait(timeout=20)
            for depot in depots:
                depot.db.close()


if __name__ == "__main__":
    if sys.argv[1:2] == ["_serve"]:
        serve(sys.argv[2:])
    else:
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument("plan", type=Path, help="trusted local start-backend dry-run JSON")
        parser.add_argument("out", type=Path)
        parser.add_argument("--worker", type=Path)
        parser.add_argument("--seconds", type=int, default=300)
        parser.add_argument("--threads", type=int, default=16)
        parser.add_argument("--swaps", type=int, default=16)
        opts = parser.parse_args()
        if opts.seconds < 1 or opts.threads < 1 or not 0 <= opts.swaps <= 256:
            parser.error("require positive duration and thread count and swaps in [0, 256]")
        bench(opts)
