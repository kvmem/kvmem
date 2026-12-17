"""Exercise file retention and cold pin admission on an idle 32K + 16K Qwen4 server."""
import argparse
import json
from pathlib import Path
from urllib.request import build_opener, ProxyHandler, Request
from uuid import uuid4


def call(key, name, **args):
    return dict(id=key, type="function", function=dict(name=name, arguments=json.dumps(args)))


def result(key, body):
    return dict(role="tool", tool_call_id=key, content=body)


def filler(n):
    return "".join(f"Batch {i} cargo row {i*7%431} stored in zone {i*37%151}.\n" for i in range(n))


def check(turns, resume):
    records = {}
    for line in turns.splitlines():
        if line.startswith("KVMEM_"):
            name, *fields = line.split()
            records.setdefault(name, []).append(dict(f.split("=", 1) for f in fields if "=" in f))
    pressure = records.get("KVMEM_LAYER_PRESSURE", [])
    stage = "pin_restore" if resume else "prefill"
    hit = next((r for r in pressure if r["stage"] == stage), None)
    if not hit or int(hit["layers"]) != 10 or records.get("KVMEM_TOOL_GAP"):
        raise AssertionError(f"expected 10-layer {stage} with tool-time selection off")
    pins, = records["KVMEM_WORKING_SET"]
    pages = int(pins["pages"])
    coverage = [r for r in records.get("KVMEM_PIN_COVERAGE", []) if r["event"] == "query"]
    if (not pages or len({r["layer"] for r in coverage}) != 10
            or any(int(r["kept"]) != pages for r in coverage)):
        raise AssertionError("the complete file must survive on all 10 layers")
    if resume and not (int(pins["missing_layers"]) and int(hit["cold"]) > 0):
        raise AssertionError("expected the newly eligible file to require archived pages")
    return dict(stage=stage, pages=pages, layers=10, restored=int(hit["cold"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker-log", type=Path, required=True)
    parser.add_argument("--url", default="http://127.0.0.1:18387", help="HTTP root without /v1")
    parser.add_argument("--model", default="qwen4-kvmem-layerwise")
    args = parser.parse_args()
    http = build_opener(ProxyHandler({}))
    root = args.url.rstrip("/")

    def ask(owner, messages, limit):
        with http.open(root + "/metrics", timeout=5) as response:
            live = json.load(response)["live"]
        if live["state"] != "idle" or live["queued"]:
            raise RuntimeError("server busy")
        payload = dict(model=args.model, messages=messages, temperature=0, reasoning_effort="none",
                       max_tokens=limit, kvmem=dict(conversation_id=owner))
        req = Request(root + "/v1/chat/completions", data=json.dumps(payload).encode(),
                      headers={"Content-Type": "application/json"})
        with http.open(req, timeout=360) as response:
            data = json.load(response)
        return data["choices"][0]["message"]["content"], data["usage"]

    for resume in (False, True):
        owner = "smoke-" + uuid4().hex
        code = "MARBLE-582109" if resume else "JASPER-742961"
        task = ("I am inspecting files. On this first turn reply with just the word READY once all file and log "
                "data have arrived. Do not mention any values until I ask." if resume else
                "In this artificial file inspection, read the seal from telemetry.cfg and keep it for a later question.")
        messages = [dict(role="user", content=task),
                    dict(role="assistant", content="", tool_calls=[call("cwd", "bash", command="pwd")]),
                    result("cwd", filler(530 if resume else 430))]
        read = call("r1", "read", path="telemetry.cfg")
        run = call("b1", "bash", command="printenv")
        file = "\n".join(f"worker_{i:03d}_pool_name = bronze_gateway" for i in range(41))
        messages += [dict(role="assistant", content="", tool_calls=[read, run] if resume else [read]),
                     result("r1", file + "\nAurora seal = " + code + "\n")]
        if resume:
            # Both tool results are new input. The read becomes eligible only on the next assistant turn.
            messages.append(result("b1", filler(2300) + "\nEnd of input. Reply READY only."))
            first, _ = ask(owner, messages, 12)
            if first.strip() != "READY":
                raise AssertionError("first turn must not repeat the answer")
            messages.append(dict(role="assistant", content=first))
        else:
            messages += [dict(role="assistant", content="", tool_calls=[run]), result("b1", filler(2590))]
        messages.append(dict(role="user", content="What is the exact Aurora seal in telemetry.cfg? "
                             "Reply only with the seal, no other text."))
        with args.worker_log.open("rb") as log:
            log.seek(0, 2)
            answer, usage = ask(owner, messages, 32)
            stats = check(log.read().decode(errors="replace"), resume)
        if answer.strip() != code or usage["prompt_tokens"] <= 49152:
            raise AssertionError("expected exact file answer after a full-window overflow")
        print(json.dumps(dict(**stats, answer=answer, usage=usage)), flush=True)


if __name__ == "__main__":
    main()
