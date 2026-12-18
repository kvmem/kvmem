"""Replay file pins across live and parked tool continuations on a fresh Qwen4 server.

Use 4096 + 2048 tokens, 32-token pages, 512-token prefill, Q8_0 KV, two retained
sessions, history reuse, transfer verification and thinking off. See the integration guide.
"""
import argparse
import json
from pathlib import Path
from urllib.request import ProxyHandler, build_opener
from uuid import uuid4

from benchmark_evidence import record_http_turn, verify_layerwise_question


def call(key, name, **args):
    return dict(id=key, type="function", function=dict(name=name, arguments=json.dumps(args)))


def result(key, body):
    return dict(role="tool", tool_call_id=key, content=body)


def perform(*calls):
    return dict(role="assistant", content="", tool_calls=list(calls))


def filler(n):
    return "".join(f"Batch {i} cargo row {i*7%431} stored in zone {i*37%151}.\n" for i in range(n))


def records(turn, tag):
    for line in turn["native"].splitlines():
        if line.startswith("KVMEM_" + tag + " "):
            yield dict(field.split("=", 1) for field in line.split()[1:] if "=" in field)


def check(turns, scorer, mtp):
    doc, live, other, parked, question = turns
    layers = set(range(3, 40, 4))
    for turn in turns:
        request, = records(turn, "LAYER_REQUEST")
        cached = turn["response"]["usage"]["prompt_tokens_details"]["cached_tokens"]
        if int(request["reuse"]) != cached:
            raise ValueError("HTTP and worker prefix lengths differ")
        if turn["stage"] in ("document", "switch") and cached:
            raise ValueError("Expected a fresh conversation")
        if turn["stage"] in ("live", "parked"):
            pins, = records(turn, "WORKING_SET")
            if (not cached or request["mode"] != "append" or request["query_begin"] != "-1"
                    or int(pins["append_pages"]) <= 0 or pins["query_pages"] != "0"
                    or list(records(turn, "LAYER_Q"))):
                raise ValueError("Tool continuation must reuse the prefix and pin only available pages")
            for move in records(turn, "LAYER_TRANSFER"):
                if move["event"] not in ("checkpoint", "prefill", "output"):
                    raise ValueError("Unexpected transfer on tool continuation")
                if move["event"] != "checkpoint" and int(move["cold"]):
                    raise ValueError("Cold transfer on append")
        for move in records(turn, "LAYER_TRANSFER"):
            planes = 10 if mtp and move["layer"] == "3" else 5
            if move["verified"] != "1" or int(move["planes"]) != planes:
                raise ValueError("Incomplete Q8_0 plane readback")
        if any(row["cold"] != "0" for row in records(turn, "LAYER_PRESSURE")):
            raise ValueError("Cold Pressure")
    if list(records(live, "LAYER_CHECKPOINT")):
        raise ValueError("Expected live prefix reuse")
    checkpoint, = records(parked, "LAYER_CHECKPOINT")
    if checkpoint["state_verified"] != "1" or not list(records(parked, "LAYER_PRESSURE")):
        raise ValueError("Missing parked-state readback or Pressure")
    pins, = records(question, "WORKING_SET")
    coverage = [r for r in records(question, "PIN_COVERAGE") if r["event"] == "query"]
    if (int(pins["query_pages"]) <= int(pins["append_pages"])
            or {int(r["layer"]) for r in coverage} != layers
            or any(r["kept"] != pins["query_pages"] for r in coverage)):
        raise ValueError("Expected a partially evicted file to be recalled by the new user Query")
    usage = question["response"]["usage"]
    # The fixed question and the Qwen4 no-thinking trailer are 20 and 7 tokens.
    end = usage["prompt_tokens"]
    proof = verify_layerwise_question(question["native"], end, usage["prompt_tokens_details"]["cached_tokens"],
                                      32, sorted(layers), (end - 27, end - 7), scorer)
    if question["response"]["choices"][0]["message"]["content"].strip() != "JASPER-742961":
        raise ValueError("Incorrect file answer")
    return dict(query=proof, pins=pins)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--worker-log", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--mtp", action="store_true")
    parser.add_argument("--layerwise-query-scorer", default="mean_k", choices=("mean_k", "qsa_indexer"))
    args = parser.parse_args()
    http = build_opener(ProxyHandler({}))
    url = f"http://127.0.0.1:{args.port}/v1/chat/completions"
    owner = uuid4().hex
    evidence = dict(status="running", smoke_only=True, mtp=args.mtp, scorer=args.layerwise_query_scorer, turns=[])
    with args.output.open("x", encoding="utf8") as stream:
        json.dump(evidence, stream)

    def save():
        tmp = args.output.with_suffix(args.output.suffix + ".tmp")
        tmp.write_text(json.dumps(evidence, indent=2, ensure_ascii=False), encoding="utf8")
        tmp.replace(args.output)

    def ask(stage, messages, limit=14):
        key = uuid4().hex if stage == "switch" else owner
        body = dict(model="kvmem-polystrata-qwen4", messages=messages, stream=False, temperature=0,
                    seed=17, max_tokens=limit, kvmem=dict(conversation_id=key))
        turn = record_http_turn(http, url, body, stage, args.worker_log, evidence, save, timeout=480)
        return turn["response"]["choices"][0]["message"]

    try:
        data = "\n".join(f"worker_{i:03d}_pool_name = bronze_gateway" for i in range(40))
        messages = [
            dict(role="user", content="I am inspecting files. Acknowledge all tool results by replying only OK "
                 "until I ask a question. Keep the contents for later."),
            perform(call("cwd", "bash", command="pwd")), result("cwd", filler(86)),
            perform(call("r1", "read", path="telemetry.cfg"), call("b1", "bash", command="printenv")),
            result("r1", data + "\nAurora seal = JASPER-742961\n"),
            result("b1", filler(465) + "\nAcknowledge with OK only.")]
        ack = ask("document", messages, 10)
        if ack["content"].strip() != "OK":
            raise ValueError("Missing neutral acknowledgement")
        messages += [ack, perform(call("edit1", "edit", path="config.toml", new_string="owner = river")),
                     result("edit1", "Applied. Reply only OK.")]
        messages += [ask("live", messages), perform(call("b2", "bash", command="pwd")),
                     result("b2", filler(225) + "\nReply only OK.")]
        ask("switch", [dict(role="user", content="Reply OK.")], 6)
        messages += [ask("parked", messages), dict(role="user", content="What is the exact Aurora seal in "
                     "telemetry.cfg? Reply only with the seal and no other text.")]
        ask("question", messages, 32)
        evidence.update(status="pass", checks=check(evidence["turns"], args.layerwise_query_scorer, args.mtp))
        print(json.dumps(evidence["checks"]))
    except Exception as error:
        evidence.update(status="fail", error=repr(error))
        raise
    finally:
        save()


if __name__ == "__main__":
    main()
