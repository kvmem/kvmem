"""Replay file pins across live and parked tool continuations on a fresh Qwen4 server.

Use 4096 + 2048 tokens, 32- or 64-token pages, 512-token prefill, Q8_0 KV, two retained
sessions, history reuse, transfer verification and thinking off. See the integration guide.
"""
import argparse
import json
import time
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


def check_budgets(turn, layers, block):
    policy, = records(turn, "WORKING_SET")
    ratio, cap = int(policy["ratio_ppm"]), int(policy["cap_tokens"])
    if int(policy["spans"]) != 2:
        raise ValueError("Missing read or edit")
    groups = {}
    for row in records(turn, "PIN_BUDGET"):
        fixed = int(row["protected_pages"])
        added, overlap = int(row["added_pages"]), int(row["overlap_pages"])
        dynamic = 4096 - block * fixed
        fraction = (dynamic * ratio // 1000000 // block) * block
        limit = fraction if cap < 0 else min(fraction, cap // block * block)
        if (int(row["block"]) != block or fixed * block != 2048 or int(row["dynamic_tokens"]) != dynamic
                or int(row["ratio_limit_tokens"]) != fraction or int(row["limit_tokens"]) != limit
                or added * block > limit or int(row["remaining_tokens"]) != dynamic - added * block):
            raise ValueError(f"Incorrect dynamic budget {row}")
        key = row["stage"], row["frontier"]
        group = groups.setdefault(key, {})
        layer = int(row["layer"])
        if layer in group:
            raise ValueError("Duplicate layer decision")
        group[layer] = int(row["admitted_spans"]), added + overlap
    for key, group in groups.items():
        if set(group) != layers or len(set(group.values())) != 1:
            raise ValueError(f"Inconsistent file admission at {key}")
    # The tool import may have a partial final page in the resident band.
    maps = set()
    band = 1024 // block
    for row in records(turn, "LAYER_MAP"):
        if row["event"] in ("query", "prefill", "output", "pin_restore"):
            maps.add((row["event"], row["frontier"], int(row["layer"])))
            end = (int(row["frontier"]) + block - 1) // block
            pages = set(map(int, row["ids"].split(",")))
            if not (set(range(band)) | set(range(end - band, end))) <= pages:
                raise ValueError("A file displaced Sink or Recent")
    # A no-op import may compute budgets without publishing another map.
    if not list(records(turn, "PIN_RESTORE")):
        groups = {k: v for k, v in groups.items() if k[0] != "pin_restore"}
    if maps != {(stage, frontier, layer) for stage, frontier in groups for layer in layers}:
        raise ValueError("Missing native map or budget decision")
    return {key: next(iter(group.values())) for key, group in groups.items()}


def check(turns, scorer, mtp, block=32, park_first=False):
    by_stage = {t["stage"]: t for t in turns}
    live, parked, question = (by_stage[k] for k in ("live", "parked", "question"))
    layers = set(range(3, 40, 4))
    for turn in turns:
        request, = records(turn, "LAYER_REQUEST")
        cached = turn["response"]["usage"]["prompt_tokens_details"]["cached_tokens"]
        if int(request["reuse"]) != cached:
            raise ValueError("HTTP and worker prefix lengths differ")
        if turn["stage"] in ("document", "switch", "park_first") and cached:
            raise ValueError("Expected a fresh conversation")
        if turn["stage"] in ("live", "parked"):
            decisions = check_budgets(turn, layers, block)
            if turn["stage"] == "parked":
                parked_pins = decisions
            if (not cached or request["mode"] != "append" or request["query_begin"] != "-1"
                    or any(stage == "query" for stage, _ in decisions)
                    or list(records(turn, "LAYER_Q"))):
                raise ValueError("Tool return lost prefix reuse or ran a Query")
            for move in records(turn, "LAYER_TRANSFER"):
                if move["event"] not in ("checkpoint", "prefill", "output", "pin_restore"):
                    raise ValueError("Unexpected transfer on tool continuation")
                if move["event"] not in ("checkpoint", "pin_restore") and int(move["cold"]):
                    raise ValueError("Cold transfer on append")
        for move in records(turn, "LAYER_TRANSFER"):
            planes = 10 if mtp and move["layer"] == "3" else 5
            if move["verified"] != "1" or int(move["planes"]) != planes:
                raise ValueError("Incomplete Q8_0 plane readback")
        if any(row["cold"] != "0" for row in records(turn, "LAYER_PRESSURE")):
            raise ValueError("Cold Pressure")
    if bool(list(records(live, "LAYER_CHECKPOINT"))) != park_first:
        raise ValueError("Unexpected reuse path on first tool return")
    repair, = records(live, "PIN_RESTORE")
    moves = [r for r in records(live, "LAYER_TRANSFER") if r["event"] == "pin_restore"]
    kept = [r for r in records(live, "PIN_COVERAGE") if r["event"] == "pin_restore"]
    admitted, = {(int(r["admitted_spans"]), int(r["added_pages"]) + int(r["overlap_pages"]))
                 for r in records(live, "PIN_BUDGET") if r["stage"] == "pin_restore"}
    if (admitted[0] != 2 or int(repair["cold"]) <= 0 or int(repair["cold"]) != sum(int(r["cold"]) for r in moves)
            or int(repair["h2d_bytes"]) != sum(int(r["h2d_bytes"]) for r in moves)
            or {int(r["layer"]) for r in moves} != layers or {int(r["layer"]) for r in kept} != layers
            or any(int(r["kept"]) != admitted[1] or int(r["cold"]) > admitted[1] for r in kept)
            or any(int(r["cold"]) == 0 and int(r["h2d_bytes"]) != 0 for r in moves)
            or any(list(records(t, "PIN_RESTORE")) for t in turns if t is not live)):
        raise ValueError("Missing or duplicated targeted repair")
    # Reconstruct the accepted view just before repair. A live request
    # appended a common suffix after its last Pressure. A parked request
    # starts from the saved map. Count only newly arrived logical IDs.
    previous = {int(r["layer"]): r for r in records(by_stage["document"], "LAYER_MAP")}
    previous.update({int(r["layer"]): r for r in records(live, "LAYER_MAP") if r["event"] == "checkpoint"})
    after = {int(r["layer"]): r for r in records(live, "LAYER_MAP") if r["event"] == "pin_restore"}
    for move in moves:
        layer = int(move["layer"])
        before = previous[layer]
        old = set(map(int, before["ids"].split(",")))
        old.update(range((int(before["frontier"]) + block - 1) // block,
                         (int(repair["frontier"]) + block - 1) // block))
        restored = set(map(int, after[layer]["ids"].split(","))) - old
        if len(restored) != int(move["cold"]):
            raise ValueError("Uploaded page count differs from the actual per-layer delta")
    checkpoint, = records(parked, "LAYER_CHECKPOINT")
    if checkpoint["state_verified"] != "1" or not list(records(parked, "LAYER_PRESSURE")):
        raise ValueError("Missing parked-state readback or Pressure")
    query_pins = check_budgets(question, layers, block)
    (spans, pages), = (value for (stage, _), value in query_pins.items() if stage == "query")
    coverage = [r for r in records(question, "PIN_COVERAGE") if r["event"] == "query"]
    if (spans != 2 or not parked_pins or any(n != 2 or count != pages for n, count in parked_pins.values())
            or {int(r["layer"]) for r in coverage} != layers
            or any(int(r["kept"]) != pages for r in coverage)):
        raise ValueError("Repaired file lost during Pressure or user Query")
    usage = question["response"]["usage"]
    # The fixed question and the Qwen4 no-thinking trailer are 20 and 7 tokens.
    end = usage["prompt_tokens"]
    proof = verify_layerwise_question(question["native"], end, usage["prompt_tokens_details"]["cached_tokens"],
                                      block, sorted(layers), (end - 27, end - 7), scorer)
    if question["response"]["choices"][0]["message"]["content"].strip() != "JASPER-742961":
        raise ValueError("Incorrect file answer")
    return dict(query=proof, repair=repair, pins=next(r for r in records(question, "PIN_BUDGET") if r["stage"] == "query"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--worker-log", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--mtp", action="store_true")
    parser.add_argument("--park-first", action="store_true")
    parser.add_argument("--block-tokens", type=int, default=32, choices=(32, 64))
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
        # Windows can briefly hold the newly written evidence file open.
        for attempt in range(5):
            try:
                tmp.replace(args.output)
                break
            except PermissionError:
                if attempt == 4:
                    raise
                time.sleep(0.05 * (attempt + 1))

    def ask(stage, messages, limit=14):
        key = uuid4().hex if stage in ("switch", "park_first") else owner
        body = dict(model="kvmem-polystrata-qwen4", messages=messages, stream=False, temperature=0,
                    seed=17, max_tokens=limit, kvmem=dict(conversation_id=key))
        turn = record_http_turn(http, url, body, stage, args.worker_log, evidence, save, timeout=480)
        return turn["response"]["choices"][0]["message"]

    try:
        data = "\n".join(f"worker_{i:03d}_pool_name = bronze_gateway" for i in range(12))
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
        if args.park_first:
            ask("park_first", [dict(role="user", content="Reply READY.")], 6)
        messages += [ack, perform(call("edit1", "edit", path="config.toml", new_string="owner = river")),
                     result("edit1", "Applied. Reply only OK.")]
        messages += [ask("live", messages), perform(call("b2", "bash", command="pwd")),
                     result("b2", filler(225) + "\nReply only OK.")]
        ask("switch", [dict(role="user", content="Reply OK.")], 6)
        messages += [ask("parked", messages), dict(role="user", content="What is the exact Aurora seal in "
                     "telemetry.cfg? Reply only with the seal and no other text.")]
        ask("question", messages, 32)
        evidence.update(status="pass", checks=check(evidence["turns"], args.layerwise_query_scorer,
                                                    args.mtp, args.block_tokens, args.park_first))
        print(json.dumps(evidence["checks"]))
    except Exception as error:
        evidence.update(status="fail", error=repr(error))
        raise
    finally:
        save()


if __name__ == "__main__":
    main()
