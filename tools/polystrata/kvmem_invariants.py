#!/usr/bin/env python3
"""Serial gate for the KVMem invariants of the PolyStrata backend (hardening plan P5).

Runs strata-poly once per invariant and asserts on what it prints; no request is compared
against a golden answer, so a change in the model's output is not a failure.  Each check
names the contract of docs/plans/polystrata-poly11-upgrade.md it protects.

    python3 tools/polystrata/kvmem_invariants.py --binary build-poly10-hip-linux/strata-poly \
        --model /mnt/ai/models/Qwen4-35B-A3B/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf

--inkling-model adds the Inkling 2 HIP reachability check.  Exit code 0: every check passed.
"""
import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
import threading

ARENA_RESERVE_MIB = 256
BUDGET_TOKENS, GEN_RESERVE = 36864, 4096
COMMON = ["--max-context", "65536", "--prompt-batch", "512", "--vram-reserve-mib", str(ARENA_RESERVE_MIB),
          "--kvmem-host-mib", "12288", "--kvmem-block-tokens", "32", "--window", "1",
          "--no-draft", "--lookup", "0"]
PROMPT = ["--tokens", "1,2,3,4,5,6,7,8", "--max-new", "16"]
BUDGET = ["--kvmem-budget", str(BUDGET_TOKENS), "--kvmem-gen-reserve", str(GEN_RESERVE),
          "--kvmem-sink-tokens", "12288", "--kvmem-recent-tokens", "1024"]

failures = []


def run(binary, model, extra, env=None, prompt=True):
    command = [binary, "--model", model, "--kv", "q8_0", *COMMON, *extra]
    if prompt:
        command += PROMPT
    # Inherited overrides would silently turn the default mapping test into a forced mode.
    environment = os.environ.copy()
    for key in ("STRATA_KVMEM_LAZY_KV", "STRATA_FREEZE_EXPERTS", "STRATA_GPU_EXPERTS"):
        environment.pop(key, None)
    environment.update(env or {})
    done = subprocess.run(command, capture_output=True, text=True, env=environment)
    return done.returncode, done.stdout + done.stderr


def check(name, contract, condition, detail=""):
    print(f"{'PASS' if condition else 'FAIL'}  {name}  [{contract}]  {detail}", flush=True)
    if not condition:
        failures.append(name)


def field(text, line, key):
    found = re.search(rf"^{line} .*\b{key}=(\S+)", text, re.M)
    return found.group(1) if found else None


def check_mapping(name, code, text, *, force_eager=False):
    ledger = next((line for line in text.splitlines() if line.startswith("KVMEM_LEDGER ")), "")
    values = {k: int(v) for k, v in re.findall(r"\b(\w+)=(\d+)(?=\s|$)", ledger)}
    dynamic = values.get("vmm") == 1 and not force_eager
    capacity = BUDGET_TOKENS + GEN_RESERVE
    rows = values.get("kv_rows", 0)
    mapped = values.get("mapped_kv_bytes", 0)
    reserved = values.get("reserved_kv_bytes", 0)
    # VMM allocation granularity may round a partial logical mapping up to the
    # full reservation. Check the mapped row count independently of its bytes.
    check(f"{name} ({'dynamic' if dynamic else 'eager'})", "C1",
          code == 0 and values.get("vmm") in (0, 1) and values.get("payload_mib", 0) > 0
          and values.get("mapped_before_arena") == int(not dynamic)
          and values.get("kv_capacity") == capacity and 0 < mapped <= reserved
          and (0 < rows < capacity if dynamic else rows == capacity and mapped == reserved)
          and values.get("arena_reserve_mib") == ARENA_RESERVE_MIB,
          ledger or text.strip()[-240:])


def check_growth(args):
    """Grow one session across both thresholds, then exercise mixed slot positions."""
    common = [args.binary, "--model", args.model, "--kv", "q8_0", "--serve",
              "--max-context", "69632", "--prompt-batch", "256", "--vram-reserve-mib", "256",
              "--kvmem-host-mib", "4096", "--kvmem-block-tokens", "32", "--lookup", "0",
              "--eos-ids", "2147483647", "--kvmem-verify-transfers"]
    env = os.environ.copy()
    for key in ("STRATA_KVMEM_LAZY_KV", "STRATA_FREEZE_EXPERTS", "STRATA_GPU_EXPERTS", "STRATA_POLY_FULL_GRAPH"):
        env.pop(key, None)
    env.update(KVMEM_ASYNC_CAPTURE="1", KVMEM_POLY_STORAGE_METRICS="1",
               KVMEM_POLY_TOOL_REFRESH="prefill", KVMEM_POLY_TOOL_REFRESH_MIN_SWAP="1")

    def ids(length, offset):
        return ",".join(str(100 + (i * 31 + offset) % 479) for i in range(length))

    def execute(extra, lines):
        # QUIT cancels active batch slots. Wait for every request to finish.
        with tempfile.TemporaryFile(mode="w+t") as err, subprocess.Popen(
                common + extra, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                stderr=err, text=True, env=env) as proc:
            deadline = threading.Timer(360, proc.kill)
            deadline.start()
            output = []
            # BGEN emits DONE for admission, then BDONE for final output.
            terminal = "BDONE " if "--batch" in extra else "DONE "
            remaining = len(lines)
            try:
                print("\n".join(lines), file=proc.stdin, flush=True)
                for line in proc.stdout:
                    output.append(line)
                    if line.startswith(("ERR ", "SERR ")) or re.match(r"BADM \d+ 0", line):
                        break
                    if line.startswith(terminal):
                        remaining -= 1
                        if not remaining:
                            print("QUIT", file=proc.stdin, flush=True)
                if remaining and proc.poll() is None:
                    proc.kill()
                proc.wait()
            finally:
                deadline.cancel()
                if proc.poll() is None:
                    proc.kill()
            err.seek(0)
            stdout, log = "".join(output), err.read()
            if proc.returncode or remaining:
                raise RuntimeError(stdout[-1000:] + log[-1500:])
            return stdout, log

    lengths = [256, 16384, 65536]
    stdout, log = execute(["--window", "1", "--no-draft", "--kvmem-budget", "32768",
                           "--kvmem-gen-reserve", "16384"],
                          [f"GEN 32 temperature=0 query_begin=0 query_end=0 {ids(n, i)}"
                           for i, n in enumerate(lengths)])
    completed = re.findall(r"^DONE 32 (\d+) [^\n]+? length ", stdout, re.M)
    check("independent requests through the budget boundary", "C5", list(map(int, completed)) == lengths)
    if field(log, "KVMEM_LEDGER", "mapped_before_arena") == "0":
        points = [dict((k, int(v)) for k, v in re.findall(r"(\w+)=(\d+)", line))
                  for line in log.splitlines() if line.startswith("KVMEM_RESIDENCY ")]
        rows = [p["kv_rows"] for p in points]
        sizes = [p["mapped_kv_bytes"] for p in points]
        reserved = int(field(log, "KVMEM_LEDGER", "reserved_kv_bytes"))
        check("KV grows and stops at 32K + 16K", "C1",
              len(rows) == 3 and 0 < rows[0] < rows[1] < rows[2] == 49152
              and 0 < sizes[0] <= sizes[1] <= sizes[2] <= reserved
              and all(p["visible"] <= p["kv_rows"] <= p["kv_capacity"] == 49152 for p in points),
              f"rows={rows} bytes={sizes}")
    check("over-budget refresh and verified restore", "C5",
          bool(re.search(r"swapped_in=[1-9]\d* swapped_out=[1-9]\d*", log)))

    # The two slots have different logical and compact positions. The long
    # history must survive moving from the prompt sequence to its decode slot.
    # A non-aligned prompt puts the two slots on different feedback and
    # archive steps. Exercise both the batched capture and the MTP fallback.
    for flags, label in ((["--window", "1", "--no-draft"], "without draft"),
                         (["--window", "3", "--kvmem-mtp"], "with MTP loaded")):
        stdout, log = execute(["--batch", "2", *flags, "--kvmem-budget", "4096",
                               "--kvmem-gen-reserve", "1024"],
                              [f"BGEN {i} 64 temperature=0 query_begin=0 query_end=0 {ids(n, i)}"
                               for i, n in enumerate((8448, 263))])
        finished = re.findall(r"^BDONE (\d+) 64 length ", stdout, re.M)
        check(f"mixed slots after paging {label}", "C5",
              sorted(finished) == ["0", "1"] and "device=pressure" in log, stdout[-240:])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--binary", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--dmtp-dir", help="optional Qwen4 DMTP directory for KVMem+DMTP invariant checks")
    parser.add_argument("--inkling-model")
    parser.add_argument("--growth", action="store_true",
                        help="Also exercise 64K and mixed-length Qwen4 requests with byte verification")
    args = parser.parse_args()
    if args.growth:
        check_growth(args)

    # C12: the console learns from the handshake that a budget quote and Qwen4 DMTP exist.
    done = subprocess.run([args.binary, "--kvmem-capabilities"], capture_output=True, text=True)
    check("capabilities advertise budget planning", "C12",
          done.returncode == 0 and '"budget_planning_version":1' in done.stdout, done.stdout.strip()[-60:])
    check("capabilities advertise qwen4 DMTP", "C12",
          done.returncode == 0 and '"qwen4_dmtp":true' in done.stdout and '"qwen4_dmtp_max_drafts":7' in done.stdout,
          done.stdout.strip()[-80:])

    formats = json.loads(done.stdout)["model_kv_formats"]["qwen4exp"]
    # C1: --kv-whole wins even when the environment requests growth.
    lazy = {"STRATA_KVMEM_LAZY_KV": "1"}
    code, text = run(args.binary, args.model, [*BUDGET, "--kv-whole"], env=lazy)
    check_mapping("--kv-whole overrides lazy=1", code, text, force_eager=True)
    check("aux and host tiers reported", "C2",
          field(text, "KVMEM_AUX", "device_mib") is not None and field(text, "KVMEM_HOST", "host_mib") == "12288")
    check("request admitted as resident", "C5", field(text, "KVMEM_ADMIT", "device") == "resident")

    code, text = run(args.binary, args.model, [*BUDGET, "--vram-pool"])
    check("vram pool stays out of a KVMem budget", "C1",
          code == 0 and "VRAM pool" not in text and "--vram-pool is off under KVMem" in text)

    # C1: the single-card short request maps only a prefix when VMM is
    # available. Neither mode should charge the KV payload to the arena twice.
    for name, env, eager in (
        ("automatic KV mapping", {}, False),
        ("lazy=1", lazy, False),
        ("lazy=0", {"STRATA_KVMEM_LAZY_KV": "0"}, True),
        ("frozen experts override lazy=1", {**lazy, "STRATA_FREEZE_EXPERTS": "1"}, True),
    ):
        code, text = run(args.binary, args.model, BUDGET, env=env)
        check_mapping(name, code, text, force_eager=eager)

    # C1/C12: the quote of the loaded card.
    code, text = run(args.binary, args.model, [*BUDGET, "--kvmem-plan-budget"], env=lazy, prompt=False)
    check_mapping("budget quote overrides lazy=1", code, text, force_eager=True)
    plan = re.search(r"^KVMEM_BUDGET_PLAN (\{.*\})$", text, re.M)
    quote = json.loads(plan.group(1)) if plan else {}
    check("budget quote emitted", "C1",
          code == 0 and quote.get("available") == 1 and quote.get("maximum_budget", 0) >= quote.get("budget", 1)
          and "READY" not in text,
          f"budget={quote.get('budget')} maximum={quote.get('maximum_budget')} "
          f"minimum={quote.get('minimum_budget')}")

    # C1/C12: the wire format reports the payload rate of one sequence.
    # Compare the total quote to the independently logged allocation ledger.
    code, text = run(args.binary, args.model,
                     ["--batch", "3", "--kvmem-history-reuse", "--kvmem-sessions", "4",
                      "--kvmem-budget", "4096", "--kvmem-gen-reserve", "1024", "--kvmem-plan-budget"],
                     prompt=False)
    plan = re.search(r"^KVMEM_BUDGET_PLAN (\{.*\})$", text, re.M)
    quote = json.loads(plan.group(1)) if plan else {}
    check("batch budget quote emitted", "C12", code == 0 and quote.get("concurrency") == 3,
          str(quote) if quote else text[-300:])
    if quote:
        payload = 4 * (quote["budget"] + quote["reserve"]) * quote["payload_bytes_per_token"]
        padding = quote.get("kv_padding_bytes", -1)
        aux = quote["runtime_bytes"] - payload - padding
        check("budget covers primary and three slots", "C1",
              payload > 0 and padding >= 0 and str(payload) == field(text, "KVMEM_LEDGER", "reserved_kv_bytes")
              and str(aux >> 20) == field(text, "KVMEM_LEDGER", "aux_mib"),
              f"payload={payload} padding={padding} runtime={quote['runtime_bytes']}")
        expanded = quote["available_bytes"] + quote["arena_bytes"]
        check("arena yield uses expanded safety margin", "C12",
              quote.get("arena_yield_safety_bytes") == max(128 << 20, expanded // 20))

    # C5/C10: a request larger than the card's cache is answered from the bounded selected view, and said so.
    long_prompt = ",".join(str(i) for i in range(1, 2001))
    code, text = run(args.binary, args.model,
                     ["--kvmem-budget", "1024", "--kvmem-gen-reserve", "256", "--tokens", long_prompt, "--max-new", "8"],
                     prompt=False)
    check("over-capacity request admitted as pressure", "C5",
          code == 0 and field(text, "KVMEM_ADMIT", "device") == "pressure")

    # C2: a request the Host tier cannot hold is refused with its own numbers.
    code, text = run(args.binary, args.model,
                     ["--kvmem-budget", "1024", "--kvmem-gen-reserve", "256", "--kvmem-host-mib", "8",
                      "--tokens", long_prompt, "--max-new", "8"], prompt=False)
    check("host overflow refused with byte counts", "C2", code != 0 and "payload bytes, over the" in text)

    # C11: the modes KVMem cannot read are refused.
    for name, extra in (("basinkv", ["--basinkv"]), ("kv-resident", ["--kv-resident", "4096"])):
        code, text = run(args.binary, args.model, [*BUDGET, *extra])
        check(f"{name} refused under KVMem", "C11", code != 0 and "kvmem" in text.lower())
    code, text = run(args.binary, args.model, [*BUDGET, "--kv", "q4_0"])
    check("q4_0 refused under KVMem", "C11", code != 0 and "kvmem" in text.lower())
    code, text = run(args.binary, args.model, [*BUDGET, "--kv", "nvfp4"])
    if "nvfp4" in formats:
        check("native Qwen4 NVFP4 KV", "C11", code == 0 and "nvfp4 KV cache" in text)
        code, text = run(args.binary, args.model, [
            "--kv", "nvfp4", "--kvmem-budget", "1024", "--kvmem-gen-reserve", "512",
            "--kvmem-verify-transfers", "--tokens", long_prompt, "--max-new", "8"], prompt=False)
        check("NVFP4 compact KV under pressure", "C5",
              code == 0 and field(text, "KVMEM_ADMIT", "device") == "pressure")
    else:
        check("unsupported NVFP4 backend refused", "C11", code != 0 and "nvfp4" in text.lower())

    if args.dmtp_dir:
        dmtp_common = ["--max-context", "65536", "--prompt-batch", "512", "--vram-reserve-mib", "256",
                       "--kvmem-host-mib", "12288", "--kvmem-block-tokens", "32", "--window", "8",
                       "--kvmem-mtp", "--dmtp", args.dmtp_dir, "--lookup", "0"]
        done = subprocess.run([args.binary, "--model", args.model, "--kv", "q8_0", *dmtp_common,
                               "--kvmem-budget", "2048", "--kvmem-gen-reserve", "512", "--kvmem-plan-budget"],
                              capture_output=True, text=True)
        dmtp_out = done.stdout + done.stderr
        dmtp_plan = re.search(r"^KVMEM_BUDGET_PLAN (\{.*\})$", dmtp_out, re.M)
        dmtp_quote = json.loads(dmtp_plan.group(1)) if dmtp_plan else {}
        check("DMTP budget quote emitted", "C12",
              done.returncode == 0 and dmtp_quote.get("dmtp") == 1 and dmtp_quote.get("dmtp_bytes", 0) > 0,
              f"dmtp={dmtp_quote.get('dmtp')} dmtp_bytes={dmtp_quote.get('dmtp_bytes')}")
        done = subprocess.run([args.binary, "--model", args.model, "--kv", "q8_0", *dmtp_common,
                               "--kvmem-budget", "1024", "--kvmem-gen-reserve", "256",
                               "--tokens", long_prompt, "--max-new", "16"],
                              capture_output=True, text=True)
        dmtp_press = done.stdout + done.stderr
        check("DMTP pressure request succeeds", "C5",
              done.returncode == 0 and field(dmtp_press, "KVMEM_ADMIT", "device") == "pressure"
              and "DMTP drafter loaded" in dmtp_press)
        done = subprocess.run([args.binary, "--model", args.model, "--kv", "q8_0", *COMMON, *BUDGET,
                               "--dmtp", args.dmtp_dir, *PROMPT],
                              capture_output=True, text=True)
        check("DMTP without --kvmem-mtp refused", "C11",
              done.returncode != 0 and "--kvmem-mtp" in (done.stdout + done.stderr))

    # C8: Inkling 2 reaches its HIP path.
    if args.inkling_model:
        command = [args.binary, "--model", args.inkling_model, "--kv", "q8_0", "--max-context", "16384",
                   "--prompt-batch", "512", "--kvmem-budget", "8192", "--kvmem-gen-reserve", "1024",
                   "--kvmem-host-mib", "12288", "--kvmem-block-tokens", "32", "--window", "1", "--no-draft",
                   "--lookup", "0", "--tokens", "1,2,3", "--max-new", "8"]
        done = subprocess.run(command, capture_output=True, text=True)
        check("Inkling 2 KVMem runs on HIP", "C8",
              done.returncode == 0 and "KVMem Inkling 2 requires Windows CUDA or HIP" not in done.stdout + done.stderr)

    print("FAILURES: " + ", ".join(failures) if failures else "all invariants hold", flush=True)
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
