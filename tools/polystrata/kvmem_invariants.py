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

COMMON = ["--max-context", "65536", "--prompt-batch", "512", "--vram-reserve-mib", "256",
          "--kvmem-host-mib", "12288", "--kvmem-block-tokens", "32", "--window", "1",
          "--no-draft", "--lookup", "0"]
PROMPT = ["--tokens", "1,2,3,4,5,6,7,8", "--max-new", "16"]
BUDGET = ["--kvmem-budget", "36864", "--kvmem-gen-reserve", "4096",
          "--kvmem-sink-tokens", "12288", "--kvmem-recent-tokens", "1024"]

failures = []


def run(binary, model, extra, env=None, prompt=True):
    command = [binary, "--model", model, "--kv", "q8_0", *COMMON, *extra]
    if prompt:
        command += PROMPT
    environment = dict(os.environ, **(env or {}))
    done = subprocess.run(command, capture_output=True, text=True, env=environment)
    return done.returncode, done.stdout + done.stderr


def check(name, contract, condition, detail=""):
    print(f"{'PASS' if condition else 'FAIL'}  {name}  [{contract}]  {detail}", flush=True)
    if not condition:
        failures.append(name)


def field(text, line, key):
    found = re.search(rf"^{line} .*\b{key}=(\S+)", text, re.M)
    return found.group(1) if found else None


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--binary", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--dmtp-dir", help="optional Qwen4 DMTP directory for KVMem+DMTP invariant checks")
    parser.add_argument("--inkling-model")
    args = parser.parse_args()

    # C12: the console learns from the handshake that a budget quote and Qwen4 DMTP exist.
    done = subprocess.run([args.binary, "--kvmem-capabilities"], capture_output=True, text=True)
    check("capabilities advertise budget planning", "C12",
          done.returncode == 0 and '"budget_planning_version":1' in done.stdout, done.stdout.strip()[-60:])
    check("capabilities advertise qwen4 DMTP", "C12",
          done.returncode == 0 and '"qwen4_dmtp":true' in done.stdout and '"qwen4_dmtp_max_drafts":7' in done.stdout,
          done.stdout.strip()[-80:])

    # C1: the caches are mapped before the expert arena is sized, and a pool never claims VRAM beside them.
    code, text = run(args.binary, args.model, [*BUDGET])
    check("eager caches, ledger reported", "C1",
          code == 0 and field(text, "KVMEM_LEDGER", "mapped_before_arena") == "1"
          and int(field(text, "KVMEM_LEDGER", "payload_mib") or 0) > 0,
          f"payload_mib={field(text, 'KVMEM_LEDGER', 'payload_mib')}")
    check("aux and host tiers reported", "C2",
          field(text, "KVMEM_AUX", "device_mib") is not None and field(text, "KVMEM_HOST", "host_mib") == "12288")
    check("request admitted as resident", "C5", field(text, "KVMEM_ADMIT", "device") == "resident")

    code, text = run(args.binary, args.model, [*BUDGET, "--vram-pool"])
    check("vram pool stays out of a KVMem budget", "C1",
          code == 0 and "VRAM pool" not in text and "--vram-pool is off under KVMem" in text)

    # C1: with upstream's lazy mapping kept, the arena leaves the payload free.
    code, text = run(args.binary, args.model, BUDGET, env={"STRATA_KVMEM_LAZY_KV": "1"})
    reserve = int(field(text, "KVMEM_LEDGER", "arena_reserve_mib") or 0)
    payload = int(field(text, "KVMEM_LEDGER", "payload_mib") or 0)
    aux = int(field(text, "KVMEM_LEDGER", "aux_mib") or 0)
    check("lazy caches reserve the payload before the arena", "C1",
          code == 0 and field(text, "KVMEM_LEDGER", "mapped_before_arena") == "0"
          and (256 + payload + aux - 2) <= reserve <= (256 + payload + aux + 64),
          f"arena_reserve_mib={reserve} payload_mib={payload} aux_mib={aux}")

    # C1/C12: the quote of the loaded card.
    code, text = run(args.binary, args.model, [*BUDGET, "--kvmem-plan-budget"], prompt=False)
    plan = re.search(r"^KVMEM_BUDGET_PLAN (\{.*\})$", text, re.M)
    quote = json.loads(plan.group(1)) if plan else {}
    check("budget quote emitted", "C1",
          code == 0 and quote.get("available") == 1 and quote.get("maximum_budget", 0) >= quote.get("budget", 1)
          and "READY" not in text,
          f"budget={quote.get('budget')} maximum={quote.get('maximum_budget')} "
          f"minimum={quote.get('minimum_budget')}")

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
    check("nvfp4 refused under KVMem", "C11", code != 0 and "kvmem" in text.lower())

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
