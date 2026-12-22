"""Single-GPU Glimmer integration test, without sidecar weights."""

import argparse
import json
import os
from pathlib import Path
import subprocess as sp
import tempfile
import time
import urllib.request

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("server", type=Path)
parser.add_argument("model", type=Path)
parser.add_argument("--port", type=int, default=18602)
args = parser.parse_args()
base_env = os.environ.copy()
base_env.pop("KVMEM_GLIMMER_QSA_DIR", None)
logs = tempfile.TemporaryDirectory()


def prompt(n):
    return (
        "Read this archive. Return only the requested code.\n"
        + "".join(
            (
                f"Station {i}: status normal.\n"
                if i != 23
                else "Station 23: access code is MAPLE-7319.\n"
            )
            for i in range(n)
        )
        + "What is the access code for station 23? Reply with the code only."
    )


def api(port, route, payload=None, timeout=600):
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/{route}",
        data=None if payload is None else json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


for mode in ["mean", "custom"]:
    flags = [
        "--kvmem",
        "--kvmem-budget",
        "1024" if mode == "custom" else "2048",
        "--kvmem-gen-reserve",
        "512",
        "--kvmem-host-mib",
        "4096",
    ]
    if mode == "custom":
        flags += ["--kvmem-sink-tokens", "128", "--kvmem-recent-tokens", "128"]
    env = base_env.copy()
    log = Path(logs.name) / (mode + ".log")
    cmd = [
        str(args.server.resolve()),
        str(args.model.resolve()),
        "--host",
        "127.0.0.1",
        "--port",
        str(args.port),
        "--max-context",
        "32768",
        "--max-concurrency",
        "1",
        "--prefill-chunk",
        "512",
        "--kv-dtype",
        "bf16",
        "--device-profile",
        "off",
        "--device",
        "0",
        "--spec",
        "none",
        "--no-thinking",
    ] + flags
    p = sp.Popen(cmd, env=env, stdout=log.open("w"), stderr=sp.STDOUT)
    try:
        for i in range(120):
            if p.poll() != None:
                raise RuntimeError(log.read_text()[-700:])
            try:
                mid = api(args.port, "v1/models", timeout=4)["data"][0]["id"]
                break
            except Exception:
                time.sleep(1)
        else:
            raise TimeoutError()
        expected = "pages=16 sink=128 recent=128" if mode == "custom" else "pages=32"
        assert f"tier=mean-k {expected}" in log.read_text()
        assert "tier=host-kvmem" not in log.read_text()
        cases = (
            [(64, 20), (1000, 20), (3970, 20), (65, 20), (900, 1100), (66, 20)]
            if mode == "mean"
            else [(900, 20)]
        )
        for i, (n, m) in enumerate(cases):
            code = ["MAPLE", "CEDAR", "BIRCH", "OAK", "PINE", "ROSE"][i] + "-7319"
            text = prompt(n).replace("MAPLE-7319", code)
            if m > 100:
                text = text.replace(
                    "Return only the requested code.", "Read carefully."
                ).replace(
                    "Reply with the code only.",
                    "Start with the code, then list stations 0 to 600 and their status one per line.",
                )
            a = api(
                args.port,
                "v1/chat/completions",
                dict(
                    model=mid,
                    max_tokens=m,
                    temperature=0,
                    stream=False,
                    messages=[dict(role="user", content=text)],
                ),
            )
            ans = a["choices"][0]["message"]["content"].strip()
            print(
                mode,
                a["usage"]["prompt_tokens"],
                a["usage"]["completion_tokens"],
                code,
                repr(ans[:32]),
            )
            assert ans.startswith(code)
            if m > 100:
                assert a["usage"]["completion_tokens"] == m
    finally:
        p.terminate()
        try:
            p.wait(12)
        except sp.TimeoutExpired:
            p.kill()
            p.wait()
