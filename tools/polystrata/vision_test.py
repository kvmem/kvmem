#!/usr/bin/env python3
"""Exercise image reuse and optionally Layerwise visual recall across eviction."""
from __future__ import annotations

import argparse
import base64
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import urllib.error
import urllib.request



CODE = "CODE-7319"


def make_image(code=CODE) -> bytes:
    from PIL import Image, ImageDraw, ImageFont
    image = Image.new("RGB", (1024, 512), "white")
    draw = ImageDraw.Draw(image)
    fonts = [Path(os.environ.get("WINDIR", r"C:\Windows")) / "Fonts" / name
             for name in ("arialbd.ttf", "calibrib.ttf", "segoeuib.ttf")]
    font = next((ImageFont.truetype(str(path), 128) for path in fonts if path.is_file()), ImageFont.load_default())
    draw.text((120, 165), code, fill="black", font=font)
    data = io.BytesIO()
    image.save(data, "PNG")
    return data.getvalue()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "worker", "vision-worker", "mmproj", "model", "tokenizer", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--gpu", required=True)
    parser.add_argument("--port", type=int, default=18286)
    parser.add_argument("--mtp-drafts", type=int, choices=range(8), default=2)
    parser.add_argument("--layerwise", choices=("mean_k", "qsa_indexer"))
    parser.add_argument("--draft-model", type=Path)
    parser.add_argument("--dmtp-dir", type=Path)
    parser.add_argument("--vision-elastic", action="store_true")
    parser.add_argument("--kv-type",choices=("f16","q8_0","nvfp4"),default="f16")
    parser.add_argument("--vision-device", choices=("cpu", "gpu"), default="cpu")
    parser.add_argument("--image",type=Path,help="existing CODE-7319 PNG fixture; avoids the optional Pillow dependency")
    args = parser.parse_args()
    if args.vision_elastic and args.vision_device != "gpu":
        parser.error("--vision-elastic requires --vision-device gpu")
    if args.mtp_drafts > 3 and not args.dmtp_dir:
        parser.error("more than three drafts requires --dmtp-dir")
    if not args.mtp_drafts and (args.draft_model or args.dmtp_dir):
        parser.error("draft weights require a positive --mtp-drafts")
    args.model = args.model.absolute()
    for name in ("source", "worker", "vision_worker", "mmproj", "tokenizer", "out"):
        setattr(args, name, getattr(args, name).resolve())
    args.out.mkdir(parents=True, exist_ok=True)
    png = args.image.read_bytes() if args.image else make_image()
    (args.out / "code.png").write_bytes(png)
    image_url = "data:image/png;base64," + base64.b64encode(png).decode("ascii")
    command = [sys.executable, str(Path(__file__).with_name("server.py")),
               "--source", str(args.source), "--worker", str(args.worker), "--model", str(args.model),
               "--tokenizer", str(args.tokenizer), "--gpu", args.gpu, "--port", str(args.port),
               "--context", "16384", "--budget", "2048", "--reserve", "1024", "--prefill", "1024",
               "--max-tokens", "32", "--host-mib", "4096" if args.layerwise else "1024", "--history-reuse", "--mtp-drafts", str(args.mtp_drafts),
               "--vision-worker", str(args.vision_worker), "--mmproj", str(args.mmproj),
               "--vision-device", args.vision_device,"--kv-type",args.kv_type, "--vision-tokens", "300", "--vision-threads", "8",
               "--log", str(args.out / "native.log")]
    if args.vision_elastic:
        command += ["--vision-elastic", "--vision-idle-s", "2"]
    if args.layerwise:
        command += ["--recall-strategy", "layerwise", "--layerwise-query-scorer", args.layerwise,
                    "--thinking-mode", "off", "--verify-transfers", "--retained-sessions", "2"]
        if args.layerwise == "qsa_indexer":
            command += ["--layerwise-prefill-scorer", "indexer_raw", "--layerwise-indexer-half-life", "4096"]
    if args.draft_model:
        command += ["--draft-model", str(args.draft_model.resolve())]
    if args.dmtp_dir:
        command += ["--draft-method", "dmtp", "--dmtp-dir", str(args.dmtp_dir.resolve())]
    command += ["--", "--threads", "4", "--stage-mib", "256", "--tail-skip", "0"]
    base = f"http://127.0.0.1:{args.port}"
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def request(path, payload=None, timeout=600):
        data = None if payload is None else json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(base + path, data=data, headers={"Content-Type": "application/json"})
        with opener.open(req, timeout=timeout) as response:
            return json.load(response)

    alias = "kvmem-polystrata-qwen4" if args.layerwise else "kvmem-polystrata-qwen35"
    first_body = {"model": alias, "temperature": 0, "max_tokens": 32,
                  "chat_template_kwargs": {"enable_thinking": False},
                  "messages": [{"role": "user", "content": [
                      {"type": "image_url", "image_url": {"url": image_url}},
                      {"type": "text", "text": "Read the large black code. Reply with only the exact code."},
                  ]}]}
    result = {"status": "running", "command": command, "gpu_uuid": args.gpu, "expected": CODE}
    with (args.out / "server.log").open("w", encoding="utf-8") as log:
        proc = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT,
                                creationflags=0x08000000 if os.name == "nt" else 0)
        try:
            deadline = time.monotonic() + 600
            while True:
                if proc.poll() is not None:
                    raise RuntimeError(f"frontend exited: {proc.returncode}")
                try:
                    request("/health", timeout=5)
                    break
                except (OSError, urllib.error.URLError):
                    if time.monotonic() > deadline:
                        raise TimeoutError("frontend health timeout")
                    time.sleep(.5)
            props = request("/props")
            assert props["modalities"]["vision"] is True, props
            assert props["kvmem"]["vision"] is True, props
            first = request("/v1/chat/completions", first_body)
            result.update(first_request=first_body,first=first)
            answer = first["choices"][0]["message"]["content"].strip()
            assert answer == CODE, first
            if args.vision_elastic:
                time.sleep(5)  # let the encoder exit and the expert cache reclaim its memory
            second_body = dict(first_body)
            second_body["messages"] = first_body["messages"] + [
                {"role": "assistant", "content": CODE},
                {"role": "user", "content": "Repeat only the exact code from the image."},
            ]
            second = request("/v1/chat/completions", second_body)
            result.update(second_request=second_body,second=second)
            repeated = second["choices"][0]["message"]["content"].strip()
            assert repeated == CODE, second
            cached = second["usage"]["prompt_tokens_details"]["cached_tokens"]
            assert cached > 0, second
            if args.layerwise:
                # No answer in the transcript: the model must read the picture.
                archive = {"role": "user", "content": "Red blue orange green. " * 780 + "Acknowledge with OK."}
                ack = request("/v1/chat/completions", dict(first_body, messages=[archive], max_tokens=8))
                prefix = [archive, {"role": "assistant", "content": ack["choices"][0]["message"]["content"]}]
                cold = request("/v1/chat/completions", dict(first_body, messages=prefix + first_body["messages"]))
                assert cold["choices"][0]["message"]["content"].strip() == CODE, cold
                assert cold["usage"]["prompt_tokens_details"]["cached_tokens"] > 0, cold
                log_text = (args.out / "native.log").read_text(encoding="utf-8", errors="replace")
                assert "KVMEM_LAYER_MEDIA images=1 projection=1" in log_text
                assert "KVMEM_LAYER_Q " in log_text and "KVMEM_LAYER_PRESSURE " in log_text
                if args.dmtp_dir:
                    assert "DMTP drafter loaded" in log_text
                if args.draft_model:
                    assert "using external MTP block" in log_text
                result["cold"] = cold
                if not args.image:
                    # Identical layout, different pixels. A cached image must never match it.
                    changed_code = "CODE-4286"
                    url = "data:image/png;base64," + base64.b64encode(make_image(changed_code)).decode("ascii")
                    changed_image = {"type": "image_url", "image_url": {"url": url}}
                    changed = {"role": "user", "content": [changed_image, first_body["messages"][0]["content"][1]]}
                    retry = request("/v1/chat/completions", dict(first_body, messages=prefix + [changed]))
                    assert retry["choices"][0]["message"]["content"].strip() == changed_code, retry
                    result["changed"] = retry
                    if args.vision_elastic:
                        server_log = (args.out / "server.log").read_text(encoding="utf-8", errors="replace")
                        assert server_log.count("the image encoder started in") >= 2, server_log[-2000:]
                        assert "the expert cache took its VRAM back" in server_log, server_log[-2000:]
            result.update(status="pass", props=props, first=first, second=second, cached_tokens=cached)
        except Exception as error:
            result.update(status="fail", error=str(error))
            raise
        finally:
            try:
                if proc.poll() is None:
                    if os.name == "nt":
                        # An idle vision child may exit as taskkill enumerates the tree.
                        subprocess.run(["taskkill", "/PID", str(proc.pid), "/T", "/F"], capture_output=True)
                    else:
                        proc.terminate()
                    proc.wait(timeout=30)
            finally:
                (args.out / "results.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"status": result["status"], "answer": CODE, "cached_tokens": result["cached_tokens"]}))


if __name__ == "__main__":
    main()
