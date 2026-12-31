"""Comprehensive unit and HTTP integration tests for KVMem Skydive Mode console additions.

Run with portable Python 3.12.13:
    python.exe -X utf8 -I tests/test_skydive_console.py
"""
from __future__ import annotations

import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import importlib.util
import io
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
import unittest
from unittest import mock
import urllib.error
import urllib.request
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from launcher.skydive import SkydiveManager  # noqa: E402


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


install_voice_mod = _load_module("install_skydive_voice", ROOT / "scripts/install-skydive-voice.py")
package_unified_mod = _load_module("package_unified", ROOT / "scripts/windows/package-unified.py")


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _no_proxy_opener():
    return urllib.request.build_opener(urllib.request.ProxyHandler({}))


class _MockKVMemServer:
    """Loopback mock KVMem server supporting PolyStrata duplex (v1/v2) and llama.cpp fallback."""

    def __init__(
        self,
        *,
        duplex: bool = True,
        codesign_version: int = 2,
        max_context: int | None = 262144,
        kvmem_budget: int | None = 16384,
        kvmem_sparse_paging: bool | None = True,
        vision_images: bool | None = True,
        props_vision: bool | None = None,
    ):
        self.duplex = duplex
        self.codesign_version = codesign_version
        self.max_context = max_context
        self.kvmem_budget = kvmem_budget
        self.kvmem_sparse_paging = kvmem_sparse_paging
        self.vision_images = vision_images
        self.props_vision = props_vision
        self.interrupts: list[dict] = []
        parent = self

        class MockHandler(BaseHTTPRequestHandler):
            def log_message(self, *_):
                pass

            def _send_json(self, code: int, obj: dict):
                body = json.dumps(obj).encode("utf-8")
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self):
                if self.path == "/health":
                    payload = {"status": "ok", "model": "Qwen4-35B-A3B"}
                    if parent.vision_images is not None:
                        payload["images"] = parent.vision_images
                    if parent.duplex:
                        payload["service"] = "strata"
                    self._send_json(200, payload)
                elif self.path == "/props":
                    payload = {"model_alias": "llama-mock"}
                    if parent.props_vision is not None:
                        payload["modalities"] = {"vision": parent.props_vision}
                    self._send_json(200, payload)
                elif self.path == "/v1/kv/capabilities":
                    if parent.duplex:
                        features = [
                            "priority_preempt",
                            "prefill_only",
                            "server_interrupt",
                            "vision_preencode",
                        ]
                        if parent.codesign_version >= 2:
                            features.append("sparse_context_paging")
                        caps: dict = {
                            "codesign_version": parent.codesign_version,
                            "features": features,
                            "pinned_slots": [],
                        }
                        if parent.max_context is not None:
                            caps["max_context"] = parent.max_context
                        if parent.kvmem_budget is not None:
                            caps["kvmem_budget"] = parent.kvmem_budget
                        if parent.kvmem_sparse_paging is not None:
                            caps["kvmem_sparse_paging"] = parent.kvmem_sparse_paging
                        self._send_json(200, caps)
                    else:
                        self._send_json(404, {"error": "Not found"})
                else:
                    self._send_json(404, {"error": "Not found"})

            def do_POST(self):
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length) if length > 0 else b"{}"
                if self.path == "/v1/kv/interrupt":
                    parent.interrupts.append(json.loads(raw.decode("utf-8")))
                    self._send_json(200, {"cancelled": 1})
                else:
                    self._send_json(404, {"error": "Not found"})

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), MockHandler)
        self.port = int(self.server.server_address[1])
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *_):
        self.server.shutdown()
        self.server.server_close()


class TestVoiceInstaller(unittest.TestCase):
    def test_build_ssl_context_loads_ca_certs(self):
        import ssl

        ctx = install_voice_mod.build_ssl_context()
        self.assertIsInstance(ctx, ssl.SSLContext)
        self.assertTrue(ctx.check_hostname)
        self.assertEqual(ctx.verify_mode, ssl.CERT_REQUIRED)
        stats = ctx.cert_store_stats()
        self.assertGreater(stats.get("x509_ca", 0), 0, f"Expected loaded CA certs, got {stats}")

    def test_linux_ca_bundle_only_fills_empty_default_trust_store(self):
        import ssl

        for count, overrides, exists, expected in (
            (0, {}, True, True),
            (1, {}, True, False),
            (0, {}, False, False),
            (0, {"SSL_CERT_FILE": "/custom.pem"}, True, False),
            (0, {"SSL_CERT_DIR": "/custom"}, True, False),
        ):
            with (
                self.subTest(count=count, overrides=overrides, exists=exists),
                mock.patch.dict(sys.modules, certifi=None),
                mock.patch.dict(os.environ, overrides, clear=True),
                mock.patch.object(sys, "platform", "linux"),
                mock.patch.object(Path, "is_file", return_value=exists),
                mock.patch.object(ssl, "create_default_context") as factory,
                mock.patch.object(ssl, "enum_certificates", return_value=[], create=True),
            ):
                ctx = factory.return_value
                ctx.cert_store_stats.return_value = {"x509_ca": count}
                self.assertIs(install_voice_mod.build_ssl_context(), ctx)
                factory.assert_called_once_with()
                if expected:
                    bundle = Path("/etc/ssl/certs/ca-certificates.crt")
                    ctx.load_verify_locations.assert_called_once_with(cafile=str(bundle))
                else:
                    ctx.load_verify_locations.assert_not_called()

    def test_https_download_passes_ssl_context_while_http_omits_it(self):
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            audio_dir = base / "audio"
            sv_dir = audio_dir / "sense-voice"
            seen_kwargs = []

            def fake_urlopen(req, **kwargs):
                seen_kwargs.append((req.full_url, kwargs))
                raise urllib.error.URLError("stubbed")

            with mock.patch.object(install_voice_mod.urllib.request, "urlopen", side_effect=fake_urlopen):
                with self.assertRaises(urllib.error.URLError):
                    install_voice_mod.download_and_install(
                        audio_dir, sv_dir, url="https://example.invalid/model.tar.bz2"
                    )
                with self.assertRaises(urllib.error.URLError):
                    install_voice_mod.download_and_install(
                        audio_dir, sv_dir, url="http://127.0.0.1:9/model.tar.bz2"
                    )

            self.assertEqual(len(seen_kwargs), 2)
            self.assertIn("context", seen_kwargs[0][1])
            self.assertIsNotNone(seen_kwargs[0][1]["context"])
            self.assertNotIn("context", seen_kwargs[1][1])

    def test_resolve_dirs_handles_both_audio_and_sensevoice_paths(self):
        with tempfile.TemporaryDirectory() as td:
            audio = Path(td) / "audio"
            a1, s1 = install_voice_mod.resolve_dirs(audio)
            a2, s2 = install_voice_mod.resolve_dirs(audio / "sense-voice")
            self.assertEqual(a1, a2)
            self.assertEqual(s1, s2)
            self.assertEqual(s1.name, "sense-voice")

    def test_download_extract_atomic_and_status_file(self):
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            audio_dir = base / "tools/kvdive/audio"
            audio_dir.mkdir(parents=True)
            sherpa_name = "sherpa-onnx-c-api.dll" if os.name == "nt" else "libsherpa-onnx-c-api.so"
            ort_name = "onnxruntime.dll" if os.name == "nt" else "libonnxruntime.so"
            (audio_dir / sherpa_name).write_bytes(b"dll")
            (audio_dir / ort_name).write_bytes(b"ort")
            (audio_dir / "silero_vad.onnx").write_bytes(b"vad")

            # Build synthetic tar.bz2 containing valid files + a traversal attempt that must be ignored
            tar_bytes = io.BytesIO()
            with tarfile.open(fileobj=tar_bytes, mode="w:bz2") as tf:
                for arcname, payload in (
                    ("sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2024-07-17/model.int8.onnx", b"MOCK_ONNX_MODEL_DATA" * 64),
                    ("sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2024-07-17/tokens.txt", b"0 <blk>\n1 hello\n"),
                    ("../../evil.txt", b"must-not-extract"),
                ):
                    info = tarfile.TarInfo(name=arcname)
                    info.size = len(payload)
                    tf.addfile(info, io.BytesIO(payload))
            archive_data = tar_bytes.getvalue()
            archive_sha = hashlib.sha256(archive_data).hexdigest()

            class ArchiveHandler(BaseHTTPRequestHandler):
                def log_message(self, *_):
                    pass

                def do_GET(self):
                    self.send_response(200)
                    self.send_header("Content-Type", "application/x-bzip2")
                    self.send_header("Content-Length", str(len(archive_data)))
                    self.end_headers()
                    self.wfile.write(archive_data)

            srv = ThreadingHTTPServer(("127.0.0.1", 0), ArchiveHandler)
            port = srv.server_address[1]
            t = threading.Thread(target=srv.serve_forever, daemon=True)
            t.start()
            try:
                status_file = base / "state/voice-status.json"
                url = f"http://127.0.0.1:{port}/sensevoice.tar.bz2"

                # Verify SHA mismatch fails cleanly and writes error state
                with self.assertRaises(ValueError):
                    install_voice_mod.download_and_install(
                        audio_dir,
                        audio_dir / "sense-voice",
                        url=url,
                        status_file=status_file,
                        expected_sha256="0" * 64,
                    )
                err_state = json.loads(status_file.read_text(encoding="utf-8"))
                self.assertEqual(err_state["state"], "error")
                self.assertFalse((audio_dir / "sense-voice/model.int8.onnx").exists())

                # Verify valid download & atomic extraction
                res = install_voice_mod.download_and_install(
                    audio_dir,
                    audio_dir / "sense-voice",
                    url=url,
                    status_file=status_file,
                    expected_sha256=archive_sha,
                )
                self.assertTrue(res["downloaded"])
                self.assertTrue(res["sensevoice_ready"])
                self.assertTrue(res["all_ready"])
                self.assertFalse((base / "evil.txt").exists())
                done_state = json.loads(status_file.read_text(encoding="utf-8"))
                self.assertEqual(done_state["state"], "done")
                self.assertEqual(done_state["percent"], 100.0)

                # Verify idempotency (second call skips download)
                res2 = install_voice_mod.download_and_install(
                    audio_dir,
                    audio_dir / "sense-voice",
                    url=url,
                    status_file=status_file,
                )
                self.assertFalse(res2["downloaded"])
                self.assertTrue(res2["already_installed"])
            finally:
                srv.shutdown()
                srv.server_close()

    def test_verified_mirror_constants_present(self):
        self.assertEqual(
            install_voice_mod.DEFAULT_SENSEVOICE_ARCHIVE_SHA256,
            "7d1efa2138a65b0b488df37f8b89e3d91a60676e416f515b952358d83dfd347e",
        )
        self.assertEqual(
            install_voice_mod.SENSEVOICE_MODEL_SHA256,
            "c71f0ce00bec95b07744e116345e33d8cbbe08cef896382cf907bf4b51a2cd51",
        )
        self.assertEqual(
            install_voice_mod.SENSEVOICE_TOKENS_SHA256,
            "f449eb28dc567533d7fa59be34e2abca8784f771850c78a47fb731a31429a1dc",
        )
        self.assertEqual(
            install_voice_mod.SHERPA_WHEEL_SHA256,
            "c4ae7a06bedc35b52f1278c2dbddd5d33758ae0573a11357bcf87577c8502574",
        )
        self.assertEqual(
            install_voice_mod.SHERPA_DLL_SHA256,
            "ed3560d8abd22766f97c873c00e51701fa92be2a2b9a20646e21a8cde681fb6a",
        )
        self.assertEqual(
            install_voice_mod.ONNXRUNTIME_DLL_SHA256,
            "7f66f939a881baf4f46a2216496798edf4a1429878b646d12674aa62f27d8a25",
        )
        self.assertEqual(
            install_voice_mod.SILERO_VAD_V512_SHA256,
            "2623a2953f6ff3d2c1e61740c6cdb7168133479b267dfef114a4a3cc5bdd788f",
        )
        self.assertEqual(
            install_voice_mod.SILERO_VAD_K2FSA_SHA256,
            "9e2449e1087496d8d4caba907f23e0bd3f78d91fa552479bb9c23ac09cbb1fd6",
        )
        self.assertEqual(set(install_voice_mod.SENSEVOICE_SOURCES), {"github", "modelscope", "hfmirror"})
        self.assertEqual(set(install_voice_mod.SHERPA_RUNTIME_SOURCES), {"aliyun", "pypi"})
        self.assertEqual(set(install_voice_mod.SILERO_VAD_SOURCES), {"modelscope", "jsdelivr", "github"})

    def test_direct_file_download_error_and_slow_speed_failover(self):
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            audio_dir = base / "audio"
            audio_dir.mkdir(parents=True)
            sherpa_name = "sherpa-onnx-c-api.dll" if os.name == "nt" else "libsherpa-onnx-c-api.so"
            ort_name = "onnxruntime.dll" if os.name == "nt" else "libonnxruntime.so"
            (audio_dir / sherpa_name).write_bytes(b"dll")
            (audio_dir / ort_name).write_bytes(b"ort")
            (audio_dir / "silero_vad.onnx").write_bytes(b"vad")

            tokens_data = b"0 <blk>\n1 ok\n"
            model_data = b"SENSEVOICE_INT8_PAYLOAD_" * 2048  # ~48 KiB
            tokens_sha = hashlib.sha256(tokens_data).hexdigest()
            model_sha = hashlib.sha256(model_data).hexdigest()

            hits: list[str] = []

            class MirrorHandler(BaseHTTPRequestHandler):
                def log_message(self, *_):
                    pass

                def do_GET(self):
                    hits.append(self.path)
                    is_range = bool(self.headers.get("Range"))
                    if self.path.startswith("/broken/"):
                        self.send_response(503)
                        self.end_headers()
                        return
                    if self.path.startswith("/corrupt/"):
                        body = b"CORRUPT_DATA"
                        self.send_response(200)
                        self.send_header("Content-Length", str(len(body)))
                        self.end_headers()
                        self.wfile.write(body)
                        return
                    if self.path == "/slow/tokens.txt":
                        self.send_response(200)
                        self.send_header("Content-Length", str(len(tokens_data)))
                        self.end_headers()
                        self.wfile.write(tokens_data)
                        return
                    if self.path == "/slow/model.int8.onnx":
                        if is_range:
                            # Fast probe response so /slow ranks first before dribbling on full GET!
                            chunk = model_data[:4096]
                            self.send_response(206)
                            self.send_header("Content-Length", str(len(chunk)))
                            self.end_headers()
                            self.wfile.write(chunk)
                            return
                        self.send_response(200)
                        self.send_header("Content-Length", str(len(model_data)))
                        self.end_headers()
                        # Dribble 1 KiB every 0.12s (~8 KiB/s << 256 KiB/s) to trigger SlowDownloadError
                        pos = 0
                        while pos < len(model_data):
                            try:
                                self.wfile.write(model_data[pos : pos + 1024])
                                self.wfile.flush()
                            except OSError:
                                return
                            pos += 1024
                            time.sleep(0.12)
                        return
                    if self.path == "/good/tokens.txt":
                        self.send_response(200)
                        self.send_header("Content-Length", str(len(tokens_data)))
                        self.end_headers()
                        self.wfile.write(tokens_data)
                        return
                    if self.path == "/good/model.int8.onnx":
                        body = model_data[:4096] if is_range else model_data
                        self.send_response(206 if is_range else 200)
                        self.send_header("Content-Length", str(len(body)))
                        self.end_headers()
                        if is_range:
                            time.sleep(0.08)  # Slightly slower probe than /slow so /slow is tried first
                        self.wfile.write(body)
                        return
                    self.send_response(404)
                    self.end_headers()

            srv = ThreadingHTTPServer(("127.0.0.1", 0), MirrorHandler)
            port = srv.server_address[1]
            t = threading.Thread(target=srv.serve_forever, daemon=True)
            t.start()
            try:
                status_file = base / "state/status.json"
                # Case 1: Error + corrupt SHA failover -> good direct mirror
                sources_err = {
                    "broken": {
                        "id": "broken",
                        "label": "Broken Mirror",
                        "mode": "direct",
                        "probe_url": f"http://127.0.0.1:{port}/broken/model.int8.onnx",
                        "files": {
                            "tokens.txt": {"url": f"http://127.0.0.1:{port}/broken/tokens.txt", "sha256": tokens_sha},
                            "model.int8.onnx": {"url": f"http://127.0.0.1:{port}/broken/model.int8.onnx", "sha256": model_sha},
                        },
                    },
                    "corrupt": {
                        "id": "corrupt",
                        "label": "Corrupt Mirror",
                        "mode": "direct",
                        "probe_url": f"http://127.0.0.1:{port}/corrupt/model.int8.onnx",
                        "files": {
                            "tokens.txt": {"url": f"http://127.0.0.1:{port}/corrupt/tokens.txt", "sha256": tokens_sha},
                            "model.int8.onnx": {"url": f"http://127.0.0.1:{port}/corrupt/model.int8.onnx", "sha256": model_sha},
                        },
                    },
                    "modelscope": {
                        "id": "modelscope",
                        "label": "ModelScope 国内源",
                        "mode": "direct",
                        "probe_url": f"http://127.0.0.1:{port}/good/model.int8.onnx",
                        "files": {
                            "tokens.txt": {"url": f"http://127.0.0.1:{port}/good/tokens.txt", "sha256": tokens_sha},
                            "model.int8.onnx": {"url": f"http://127.0.0.1:{port}/good/model.int8.onnx", "sha256": model_sha},
                        },
                    },
                }
                res = install_voice_mod.download_and_install(
                    audio_dir,
                    audio_dir / "sense-voice",
                    source="auto",
                    component="asr",
                    sources=sources_err,
                    status_file=status_file,
                    probe_timeout=2.0,
                )
                self.assertTrue(res["downloaded"])
                self.assertEqual(res["source"], "modelscope")
                self.assertEqual(res["file_sha256"]["model.int8.onnx"], model_sha)
                self.assertEqual(res["file_sha256"]["tokens.txt"], tokens_sha)
                st = json.loads(status_file.read_text(encoding="utf-8"))
                self.assertEqual(st["state"], "done")
                self.assertEqual(st["source"], "modelscope")
                self.assertEqual(st["source_label"], "ModelScope 国内源")
                self.assertIn("speed_bps", st)

                # Case 2: Slow-speed watchdog triggers mid-download on /slow and fails over to /good!
                hits.clear()
                sources_slow = {
                    "slow": {
                        "id": "slow",
                        "label": "Slow Mirror",
                        "mode": "direct",
                        "probe_url": f"http://127.0.0.1:{port}/slow/model.int8.onnx",
                        "files": {
                            "tokens.txt": {"url": f"http://127.0.0.1:{port}/slow/tokens.txt", "sha256": tokens_sha},
                            "model.int8.onnx": {"url": f"http://127.0.0.1:{port}/slow/model.int8.onnx", "sha256": model_sha},
                        },
                    },
                    "hfmirror": {
                        "id": "hfmirror",
                        "label": "HF-Mirror",
                        "mode": "direct",
                        "probe_url": f"http://127.0.0.1:{port}/good/model.int8.onnx",
                        "files": {
                            "tokens.txt": {"url": f"http://127.0.0.1:{port}/good/tokens.txt", "sha256": tokens_sha},
                            "model.int8.onnx": {"url": f"http://127.0.0.1:{port}/good/model.int8.onnx", "sha256": model_sha},
                        },
                    },
                }
                res_slow = install_voice_mod.download_and_install(
                    audio_dir,
                    audio_dir / "sense-voice",
                    source="auto",
                    component="asr",
                    force=True,
                    min_speed_kib=256.0,
                    warmup_sec=0.3,
                    window_sec=0.4,
                    probe_timeout=2.0,
                    sources=sources_slow,
                    status_file=status_file,
                )
                self.assertTrue(res_slow["downloaded"])
                self.assertEqual(res_slow["source"], "hfmirror")
                self.assertIn("/slow/model.int8.onnx", hits)
                self.assertIn("/good/model.int8.onnx", hits)
                # Verify zero leftover .tmp files
                leftovers = [p.name for p in (audio_dir / "sense-voice").iterdir() if p.name.endswith(".tmp")]
                self.assertEqual(leftovers, [])
            finally:
                srv.shutdown()
                srv.server_close()

    @unittest.skipUnless(os.name == "nt", "Windows sherpa-onnx wheel runtime repair")
    def test_runtime_wheel_and_vad_auto_repair_with_failover(self):
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            audio_dir = base / "tools/kvdive/audio"
            sv_dir = audio_dir / "sense-voice"

            sherpa_bytes = b"MOCK_SHERPA_C_API_DLL_V204" * 64
            ort_bytes = b"MOCK_ONNXRUNTIME_DLL_V204" * 64
            vad_bytes = b"MOCK_SILERO_VAD_ONNX_V512" * 64
            sherpa_sha = hashlib.sha256(sherpa_bytes).hexdigest()
            ort_sha = hashlib.sha256(ort_bytes).hexdigest()
            vad_sha = hashlib.sha256(vad_bytes).hexdigest()

            whl_buf = io.BytesIO()
            with zipfile.ZipFile(whl_buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
                zf.writestr("sherpa_onnx/lib/sherpa-onnx-c-api.dll", sherpa_bytes)
                zf.writestr("sherpa_onnx/lib/onnxruntime.dll", ort_bytes)
                zf.writestr("../../evil.dll", b"must-not-extract")
            whl_data = whl_buf.getvalue()
            whl_sha = hashlib.sha256(whl_data).hexdigest()

            class RuntimeHandler(BaseHTTPRequestHandler):
                def log_message(self, *_):
                    pass

                def do_GET(self):
                    if self.path == "/wheel-fail":
                        self.send_response(500)
                        self.end_headers()
                        return
                    if self.path == "/wheel-ok":
                        self.send_response(200)
                        self.send_header("Content-Length", str(len(whl_data)))
                        self.end_headers()
                        self.wfile.write(whl_data)
                        return
                    if self.path == "/vad-bad":
                        bad = b"BAD_VAD_BYTES"
                        self.send_response(200)
                        self.send_header("Content-Length", str(len(bad)))
                        self.end_headers()
                        self.wfile.write(bad)
                        return
                    if self.path == "/vad-ok":
                        self.send_response(200)
                        self.send_header("Content-Length", str(len(vad_bytes)))
                        self.end_headers()
                        self.wfile.write(vad_bytes)
                        return
                    self.send_response(404)
                    self.end_headers()

            srv = ThreadingHTTPServer(("127.0.0.1", 0), RuntimeHandler)
            port = srv.server_address[1]
            t = threading.Thread(target=srv.serve_forever, daemon=True)
            t.start()
            try:
                status_file = base / "state/rt-status.json"
                wheel_sources = {
                    "fail": {
                        "id": "fail",
                        "label": "Broken Wheel Mirror",
                        "url": f"http://127.0.0.1:{port}/wheel-fail",
                        "probe_url": f"http://127.0.0.1:{port}/wheel-fail",
                        "sha256": whl_sha,
                    },
                    "aliyun": {
                        "id": "aliyun",
                        "label": "Aliyun PyPI 国内源",
                        "url": f"http://127.0.0.1:{port}/wheel-ok",
                        "probe_url": f"http://127.0.0.1:{port}/wheel-ok",
                        "sha256": whl_sha,
                        "size_bytes": len(whl_data),
                        "dll_sha256": {
                            "sherpa-onnx-c-api.dll": sherpa_sha,
                            "onnxruntime.dll": ort_sha,
                        },
                    },
                }
                vad_sources = {
                    "bad": {
                        "id": "bad",
                        "label": "Corrupt VAD Mirror",
                        "url": f"http://127.0.0.1:{port}/vad-bad",
                        "probe_url": f"http://127.0.0.1:{port}/vad-bad",
                        "sha256": vad_sha,
                    },
                    "modelscope": {
                        "id": "modelscope",
                        "label": "ModelScope 国内源",
                        "url": f"http://127.0.0.1:{port}/vad-ok",
                        "probe_url": f"http://127.0.0.1:{port}/vad-ok",
                        "sha256": vad_sha,
                    },
                }
                res = install_voice_mod.download_and_install(
                    audio_dir,
                    sv_dir,
                    component="runtime",
                    wheel_sources=wheel_sources,
                    vad_sources=vad_sources,
                    status_file=status_file,
                    probe_timeout=2.0,
                )
                self.assertTrue(res["downloaded"])
                self.assertTrue(res["runtime_ready"])
                self.assertTrue(res["sherpa_dll"])
                self.assertTrue(res["onnxruntime_dll"])
                self.assertTrue(res["silero_vad"])
                self.assertEqual((audio_dir / "sherpa-onnx-c-api.dll").read_bytes(), sherpa_bytes)
                self.assertEqual((audio_dir / "onnxruntime.dll").read_bytes(), ort_bytes)
                self.assertEqual((audio_dir / "silero_vad.onnx").read_bytes(), vad_bytes)
                self.assertFalse((base / "tools/evil.dll").exists())
                self.assertFalse((base / "evil.dll").exists())

                # Second runtime call without force is idempotent
                res2 = install_voice_mod.download_and_install(
                    audio_dir,
                    sv_dir,
                    component="runtime",
                    wheel_sources=wheel_sources,
                    vad_sources=vad_sources,
                    status_file=status_file,
                )
                self.assertFalse(res2["downloaded"])
                self.assertTrue(res2["already_installed"])
            finally:
                srv.shutdown()
                srv.server_close()


class TestSkydiveManager(unittest.TestCase):
    def test_consent_validation_and_key_preservation(self):
        with tempfile.TemporaryDirectory() as td:
            pkg = Path(td) / "pkg"
            state = Path(td) / "state"
            settings_path = pkg / "data/KV-Dive.settings.json"
            settings_path.parent.mkdir(parents=True)
            settings_path.write_text(
                json.dumps(
                    {
                        "allowDesktopApps": False,
                        "allowSystemInput": False,
                        "inputDevice": "USB Mic",
                        "defaultApps": {"browser": {"name": "Chrome", "id": "chrome"}},
                        "worker": {"cmd": "custom-cli", "timeoutSec": 180},
                        "confirmDestructive": True,
                        "soundEnabled": True,
                        "voiceMode": "ptt",
                        "kvmemUrl": "http://127.0.0.1:18200",
                        "model": "qwen4-vl",
                        "apiKey": "local-key",
                    }
                ),
                encoding="utf-8",
            )
            mgr = SkydiveManager(backend_root=pkg, state_dir=state, console_root=ROOT)

            # Strict boolean and allowed-key checks (obsolete appendOnlyHistory must be rejected)
            for bad in (
                {"allowDesktopApps": "true"},
                {"allowSystemInput": 1},
                {"confirmGate": 0},
                {"appendOnlyHistory": True},
                {"appendOnlyHistory": False},
                {"unknownKey": True},
                {},
            ):
                with self.assertRaises(ValueError):
                    mgr.update_consent(bad)

            # Valid update preserves existing v0.2.0 keys and isolates console-only prefs
            st = mgr.update_consent(
                {
                    "allowDesktopApps": True,
                    "allowSystemInput": True,
                    "confirmGate": False,
                }
            )
            self.assertTrue(st["settings"]["allowDesktopApps"])
            self.assertTrue(st["settings"]["allowSystemInput"])
            self.assertFalse(st["settings"]["confirmGate"])
            self.assertNotIn("appendOnlyHistory", st["settings"])
            self.assertTrue(st["settings"]["consent_ready"])

            saved = json.loads(settings_path.read_text(encoding="utf-8"))
            self.assertEqual(saved["inputDevice"], "USB Mic")
            self.assertEqual(saved["defaultApps"]["browser"]["id"], "chrome")
            self.assertEqual(saved["worker"]["cmd"], "custom-cli")
            self.assertEqual(saved["confirmDestructive"], True)
            self.assertEqual(saved["soundEnabled"], True)
            self.assertEqual(saved["voiceMode"], "ptt")
            self.assertEqual(saved["kvmemUrl"], "http://127.0.0.1:18200")
            self.assertEqual(saved["model"], "qwen4-vl")
            self.assertEqual(saved["apiKey"], "local-key")
            self.assertNotIn("confirmGate", saved)
            self.assertNotIn("appendOnlyHistory", saved)

            saved_prefs = json.loads((state / "skydive-prefs.json").read_text(encoding="utf-8"))
            self.assertEqual(saved_prefs["confirmGate"], False)
            self.assertNotIn("appendOnlyHistory", saved_prefs)

    def test_legacy_prefs_append_only_history_ignored_cleanly(self):
        with tempfile.TemporaryDirectory() as td:
            pkg = Path(td) / "pkg"
            state = Path(td) / "state"
            state.mkdir(parents=True)
            prefs_path = state / "skydive-prefs.json"

            # Legacy on-disk skydive-prefs.json with obsolete appendOnlyHistory key must load cleanly
            for legacy_payload, expected_gate in (
                ({"schema_version": 1, "confirmGate": False, "appendOnlyHistory": True}, False),
                ({"schema_version": 1, "appendOnlyHistory": True}, True),
                ({"schema_version": 1, "confirmGate": True, "appendOnlyHistory": False}, True),
                ({"schema_version": 1, "appendOnlyHistory": "legacy-invalid"}, True),
            ):
                with self.subTest(legacy_payload=legacy_payload):
                    prefs_path.write_text(json.dumps(legacy_payload), encoding="utf-8")
                    mgr = SkydiveManager(backend_root=pkg, state_dir=state, console_root=ROOT)
                    st = mgr.status()
                    self.assertEqual(st["settings"]["confirmGate"], expected_gate)
                    self.assertNotIn("appendOnlyHistory", st["settings"])

            # Writing confirmGate rewrites prefs cleanly without preserving obsolete appendOnlyHistory
            prefs_path.write_text(
                json.dumps({"schema_version": 1, "confirmGate": False, "appendOnlyHistory": True}),
                encoding="utf-8",
            )
            mgr = SkydiveManager(backend_root=pkg, state_dir=state, console_root=ROOT)
            updated = mgr.update_consent({"confirmGate": True})
            self.assertTrue(updated["settings"]["confirmGate"])
            self.assertNotIn("appendOnlyHistory", updated["settings"])
            rewritten = json.loads(prefs_path.read_text(encoding="utf-8"))
            self.assertEqual(rewritten["confirmGate"], True)
            self.assertNotIn("appendOnlyHistory", rewritten)

            # Obsolete appendOnlyHistory is also rejected in start() payloads
            with self.assertRaisesRegex(ValueError, "appendOnlyHistory"):
                mgr.start({"mode": "chat", "appendOnlyHistory": True})

    def test_live_kvmem_probes_duplex_and_fallback(self):
        with tempfile.TemporaryDirectory() as td:
            mgr = SkydiveManager(backend_root=Path(td) / "pkg", state_dir=Path(td) / "state", console_root=ROOT)
            with _MockKVMemServer(
                duplex=True,
                codesign_version=2,
                max_context=262144,
                kvmem_budget=16384,
                kvmem_sparse_paging=True,
                vision_images=True,
            ) as mock_poly_v2:
                probe = mgr._probe_kvmem(host="127.0.0.1", port=mock_poly_v2.port)
                self.assertTrue(probe["reachable"])
                self.assertTrue(probe["health_ok"])
                self.assertTrue(probe["duplex_active"])
                self.assertEqual(probe["codesign_version"], 2)
                self.assertIn("server_interrupt", probe["duplex_features"])
                self.assertIn("sparse_context_paging", probe["duplex_features"])
                self.assertEqual(probe["max_context"], 262144)
                self.assertEqual(probe["kvmem_budget"], 16384)
                self.assertTrue(probe["kvmem_sparse_paging"])
                self.assertTrue(probe["vision_images"])

            with _MockKVMemServer(
                duplex=True,
                codesign_version=1,
                max_context=None,
                kvmem_budget=None,
                kvmem_sparse_paging=None,
                vision_images=True,
            ) as mock_poly_v1:
                probe = mgr._probe_kvmem(host="127.0.0.1", port=mock_poly_v1.port)
                self.assertTrue(probe["duplex_active"])
                self.assertEqual(probe["codesign_version"], 1)
                self.assertIsNone(probe["max_context"])
                self.assertIsNone(probe["kvmem_sparse_paging"])

            with _MockKVMemServer(duplex=False, vision_images=None, props_vision=False) as mock_llama:
                probe = mgr._probe_kvmem(host="127.0.0.1", port=mock_llama.port)
                self.assertTrue(probe["reachable"])
                self.assertTrue(probe["health_ok"])
                self.assertFalse(probe["duplex_active"])
                self.assertEqual(probe["duplex_features"], [])
                self.assertIsNone(probe["max_context"])
                self.assertFalse(probe["vision_images"])

    def test_start_prerequisites_and_stop_interrupt(self):
        with tempfile.TemporaryDirectory() as td:
            pkg = Path(td) / "pkg"
            state = Path(td) / "state"
            kvdive_dir = pkg / "tools/kvdive"
            audio_dir = kvdive_dir / "audio"
            audio_dir.mkdir(parents=True)
            # Create a dummy executable file (for prerequisite validation before spawn)
            fake_exe = kvdive_dir / ("kv-dive.exe" if os.name == "nt" else "kv-dive")
            fake_exe.write_bytes(b"stub")

            mgr = SkydiveManager(backend_root=pkg, state_dir=state, console_root=ROOT)

            # 1. Missing consent blocks start
            with self.assertRaisesRegex(ValueError, "allowDesktopApps"):
                mgr.start({"mode": "chat"})

            mgr.update_consent({"allowDesktopApps": True, "allowSystemInput": True})

            # 2. Unreachable KVMem blocks start
            dead_port = _free_port()
            with self.assertRaisesRegex(ValueError, "KVMem"):
                mgr.start({"mode": "chat", "port": dead_port})

            # 3. Missing voice assets blocks --mic
            with _MockKVMemServer(duplex=True, vision_images=True) as mock_kv:
                with self.assertRaisesRegex(ValueError, "sherpa-onnx|Voice runtime"):
                    mgr.start({"mode": "mic", "port": mock_kv.port})

                # Add voice runtime libs + VAD, still missing SenseVoice -> blocked with ASR error
                sherpa_name = "sherpa-onnx-c-api.dll" if os.name == "nt" else "libsherpa-onnx-c-api.so"
                ort_name = "onnxruntime.dll" if os.name == "nt" else "libonnxruntime.so"
                (audio_dir / sherpa_name).write_bytes(b"dll")
                (audio_dir / ort_name).write_bytes(b"ort")
                (audio_dir / "silero_vad.onnx").write_bytes(b"vad")
                with self.assertRaisesRegex(ValueError, "SenseVoice"):
                    mgr.start({"mode": "mic", "port": mock_kv.port})

                # Invalid mode rejected
                with self.assertRaises(ValueError):
                    mgr.start({"mode": "evil;cmd", "port": mock_kv.port})

                # Stop sends best-effort /v1/kv/interrupt
                mgr._last_url = f"http://127.0.0.1:{mock_kv.port}"
                stopped = mgr.stop()
                self.assertTrue(stopped["stopped"])
                self.assertTrue(stopped["interrupt_sent"])
                self.assertEqual(stopped["interrupt_status"], 200)
                self.assertEqual(mock_kv.interrupts[-1], {"scope": "fast", "reason": "console_stop"})

    def test_managed_process_env_logs_and_clean_stop(self):
        with tempfile.TemporaryDirectory() as td:
            pkg = Path(td) / "pkg"
            state = Path(td) / "state"
            kvdive_dir = pkg / "tools/kvdive"
            audio_dir = kvdive_dir / "audio"
            audio_dir.mkdir(parents=True)
            fake_exe = kvdive_dir / ("kv-dive.exe" if os.name == "nt" else "kv-dive")
            fake_exe.write_bytes(b"stub")

            # Write a real Python stub child process that reports v0.2.0, prints env vars, and waits
            env_dump = state / "child-env.json"
            stub_py = Path(td) / "stub_kvdive.py"
            stub_py.write_text(
                "import json, os, sys, time\n"
                "if '--version' in sys.argv[1:]:\n"
                "    print('kv-dive 0.2.0', flush=True)\n"
                "    raise SystemExit(0)\n"
                f"with open({str(env_dump)!r}, 'w', encoding='utf-8') as f:\n"
                "    json.dump({\n"
                "        'argv': sys.argv[1:],\n"
                "        'KVMEM_URL': os.environ.get('KVMEM_URL'),\n"
                "        'DIVE_AUDIO_DIR': os.environ.get('DIVE_AUDIO_DIR'),\n"
                "        'DIVE_PYTHON': os.environ.get('DIVE_PYTHON'),\n"
                "        'DIVE_CONFIRM_GATE': os.environ.get('DIVE_CONFIRM_GATE'),\n"
                "        'DIVE_APPEND_ONLY_HISTORY': os.environ.get('DIVE_APPEND_ONLY_HISTORY'),\n"
                "        'DIVE_APPEND_ONLY_HISTORY_PRESENT': 'DIVE_APPEND_ONLY_HISTORY' in os.environ,\n"
                "        'KVDIVE_SETTINGS': os.environ.get('KVDIVE_SETTINGS'),\n"
                "    }, f)\n"
                "print('stub skydive agent started', flush=True)\n"
                "time.sleep(30)\n",
                encoding="utf-8",
            )

            mgr = SkydiveManager(backend_root=pkg, state_dir=state, console_root=ROOT)
            mgr.update_consent({"allowDesktopApps": True, "allowSystemInput": True, "confirmGate": True})
            # Even if a legacy skydive-prefs.json contains appendOnlyHistory, launch must not inject it.
            (state / "skydive-prefs.json").write_text(
                json.dumps({"schema_version": 1, "confirmGate": True, "appendOnlyHistory": True}),
                encoding="utf-8",
            )

            real_popen = subprocess.Popen
            real_run = subprocess.run

            def fake_popen(argv, *args, **kwargs):
                if argv and Path(argv[0]).resolve() == fake_exe.resolve():
                    argv = [sys.executable, "-X", "utf8", "-I", str(stub_py)] + list(argv[1:])
                return real_popen(argv, *args, **kwargs)

            def fake_run(argv, *args, **kwargs):
                if argv and Path(argv[0]).resolve() == fake_exe.resolve():
                    argv = [sys.executable, "-X", "utf8", "-I", str(stub_py)] + list(argv[1:])
                return real_run(argv, *args, **kwargs)

            clean_env = {k: v for k, v in os.environ.items() if k != "DIVE_APPEND_ONLY_HISTORY"}
            with _MockKVMemServer(duplex=True, vision_images=True) as mock_kv:
                with (
                    mock.patch.dict(os.environ, clean_env, clear=True),
                    mock.patch("launcher.skydive.subprocess.Popen", side_effect=fake_popen),
                    mock.patch("launcher.skydive.subprocess.run", side_effect=fake_run),
                ):
                    st = mgr.start({"mode": "chat", "port": mock_kv.port})
                try:
                    self.assertTrue(st["binary"]["found"])
                    self.assertEqual(st["binary"]["version"], "0.2.0")
                    self.assertEqual(st["binary"]["raw_version"], "kv-dive 0.2.0")
                    self.assertTrue(st["process"]["running"])
                    self.assertIsNotNone(st["process"]["pid"])
                    self.assertEqual(st["process"]["mode"], "chat")
                    self.assertIsNotNone(st["process"]["started_at"])
                    self.assertNotIn("appendOnlyHistory", st["settings"])

                    # Duplicate start while running must be refused
                    with self.assertRaisesRegex(ValueError, "already running"):
                        mgr.start({"mode": "chat", "port": mock_kv.port})

                    # Wait for child to flush env dump and log
                    deadline = time.monotonic() + 5.0
                    while time.monotonic() < deadline and not env_dump.is_file():
                        time.sleep(0.05)
                    self.assertTrue(env_dump.is_file(), "stub child did not write env dump")
                    captured = json.loads(env_dump.read_text(encoding="utf-8"))
                    self.assertEqual(captured["argv"], ["--chat"])
                    self.assertEqual(captured["KVMEM_URL"], f"http://127.0.0.1:{mock_kv.port}")
                    self.assertEqual(Path(captured["DIVE_AUDIO_DIR"]), audio_dir.resolve())
                    self.assertTrue(captured["DIVE_PYTHON"])
                    self.assertEqual(captured["DIVE_CONFIRM_GATE"], "1")
                    self.assertFalse(captured["DIVE_APPEND_ONLY_HISTORY_PRESENT"])
                    self.assertIsNone(captured["DIVE_APPEND_ONLY_HISTORY"])
                    self.assertEqual(Path(captured["KVDIVE_SETTINGS"]), (pkg / "data/KV-Dive.settings.json").resolve())

                    # Recent logs should include stdout line
                    time.sleep(0.1)
                    st2 = mgr.status()
                    self.assertTrue(any("stub skydive agent started" in line for line in st2["process"]["recent_logs"]))

                    # Stop terminates process and sends /v1/kv/interrupt
                    stopped = mgr.stop()
                    self.assertFalse(stopped["process"]["running"])
                    self.assertTrue(stopped["interrupt_sent"])
                    self.assertEqual(mock_kv.interrupts[-1], {"scope": "fast", "reason": "console_stop"})
                finally:
                    mgr.close()

    def test_install_voice_idempotent_and_refuses_concurrent(self):
        with tempfile.TemporaryDirectory() as td:
            pkg = Path(td) / "pkg"
            state = Path(td) / "state"
            audio_dir = pkg / "tools/kvdive/audio"
            sv_dir = audio_dir / "sense-voice"
            sv_dir.mkdir(parents=True)
            (sv_dir / "model.int8.onnx").write_bytes(b"model")
            (sv_dir / "tokens.txt").write_bytes(b"tokens")

            mgr = SkydiveManager(backend_root=pkg, state_dir=state, console_root=ROOT)

            # Invalid component must be rejected cleanly
            with self.assertRaisesRegex(ValueError, "component"):
                mgr.install_voice({"component": "bogus"})

            # With only ASR present, component="asr" is already installed
            res_asr = mgr.install_voice({"component": "asr"})
            self.assertFalse(res_asr["started"])
            self.assertTrue(res_asr["already_installed"])
            self.assertEqual(res_asr["component"], "asr")
            self.assertEqual(res_asr["voice_download"]["state"], "done")

            # Seed runtime files -> both component="runtime" and default component="all" are idempotent
            sherpa_name = "sherpa-onnx-c-api.dll" if os.name == "nt" else "libsherpa-onnx-c-api.so"
            ort_name = "onnxruntime.dll" if os.name == "nt" else "libonnxruntime.so"
            (audio_dir / sherpa_name).write_bytes(b"dll")
            (audio_dir / ort_name).write_bytes(b"ort")
            (audio_dir / "silero_vad.onnx").write_bytes(b"vad")

            res_rt = mgr.install_voice({"component": "runtime"})
            self.assertFalse(res_rt["started"])
            self.assertTrue(res_rt["already_installed"])
            self.assertEqual(res_rt["component"], "runtime")

            res = mgr.install_voice({})
            self.assertFalse(res["started"])
            self.assertTrue(res["already_installed"])
            self.assertEqual(res["component"], "all")
            self.assertEqual(res["voice_download"]["state"], "done")

            # Simulate an active concurrent download process -> must refuse duplicate
            sleeper = subprocess.Popen(
                [sys.executable, "-c", "import time; time.sleep(10)"],
                creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
            )
            try:
                mgr._voice_proc = sleeper
                with self.assertRaisesRegex(ValueError, "already in progress"):
                    mgr.install_voice({"force": True})
            finally:
                mgr.close()

    def test_skydive_js_has_no_unsafe_html_sinks_and_public_wording(self):
        js_text = (ROOT / "ui/monitor/skydive.js").read_text(encoding="utf-8")
        html_text = (ROOT / "ui/monitor/index.html").read_text(encoding="utf-8")
        i18n_text = (ROOT / "ui/monitor/i18n.js").read_text(encoding="utf-8")
        launcher_text = (ROOT / "ui/monitor/launcher.js").read_text(encoding="utf-8")
        py_text = (ROOT / "scripts/launcher/skydive.py").read_text(encoding="utf-8")
        ps1_text = (ROOT / "scripts/windows/start-skydive.ps1").read_text(encoding="utf-8")
        # Strip block/line comments so documentation comments don't trigger false positives
        import re

        code_only = re.sub(r"/\*.*?\*/", "", js_text, flags=re.S)
        code_only = re.sub(r"//[^\n]*", "", code_only)
        for forbidden in (".innerHTML", ".outerHTML", "insertAdjacentHTML", "document.write", "eval(", "new Function"):
            self.assertNotIn(forbidden, code_only, f"Forbidden unsafe sink found in skydive.js: {forbidden}")
        # Public-facing UI copy must credit DeskDive, use Fly Mode branding, and avoid internal KV-Dive branding outside filenames
        self.assertIn("DeskDive", code_only)
        scrubbed_paths = code_only.replace("KV-Dive.settings.json", "")
        self.assertNotIn("KV-Dive", scrubbed_paths)
        for obsolete in ("appendOnlyHistory", "DIVE_APPEND_ONLY_HISTORY", "togAppendOnly"):
            self.assertNotIn(obsolete, js_text, f"Obsolete toggle reference still in skydive.js: {obsolete}")

        # Fly Mode user-visible copy & backwards-compatible internal plumbing checks
        self.assertIn('data-page="skydive"', html_text)
        self.assertIn('data-view="skydive"', html_text)
        self.assertIn('aria-label="Fly 模式"', html_text)
        self.assertIn('<span class="s-nav-full">Fly 模式</span>', html_text)
        self.assertIn('<span class="s-nav-short" aria-hidden="true">Fly</span>', html_text)
        self.assertNotIn("Skydive 模式", html_text)
        self.assertIn("类似 Skydive", html_text)

        # i18n zh/en parity: every Fly Mode string authored in index.html must map cleanly in i18n.js
        about_zh = (
            "Fly 模式提供类似 Skydive 的本地免费语音操控体验；其早期探索与本地桌面安全理念"
            "（物理接管、本地确认门、HUD 避让）受开源项目 DeskDive 启发，后续为与 KVMem 全双工"
            "本地推理深度协同已采用独立架构重新实现；本地语音链路基于 sherpa-onnx、ONNX Runtime、"
            "Silero VAD 与 SenseVoice-Small。"
        )
        self.assertIn(about_zh, html_text)
        self.assertIn(f'"{about_zh}": "Fly Mode provides a Skydive-like', i18n_text)
        self.assertIn('"Fly 模式": "Fly Mode"', i18n_text)
        self.assertIn('"Fly": "Fly"', i18n_text)
        self.assertNotIn('"Skydive 模式"', i18n_text)
        self.assertNotIn('"Skydive":', i18n_text)

        # skydive.js: Fly Mode branding everywhere except the intro subtitle Skydive-like comparison
        for expected in (
            "Fly 模式 · 本地语音桌面助手",
            "Fly Mode · Local Voice Desktop Agent",
            "类似 Skydive",
            "Skydive-like",
            "3. Fly 桌面代理程序",
            "3. Fly Desktop Agent",
            "Fly 运行日志（skydive.log）",
            "Fly runtime logs (skydive.log)",
            "停止 Fly 模式",
            "Stop Fly Mode",
            "PolyStrata · Fly 语音桌面",
            "PolyStrata · Fly Voice Desktop",
        ):
            self.assertIn(expected, code_only)
        for stale in (
            "Skydive 模式",
            "Skydive Mode",
            "Skydive 桌面代理",
            "Skydive desktop agent",
            "Skydive Desktop Agent",
            "停止 Skydive",
            "Stop Skydive",
            "Skydive 语音",
            "Skydive Voice",
            "Skydive 文字浮窗",
            "Skydive Text HUD",
            "Skydive 运行日志",
            "No Skydive logs",
            "Skydive 已停止",
            "Skydive stopped",
            "刷新 Skydive",
            "refresh Skydive",
        ):
            self.assertNotIn(stale, code_only, f"Stale visible Skydive label still in skydive.js: {stale}")

        # launcher.js: internal preset id preserved, visible titles/notes/toast renamed to Fly
        self.assertIn("id:'polystrata-skydive'", launcher_text)
        self.assertIn("['PolyStrata · Fly 语音桌面','PolyStrata · Fly Voice Desktop']", launcher_text)
        self.assertNotIn("Skydive 语音桌面", launcher_text)
        self.assertNotIn("Skydive Voice Desktop", launcher_text)

        # Backend & PowerShell launcher user-facing messages
        for text, label in ((py_text, "skydive.py"), (ps1_text, "start-skydive.ps1")):
            for stale in ("Skydive 模式", "Skydive Mode", "Skydive 桌面代理", "Skydive desktop agent", "Skydive 语音桌面", "Skydive Voice Desktop"):
                self.assertNotIn(stale, text, f"Stale visible Skydive label still in {label}: {stale}")
        self.assertIn("Fly 模式", py_text)
        self.assertIn("Fly Mode", py_text)
        self.assertIn("Fly 模式", ps1_text)
        self.assertIn("Fly Mode", ps1_text)

    @unittest.skipUnless(os.name == "nt", "Windows PowerShell launcher test")
    def test_start_skydive_ps1_dry_run_modes(self):
        ps_exe = os.path.join(
            os.environ.get("SystemRoot", r"C:\Windows"),
            "System32",
            "WindowsPowerShell",
            "v1.0",
            "powershell.exe",
        )
        script = str(ROOT / "scripts/windows/start-skydive.ps1")
        for extra_args, want_arg, want_gate in (
            (["-Mode", "mic"], "--mic", "1"),
            (["-Mode", "doctor"], "doctor", "1"),
            (["-Mode", "chat", "-NoConfirmGate", "-Language", "en"], "--chat", "0"),
        ):
            proc = subprocess.run(
                [ps_exe, "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", script, *extra_args, "-DryRun"],
                capture_output=True,
                text=True,
                encoding="utf-8",
                check=True,
                timeout=15,
            )
            plan = json.loads(proc.stdout)
            self.assertEqual(plan["args"], [want_arg])
            self.assertEqual(plan["environment"]["DIVE_CONFIRM_GATE"], want_gate)
            self.assertNotIn("DIVE_APPEND_ONLY_HISTORY", plan["environment"])
            self.assertNotIn("appendOnlyHistory", plan["consent"])


class TestPackageUnifiedHelpers(unittest.TestCase):
    def test_polystrata_duplex_overlay_verifies_base_sha(self):
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            out = base / "out"
            duplex = base / "duplex"
            (out / "backends/polystrata/serve").mkdir(parents=True)
            duplex.mkdir(parents=True)

            orig_bytes = b"# original server.py\n"
            orig_sha = hashlib.sha256(orig_bytes).hexdigest()
            (out / "backends/polystrata/serve/server.py").write_bytes(orig_bytes)

            patched_bytes = b"# patched server.py with codesign\n"
            codesign_bytes = b"# codesign.py\n"
            (duplex / "server.py").write_bytes(patched_bytes)
            (duplex / "codesign.py").write_bytes(codesign_bytes)
            (duplex / "duplex-manifest.json").write_text(
                json.dumps(
                    {
                        "codesign_version": 2,
                        "commit": "344a8cc082f9a27f1f943e2358a6fce751006f2c",
                        "base_server_sha256": orig_sha,
                        "patched_server_sha256": hashlib.sha256(patched_bytes).hexdigest(),
                        "codesign_sha256": hashlib.sha256(codesign_bytes).hexdigest(),
                    }
                ),
                encoding="utf-8",
            )

            meta = package_unified_mod._apply_polystrata_duplex(out, duplex)
            self.assertEqual(meta["codesign_version"], 2)
            self.assertEqual(meta["base_server_sha256"], orig_sha)
            self.assertTrue((out / "backends/polystrata/serve/codesign.py").is_file())
            self.assertEqual((out / "backends/polystrata/serve/server.py").read_bytes(), patched_bytes)

            # Applying again must fail because base SHA no longer matches original!
            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                package_unified_mod._apply_polystrata_duplex(out, duplex)

    def test_kvdive_bundle_helper_and_readme_rendering(self):
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            bundle = base / "bundle"
            (bundle / "tools/kvdive/audio").mkdir(parents=True)
            (bundle / "licenses").mkdir(parents=True)
            exe_bytes = b"MOCK_SKYDIVE_AGENT_V020"
            exe_sha = hashlib.sha256(exe_bytes).hexdigest()
            (bundle / "tools/kvdive/kv-dive.exe").write_bytes(exe_bytes)
            (bundle / "tools/kvdive/audio/sherpa-onnx-c-api.dll").write_bytes(b"sherpa")
            (bundle / "tools/kvdive/audio/onnxruntime.dll").write_bytes(b"ort")
            (bundle / "tools/kvdive/audio/silero_vad.onnx").write_bytes(b"vad")
            (bundle / "licenses/sherpa-onnx-Apache-2.0.txt").write_text("Apache-2.0\n", encoding="utf-8")
            (bundle / "kvdive-bundle-manifest.json").write_text(
                json.dumps(
                    {
                        "kvdive": {
                            "version": "0.2.0",
                            "commit": "344a8cc082f9a27f1f943e2358a6fce751006f2c",
                            "exe_sha256": exe_sha,
                        }
                    }
                ),
                encoding="utf-8",
            )

            out = base / "out"
            out.mkdir()
            kv_meta = package_unified_mod._apply_kvdive_bundle(out, bundle)
            self.assertEqual(kv_meta["version"], "0.2.0")
            self.assertEqual(kv_meta["commit"], "344a8cc082f9a27f1f943e2358a6fce751006f2c")
            self.assertEqual(kv_meta["executable_sha256"], exe_sha)
            self.assertTrue(kv_meta["voice_runtime_bundled"])
            self.assertFalse(kv_meta["asr_model_bundled"])
            self.assertTrue((out / "tools/kvdive/kv-dive.exe").is_file())
            self.assertTrue((out / "licenses/sherpa-onnx-Apache-2.0.txt").is_file())
            self.assertTrue((out / "provenance/kvdive-bundle-manifest.json").is_file())

            class DummyPkg:
                version = "0.21.0"

            # README with Skydive + native PolyStrata duplex (no external duplex overlay required)
            rd_skydive = package_unified_mod._render_readme(
                "0.21.0-skydive",
                "llamacpp",
                "cuda",
                DummyPkg(),
                DummyPkg(),
                "windows-x64-nvidia-rtx50-unified",
                None,
                [],
                ["sm_120a"],
                None,
                kvdive_info=kv_meta,
                native_duplex=True,
            )
            self.assertIn("Fly 模式", rd_skydive)
            self.assertIn("Fly Mode", rd_skydive)
            self.assertIn("类似 Skydive", rd_skydive)
            self.assertIn("Skydive-like", rd_skydive)
            self.assertNotIn("Skydive 模式", rd_skydive)
            self.assertNotIn("Skydive Mode", rd_skydive)
            self.assertIn("START-SKYDIVE-CN.bat", rd_skydive)
            self.assertIn("SenseVoice-Small INT8", rd_skydive)
            self.assertIn("DeskDive", rd_skydive)
            self.assertIn("https://github.com/lymvista/DeskDive", rd_skydive)
            self.assertNotIn("KV-Dive", rd_skydive)

            # Backward-compatible README without Fly Mode
            rd_plain = package_unified_mod._render_readme(
                "0.21.0",
                "llamacpp",
                "cuda",
                DummyPkg(),
                DummyPkg(),
                "windows-x64-nvidia-rtx50-unified",
                None,
                [],
                ["sm_120a"],
                None,
            )
            self.assertNotIn("Fly 模式", rd_plain)
            self.assertNotIn("Skydive 模式", rd_plain)

    def test_common_overlays_and_launcher_js_sealkv_coexistence(self):
        missing = [rel for rel in package_unified_mod.COMMON_OVERLAYS if not (ROOT / rel).is_file()]
        self.assertEqual(missing, [], f"Missing COMMON_OVERLAYS files: {missing}")

        launcher_js = (ROOT / "ui/monitor/launcher.js").read_text(encoding="utf-8")
        for marker in (
            # Skydive preset + Mmproj guidance
            "polystrata-skydive",
            "--shared-prefix-mib",
            "data-mmproj-guidance",
            "open_mmproj",
            # PR #572 SealKV markers (must remain intact)
            "sk2v2",
            "syncLlamaSealKv",
            "data-llamacpp-sealkv-note",
            # PR #570 / #571 markers
            "polySpecManuallySet",
            "preserveGlimmerPreset",
            "function renderKvGuidance()",
            "data-kv-guidance",
        ):
            self.assertIn(marker, launcher_js, f"Missing expected marker in launcher.js: {marker}")


class TestLiveLocalConsoleHTTP(unittest.TestCase):
    def test_console_http_skydive_endpoints_and_ui_assets(self):
        port = _free_port()
        with tempfile.TemporaryDirectory() as td:
            state_dir = Path(td) / "state"
            proc = subprocess.Popen(
                [
                    sys.executable,
                    "-X",
                    "utf8",
                    "-I",
                    str(ROOT / "scripts/local-console.py"),
                    "--host",
                    "127.0.0.1",
                    "--port",
                    str(port),
                    "--backend-root",
                    str(ROOT),
                    "--state-dir",
                    str(state_dir),
                ],
                cwd=str(ROOT),
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
            )
            opener = _no_proxy_opener()
            base_url = f"http://127.0.0.1:{port}"
            try:
                # Wait until server responds
                deadline = time.monotonic() + 10.0
                info = None
                while time.monotonic() < deadline:
                    try:
                        with opener.open(base_url + "/api/launcher/info", timeout=1.0) as resp:
                            info = json.loads(resp.read().decode("utf-8"))
                            break
                    except Exception:
                        time.sleep(0.15)
                self.assertIsNotNone(info, "local-console.py did not start in time")
                token = info["token"]

                # 1. Monitor HTML & Skydive static assets
                with opener.open(base_url + "/monitor/", timeout=2.0) as resp:
                    self.assertEqual(resp.status, 200)
                    html = resp.read().decode("utf-8")
                    self.assertIn("/monitor/skydive.js", html)
                    self.assertIn("/monitor/skydive.css", html)
                    self.assertIn('data-page="skydive"', html)
                    self.assertIn('data-view="skydive"', html)
                    self.assertIn("Fly 模式", html)
                    self.assertNotIn("Skydive 模式", html)

                with opener.open(base_url + "/monitor/skydive.js", timeout=2.0) as resp:
                    self.assertEqual(resp.status, 200)
                    self.assertIn("javascript", resp.headers.get("Content-Type", ""))
                    self.assertIn("skydiveReady", resp.read().decode("utf-8"))

                with opener.open(base_url + "/monitor/skydive.css", timeout=2.0) as resp:
                    self.assertEqual(resp.status, 200)
                    self.assertIn("text/css", resp.headers.get("Content-Type", ""))

                with opener.open(base_url + "/monitor/launcher.js", timeout=2.0) as resp:
                    self.assertEqual(resp.status, 200)
                    self.assertIn("polystrata-skydive", resp.read().decode("utf-8"))

                # 2. GET /api/skydive/status
                with opener.open(base_url + "/api/skydive/status", timeout=3.0) as resp:
                    self.assertEqual(resp.status, 200)
                    st = json.loads(resp.read().decode("utf-8"))
                    for key in ("binary", "voice_runtime", "asr", "voice_download", "settings", "process", "kvmem"):
                        self.assertIn(key, st)

                # 3. POST /api/skydive/consent without token -> 403
                req_no_tok = urllib.request.Request(
                    base_url + "/api/skydive/consent",
                    data=b'{"confirmGate":true}',
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with self.assertRaises(urllib.error.HTTPError) as ctx:
                    opener.open(req_no_tok, timeout=2.0)
                self.assertEqual(ctx.exception.code, 403)
                ctx.exception.close()

                # 4. POST /api/skydive/consent with token and non-bool -> 400
                req_bad_bool = urllib.request.Request(
                    base_url + "/api/skydive/consent",
                    data=b'{"confirmGate":"yes"}',
                    headers={"Content-Type": "application/json", "X-KVMem-Token": token},
                    method="POST",
                )
                with self.assertRaises(urllib.error.HTTPError) as ctx2:
                    opener.open(req_bad_bool, timeout=2.0)
                self.assertEqual(ctx2.exception.code, 400)
                ctx2.exception.close()

                # 5. POST /api/skydive/consent with token and valid confirmGate -> 200
                req_ok = urllib.request.Request(
                    base_url + "/api/skydive/consent",
                    data=b'{"confirmGate":true}',
                    headers={"Content-Type": "application/json", "X-KVMem-Token": token},
                    method="POST",
                )
                with opener.open(req_ok, timeout=2.0) as resp:
                    self.assertEqual(resp.status, 200)
                    res = json.loads(resp.read().decode("utf-8"))
                    self.assertTrue(res["settings"]["confirmGate"])

                # 6. POST /api/skydive/stop -> 200 cleanly
                req_stop = urllib.request.Request(
                    base_url + "/api/skydive/stop",
                    data=b"{}",
                    headers={"Content-Type": "application/json", "X-KVMem-Token": token},
                    method="POST",
                )
                with opener.open(req_stop, timeout=2.0) as resp:
                    self.assertEqual(resp.status, 200)
                    res = json.loads(resp.read().decode("utf-8"))
                    self.assertTrue(res["stopped"])
            finally:
                proc.terminate()
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=3)
                if proc.stdout:
                    proc.stdout.close()
                if proc.stderr:
                    proc.stderr.close()


if __name__ == "__main__":
    unittest.main(verbosity=2)
