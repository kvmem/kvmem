#!/usr/bin/env python3
"""Download and verify SenseVoice-Small INT8 ASR and voice runtime assets for KVMem Skydive Mode.

Uses only Python standard library modules (plus bundled certifi when present) so it runs
cleanly under the bundled portable Python 3.12 runtime in isolated mode (-I).

Supports automatic fastest-mirror selection and mid-download slow-speed/error failover
across verified official sources (GitHub, ModelScope China mirror, HF-Mirror), with
strict SHA-256 verification and atomic file placement.
"""
from __future__ import annotations

import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import ssl
import sys
import tarfile
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile

# Verified official SenseVoice-Small INT8 archive (k2-fsa/sherpa-onnx asr-models, ~155.5 MiB download, ~228 MB unpacked).
DEFAULT_SENSEVOICE_URL = (
    "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/"
    "sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2024-07-17.tar.bz2"
)
DEFAULT_SENSEVOICE_ARCHIVE = "sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2024-07-17.tar.bz2"
DEFAULT_SENSEVOICE_INNER_FILES = (
    "sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2024-07-17/model.int8.onnx",
    "sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2024-07-17/tokens.txt",
)
DEFAULT_SENSEVOICE_ARCHIVE_SHA256 = "7d1efa2138a65b0b488df37f8b89e3d91a60676e416f515b952358d83dfd347e"

# Verified exact SHA-256 digests of the extracted SenseVoice-Small INT8 files (identical across ModelScope & HF-Mirror).
SENSEVOICE_MODEL_SHA256 = "c71f0ce00bec95b07744e116345e33d8cbbe08cef896382cf907bf4b51a2cd51"
SENSEVOICE_MODEL_SIZE = 239233841
SENSEVOICE_TOKENS_SHA256 = "f449eb28dc567533d7fa59be34e2abca8784f771850c78a47fb731a31429a1dc"
SENSEVOICE_TOKENS_SIZE = 315894

SENSEVOICE_SOURCES: dict[str, dict[str, object]] = {
    "github": {
        "id": "github",
        "label": "GitHub",
        "mode": "archive",
        "url": DEFAULT_SENSEVOICE_URL,
        "sha256": DEFAULT_SENSEVOICE_ARCHIVE_SHA256,
        "size_bytes": 163002883,
        "probe_url": DEFAULT_SENSEVOICE_URL,
        "speed_weight": 1.35,  # ~155.5 MiB compressed vs ~228.5 MiB uncompressed direct files
    },
    "modelscope": {
        "id": "modelscope",
        "label": "ModelScope 国内源",
        "mode": "direct",
        "probe_url": (
            "https://modelscope.cn/models/pengzhendong/"
            "sherpa-onnx-sense-voice-zh-en-ja-ko-yue/resolve/master/model.int8.onnx"
        ),
        "speed_weight": 1.0,
        "files": {
            "tokens.txt": {
                "url": (
                    "https://modelscope.cn/models/pengzhendong/"
                    "sherpa-onnx-sense-voice-zh-en-ja-ko-yue/resolve/master/tokens.txt"
                ),
                "sha256": SENSEVOICE_TOKENS_SHA256,
                "size_bytes": SENSEVOICE_TOKENS_SIZE,
            },
            "model.int8.onnx": {
                "url": (
                    "https://modelscope.cn/models/pengzhendong/"
                    "sherpa-onnx-sense-voice-zh-en-ja-ko-yue/resolve/master/model.int8.onnx"
                ),
                "sha256": SENSEVOICE_MODEL_SHA256,
                "size_bytes": SENSEVOICE_MODEL_SIZE,
            },
        },
    },
    "hfmirror": {
        "id": "hfmirror",
        "label": "HF-Mirror",
        "mode": "direct",
        "probe_url": (
            "https://hf-mirror.com/csukuangfj/"
            "sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17/resolve/main/model.int8.onnx"
        ),
        "speed_weight": 1.0,
        "files": {
            "tokens.txt": {
                "url": (
                    "https://hf-mirror.com/csukuangfj/"
                    "sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17/resolve/main/tokens.txt"
                ),
                "sha256": SENSEVOICE_TOKENS_SHA256,
                "size_bytes": SENSEVOICE_TOKENS_SIZE,
            },
            "model.int8.onnx": {
                "url": (
                    "https://hf-mirror.com/csukuangfj/"
                    "sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17/resolve/main/model.int8.onnx"
                ),
                "sha256": SENSEVOICE_MODEL_SHA256,
                "size_bytes": SENSEVOICE_MODEL_SIZE,
            },
        },
    },
}

REQUIRED_SENSEVOICE_FILES = ("model.int8.onnx", "tokens.txt")

# Verified Windows x64 sherpa-onnx v2.0.4 runtime wheel & extracted DLL SHA-256 digests.
SHERPA_WHEEL_SHA256 = "c4ae7a06bedc35b52f1278c2dbddd5d33758ae0573a11357bcf87577c8502574"
SHERPA_WHEEL_SIZE = 18346926
SHERPA_DLL_SHA256 = "ed3560d8abd22766f97c873c00e51701fa92be2a2b9a20646e21a8cde681fb6a"
ONNXRUNTIME_DLL_SHA256 = "7f66f939a881baf4f46a2216496798edf4a1429878b646d12674aa62f27d8a25"

SHERPA_RUNTIME_SOURCES: dict[str, dict[str, object]] = {
    "aliyun": {
        "id": "aliyun",
        "label": "Aliyun PyPI 国内源",
        "url": (
            "https://mirrors.aliyun.com/pypi/packages/17/1c/"
            "c257f40d17c228c627961f7d65fbb2aa4397c7393cb6779b99eeb32f9947/"
            "sherpa_onnx_core-2.0.4-py3-none-win_amd64.whl"
        ),
        "probe_url": (
            "https://mirrors.aliyun.com/pypi/packages/17/1c/"
            "c257f40d17c228c627961f7d65fbb2aa4397c7393cb6779b99eeb32f9947/"
            "sherpa_onnx_core-2.0.4-py3-none-win_amd64.whl"
        ),
        "sha256": SHERPA_WHEEL_SHA256,
        "size_bytes": SHERPA_WHEEL_SIZE,
        "speed_weight": 1.0,
        "dll_sha256": {
            "sherpa-onnx-c-api.dll": SHERPA_DLL_SHA256,
            "onnxruntime.dll": ONNXRUNTIME_DLL_SHA256,
        },
    },
    "pypi": {
        "id": "pypi",
        "label": "PyPI",
        "url": (
            "https://files.pythonhosted.org/packages/17/1c/"
            "c257f40d17c228c627961f7d65fbb2aa4397c7393cb6779b99eeb32f9947/"
            "sherpa_onnx_core-2.0.4-py3-none-win_amd64.whl"
        ),
        "probe_url": (
            "https://files.pythonhosted.org/packages/17/1c/"
            "c257f40d17c228c627961f7d65fbb2aa4397c7393cb6779b99eeb32f9947/"
            "sherpa_onnx_core-2.0.4-py3-none-win_amd64.whl"
        ),
        "sha256": SHERPA_WHEEL_SHA256,
        "size_bytes": SHERPA_WHEEL_SIZE,
        "speed_weight": 1.0,
        "dll_sha256": {
            "sherpa-onnx-c-api.dll": SHERPA_DLL_SHA256,
            "onnxruntime.dll": ONNXRUNTIME_DLL_SHA256,
        },
    },
}

# Verified silero_vad.onnx mirrors (all C-API verified with sherpa-onnx v2.0.4).
SILERO_VAD_V512_SHA256 = "2623a2953f6ff3d2c1e61740c6cdb7168133479b267dfef114a4a3cc5bdd788f"
SILERO_VAD_K2FSA_SHA256 = "9e2449e1087496d8d4caba907f23e0bd3f78d91fa552479bb9c23ac09cbb1fd6"

SILERO_VAD_SOURCES: dict[str, dict[str, object]] = {
    "modelscope": {
        "id": "modelscope",
        "label": "ModelScope 国内源",
        "url": "https://modelscope.cn/models/pengzhendong/silero-vad/resolve/master/silero_vad.onnx",
        "probe_url": "https://modelscope.cn/models/pengzhendong/silero-vad/resolve/master/silero_vad.onnx",
        "sha256": SILERO_VAD_V512_SHA256,
        "speed_weight": 1.0,
    },
    "jsdelivr": {
        "id": "jsdelivr",
        "label": "jsDelivr CDN",
        "url": "https://cdn.jsdelivr.net/gh/snakers4/silero-vad@v5.1.2/src/silero_vad/data/silero_vad.onnx",
        "probe_url": "https://cdn.jsdelivr.net/gh/snakers4/silero-vad@v5.1.2/src/silero_vad/data/silero_vad.onnx",
        "sha256": SILERO_VAD_V512_SHA256,
        "speed_weight": 1.0,
    },
    "github": {
        "id": "github",
        "label": "GitHub",
        "url": "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/silero_vad.onnx",
        "probe_url": "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/silero_vad.onnx",
        "sha256": SILERO_VAD_K2FSA_SHA256,
        "speed_weight": 1.0,
    },
}

REQUIRED_RUNTIME_DLLS = ("sherpa-onnx-c-api.dll", "onnxruntime.dll")

USER_AGENT = "Mozilla/5.0 KVMem-Skydive/0.1"
CHUNK_SIZE = 256 * 1024
PROBE_RANGE_BYTES = 262144  # 256 KiB probe
DEFAULT_PROBE_TIMEOUT = 4.0
DEFAULT_MIN_SPEED_KIB = 256.0
DEFAULT_WARMUP_SEC = 8.0
DEFAULT_SPEED_WINDOW_SEC = 8.0
STATUS_INTERVAL_SEC = 0.25


class SlowDownloadError(RuntimeError):
    """Raised when rolling download throughput drops below the failover threshold."""


def _now_ms() -> int:
    return int(time.time() * 1000)


def resolve_dirs(target_dir: str | Path | None) -> tuple[Path, Path]:
    """Return (audio_dir, sensevoice_dir) for a given --target-dir or default package root."""
    if target_dir is None or not str(target_dir).strip():
        root = Path(__file__).resolve().parents[1]
        audio_dir = (root / "tools" / "kvdive" / "audio").resolve()
        return audio_dir, audio_dir / "sense-voice"
    resolved = Path(target_dir).expanduser().resolve()
    if resolved.name.lower() == "sense-voice":
        return resolved.parent, resolved
    return resolved, resolved / "sense-voice"


def _file_info(path: Path) -> dict[str, object]:
    try:
        st = path.stat()
        exists = path.is_file() and st.st_size > 0
        return {"path": str(path), "exists": exists, "bytes": int(st.st_size) if path.is_file() else 0}
    except OSError:
        return {"path": str(path), "exists": False, "bytes": 0}


def _detect_qwen3_asr(audio_dir: Path) -> bool:
    gg_dir = audio_dir / "gg"
    if not gg_dir.is_dir():
        return False
    exe_name = "llama-server.exe" if os.name == "nt" else "llama-server"
    if not (gg_dir / exe_name).is_file():
        return False
    try:
        names = [p.name.lower() for p in gg_dir.iterdir() if p.is_file() and p.suffix.lower() == ".gguf"]
    except OSError:
        return False
    has_mmproj = any("mmproj" in n for n in names)
    has_model = any("mmproj" not in n and ("asr" in n or "qwen3" in n) for n in names)
    return has_mmproj and has_model


def check_voice_assets(audio_dir: Path, sensevoice_dir: Path) -> dict[str, object]:
    """Inspect bundled voice runtime DLLs, Silero VAD, and local ASR models."""
    sherpa_name = "sherpa-onnx-c-api.dll" if os.name == "nt" else "libsherpa-onnx-c-api.so"
    ort_name = "onnxruntime.dll" if os.name == "nt" else "libonnxruntime.so"

    sherpa = _file_info(audio_dir / sherpa_name)
    ort = _file_info(audio_dir / ort_name)
    vad = _file_info(audio_dir / "silero_vad.onnx")
    sv_model = _file_info(sensevoice_dir / "model.int8.onnx")
    sv_tokens = _file_info(sensevoice_dir / "tokens.txt")

    runtime_ready = bool(sherpa["exists"] and ort["exists"] and vad["exists"])
    sensevoice_ready = bool(sv_model["exists"] and sv_tokens["exists"])
    qwen3_ready = _detect_qwen3_asr(audio_dir)

    missing = []
    if not sherpa["exists"]:
        missing.append(sherpa_name)
    if not ort["exists"]:
        missing.append(ort_name)
    if not vad["exists"]:
        missing.append("silero_vad.onnx")
    if not sv_model["exists"]:
        missing.append("sense-voice/model.int8.onnx")
    if not sv_tokens["exists"]:
        missing.append("sense-voice/tokens.txt")

    return {
        "schema_version": 1,
        "audio_dir": str(audio_dir),
        "sensevoice_dir": str(sensevoice_dir),
        "sherpa_dll": bool(sherpa["exists"]),
        "onnxruntime_dll": bool(ort["exists"]),
        "silero_vad": bool(vad["exists"]),
        "runtime_ready": runtime_ready,
        "sensevoice_ready": sensevoice_ready,
        "qwen3_ready": qwen3_ready,
        "asr_ready": bool(sensevoice_ready or qwen3_ready),
        "all_ready": bool(runtime_ready and (sensevoice_ready or qwen3_ready)),
        "missing": missing,
        "files": {
            "sherpa": sherpa,
            "onnxruntime": ort,
            "silero_vad": vad,
            "sensevoice_model": sv_model,
            "sensevoice_tokens": sv_tokens,
        },
        "default_url": DEFAULT_SENSEVOICE_URL,
        "available_sources": list(SENSEVOICE_SOURCES.keys()),
    }


def write_status_atomic(status_file: Path | None, payload: dict[str, object]) -> None:
    if status_file is None:
        return
    status_file.parent.mkdir(parents=True, exist_ok=True)
    tmp = status_file.parent / f".{status_file.name}.{os.getpid()}.tmp"
    encoded = (json.dumps(payload, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    try:
        with tmp.open("wb") as stream:
            stream.write(encoded)
            stream.flush()
            try:
                os.fsync(stream.fileno())
            except OSError:
                pass
        attempts = 6 if os.name == "nt" else 1
        for attempt in range(attempts):
            try:
                os.replace(tmp, status_file)
                return
            except PermissionError:
                if attempt + 1 >= attempts:
                    raise
                time.sleep(0.03 * (attempt + 1))
    finally:
        try:
            if tmp.exists():
                tmp.unlink()
        except OSError:
            pass


def _validate_url(url: str) -> str:
    parsed = urllib.parse.urlsplit(url.strip())
    if parsed.scheme.lower() not in ("https", "http", "file"):
        raise ValueError(f"Unsupported URL scheme: {parsed.scheme or '<empty>'}")
    if parsed.scheme.lower() in ("https", "http") and not parsed.netloc:
        raise ValueError("Download URL must include a host")
    return url.strip()


def build_ssl_context() -> ssl.SSLContext:
    """Build an HTTPS SSLContext reliable under bundled portable Python (-I).

    Loads bundled certifi CA roots when available (falling back to default context)
    and on Windows also merges OS ROOT and CA certificate stores (encoding == x509_asn)
    so both public CDNs (GitHub Releases, ModelScope, HF-Mirror) and OS/proxy-trusted
    CAs verify cleanly.
    """
    cafile = None
    try:
        import certifi  # type: ignore[import-not-found]

        candidate = certifi.where()
        if candidate and Path(candidate).is_file():
            cafile = candidate
    except Exception:
        cafile = None

    ctx = ssl.create_default_context(cafile=cafile) if cafile else ssl.create_default_context()

    # Some Linux Python builds point OpenSSL at a private prefix, or only
    # load the hashed certificate directory lazily. Respect explicit CA paths.
    if (sys.platform.startswith("linux") and not cafile
            and "SSL_CERT_FILE" not in os.environ and "SSL_CERT_DIR" not in os.environ
            and not ctx.cert_store_stats().get("x509_ca")):
        bundle = Path("/etc/ssl/certs/ca-certificates.crt")
        if bundle.is_file():
            ctx.load_verify_locations(cafile=str(bundle))

    if os.name == "nt" and hasattr(ssl, "enum_certificates"):
        server_auth_oid = "1.3.6.1.5.5.7.3.1"
        for store in ("ROOT", "CA"):
            try:
                entries = ssl.enum_certificates(store)
            except OSError:
                continue
            valid_certs: list[bytes] = []
            for cert_bytes, encoding, trust in entries:
                if encoding != "x509_asn" or not cert_bytes:
                    continue
                if store == "ROOT" and trust is not True:
                    if not (isinstance(trust, (set, frozenset, list, tuple)) and server_auth_oid in trust):
                        continue
                valid_certs.append(cert_bytes)
            if not valid_certs:
                continue
            try:
                ctx.load_verify_locations(cadata=b"".join(valid_certs))
            except ssl.SSLError:
                for cert_bytes in valid_certs:
                    try:
                        ctx.load_verify_locations(cadata=cert_bytes)
                    except ssl.SSLError:
                        continue
    return ctx


def _urlopen_with_ssl(
    req: urllib.request.Request,
    *,
    timeout: float,
    ssl_ctx: ssl.SSLContext | None,
):
    scheme = urllib.parse.urlsplit(req.full_url).scheme.lower()
    if scheme == "https":
        return urllib.request.urlopen(req, timeout=timeout, context=ssl_ctx or build_ssl_context())
    return urllib.request.urlopen(req, timeout=timeout)


def _probe_single_source(
    source_spec: dict[str, object],
    *,
    probe_timeout: float,
    ssl_ctx: ssl.SSLContext | None,
) -> tuple[bool, float, float]:
    """Probe a source via Range GET (256 KiB, <= probe_timeout). Returns (ok, weighted_bps, raw_bps)."""
    probe_url = str(source_spec.get("probe_url") or source_spec.get("url") or "").strip()
    if not probe_url:
        return False, 0.0, 0.0
    headers = {
        "User-Agent": USER_AGENT,
        "Range": f"bytes=0-{PROBE_RANGE_BYTES - 1}",
    }
    t0 = time.monotonic()
    deadline = t0 + max(0.5, float(probe_timeout))
    read_bytes = 0
    try:
        req = urllib.request.Request(probe_url, headers=headers)
        with _urlopen_with_ssl(req, timeout=probe_timeout, ssl_ctx=ssl_ctx) as resp:
            status = getattr(resp, "status", 200)
            if status not in (200, 206):
                return False, 0.0, 0.0
            while read_bytes < PROBE_RANGE_BYTES and time.monotonic() < deadline:
                chunk = resp.read(min(65536, PROBE_RANGE_BYTES - read_bytes))
                if not chunk:
                    break
                read_bytes += len(chunk)
        elapsed = max(time.monotonic() - t0, 0.001)
        if read_bytes <= 0:
            return False, 0.0, 0.0
        raw_bps = read_bytes / elapsed
        weight = float(source_spec.get("speed_weight") or 1.0)
        return True, raw_bps * weight, raw_bps
    except Exception:
        return False, 0.0, 0.0


def probe_and_rank_sources(
    sources: dict[str, dict[str, object]],
    *,
    probe_timeout: float = DEFAULT_PROBE_TIMEOUT,
    ssl_ctx: ssl.SSLContext | None = None,
) -> list[dict[str, object]]:
    """Concurrently probe sources and rank reachable mirrors by weighted throughput."""
    ordered_specs = [dict(spec) for spec in sources.values()]
    if len(ordered_specs) <= 1:
        return ordered_specs

    results: dict[str, tuple[bool, float, float]] = {}
    with ThreadPoolExecutor(max_workers=len(ordered_specs)) as pool:
        future_map = {
            pool.submit(_probe_single_source, spec, probe_timeout=probe_timeout, ssl_ctx=ssl_ctx): str(spec["id"])
            for spec in ordered_specs
        }
        for fut in as_completed(future_map):
            sid = future_map[fut]
            try:
                results[sid] = fut.result()
            except Exception:
                results[sid] = (False, 0.0, 0.0)

    reachable: list[tuple[float, int, dict[str, object]]] = []
    failed: list[dict[str, object]] = []
    for idx, spec in enumerate(ordered_specs):
        sid = str(spec["id"])
        ok, weighted_bps, _raw_bps = results.get(sid, (False, 0.0, 0.0))
        if ok:
            reachable.append((weighted_bps, idx, spec))
        else:
            failed.append(spec)
    reachable.sort(key=lambda item: (-item[0], item[1]))
    return [item[2] for item in reachable] + failed


def _safe_extract_sensevoice(archive_path: Path, sensevoice_dir: Path) -> dict[str, int]:
    """Extract only model.int8.onnx and tokens.txt atomically without using extractall()."""
    sensevoice_dir.mkdir(parents=True, exist_ok=True)
    extracted_tmps: dict[str, Path] = {}
    extracted_sizes: dict[str, int] = {}
    pid = os.getpid()

    try:
        with tarfile.open(archive_path, mode="r:*") as tf:
            for member in tf.getmembers():
                if not member.isfile():
                    continue
                posix = PurePosixPath(member.name.replace("\\", "/"))
                if ".." in posix.parts:
                    continue
                leaf = posix.name
                if leaf not in REQUIRED_SENSEVOICE_FILES or leaf in extracted_tmps:
                    continue
                src = tf.extractfile(member)
                if src is None:
                    continue
                tmp_target = sensevoice_dir / f".{leaf}.{pid}.tmp"
                written = 0
                with src, tmp_target.open("wb") as dst:
                    while True:
                        buf = src.read(CHUNK_SIZE)
                        if not buf:
                            break
                        dst.write(buf)
                        written += len(buf)
                    dst.flush()
                    try:
                        os.fsync(dst.fileno())
                    except OSError:
                        pass
                if written <= 0:
                    tmp_target.unlink(missing_ok=True)
                    raise ValueError(f"Extracted empty file from archive: {leaf}")
                extracted_tmps[leaf] = tmp_target
                extracted_sizes[leaf] = written

        missing = [name for name in REQUIRED_SENSEVOICE_FILES if name not in extracted_tmps]
        if missing:
            raise ValueError(f"Archive is missing required SenseVoice files: {', '.join(missing)}")

        # Promote both temp files atomically only after both extracted cleanly.
        for leaf in REQUIRED_SENSEVOICE_FILES:
            os.replace(extracted_tmps[leaf], sensevoice_dir / leaf)
            extracted_tmps.pop(leaf, None)
        return extracted_sizes
    finally:
        for leftover in extracted_tmps.values():
            try:
                leftover.unlink(missing_ok=True)
            except OSError:
                pass


def _safe_extract_sherpa_wheel(
    wheel_path: Path,
    audio_dir: Path,
    *,
    expected_dll_sha256: dict[str, str] | None = None,
) -> dict[str, dict[str, object]]:
    """Extract only sherpa-onnx-c-api.dll and onnxruntime.dll from wheel with traversal & SHA-256 checks."""
    audio_dir.mkdir(parents=True, exist_ok=True)
    extracted_tmps: dict[str, Path] = {}
    extracted_info: dict[str, dict[str, object]] = {}
    pid = os.getpid()
    expected_map = expected_dll_sha256 or {
        "sherpa-onnx-c-api.dll": SHERPA_DLL_SHA256,
        "onnxruntime.dll": ONNXRUNTIME_DLL_SHA256,
    }

    try:
        with zipfile.ZipFile(wheel_path, mode="r") as zf:
            for member in zf.infolist():
                if member.is_dir():
                    continue
                posix = PurePosixPath(member.filename.replace("\\", "/"))
                if ".." in posix.parts or member.filename.startswith("/") or ":" in member.filename:
                    continue
                leaf = posix.name
                if leaf not in REQUIRED_RUNTIME_DLLS or leaf in extracted_tmps:
                    continue
                # Guard against symlinks inside zip archives (Unix symlink bit 0o120000 in external_attr >> 16).
                if ((member.external_attr >> 16) & 0o170000) == 0o120000:
                    continue
                tmp_target = audio_dir / f".{leaf}.{pid}.tmp"
                hasher = hashlib.sha256()
                written = 0
                with zf.open(member, "r") as src, tmp_target.open("wb") as dst:
                    while True:
                        buf = src.read(CHUNK_SIZE)
                        if not buf:
                            break
                        dst.write(buf)
                        hasher.update(buf)
                        written += len(buf)
                    dst.flush()
                    try:
                        os.fsync(dst.fileno())
                    except OSError:
                        pass
                if written <= 0:
                    tmp_target.unlink(missing_ok=True)
                    raise ValueError(f"Extracted empty DLL from wheel: {leaf}")
                actual_sha = hasher.hexdigest().lower()
                want_sha = str(expected_map.get(leaf) or "").strip().lower()
                if want_sha and actual_sha != want_sha:
                    tmp_target.unlink(missing_ok=True)
                    raise ValueError(f"DLL SHA-256 mismatch for {leaf}: expected {want_sha}, got {actual_sha}")
                extracted_tmps[leaf] = tmp_target
                extracted_info[leaf] = {"bytes": written, "sha256": actual_sha}

        missing = [name for name in REQUIRED_RUNTIME_DLLS if name not in extracted_tmps]
        if missing:
            raise ValueError(f"Wheel is missing required runtime DLLs: {', '.join(missing)}")

        for leaf in REQUIRED_RUNTIME_DLLS:
            os.replace(extracted_tmps[leaf], audio_dir / leaf)
            extracted_tmps.pop(leaf, None)
        return extracted_info
    finally:
        for leftover in extracted_tmps.values():
            try:
                leftover.unlink(missing_ok=True)
            except OSError:
                pass


def install_voice_runtime(
    audio_dir: Path,
    sensevoice_dir: Path,
    *,
    emit,
    ssl_ctx: ssl.SSLContext | None,
    force: bool = False,
    min_speed_bps: float = DEFAULT_MIN_SPEED_KIB * 1024.0,
    warmup_sec: float = DEFAULT_WARMUP_SEC,
    window_sec: float = DEFAULT_SPEED_WINDOW_SEC,
    probe_timeout: float = DEFAULT_PROBE_TIMEOUT,
    timeout: float = 60.0,
    wheel_sources: dict[str, dict[str, object]] | None = None,
    vad_sources: dict[str, dict[str, object]] | None = None,
) -> dict[str, object]:
    """Repair missing (or forced) sherpa-onnx-c-api.dll, onnxruntime.dll, and silero_vad.onnx."""
    status = check_voice_assets(audio_dir, sensevoice_dir)
    need_dlls = force or not (status["sherpa_dll"] and status["onnxruntime_dll"])
    need_vad = force or not status["silero_vad"]
    if not need_dlls and not need_vad:
        return {"repaired": False, "dlls_repaired": False, "vad_repaired": False}

    audio_dir.mkdir(parents=True, exist_ok=True)
    repaired_details: dict[str, object] = {
        "repaired": False,
        "dlls_repaired": False,
        "vad_repaired": False,
    }

    if need_dlls:
        wheel_catalog = wheel_sources if wheel_sources is not None else SHERPA_RUNTIME_SOURCES
        emit(
            "downloading",
            0.0,
            0,
            SHERPA_WHEEL_SIZE,
            "Probing fastest mirror for sherpa-onnx runtime...",
            source="auto",
            source_label="Auto",
        )
        wheel_plan = probe_and_rank_sources(wheel_catalog, probe_timeout=probe_timeout, ssl_ctx=ssl_ctx)
        wheel_errors: list[str] = []
        wheel_ok = False
        for idx, spec in enumerate(wheel_plan):
            has_fallback = idx + 1 < len(wheel_plan)
            sid = str(spec.get("id") or f"wheel-{idx}")
            slabel = str(spec.get("label") or sid)
            wurl = _validate_url(str(spec["url"]))
            want_sha = str(spec.get("sha256") or "").strip().lower()
            hint_total = int(spec.get("size_bytes") or 0)
            tmp_whl = audio_dir / f".sherpa-wheel-{os.getpid()}.whl.tmp"
            eff_timeout = min(timeout, max(12.0, warmup_sec + 4.0)) if has_fallback else timeout
            watchdog = _SpeedWatchdog(
                min_speed_bps=min_speed_bps,
                warmup_sec=warmup_sec,
                window_sec=window_sec,
                enabled=has_fallback,
            )
            known_total = hint_total

            def on_wheel_progress(done_bytes: int, header_len: int, speed_bps: float, *, force: bool = False) -> None:
                nonlocal known_total
                if header_len > 0:
                    known_total = header_len
                pct = (done_bytes / known_total * 85.0) if known_total > 0 else 0.0
                emit(
                    "downloading",
                    pct,
                    done_bytes,
                    known_total,
                    f"Downloading sherpa-onnx runtime ({slabel})",
                    source=sid,
                    source_label=slabel,
                    speed_bps=speed_bps,
                    url=wurl,
                )

            try:
                emit(
                    "downloading",
                    0.0,
                    0,
                    known_total,
                    f"Connecting to {slabel} (sherpa-onnx runtime)",
                    source=sid,
                    source_label=slabel,
                    speed_bps=0.0,
                    url=wurl,
                )
                downloaded, actual_sha, header_len = _stream_url_to_file(
                    wurl,
                    tmp_whl,
                    timeout=eff_timeout,
                    ssl_ctx=ssl_ctx,
                    watchdog=watchdog,
                    base_bytes=0,
                    on_progress=on_wheel_progress,
                )
                if header_len > 0:
                    known_total = header_len
                if want_sha and actual_sha != want_sha:
                    raise ValueError(f"Wheel SHA-256 mismatch ({slabel}): expected {want_sha}, got {actual_sha}")
                emit(
                    "extracting",
                    90.0,
                    downloaded,
                    known_total or downloaded,
                    "Extracting sherpa-onnx-c-api.dll and onnxruntime.dll",
                    source=sid,
                    source_label=slabel,
                    speed_bps=0.0,
                    url=wurl,
                )
                dll_sha_map = spec.get("dll_sha256") if isinstance(spec.get("dll_sha256"), dict) else None
                dll_info = _safe_extract_sherpa_wheel(tmp_whl, audio_dir, expected_dll_sha256=dll_sha_map)
                repaired_details["dlls_repaired"] = True
                repaired_details["repaired"] = True
                repaired_details["runtime_source"] = sid
                repaired_details["runtime_dlls"] = dll_info
                wheel_ok = True
                break
            except Exception as exc:
                wheel_errors.append(f"{slabel}: {type(exc).__name__}: {exc}")
                if has_fallback:
                    nxt = wheel_plan[idx + 1]
                    nxt_label = str(nxt.get("label") or nxt.get("id") or "next mirror")
                    emit(
                        "downloading",
                        0.0,
                        0,
                        0,
                        f"{slabel} unavailable/slow ({type(exc).__name__}); switching to {nxt_label}...",
                        source=str(nxt.get("id") or ""),
                        source_label=nxt_label,
                        speed_bps=0.0,
                    )
            finally:
                try:
                    if tmp_whl.exists():
                        tmp_whl.unlink()
                except OSError:
                    pass
        if not wheel_ok:
            raise RuntimeError("All sherpa-onnx runtime mirrors failed: " + " | ".join(wheel_errors))

    if need_vad:
        vad_catalog = vad_sources if vad_sources is not None else SILERO_VAD_SOURCES
        vad_plan = probe_and_rank_sources(vad_catalog, probe_timeout=probe_timeout, ssl_ctx=ssl_ctx)
        vad_errors: list[str] = []
        vad_ok = False
        for idx, spec in enumerate(vad_plan):
            has_fallback = idx + 1 < len(vad_plan)
            sid = str(spec.get("id") or f"vad-{idx}")
            slabel = str(spec.get("label") or sid)
            vurl = _validate_url(str(spec["url"]))
            want_sha = str(spec.get("sha256") or "").strip().lower()
            tmp_vad = audio_dir / f".silero_vad.{os.getpid()}.onnx.tmp"
            eff_timeout = min(timeout, max(10.0, warmup_sec + 4.0)) if has_fallback else timeout
            watchdog = _SpeedWatchdog(
                min_speed_bps=min_speed_bps,
                warmup_sec=warmup_sec,
                window_sec=window_sec,
                enabled=has_fallback,
            )

            def on_vad_progress(done_bytes: int, header_len: int, speed_bps: float, *, force: bool = False) -> None:
                pct = (done_bytes / header_len * 98.0) if header_len > 0 else 95.0
                emit(
                    "downloading",
                    pct,
                    done_bytes,
                    header_len,
                    f"Downloading silero_vad.onnx ({slabel})",
                    source=sid,
                    source_label=slabel,
                    speed_bps=speed_bps,
                    url=vurl,
                )

            try:
                written, actual_sha, _ = _stream_url_to_file(
                    vurl,
                    tmp_vad,
                    timeout=eff_timeout,
                    ssl_ctx=ssl_ctx,
                    watchdog=watchdog,
                    base_bytes=0,
                    on_progress=on_vad_progress,
                )
                if want_sha and actual_sha != want_sha:
                    raise ValueError(f"silero_vad.onnx SHA-256 mismatch ({slabel}): expected {want_sha}, got {actual_sha}")
                os.replace(tmp_vad, audio_dir / "silero_vad.onnx")
                repaired_details["vad_repaired"] = True
                repaired_details["repaired"] = True
                repaired_details["vad_source"] = sid
                repaired_details["vad_bytes"] = written
                repaired_details["vad_sha256"] = actual_sha
                vad_ok = True
                break
            except Exception as exc:
                vad_errors.append(f"{slabel}: {type(exc).__name__}: {exc}")
                if has_fallback:
                    nxt = vad_plan[idx + 1]
                    nxt_label = str(nxt.get("label") or nxt.get("id") or "next mirror")
                    emit(
                        "downloading",
                        0.0,
                        0,
                        0,
                        f"{slabel} unavailable/slow ({type(exc).__name__}); switching to {nxt_label}...",
                        source=str(nxt.get("id") or ""),
                        source_label=nxt_label,
                        speed_bps=0.0,
                    )
            finally:
                try:
                    if tmp_vad.exists():
                        tmp_vad.unlink()
                except OSError:
                    pass
        if not vad_ok:
            raise RuntimeError("All silero_vad.onnx mirrors failed: " + " | ".join(vad_errors))

    return repaired_details


class _SpeedWatchdog:
    """Rolling throughput estimator + optional slow-speed failover guard."""

    def __init__(
        self,
        *,
        min_speed_bps: float,
        warmup_sec: float,
        window_sec: float,
        enabled: bool,
    ) -> None:
        self.min_speed_bps = max(0.0, float(min_speed_bps))
        self.warmup_sec = max(0.0, float(warmup_sec))
        self.window_sec = max(0.1, float(window_sec))
        self.enabled = bool(enabled and self.min_speed_bps > 0)
        now = time.monotonic()
        self.started = now
        self.samples: deque[tuple[float, int]] = deque([(now, 0)])

    def update(self, cumulative_bytes: int, *, now: float | None = None) -> float:
        t = time.monotonic() if now is None else now
        self.samples.append((t, int(cumulative_bytes)))
        cutoff = t - self.window_sec
        while len(self.samples) > 2 and self.samples[1][0] <= cutoff:
            self.samples.popleft()
        old_t, old_b = self.samples[0]
        dt = t - old_t
        speed_bps = max(0.0, (cumulative_bytes - old_b) / dt) if dt > 0.05 else 0.0
        elapsed = t - self.started
        if self.enabled and elapsed >= self.warmup_sec and dt >= min(self.window_sec * 0.5, self.warmup_sec):
            if speed_bps < self.min_speed_bps:
                raise SlowDownloadError(
                    f"Download speed too slow ({speed_bps / 1024:.1f} KiB/s < "
                    f"{self.min_speed_bps / 1024:.1f} KiB/s)"
                )
        return speed_bps


def _stream_url_to_file(
    url: str,
    dest_tmp: Path,
    *,
    timeout: float,
    ssl_ctx: ssl.SSLContext | None,
    watchdog: _SpeedWatchdog,
    base_bytes: int,
    on_progress,
) -> tuple[int, str, int]:
    """Stream URL to dest_tmp. Returns (written_bytes, sha256_hex, header_content_length)."""
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    hasher = hashlib.sha256()
    written = 0
    content_length = 0
    last_emit = 0.0

    with _urlopen_with_ssl(req, timeout=timeout, ssl_ctx=ssl_ctx) as resp:
        cl_hdr = resp.headers.get("Content-Length")
        if cl_hdr and cl_hdr.strip().isdigit():
            content_length = int(cl_hdr.strip())
        on_progress(base_bytes, content_length, 0.0, force=True)
        last_emit = time.monotonic()

        with dest_tmp.open("wb") as out_stream:
            while True:
                chunk = resp.read(CHUNK_SIZE)
                if not chunk:
                    break
                out_stream.write(chunk)
                hasher.update(chunk)
                written += len(chunk)
                now = time.monotonic()
                speed_bps = watchdog.update(base_bytes + written, now=now)
                if now - last_emit >= STATUS_INTERVAL_SEC:
                    on_progress(base_bytes + written, content_length, speed_bps, force=False)
                    last_emit = now
            out_stream.flush()
            try:
                os.fsync(out_stream.fileno())
            except OSError:
                pass
    final_speed = watchdog.update(base_bytes + written)
    on_progress(base_bytes + written, content_length, final_speed, force=True)
    if written <= 0:
        raise ValueError(f"Downloaded empty file from {url}")
    return written, hasher.hexdigest().lower(), content_length


def _download_archive_source(
    source_spec: dict[str, object],
    audio_dir: Path,
    sensevoice_dir: Path,
    *,
    emit,
    ssl_ctx: ssl.SSLContext | None,
    timeout: float,
    has_fallback: bool,
    min_speed_bps: float,
    warmup_sec: float,
    window_sec: float,
    expected_sha256: str = "",
) -> dict[str, object]:
    url = _validate_url(str(source_spec["url"]))
    source_id = str(source_spec.get("id") or "custom")
    source_label = str(source_spec.get("label") or source_id)
    hint_total = int(source_spec.get("size_bytes") or 0)
    check_sha = expected_sha256.strip().lower() or str(source_spec.get("sha256") or "").strip().lower()

    sensevoice_dir.mkdir(parents=True, exist_ok=True)
    tmp_archive = sensevoice_dir / f".sensevoice-download-{os.getpid()}.tar.tmp"
    eff_timeout = min(timeout, max(12.0, warmup_sec + 4.0)) if has_fallback else timeout
    watchdog = _SpeedWatchdog(
        min_speed_bps=min_speed_bps,
        warmup_sec=warmup_sec,
        window_sec=window_sec,
        enabled=has_fallback,
    )
    known_total = hint_total

    def on_progress(done_bytes: int, header_len: int, speed_bps: float, *, force: bool = False) -> None:
        nonlocal known_total
        if header_len > 0:
            known_total = header_len
        pct = (done_bytes / known_total * 90.0) if known_total > 0 else 0.0
        emit(
            "downloading",
            pct,
            done_bytes,
            known_total,
            f"Downloading SenseVoice-Small INT8 ({source_label})",
            source=source_id,
            source_label=source_label,
            speed_bps=speed_bps,
            url=url,
        )

    try:
        emit(
            "downloading",
            0.0,
            0,
            known_total,
            f"Connecting to {source_label}",
            source=source_id,
            source_label=source_label,
            speed_bps=0.0,
            url=url,
        )
        downloaded, actual_sha, header_len = _stream_url_to_file(
            url,
            tmp_archive,
            timeout=eff_timeout,
            ssl_ctx=ssl_ctx,
            watchdog=watchdog,
            base_bytes=0,
            on_progress=on_progress,
        )
        if header_len > 0:
            known_total = header_len
        if check_sha and actual_sha != check_sha:
            raise ValueError(f"Archive SHA-256 mismatch ({source_label}): expected {check_sha}, got {actual_sha}")

        emit(
            "extracting",
            92.0,
            downloaded,
            known_total or downloaded,
            "Extracting model.int8.onnx and tokens.txt",
            source=source_id,
            source_label=source_label,
            speed_bps=0.0,
            url=url,
        )
        sizes = _safe_extract_sensevoice(tmp_archive, sensevoice_dir)
        final_check = check_voice_assets(audio_dir, sensevoice_dir)
        if not final_check["sensevoice_ready"]:
            raise RuntimeError("Extraction completed but SenseVoice files failed verification")

        emit(
            "done",
            100.0,
            downloaded,
            known_total or downloaded,
            f"SenseVoice-Small INT8 installed ({source_label})",
            source=source_id,
            source_label=source_label,
            speed_bps=0.0,
            url=url,
        )
        return {
            **final_check,
            "downloaded": True,
            "already_installed": False,
            "source": source_id,
            "source_label": source_label,
            "archive_bytes": downloaded,
            "archive_sha256": actual_sha,
            "extracted_bytes": sizes,
        }
    finally:
        try:
            if tmp_archive.exists():
                tmp_archive.unlink()
        except OSError:
            pass


def _download_direct_source(
    source_spec: dict[str, object],
    audio_dir: Path,
    sensevoice_dir: Path,
    *,
    emit,
    ssl_ctx: ssl.SSLContext | None,
    timeout: float,
    has_fallback: bool,
    min_speed_bps: float,
    warmup_sec: float,
    window_sec: float,
) -> dict[str, object]:
    source_id = str(source_spec.get("id") or "direct")
    source_label = str(source_spec.get("label") or source_id)
    files_spec = source_spec.get("files")
    if not isinstance(files_spec, dict):
        raise ValueError(f"Direct source {source_id} is missing files mapping")
    for required in REQUIRED_SENSEVOICE_FILES:
        if required not in files_spec:
            raise ValueError(f"Direct source {source_id} is missing {required}")

    # Download tiny tokens.txt first to fail fast on broken mirrors before fetching 228 MB model.
    ordered_names = ("tokens.txt", "model.int8.onnx")
    file_totals = {name: int((files_spec[name] or {}).get("size_bytes") or 0) for name in ordered_names}
    combined_total = sum(file_totals.values())
    sensevoice_dir.mkdir(parents=True, exist_ok=True)
    pid = os.getpid()
    tmp_paths: dict[str, Path] = {}
    extracted_bytes: dict[str, int] = {}
    verified_shas: dict[str, str] = {}

    eff_timeout = min(timeout, max(12.0, warmup_sec + 4.0)) if has_fallback else timeout
    watchdog = _SpeedWatchdog(
        min_speed_bps=min_speed_bps,
        warmup_sec=warmup_sec,
        window_sec=window_sec,
        enabled=has_fallback,
    )
    cumulative_done = 0

    try:
        for name in ordered_names:
            finfo = files_spec[name]
            furl = _validate_url(str(finfo["url"]))
            expected_sha = str(finfo.get("sha256") or "").strip().lower()
            tmp_target = sensevoice_dir / f".{name}.{pid}.tmp"
            tmp_paths[name] = tmp_target

            def make_cb(file_name: str, file_url: str, base: int):
                def cb(done_bytes: int, header_len: int, speed_bps: float, *, force: bool = False) -> None:
                    nonlocal combined_total
                    if header_len > 0 and file_totals[file_name] != header_len:
                        file_totals[file_name] = header_len
                        combined_total = sum(file_totals.values())
                    pct = (done_bytes / combined_total * 99.0) if combined_total > 0 else 0.0
                    emit(
                        "downloading",
                        pct,
                        done_bytes,
                        combined_total,
                        f"Downloading {file_name} ({source_label})",
                        source=source_id,
                        source_label=source_label,
                        speed_bps=speed_bps,
                        url=file_url,
                    )

                return cb

            emit(
                "downloading",
                (cumulative_done / combined_total * 99.0) if combined_total > 0 else 0.0,
                cumulative_done,
                combined_total,
                f"Connecting to {source_label} ({name})",
                source=source_id,
                source_label=source_label,
                speed_bps=0.0,
                url=furl,
            )
            written, actual_sha, header_len = _stream_url_to_file(
                furl,
                tmp_target,
                timeout=eff_timeout,
                ssl_ctx=ssl_ctx,
                watchdog=watchdog,
                base_bytes=cumulative_done,
                on_progress=make_cb(name, furl, cumulative_done),
            )
            if header_len > 0:
                file_totals[name] = header_len
                combined_total = sum(file_totals.values())
            if expected_sha and actual_sha != expected_sha:
                raise ValueError(
                    f"SHA-256 mismatch for {name} ({source_label}): expected {expected_sha}, got {actual_sha}"
                )
            cumulative_done += written
            extracted_bytes[name] = written
            verified_shas[name] = actual_sha

        # Promote both verified files atomically.
        for name in REQUIRED_SENSEVOICE_FILES:
            os.replace(tmp_paths[name], sensevoice_dir / name)
            tmp_paths.pop(name, None)

        final_check = check_voice_assets(audio_dir, sensevoice_dir)
        if not final_check["sensevoice_ready"]:
            raise RuntimeError("Direct download completed but SenseVoice files failed verification")

        emit(
            "done",
            100.0,
            cumulative_done,
            combined_total or cumulative_done,
            f"SenseVoice-Small INT8 installed ({source_label})",
            source=source_id,
            source_label=source_label,
            speed_bps=0.0,
            url=str(source_spec.get("probe_url") or ""),
        )
        return {
            **final_check,
            "downloaded": True,
            "already_installed": False,
            "source": source_id,
            "source_label": source_label,
            "extracted_bytes": extracted_bytes,
            "file_sha256": verified_shas,
        }
    finally:
        for leftover in tmp_paths.values():
            try:
                leftover.unlink(missing_ok=True)
            except OSError:
                pass


def download_and_install(
    audio_dir: Path,
    sensevoice_dir: Path,
    *,
    url: str | None = None,
    source: str = "auto",
    component: str = "all",
    min_speed_kib: float = DEFAULT_MIN_SPEED_KIB,
    sources: dict[str, dict[str, object]] | None = None,
    wheel_sources: dict[str, dict[str, object]] | None = None,
    vad_sources: dict[str, dict[str, object]] | None = None,
    warmup_sec: float = DEFAULT_WARMUP_SEC,
    window_sec: float = DEFAULT_SPEED_WINDOW_SEC,
    probe_timeout: float = DEFAULT_PROBE_TIMEOUT,
    status_file: Path | None = None,
    force: bool = False,
    expected_sha256: str = "",
    timeout: float = 60.0,
) -> dict[str, object]:
    if component not in ("all", "asr", "runtime"):
        raise ValueError(f"Unsupported component: {component!r} (expected all, asr, or runtime)")
    started_at = _now_ms()
    last_state_meta = {"bytes": 0, "total_bytes": 0, "source": "", "source_label": "", "url": ""}

    def emit(
        state: str,
        percent: float,
        downloaded: int,
        total: int,
        message: str = "",
        error: str = "",
        *,
        source: str = "",
        source_label: str = "",
        speed_bps: float = 0.0,
        url: str = "",
    ) -> dict[str, object]:
        last_state_meta["bytes"] = int(downloaded)
        last_state_meta["total_bytes"] = int(total)
        if source:
            last_state_meta["source"] = source
        if source_label:
            last_state_meta["source_label"] = source_label
        if url:
            last_state_meta["url"] = url
        payload = {
            "state": state,
            "component": component,
            "percent": round(max(0.0, min(100.0, float(percent))), 2),
            "bytes": int(downloaded),
            "total_bytes": int(total),
            "speed_bps": round(max(0.0, float(speed_bps)), 1),
            "source": source or last_state_meta["source"],
            "source_label": source_label or last_state_meta["source_label"],
            "message": message,
            "error": error,
            "url": url or last_state_meta["url"],
            "target_dir": str(sensevoice_dir),
            "started_at": started_at,
            "updated_at": _now_ms(),
        }
        write_status_atomic(status_file, payload)
        return payload

    existing = check_voice_assets(audio_dir, sensevoice_dir)
    ssl_ctx = build_ssl_context()
    min_speed_bps = max(0.0, float(min_speed_kib)) * 1024.0

    # Single explicit --url override: backward-compatible ASR archive download without touching runtime.
    if url is not None and str(url).strip():
        if existing["sensevoice_ready"] and not force:
            total_existing = int(existing["files"]["sensevoice_model"]["bytes"]) + int(
                existing["files"]["sensevoice_tokens"]["bytes"]
            )
            emit("done", 100.0, total_existing, total_existing, "SenseVoice model already installed")
            return {**existing, "downloaded": False, "already_installed": True}
        validated_url = _validate_url(str(url))
        is_default_gh = validated_url == DEFAULT_SENSEVOICE_URL
        custom_spec: dict[str, object] = {
            "id": "github" if is_default_gh else "custom",
            "label": "GitHub" if is_default_gh else "Custom URL",
            "mode": "archive",
            "url": validated_url,
            "sha256": DEFAULT_SENSEVOICE_ARCHIVE_SHA256 if is_default_gh else "",
            "size_bytes": 163002883 if is_default_gh else 0,
        }
        try:
            return _download_archive_source(
                custom_spec,
                audio_dir,
                sensevoice_dir,
                emit=emit,
                ssl_ctx=ssl_ctx,
                timeout=timeout,
                has_fallback=False,
                min_speed_bps=0.0,
                warmup_sec=warmup_sec,
                window_sec=window_sec,
                expected_sha256=expected_sha256,
            )
        except Exception as exc:
            err_msg = f"{type(exc).__name__}: {exc}"
            emit(
                "error",
                0.0,
                last_state_meta["bytes"],
                last_state_meta["total_bytes"],
                "Voice model installation failed",
                error=err_msg,
                source=str(custom_spec["id"]),
                source_label=str(custom_spec["label"]),
                url=validated_url,
            )
            raise

    # Runtime-only mode: repair sherpa-onnx DLLs + silero_vad.onnx and stop.
    if component == "runtime":
        if existing["runtime_ready"] and not force:
            emit("done", 100.0, 0, 0, "Voice runtime already ready")
            return {**existing, "downloaded": False, "already_installed": True, "runtime_repaired": False}
        try:
            rt_res = install_voice_runtime(
                audio_dir,
                sensevoice_dir,
                emit=emit,
                ssl_ctx=ssl_ctx,
                force=force,
                min_speed_bps=min_speed_bps,
                warmup_sec=warmup_sec,
                window_sec=window_sec,
                probe_timeout=probe_timeout,
                timeout=timeout,
                wheel_sources=wheel_sources,
                vad_sources=vad_sources,
            )
            final_check = check_voice_assets(audio_dir, sensevoice_dir)
            emit("done", 100.0, last_state_meta["bytes"], last_state_meta["total_bytes"], "Voice runtime repaired")
            return {
                **final_check,
                "downloaded": bool(rt_res.get("repaired")),
                "already_installed": not bool(rt_res.get("repaired")),
                "runtime_repair": rt_res,
            }
        except Exception as exc:
            err_msg = f"{type(exc).__name__}: {exc}"
            emit(
                "error",
                0.0,
                last_state_meta["bytes"],
                last_state_meta["total_bytes"],
                "Voice runtime repair failed",
                error=err_msg,
            )
            raise

    # In 'all' mode, auto-repair missing runtime files first (never unnecessarily re-downloading present ones).
    runtime_repair_info: dict[str, object] | None = None
    if component == "all" and not existing["runtime_ready"]:
        try:
            runtime_repair_info = install_voice_runtime(
                audio_dir,
                sensevoice_dir,
                emit=emit,
                ssl_ctx=ssl_ctx,
                force=False,
                min_speed_bps=min_speed_bps,
                warmup_sec=warmup_sec,
                window_sec=window_sec,
                probe_timeout=probe_timeout,
                timeout=timeout,
                wheel_sources=wheel_sources,
                vad_sources=vad_sources,
            )
        except Exception as exc:
            err_msg = f"{type(exc).__name__}: {exc}"
            emit(
                "error",
                0.0,
                last_state_meta["bytes"],
                last_state_meta["total_bytes"],
                "Voice runtime repair failed",
                error=err_msg,
            )
            raise
        existing = check_voice_assets(audio_dir, sensevoice_dir)

    if existing["sensevoice_ready"] and not force:
        total_existing = int(existing["files"]["sensevoice_model"]["bytes"]) + int(
            existing["files"]["sensevoice_tokens"]["bytes"]
        )
        msg = "Voice runtime repaired; SenseVoice already installed" if runtime_repair_info else "SenseVoice model already installed"
        emit("done", 100.0, total_existing, total_existing, msg)
        out = {**existing, "downloaded": bool(runtime_repair_info and runtime_repair_info.get("repaired")), "already_installed": not bool(runtime_repair_info and runtime_repair_info.get("repaired"))}
        if runtime_repair_info is not None:
            out["runtime_repair"] = runtime_repair_info
        return out

    catalog = sources if sources is not None else SENSEVOICE_SOURCES
    if source == "auto":
        emit(
            "downloading",
            0.0,
            0,
            0,
            "Probing fastest mirror (GitHub / ModelScope / HF-Mirror)...",
            source="auto",
            source_label="Auto",
        )
        plan = probe_and_rank_sources(catalog, probe_timeout=probe_timeout, ssl_ctx=ssl_ctx)
    else:
        if source not in catalog:
            raise ValueError(f"Unknown source {source!r}; expected auto or one of {', '.join(catalog)}")
        plan = [dict(catalog[source])]

    errors: list[str] = []
    last_exc: Exception | None = None

    for idx, spec in enumerate(plan):
        has_fallback = idx + 1 < len(plan)
        sid = str(spec.get("id") or f"source-{idx}")
        slabel = str(spec.get("label") or sid)
        mode = str(spec.get("mode") or "archive")
        try:
            if mode == "direct":
                res = _download_direct_source(
                    spec,
                    audio_dir,
                    sensevoice_dir,
                    emit=emit,
                    ssl_ctx=ssl_ctx,
                    timeout=timeout,
                    has_fallback=has_fallback,
                    min_speed_bps=min_speed_bps,
                    warmup_sec=warmup_sec,
                    window_sec=window_sec,
                )
            else:
                res = _download_archive_source(
                    spec,
                    audio_dir,
                    sensevoice_dir,
                    emit=emit,
                    ssl_ctx=ssl_ctx,
                    timeout=timeout,
                    has_fallback=has_fallback,
                    min_speed_bps=min_speed_bps,
                    warmup_sec=warmup_sec,
                    window_sec=window_sec,
                    expected_sha256=expected_sha256,
                )
            if runtime_repair_info is not None:
                res["runtime_repair"] = runtime_repair_info
            return res
        except Exception as exc:
            last_exc = exc
            reason = f"{slabel}: {type(exc).__name__}: {exc}"
            errors.append(reason)
            if has_fallback:
                next_spec = plan[idx + 1]
                next_label = str(next_spec.get("label") or next_spec.get("id") or "next mirror")
                emit(
                    "downloading",
                    0.0,
                    0,
                    0,
                    f"{slabel} unavailable/slow ({type(exc).__name__}); switching to {next_label}...",
                    source=str(next_spec.get("id") or ""),
                    source_label=next_label,
                    speed_bps=0.0,
                )
                continue

    combined_error = " | ".join(errors) if errors else "No download sources available"
    emit(
        "error",
        0.0,
        last_state_meta["bytes"],
        last_state_meta["total_bytes"],
        "All voice model download mirrors failed",
        error=combined_error,
    )
    if last_exc is not None:
        raise RuntimeError(combined_error) from last_exc
    raise RuntimeError(combined_error)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--target-dir",
        default=None,
        help="Skydive audio directory (default: <pkg>/tools/kvdive/audio) or sense-voice subdirectory",
    )
    parser.add_argument(
        "--source",
        choices=("auto", "github", "modelscope", "hfmirror"),
        default="auto",
        help="Mirror source selection (default: auto probe + slow-speed/error failover)",
    )
    parser.add_argument(
        "--component",
        choices=("all", "asr", "runtime"),
        default="all",
        help="Assets to install/repair: all (missing runtime + ASR), asr, or runtime (default: all)",
    )
    parser.add_argument(
        "--min-speed-kib",
        type=float,
        default=DEFAULT_MIN_SPEED_KIB,
        help="Minimum rolling speed in KiB/s before auto-switching to next mirror (default: 256.0)",
    )
    parser.add_argument(
        "--url",
        default=None,
        help="Explicit single archive URL override (disables multi-source auto-failover)",
    )
    parser.add_argument(
        "--expected-sha256",
        default="",
        help="Optional expected SHA-256 hex digest of the downloaded archive",
    )
    parser.add_argument(
        "--check-only",
        action="store_true",
        help="Inspect voice runtime and ASR model availability without downloading",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="With --check-only, exit non-zero if runtime or ASR assets are missing",
    )
    parser.add_argument(
        "--status-file",
        default=None,
        help="Optional path to write atomic JSON progress updates",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-download and overwrite existing SenseVoice files",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=60.0,
        help="Network read timeout in seconds (default: 60)",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    audio_dir, sensevoice_dir = resolve_dirs(args.target_dir)
    status_file = Path(args.status_file).resolve() if args.status_file else None

    if args.check_only:
        report = check_voice_assets(audio_dir, sensevoice_dir)
        print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)
        if args.strict and not report["all_ready"]:
            return 2
        return 0

    try:
        result = download_and_install(
            audio_dir,
            sensevoice_dir,
            url=args.url,
            source=args.source,
            component=args.component,
            min_speed_kib=args.min_speed_kib,
            status_file=status_file,
            force=args.force,
            expected_sha256=args.expected_sha256,
            timeout=args.timeout,
        )
        print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)
        return 0
    except Exception as exc:
        print(json.dumps({"ok": False, "error": str(exc)}, ensure_ascii=False), file=sys.stderr, flush=True)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
