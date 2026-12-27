"""KVMem Console controller for Skydive Mode (local voice desktop agent).

Manages binary/runtime/model readiness inspection, explicit desktop consent
persistence, asynchronous SenseVoice-Small INT8 installation and voice runtime
auto-repair, owned agent process lifecycle, and live KVMem full-duplex
capability probing (Co-Design v1/v2).
"""
from __future__ import annotations

import ctypes
import ipaddress
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from typing import Any

if os.name == "nt":
    from ctypes import wintypes


CONSENT_ALLOWED_KEYS = frozenset({"allowDesktopApps", "allowSystemInput", "confirmGate", "appendOnlyHistory"})
START_ALLOWED_KEYS = frozenset({"mode", "confirmGate", "appendOnlyHistory", "port", "host"})
INSTALL_ALLOWED_KEYS = frozenset({"force", "component"})
VALID_INSTALL_COMPONENTS = frozenset({"all", "asr", "runtime"})
VALID_MODES = frozenset({"mic", "chat"})


class _WindowsJob:
    """Owned kill-on-close Win32 Job Object for kv-dive and voice installer child processes."""

    def __init__(self) -> None:
        class BASIC(ctypes.Structure):
            _fields_ = [
                ("PerProcessUserTimeLimit", ctypes.c_int64),
                ("PerJobUserTimeLimit", ctypes.c_int64),
                ("LimitFlags", wintypes.DWORD),
                ("MinimumWorkingSetSize", ctypes.c_size_t),
                ("MaximumWorkingSetSize", ctypes.c_size_t),
                ("ActiveProcessLimit", wintypes.DWORD),
                ("Affinity", ctypes.c_size_t),
                ("PriorityClass", wintypes.DWORD),
                ("SchedulingClass", wintypes.DWORD),
            ]

        class IO(ctypes.Structure):
            _fields_ = [
                (n, ctypes.c_uint64)
                for n in (
                    "ReadOperationCount",
                    "WriteOperationCount",
                    "OtherOperationCount",
                    "ReadTransferCount",
                    "WriteTransferCount",
                    "OtherTransferCount",
                )
            ]

        class EXTENDED(ctypes.Structure):
            _fields_ = [
                ("BasicLimitInformation", BASIC),
                ("IoInfo", IO),
                ("ProcessMemoryLimit", ctypes.c_size_t),
                ("JobMemoryLimit", ctypes.c_size_t),
                ("PeakProcessMemoryUsed", ctypes.c_size_t),
                ("PeakJobMemoryUsed", ctypes.c_size_t),
            ]

        self.kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        signatures = {
            "CreateJobObjectW": ([ctypes.c_void_p, wintypes.LPCWSTR], wintypes.HANDLE),
            "SetInformationJobObject": (
                [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD],
                wintypes.BOOL,
            ),
            "AssignProcessToJobObject": ([wintypes.HANDLE, wintypes.HANDLE], wintypes.BOOL),
            "TerminateJobObject": ([wintypes.HANDLE, wintypes.UINT], wintypes.BOOL),
            "CloseHandle": ([wintypes.HANDLE], wintypes.BOOL),
        }
        for name, (argtypes, restype) in signatures.items():
            fn = getattr(self.kernel, name)
            fn.argtypes = argtypes
            fn.restype = restype
        self.handle = self.kernel.CreateJobObjectW(None, None)
        if not self.handle:
            raise ctypes.WinError(ctypes.get_last_error())
        limits = EXTENDED()
        limits.BasicLimitInformation.LimitFlags = 0x2000  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        if not self.kernel.SetInformationJobObject(
            self.handle, 9, ctypes.byref(limits), ctypes.sizeof(limits)
        ):
            self.close()
            raise ctypes.WinError(ctypes.get_last_error())

    def assign(self, process: subprocess.Popen[Any]) -> None:
        if not self.kernel.AssignProcessToJobObject(self.handle, int(process._handle)):
            process.kill()
            process.wait(timeout=5)
            raise ctypes.WinError(ctypes.get_last_error())

    def close(self) -> None:
        if self.handle:
            try:
                self.kernel.TerminateJobObject(self.handle, 1)
            finally:
                self.kernel.CloseHandle(self.handle)
                self.handle = None


def _atomic_write_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".{path.name}.{os.getpid()}.tmp"
    encoded = (json.dumps(data, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    try:
        with tmp.open("wb") as stream:
            stream.write(encoded)
            stream.flush()
            try:
                os.fsync(stream.fileno())
            except OSError:
                pass
        attempts = 5 if os.name == "nt" else 1
        for attempt in range(attempts):
            try:
                os.replace(tmp, path)
                return
            except PermissionError:
                if attempt + 1 >= attempts:
                    raise
                time.sleep(0.02 * (attempt + 1))
    finally:
        try:
            if tmp.exists():
                tmp.unlink()
        except OSError:
            pass


def _read_json_dict(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8-sig"))
        return data if isinstance(data, dict) else None
    except (OSError, ValueError):
        return None


def _no_proxy_opener() -> urllib.request.OpenerDirector:
    return urllib.request.build_opener(urllib.request.ProxyHandler({}))


class SkydiveManager:
    """Thread-safe controller for Skydive Mode inside the KVMem local console."""

    def __init__(
        self,
        controller: Any = None,
        *,
        backend_root: Path | str | None = None,
        state_dir: Path | str | None = None,
        console_root: Path | str | None = None,
    ) -> None:
        self._controller = controller
        if controller is not None:
            self.backend_root = Path(controller.backend_root).resolve()
            self.state_dir = Path(controller.state_dir).resolve()
        else:
            if backend_root is None or state_dir is None:
                raise ValueError("Provide either controller or backend_root and state_dir")
            self.backend_root = Path(backend_root).resolve()
            self.state_dir = Path(state_dir).resolve()
        self.console_root = (
            Path(console_root).resolve()
            if console_root is not None
            else Path(__file__).resolve().parents[2]
        )
        self.state_dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()

        self._version_cache: tuple[str, int, int, str, str] | None = None

        self._proc: subprocess.Popen[Any] | None = None
        self._job: _WindowsJob | None = None
        self._log_stream: Any = None
        self._mode: str | None = None
        self._started_at: int | None = None
        self._exit_code: int | None = None
        self._last_url: str | None = None

        self._voice_proc: subprocess.Popen[Any] | None = None
        self._voice_job: _WindowsJob | None = None
        self._voice_log_stream: Any = None

        self.prefs_path = self.state_dir / "skydive-prefs.json"
        self.voice_status_path = self.state_dir / "skydive-voice-status.json"
        self.log_path = self.state_dir / "skydive.log"
        self.voice_log_path = self.state_dir / "skydive-voice-install.log"

    # ---- Asset & path discovery ----

    def binary_path(self) -> Path:
        exe = "kv-dive.exe" if os.name == "nt" else "kv-dive"
        return self.backend_root / "tools" / "kvdive" / exe

    def audio_dir(self) -> Path:
        return self.backend_root / "tools" / "kvdive" / "audio"

    def python_executable(self) -> Path:
        bundled = self.backend_root / (
            "runtime/python/python.exe" if os.name == "nt" else "runtime/python/bin/python3"
        )
        if bundled.is_file():
            return bundled.resolve()
        return Path(sys.executable).resolve()

    def installer_script(self) -> Path:
        for base in (self.backend_root, self.console_root):
            candidate = base / "scripts" / "install-skydive-voice.py"
            if candidate.is_file():
                return candidate.resolve()
        return (self.console_root / "scripts" / "install-skydive-voice.py").resolve()

    def package_settings_path(self) -> Path:
        return self.backend_root / "data" / "KV-Dive.settings.json"

    def _localappdata_settings_path(self) -> Path | None:
        if os.name == "nt":
            local_app = os.environ.get("LOCALAPPDATA", "").strip()
            if local_app:
                return Path(local_app) / "KV-Dive.settings.json"
            return None
        xdg = os.environ.get("XDG_CONFIG_HOME", "").strip()
        base = Path(xdg) if xdg else (Path.home() / ".config")
        return base / "kv-dive" / "settings.json"

    def active_settings_path(self) -> Path:
        override = os.environ.get("KVDIVE_SETTINGS", "").strip()
        if override:
            return Path(override).expanduser()
        pkg = self.package_settings_path()
        if pkg.is_file():
            return pkg
        local = self._localappdata_settings_path()
        if local is not None and local.is_file():
            return local
        return pkg

    def _probe_binary(self) -> dict[str, Any]:
        exe = self.binary_path()
        if not exe.is_file():
            return {"found": False, "path": str(exe), "version": None, "raw_version": None}
        try:
            st = exe.stat()
            cache = self._version_cache
            if cache and cache[0] == str(exe) and cache[1] == st.st_size and cache[2] == st.st_mtime_ns:
                return {
                    "found": True,
                    "path": str(exe),
                    "version": cache[3] or None,
                    "raw_version": cache[4] or None,
                }
            flags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
            run = subprocess.run(
                [str(exe), "--version"],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=3,
                creationflags=flags,
            )
            raw = (run.stdout or run.stderr or "").strip().splitlines()
            first_line = raw[0].strip() if raw else ""
            match = re.search(r"([0-9]+\.[0-9]+\.[0-9]+(?:[-.][A-Za-z0-9]+)*)", first_line)
            version = match.group(1) if match else ""
            self._version_cache = (str(exe), st.st_size, st.st_mtime_ns, version, first_line)
            return {
                "found": True,
                "path": str(exe),
                "version": version or None,
                "raw_version": first_line or None,
            }
        except (OSError, subprocess.SubprocessError):
            return {"found": True, "path": str(exe), "version": None, "raw_version": None}

    def _voice_runtime_status(self) -> dict[str, Any]:
        audio = self.audio_dir()
        sherpa_name = "sherpa-onnx-c-api.dll" if os.name == "nt" else "libsherpa-onnx-c-api.so"
        ort_name = "onnxruntime.dll" if os.name == "nt" else "libonnxruntime.so"
        sherpa = (audio / sherpa_name).is_file()
        ort = (audio / ort_name).is_file()
        vad = (audio / "silero_vad.onnx").is_file()
        return {
            "audio_dir": str(audio),
            "sherpa_dll": sherpa,
            "onnxruntime_dll": ort,
            "silero_vad": vad,
            "ready": bool(sherpa and ort and vad),
        }

    def _asr_status(self) -> dict[str, Any]:
        audio = self.audio_dir()
        sv_dir = audio / "sense-voice"
        sv_model = sv_dir / "model.int8.onnx"
        sv_tokens = sv_dir / "tokens.txt"
        try:
            sensevoice_ready = (
                sv_model.is_file()
                and sv_tokens.is_file()
                and sv_model.stat().st_size > 0
                and sv_tokens.stat().st_size > 0
            )
        except OSError:
            sensevoice_ready = False

        qwen3_ready = False
        gg_dir = audio / "gg"
        exe_name = "llama-server.exe" if os.name == "nt" else "llama-server"
        if gg_dir.is_dir() and (gg_dir / exe_name).is_file():
            try:
                ggufs = [p.name.lower() for p in gg_dir.iterdir() if p.is_file() and p.suffix.lower() == ".gguf"]
                has_mmproj = any("mmproj" in name for name in ggufs)
                has_asr = any("mmproj" not in name and ("asr" in name or "qwen3" in name) for name in ggufs)
                qwen3_ready = has_mmproj and has_asr
            except OSError:
                qwen3_ready = False

        return {
            "sensevoice_ready": sensevoice_ready,
            "qwen3_ready": qwen3_ready,
            "ready": bool(sensevoice_ready or qwen3_ready),
            "sensevoice_dir": str(sv_dir),
        }

    def _read_prefs(self) -> dict[str, Any]:
        data = _read_json_dict(self.prefs_path) or {}
        confirm_gate = data.get("confirmGate")
        append_only = data.get("appendOnlyHistory")
        return {
            "confirmGate": confirm_gate if type(confirm_gate) is bool else True,
            "appendOnlyHistory": append_only if type(append_only) is bool else True,
        }

    def _settings_status(self) -> dict[str, Any]:
        path = self.active_settings_path()
        data = _read_json_dict(path)
        prefs = self._read_prefs()
        allow_apps = data.get("allowDesktopApps") is True if data is not None else False
        allow_input = data.get("allowSystemInput") is True if data is not None else False
        return {
            "settings_path": str(path),
            "exists": data is not None,
            "allowDesktopApps": allow_apps,
            "allowSystemInput": allow_input,
            "confirmGate": prefs["confirmGate"],
            "appendOnlyHistory": prefs["appendOnlyHistory"],
            "consent_ready": bool(allow_apps and allow_input),
        }

    def _cleanup_voice_proc_locked(self) -> bool:
        running = self._voice_proc is not None and self._voice_proc.poll() is None
        if self._voice_proc is not None and not running:
            if self._voice_job is not None:
                self._voice_job.close()
                self._voice_job = None
            if self._voice_log_stream is not None:
                try:
                    self._voice_log_stream.close()
                except OSError:
                    pass
                self._voice_log_stream = None
            self._voice_proc = None
        return running

    def _voice_download_status(self, asr_ready: bool, runtime_ready: bool = True) -> dict[str, Any]:
        with self._lock:
            running = self._cleanup_voice_proc_locked()
        state_data = _read_json_dict(self.voice_status_path) or {}
        state = str(state_data.get("state") or "idle")
        component = str(state_data.get("component") or "all")
        if state not in ("idle", "downloading", "extracting", "done", "error"):
            state = "idle"
        target_ready = (
            runtime_ready if component == "runtime" else (asr_ready if component == "asr" else (asr_ready and runtime_ready))
        )
        if not running and state in ("downloading", "extracting"):
            if target_ready:
                state = "done"
            else:
                state = "error"
                if not state_data.get("error"):
                    state_data["error"] = "Download process exited unexpectedly"
        if not running and state == "idle" and asr_ready:
            state = "done"
        percent = state_data.get("percent", 100.0 if state == "done" else 0.0)
        try:
            percent = max(0.0, min(100.0, float(percent)))
        except (TypeError, ValueError):
            percent = 100.0 if state == "done" else 0.0
        bytes_done = state_data.get("bytes", 0)
        total_bytes = state_data.get("total_bytes", 0)
        speed_bps = state_data.get("speed_bps", 0.0)
        return {
            "state": state,
            "component": component,
            "percent": round(percent, 2),
            "bytes": int(bytes_done) if isinstance(bytes_done, (int, float)) else 0,
            "total_bytes": int(total_bytes) if isinstance(total_bytes, (int, float)) else 0,
            "speed_bps": round(float(speed_bps), 1) if isinstance(speed_bps, (int, float)) else 0.0,
            "source": str(state_data.get("source") or ""),
            "source_label": str(state_data.get("source_label") or ""),
            "message": str(state_data.get("message") or ""),
            "error": str(state_data.get("error") or ""),
            "running": running,
            "updated_at": state_data.get("updated_at"),
        }

    # ---- KVMem live endpoint probe ----

    def _resolve_kvmem_target(self, host: str | None = None, port: int | None = None) -> dict[str, Any]:
        backend = None
        managed_state = "stopped"
        api_key = None
        detected_port = 18200
        detected_host = "127.0.0.1"

        if self._controller is not None:
            try:
                ctrl_status = self._controller.status(probe_health=False)
                managed_state = str(ctrl_status.get("state") or "stopped")
                active = ctrl_status.get("active_config")
                if isinstance(active, dict):
                    params = active.get("parameters") or {}
                    backend = params.get("Backend")
                    if isinstance(params.get("Port"), int):
                        detected_port = params["Port"]
                else:
                    draft = self._controller.draft()
                    params = (draft or {}).get("parameters") or {}
                    if isinstance(params.get("Port"), int):
                        detected_port = params["Port"]
                auth = self._controller.monitor_authorization()
                if isinstance(auth, str) and auth.startswith("Bearer "):
                    api_key = auth[len("Bearer ") :]
            except Exception:
                pass

        resolved_port = port if port is not None else detected_port
        resolved_host = host if host is not None else detected_host
        if resolved_host in ("0.0.0.0", "localhost", ""):
            resolved_host = "127.0.0.1"
        return {
            "host": resolved_host,
            "port": resolved_port,
            "url": f"http://{resolved_host}:{resolved_port}",
            "backend": backend,
            "managed_state": managed_state,
            "api_key": api_key,
        }

    def _probe_kvmem(self, host: str | None = None, port: int | None = None) -> dict[str, Any]:
        target = self._resolve_kvmem_target(host=host, port=port)
        url = target["url"]
        opener = _no_proxy_opener()
        headers: dict[str, str] = {}
        if target["api_key"]:
            headers["Authorization"] = "Bearer " + target["api_key"]

        reachable = False
        health_ok = False
        model = None
        vision_images: bool | None = None
        service_kind = None
        duplex_active = False
        codesign_version = None
        duplex_features: list[str] = []
        max_context: int | None = None
        kvmem_budget: int | None = None
        kvmem_sparse_paging: bool | None = None

        # 1. Probe /health
        try:
            req = urllib.request.Request(url + "/health", headers=headers)
            with opener.open(req, timeout=0.6) as resp:
                reachable = True
                health_ok = resp.status == 200
                body = resp.read(131072)
                try:
                    data = json.loads(body.decode("utf-8", errors="replace"))
                    if isinstance(data, dict):
                        if data.get("status") not in (None, "ok"):
                            health_ok = False
                        if isinstance(data.get("images"), bool):
                            vision_images = data["images"]
                        if isinstance(data.get("model"), str) and data["model"]:
                            model = data["model"]
                        if isinstance(data.get("service"), str):
                            service_kind = data["service"]
                except ValueError:
                    pass
        except urllib.error.HTTPError as err:
            reachable = True
            err.close()
        except (OSError, urllib.error.URLError):
            reachable = False

        # Fallback vision probe via /props (llama.cpp exposes modalities.vision there)
        if health_ok and vision_images is None:
            try:
                req = urllib.request.Request(url + "/props", headers=headers)
                with opener.open(req, timeout=0.5) as resp:
                    body = resp.read(262144)
                    data = json.loads(body.decode("utf-8", errors="replace"))
                    if isinstance(data, dict):
                        modalities = data.get("modalities")
                        if isinstance(modalities, dict) and isinstance(modalities.get("vision"), bool):
                            vision_images = modalities["vision"]
                        if not model and isinstance(data.get("model_alias"), str):
                            model = data["model_alias"]
            except (OSError, ValueError, urllib.error.URLError):
                pass

        # 2. Probe /v1/kv/capabilities for PolyStrata full-duplex co-design
        if reachable:
            try:
                req = urllib.request.Request(url + "/v1/kv/capabilities", headers=headers)
                with opener.open(req, timeout=0.6) as resp:
                    if resp.status == 200:
                        body = resp.read(131072)
                        data = json.loads(body.decode("utf-8", errors="replace"))
                        if isinstance(data, dict) and (
                            isinstance(data.get("codesign_version"), int)
                            or isinstance(data.get("features"), list)
                        ):
                            duplex_active = True
                            codesign_version = data.get("codesign_version")
                            feats = data.get("features")
                            if isinstance(feats, list):
                                duplex_features = [str(f) for f in feats if isinstance(f, str)]
                            if type(data.get("max_context")) is int and data["max_context"] > 0:
                                max_context = data["max_context"]
                            if type(data.get("kvmem_budget")) is int and data["kvmem_budget"] > 0:
                                kvmem_budget = data["kvmem_budget"]
                            if type(data.get("kvmem_sparse_paging")) is bool:
                                kvmem_sparse_paging = data["kvmem_sparse_paging"]
                            elif "sparse_context_paging" in duplex_features:
                                kvmem_sparse_paging = True
                            elif max_context is not None and kvmem_budget is not None:
                                kvmem_sparse_paging = max_context > kvmem_budget
            except urllib.error.HTTPError as err:
                err.close()
            except (OSError, ValueError, urllib.error.URLError):
                pass

        backend = target["backend"]
        if backend is None and service_kind == "strata":
            backend = "polystrata"

        return {
            "reachable": reachable,
            "health_ok": health_ok,
            "url": url,
            "port": target["port"],
            "backend": backend,
            "managed_state": target["managed_state"],
            "model": model,
            "vision_images": vision_images,
            "duplex_active": duplex_active,
            "codesign_version": codesign_version,
            "duplex_features": duplex_features,
            "max_context": max_context,
            "kvmem_budget": kvmem_budget,
            "kvmem_sparse_paging": kvmem_sparse_paging,
        }

    # ---- Managed process & logs ----

    def _release_proc_locked(self) -> None:
        if self._proc is not None and self._proc.stdin is not None:
            try:
                self._proc.stdin.close()
            except OSError:
                pass
        if self._job is not None:
            self._job.close()
            self._job = None
        if self._log_stream is not None:
            try:
                self._log_stream.close()
            except OSError:
                pass
            self._log_stream = None
        self._proc = None

    def _recent_log_lines(self, max_lines: int = 80, max_bytes: int = 32768) -> list[str]:
        if not self.log_path.is_file():
            return []
        try:
            with self.log_path.open("rb") as stream:
                stream.seek(0, os.SEEK_END)
                size = stream.tell()
                stream.seek(max(0, size - max_bytes))
                raw = stream.read(max_bytes)
            text = raw.decode("utf-8", errors="replace")
            if self._controller is not None and hasattr(self._controller, "redact"):
                text = self._controller.redact(text)
            lines = text.splitlines()
            return lines[-max_lines:]
        except OSError:
            return []

    def _process_status(self) -> dict[str, Any]:
        with self._lock:
            running = self._proc is not None and self._proc.poll() is None
            if self._proc is not None and not running:
                self._exit_code = self._proc.returncode
                self._release_proc_locked()
            pid = self._proc.pid if running and self._proc is not None else None
            mode = self._mode
            started_at = self._started_at
            exit_code = None if running else self._exit_code
        return {
            "running": running,
            "pid": pid,
            "mode": mode,
            "started_at": started_at,
            "exit_code": exit_code,
            "recent_logs": self._recent_log_lines(),
        }

    # ---- Public API endpoints ----

    def status(self) -> dict[str, Any]:
        binary = self._probe_binary()
        voice_runtime = self._voice_runtime_status()
        asr = self._asr_status()
        voice_download = self._voice_download_status(bool(asr["sensevoice_ready"]), bool(voice_runtime["ready"]))
        settings = self._settings_status()
        process = self._process_status()
        kvmem = self._probe_kvmem()
        return {
            "schema_version": 1,
            "binary": binary,
            "voice_runtime": voice_runtime,
            "asr": asr,
            "voice_download": voice_download,
            "settings": settings,
            "process": process,
            "kvmem": kvmem,
        }

    def update_consent(self, data: Any) -> dict[str, Any]:
        if not isinstance(data, dict) or not data:
            raise ValueError("需要提供 JSON 对象参数。 / Expected a non-empty JSON object.")
        extra = set(data) - CONSENT_ALLOWED_KEYS
        if extra:
            raise ValueError(f"包含未知授权字段：{', '.join(sorted(extra))} / Unknown consent keys.")
        for key, value in data.items():
            if type(value) is not bool:
                raise ValueError(f"{key} 必须为布尔值（true/false）。 / {key} must be a boolean.")

        with self._lock:
            target = self.package_settings_path()
            existing = _read_json_dict(target)
            if existing is None:
                local = self._localappdata_settings_path()
                existing = _read_json_dict(local) if local is not None else None
            merged: dict[str, Any] = dict(existing) if isinstance(existing, dict) else {}

            if "allowDesktopApps" in data:
                merged["allowDesktopApps"] = data["allowDesktopApps"]
            elif "allowDesktopApps" not in merged or type(merged["allowDesktopApps"]) is not bool:
                merged["allowDesktopApps"] = False

            if "allowSystemInput" in data:
                merged["allowSystemInput"] = data["allowSystemInput"]
            elif "allowSystemInput" not in merged or type(merged["allowSystemInput"]) is not bool:
                merged["allowSystemInput"] = False

            if "allowDesktopApps" in data or "allowSystemInput" in data:
                _atomic_write_json(target, merged)

            if "confirmGate" in data or "appendOnlyHistory" in data:
                prefs = self._read_prefs()
                if "confirmGate" in data:
                    prefs["confirmGate"] = data["confirmGate"]
                if "appendOnlyHistory" in data:
                    prefs["appendOnlyHistory"] = data["appendOnlyHistory"]
                _atomic_write_json(self.prefs_path, {"schema_version": 1, **prefs})

        return self.status()

    def install_voice(self, data: Any = None) -> dict[str, Any]:
        if data is None:
            data = {}
        if not isinstance(data, dict):
            raise ValueError("请求体必须为 JSON 对象。 / Expected a JSON object.")
        extra = set(data) - INSTALL_ALLOWED_KEYS
        if extra:
            raise ValueError(f"包含不支持的参数：{', '.join(sorted(extra))} / Unsupported parameters.")
        force = data.get("force", False)
        if type(force) is not bool:
            raise ValueError("force 必须为布尔值。 / force must be a boolean.")
        component = data.get("component", "all")
        if not isinstance(component, str) or component not in VALID_INSTALL_COMPONENTS:
            raise ValueError("component 必须为 'all'、'asr' 或 'runtime'。 / component must be 'all', 'asr', or 'runtime'.")

        with self._lock:
            if self._cleanup_voice_proc_locked():
                raise ValueError(
                    "语音组件正在下载中，请等待当前任务完成。 / Voice asset download is already in progress."
                )

            asr = self._asr_status()
            vrt = self._voice_runtime_status()
            already_ready = (
                bool(vrt["ready"])
                if component == "runtime"
                else (bool(asr["sensevoice_ready"]) if component == "asr" else bool(vrt["ready"] and asr["sensevoice_ready"]))
            )
            if already_ready and not force:
                _atomic_write_json(
                    self.voice_status_path,
                    {
                        "state": "done",
                        "component": component,
                        "percent": 100.0,
                        "bytes": 0,
                        "total_bytes": 0,
                        "speed_bps": 0.0,
                        "source": "",
                        "source_label": "",
                        "message": "Voice assets already installed",
                        "error": "",
                        "updated_at": int(time.time() * 1000),
                    },
                )
                return {
                    "started": False,
                    "already_installed": True,
                    "component": component,
                    "voice_download": self._voice_download_status(bool(asr["sensevoice_ready"]), bool(vrt["ready"])),
                }

            installer = self.installer_script()
            if not installer.is_file():
                raise ValueError(
                    "缺少语音模型安装脚本（scripts/install-skydive-voice.py）。 / "
                    "Missing voice installer script (scripts/install-skydive-voice.py)."
                )
            python_exe = self.python_executable()
            audio = self.audio_dir()
            audio.mkdir(parents=True, exist_ok=True)

            _atomic_write_json(
                self.voice_status_path,
                {
                    "state": "downloading",
                    "component": component,
                    "percent": 0.0,
                    "bytes": 0,
                    "total_bytes": 0,
                    "speed_bps": 0.0,
                    "source": "auto",
                    "source_label": "Auto",
                    "message": "Starting voice asset installation",
                    "error": "",
                    "started_at": int(time.time() * 1000),
                    "updated_at": int(time.time() * 1000),
                },
            )

            argv = [
                str(python_exe),
                "-X",
                "utf8",
                "-I",
                str(installer),
                "--target-dir",
                str(audio),
                "--component",
                component,
                "--status-file",
                str(self.voice_status_path),
            ]
            if force:
                argv.append("--force")

            flags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
            self._voice_log_stream = self.voice_log_path.open("wb")
            job = _WindowsJob() if os.name == "nt" else None
            try:
                proc = subprocess.Popen(
                    argv,
                    cwd=str(self.backend_root),
                    stdin=subprocess.DEVNULL,
                    stdout=self._voice_log_stream,
                    stderr=subprocess.STDOUT,
                    creationflags=flags,
                )
                if job is not None:
                    job.assign(proc)
                self._voice_proc = proc
                self._voice_job = job
            except Exception:
                if job is not None:
                    job.close()
                if self._voice_log_stream is not None:
                    self._voice_log_stream.close()
                    self._voice_log_stream = None
                raise

        return {
            "started": True,
            "already_installed": False,
            "component": component,
            "pid": proc.pid,
            "voice_download": self._voice_download_status(bool(asr["sensevoice_ready"]), bool(vrt["ready"])),
        }

    def start(self, data: Any = None) -> dict[str, Any]:
        if data is None:
            data = {}
        if not isinstance(data, dict):
            raise ValueError("请求体必须为 JSON 对象。 / Expected a JSON object.")
        extra = set(data) - START_ALLOWED_KEYS
        if extra:
            raise ValueError(f"包含不支持的参数：{', '.join(sorted(extra))} / Unsupported parameters.")

        mode = data.get("mode", "mic")
        if not isinstance(mode, str) or mode not in VALID_MODES:
            raise ValueError("mode 必须为 'mic' 或 'chat'。 / mode must be 'mic' or 'chat'.")

        confirm_override = data.get("confirmGate")
        if confirm_override is not None and type(confirm_override) is not bool:
            raise ValueError("confirmGate 必须为布尔值。 / confirmGate must be a boolean.")

        append_only_override = data.get("appendOnlyHistory")
        if append_only_override is not None and type(append_only_override) is not bool:
            raise ValueError("appendOnlyHistory 必须为布尔值。 / appendOnlyHistory must be a boolean.")

        port_override = data.get("port")
        if port_override is not None:
            if type(port_override) is not int or not (1 <= port_override <= 65535):
                raise ValueError("port 必须为 1–65535 的整数。 / port must be an integer between 1 and 65535.")

        host_override = data.get("host")
        if host_override is not None:
            if not isinstance(host_override, str) or not host_override.strip():
                raise ValueError("host 必须为有效的本机地址。 / host must be a valid local IPv4 address.")
            cleaned_host = host_override.strip()
            if cleaned_host == "localhost":
                cleaned_host = "127.0.0.1"
            try:
                addr = ipaddress.IPv4Address(cleaned_host)
                if not addr.is_loopback:
                    raise ValueError()
                host_override = str(addr)
            except ValueError:
                raise ValueError("出于安全限制，host 仅允许本机回环地址（127.0.0.1）。 / host must be a loopback IPv4 address.") from None

        with self._lock:
            if self._proc is not None and self._proc.poll() is None:
                raise ValueError(
                    "Skydive 模式已在运行中，请先停止后再重新启动。 / "
                    "Skydive Mode is already running; stop it before starting again."
                )
            self._release_proc_locked()

            binary = self.binary_path()
            if not binary.is_file():
                raise ValueError(
                    "未找到 Skydive 桌面代理程序（tools/kvdive/kv-dive.exe），请确认完整解压安装包。 / "
                    "Skydive desktop agent executable not found (tools/kvdive/kv-dive.exe); verify the package is complete."
                )

            settings = self._settings_status()
            if not settings["consent_ready"]:
                raise ValueError(
                    "尚未完成安全授权：请先勾选「允许启动桌面应用」和「允许模拟键盘鼠标输入」。 / "
                    "Safety consent required: enable both allowDesktopApps and allowSystemInput first."
                )

            kvmem = self._probe_kvmem(host=host_override, port=port_override)
            if not kvmem["health_ok"]:
                raise ValueError(
                    f"本地 KVMem 推理服务未运行或未就绪（{kvmem['url']}），请先在「启动配置」中启动服务。 / "
                    f"Local KVMem service is not ready at {kvmem['url']}; start the inference service in Launch configuration first."
                )

            if mode == "mic":
                voice_rt = self._voice_runtime_status()
                if not voice_rt["ready"]:
                    raise ValueError(
                        "语音运行库不完整（缺少 sherpa-onnx / onnxruntime / silero_vad.onnx），请改用文字浮窗模式或重新解压完整安装包。 / "
                        "Voice runtime assets are incomplete (sherpa-onnx / onnxruntime / silero_vad.onnx); use Text HUD mode (--chat) or extract a fresh package."
                    )
                asr = self._asr_status()
                if not asr["ready"]:
                    raise ValueError(
                        "语音模式（--mic）需要先下载 SenseVoice 语音模型；请点击「一键下载 SenseVoice 语音模型」，或改用文字浮窗模式（--chat）。 / "
                        "Voice mode (--mic) requires the SenseVoice ASR model; click Download SenseVoice Model or launch Text HUD mode (--chat)."
                    )

            confirm_gate = settings["confirmGate"] if confirm_override is None else confirm_override
            append_only_history = (
                settings["appendOnlyHistory"] if append_only_override is None else append_only_override
            )
            target_info = self._resolve_kvmem_target(host=host_override, port=port_override)

            env = dict(os.environ)
            env["KVMEM_URL"] = target_info["url"]
            env["DIVE_AUDIO_DIR"] = str(self.audio_dir())
            env["DIVE_PYTHON"] = str(self.python_executable())
            env["DIVE_CONFIRM_GATE"] = "1" if confirm_gate else "0"
            env["DIVE_APPEND_ONLY_HISTORY"] = "1" if append_only_history else "0"
            env["KVDIVE_SETTINGS"] = settings["settings_path"]
            if target_info["api_key"]:
                env["KVMEM_API_KEY"] = target_info["api_key"]
                env["OPENAI_API_KEY"] = target_info["api_key"]

            argv = [str(binary), "--mic" if mode == "mic" else "--chat"]
            flags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
            # Keep stdin open in --chat mode so the interactive stdin reader does not exit on immediate EOF.
            stdin_mode = subprocess.PIPE if mode == "chat" else subprocess.DEVNULL

            self._log_stream = self.log_path.open("wb")
            job = _WindowsJob() if os.name == "nt" else None
            try:
                proc = subprocess.Popen(
                    argv,
                    cwd=str(binary.parent),
                    env=env,
                    stdin=stdin_mode,
                    stdout=self._log_stream,
                    stderr=subprocess.STDOUT,
                    creationflags=flags,
                )
                if job is not None:
                    job.assign(proc)
                self._proc = proc
                self._job = job
                self._mode = mode
                self._started_at = int(time.time() * 1000)
                self._exit_code = None
                self._last_url = target_info["url"]
            except Exception:
                if job is not None:
                    job.close()
                self._release_proc_locked()
                raise

        return self.status()

    def _send_interrupt(self, url: str, api_key: str | None = None) -> tuple[bool, int | None]:
        payload = json.dumps({"scope": "fast", "reason": "console_stop"}).encode("utf-8")
        headers = {"Content-Type": "application/json"}
        if api_key:
            headers["Authorization"] = "Bearer " + api_key
        req = urllib.request.Request(url.rstrip("/") + "/v1/kv/interrupt", data=payload, headers=headers, method="POST")
        try:
            with _no_proxy_opener().open(req, timeout=1.0) as resp:
                resp.read(4096)
                return True, int(resp.status)
        except urllib.error.HTTPError as err:
            code = int(err.code)
            err.close()
            return False, code
        except (OSError, urllib.error.URLError):
            return False, None

    def stop(self) -> dict[str, Any]:
        with self._lock:
            target = self._resolve_kvmem_target()
            interrupt_url = self._last_url or target["url"]
            api_key = target["api_key"]
            proc = self._proc
            if proc is not None and proc.stdin is not None:
                try:
                    proc.stdin.close()
                except OSError:
                    pass
            if self._job is not None:
                self._job.close()
                self._job = None
            elif proc is not None and proc.poll() is None:
                try:
                    proc.terminate()
                except OSError:
                    pass
            if proc is not None:
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    try:
                        proc.kill()
                        proc.wait(timeout=3)
                    except OSError:
                        pass
                self._exit_code = proc.returncode
            self._release_proc_locked()

        interrupt_sent, interrupt_status = self._send_interrupt(interrupt_url, api_key=api_key)
        result = self.status()
        result["stopped"] = True
        result["interrupt_sent"] = interrupt_sent
        result["interrupt_status"] = interrupt_status
        return result

    def close(self) -> None:
        """Terminate all managed Skydive processes cleanly when the console exits."""
        with self._lock:
            proc = self._proc
            if proc is not None and proc.stdin is not None:
                try:
                    proc.stdin.close()
                except OSError:
                    pass
            if self._job is not None:
                self._job.close()
                self._job = None
            elif proc is not None and proc.poll() is None:
                try:
                    proc.terminate()
                except OSError:
                    pass
            if proc is not None:
                try:
                    proc.wait(timeout=3)
                except (OSError, subprocess.TimeoutExpired):
                    try:
                        proc.kill()
                        proc.wait(timeout=2)
                    except (OSError, subprocess.TimeoutExpired):
                        pass
            self._release_proc_locked()

            vproc = self._voice_proc
            if self._voice_job is not None:
                self._voice_job.close()
                self._voice_job = None
            elif vproc is not None and vproc.poll() is None:
                try:
                    vproc.terminate()
                except OSError:
                    pass
            if vproc is not None:
                try:
                    vproc.wait(timeout=3)
                except (OSError, subprocess.TimeoutExpired):
                    try:
                        vproc.kill()
                        vproc.wait(timeout=2)
                    except (OSError, subprocess.TimeoutExpired):
                        pass
            if self._voice_log_stream is not None:
                try:
                    self._voice_log_stream.close()
                except OSError:
                    pass
                self._voice_log_stream = None
            self._voice_proc = None
