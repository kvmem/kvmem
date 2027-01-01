"""Pure-Python HTTP/1.1 Plugin Gateway for KVMem (zero third-party dependencies).

Wraps any KVMem backend (llama.cpp, NInfer, PolyStrata, Radiance) behind a single
OpenAI-compatible endpoint:
  - Non-chat routes (/health, /props, /slots, /stats, /api/monitor/snapshot, /v1/models, ...)
    are proxied transparently with auth headers preserved.
  - POST /v1/chat/completions runs through KVMem's 4-Hook PluginRunner:
      * Stand-down or Adaptive-L1 deferred requests stream directly from upstream
        with true token-by-token SSE and immediate cancel propagation.
      * Active L1 requests resolve internal `live_compact_context` shadow reads
        server-side and report real full-chain token usage.
  - GET /api/plugins/status (and /live-compact/status) exposes live plugin metrics.
"""
from __future__ import annotations

import argparse
import http.client
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import socket
import threading
import time
from typing import Any
from urllib.parse import urlsplit

from . import PluginRunner, build_plugin_runner
from .live_compact import LiveCompactL1Plugin, derive_session_id
from .usage import summarize_usage


MAX_INTERNAL_TOOL_ROUNDS = 3
MAX_BODY_BYTES = 64 * 1024 * 1024
_HOP_BY_HOP = frozenset({
    "connection",
    "keep-alive",
    "proxy-authenticate",
    "proxy-authorization",
    "te",
    "trailers",
    "transfer-encoding",
    "upgrade",
    "host",
    "content-length",
})


def _open_upstream(upstream_url: str, timeout: float = 600.0) -> tuple[http.client.HTTPConnection, str]:
    parsed = urlsplit(upstream_url)
    host = parsed.hostname or "127.0.0.1"
    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    if parsed.scheme == "https":
        conn = http.client.HTTPSConnection(host, port, timeout=timeout)
    else:
        conn = http.client.HTTPConnection(host, port, timeout=timeout)
    base_path = parsed.path.rstrip("/")
    return conn, base_path


class _GatewayThreadingServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True

    def __init__(
        self,
        server_address: tuple[str, int],
        handler_cls: type[BaseHTTPRequestHandler],
        gateway: "PluginGateway",
    ) -> None:
        self.gateway = gateway
        super().__init__(server_address, handler_cls)


class _PluginGatewayHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        return

    def _send_json(self, status: int, payload: Any, extra_headers: dict[str, str] | None = None) -> None:
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Connection", "close")
        for k, v in (extra_headers or {}).items():
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(data)

    def _read_body(self) -> bytes:
        length_raw = self.headers.get("Content-Length")
        if length_raw is not None:
            length = int(length_raw)
            if length < 0 or length > MAX_BODY_BYTES:
                raise ValueError("Request body exceeds maximum size")
            return self.rfile.read(length) if length else b""
        if "chunked" in self.headers.get("Transfer-Encoding", "").lower():
            chunks: list[bytes] = []
            total = 0
            while True:
                line = self.rfile.readline(65536).strip()
                if not line:
                    break
                size = int(line.split(b";", 1)[0], 16)
                if size == 0:
                    while True:
                        trailer = self.rfile.readline(65536)
                        if not trailer or trailer in (b"\r\n", b"\n"):
                            break
                    break
                total += size
                if total > MAX_BODY_BYTES:
                    raise ValueError("Chunked request body exceeds maximum size")
                chunks.append(self.rfile.read(size))
                self.rfile.read(2)  # CRLF
            return b"".join(chunks)
        return b""

    def _forward_headers(self) -> dict[str, str]:
        out: dict[str, str] = {}
        for key, value in self.headers.items():
            if key.lower() in _HOP_BY_HOP:
                continue
            out[key] = value
        return out

    def _proxy_passthrough(
        self,
        method: str,
        target: str,
        body: bytes | None,
        extra_response_headers: dict[str, str] | None = None,
    ) -> None:
        gateway: PluginGateway = self.server.gateway  # type: ignore[attr-defined]
        conn, base_path = _open_upstream(gateway.upstream_url, timeout=600.0)
        try:
            headers = self._forward_headers()
            if body is not None:
                headers["Content-Length"] = str(len(body))
            conn.request(method, base_path + target, body=body, headers=headers)
            resp = conn.getresponse()

            content_type = resp.getheader("Content-Type", "application/octet-stream")
            is_sse = "text/event-stream" in content_type.lower()
            content_length = resp.getheader("Content-Length")

            self.send_response(resp.status, resp.reason)
            for key, value in resp.getheaders():
                lk = key.lower()
                if lk in _HOP_BY_HOP:
                    continue
                self.send_header(key, value)
            if extra_response_headers:
                for k, v in extra_response_headers.items():
                    self.send_header(k, v)
            if not is_sse and content_length is not None:
                self.send_header("Content-Length", content_length)
            self.send_header("Connection", "close")
            self.end_headers()

            if is_sse or content_length is None:
                while True:
                    chunk = resp.read1(8192) if hasattr(resp, "read1") else resp.read(4096)
                    if not chunk:
                        break
                    try:
                        self.wfile.write(chunk)
                        self.wfile.flush()
                    except (BrokenPipeError, ConnectionResetError, OSError):
                        # Client cancelled: immediately close upstream socket to abort generation.
                        conn.close()
                        return
            else:
                remaining = int(content_length)
                while remaining > 0:
                    chunk = resp.read(min(65536, remaining))
                    if not chunk:
                        break
                    remaining -= len(chunk)
                    self.wfile.write(chunk)
                self.wfile.flush()
        finally:
            try:
                conn.close()
            except OSError:
                pass

    def _call_upstream_json(
        self,
        path: str,
        payload: dict[str, Any],
        auth_headers: dict[str, str],
    ) -> tuple[int, dict[str, Any] | str, str]:
        gateway: PluginGateway = self.server.gateway  # type: ignore[attr-defined]
        conn, base_path = _open_upstream(gateway.upstream_url, timeout=600.0)
        try:
            raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            headers = {
                "Content-Type": "application/json",
                "Content-Length": str(len(raw)),
                **auth_headers,
            }
            conn.request("POST", base_path + path, body=raw, headers=headers)
            resp = conn.getresponse()
            data = resp.read()
            ctype = resp.getheader("Content-Type", "application/json")
            text = data.decode("utf-8", errors="replace")
            if resp.status == 200:
                return resp.status, json.loads(text), ctype
            return resp.status, text, ctype
        finally:
            try:
                conn.close()
            except OSError:
                pass

    def _send_synthetic_sse(self, completion: dict[str, Any], diag: dict[str, Any]) -> None:
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "close")
        self.send_header("X-KVMem-Session-Id", str(diag.get("session_id", "")))
        self.send_header("X-KVMem-Plugin-Mode", "live-compact-l1")
        self.end_headers()

        choices = completion.get("choices") or []
        first = choices[0] if choices and isinstance(choices[0], dict) else {}
        msg = first.get("message") if isinstance(first.get("message"), dict) else {}
        delta: dict[str, Any] = {"role": "assistant"}
        if msg.get("reasoning_content"):
            delta["reasoning_content"] = msg["reasoning_content"]
        if msg.get("content") is not None:
            delta["content"] = msg["content"]
        if msg.get("tool_calls"):
            indexed_calls = []
            for idx, tc in enumerate(msg["tool_calls"]):
                if isinstance(tc, dict) and "index" not in tc:
                    indexed_calls.append({"index": idx, **tc})
                else:
                    indexed_calls.append(tc)
            delta["tool_calls"] = indexed_calls

        chunk1 = {
            "id": completion.get("id") or "chatcmpl-kvmem-lc",
            "object": "chat.completion.chunk",
            "created": completion.get("created") or int(time.time()),
            "model": completion.get("model") or "kvmem-local",
            "choices": [{
                "index": 0,
                "delta": delta,
                "finish_reason": first.get("finish_reason") or "stop",
            }],
        }
        self.wfile.write(f"data: {json.dumps(chunk1, ensure_ascii=False)}\n\n".encode("utf-8"))
        if completion.get("usage"):
            chunk2 = {
                "id": chunk1["id"],
                "object": "chat.completion.chunk",
                "created": chunk1["created"],
                "model": chunk1["model"],
                "choices": [],
                "usage": completion["usage"],
                "kvmem_live_compact": diag,
            }
            self.wfile.write(f"data: {json.dumps(chunk2, ensure_ascii=False)}\n\n".encode("utf-8"))
        self.wfile.write(b"data: [DONE]\n\n")
        self.wfile.flush()

    @staticmethod
    def _skydive_passthrough_reason(headers: dict[str, str], body: dict[str, Any]) -> str | None:
        """Bypass L1 buffering/rewriting for Skydive / KV-Dive full-duplex requests.
        These require zero-buffering SSE, <1ms /v1/kv/interrupt, and unmodified pinned prefixes."""
        if body.get("prefill_only"):
            return "skydive-prefill-only"
        if body.get("kv_pin"):
            return "skydive-kv-pin"
        prio = str(body.get("kv_priority") or "").strip().lower()
        if prio in ("interrupt", "background"):
            return f"skydive-priority-{prio}"
        tenant = str(body.get("kv_tenant") or "").strip().lower()
        if tenant in ("fast", "background"):
            return f"skydive-tenant-{tenant}"
        cache_key = str(body.get("prompt_cache_key") or body.get("promptCacheKey") or "").strip()
        if not cache_key:
            for hk, hv in headers.items():
                if hk.lower() == "x-kv-cache-key":
                    cache_key = str(hv or "").strip()
                    break
        if cache_key.lower().startswith("dive-"):
            return "skydive-lane-passthrough"
        return None

    def _handle_chat_completions(self) -> None:
        gateway: PluginGateway = self.server.gateway  # type: ignore[attr-defined]
        auth_headers = {
            k: v for k, v in self.headers.items()
            if k.lower() in ("authorization", "x-api-key", "x-kv-cache-key")
        }
        gateway.probe_props_once(auth_headers)

        raw_body = self._read_body()
        try:
            body = json.loads(raw_body.decode("utf-8"))
        except Exception:
            self._send_json(400, {"error": {"message": "Invalid JSON body"}})
            return
        if not isinstance(body, dict):
            self._send_json(400, {"error": {"message": "Request body must be a JSON object"}})
            return

        session_id = derive_session_id(dict(self.headers.items()), body)
        skydive_reason = self._skydive_passthrough_reason(dict(self.headers.items()), body)
        if not skydive_reason and self.headers.get("X-KVMem-L1", "").strip().lower() == "off":
            skydive_reason = "l1-bypass"
        if skydive_reason:
            self._proxy_passthrough(
                "POST",
                "/v1/chat/completions",
                raw_body,
                extra_response_headers={
                    "X-KVMem-Session-Id": session_id,
                    "X-KVMem-Plugin-Mode": skydive_reason,
                },
            )
            return
        # An inferred owner can cover multiple concurrent branches. Only one
        # request may update its retained history, never serialize upstream work.
        with gateway._session_lock:
            isolated = session_id in gateway._active_sessions
            if not isolated:
                gateway._active_sessions.add(session_id)
        try:
            self._run_chat(body, raw_body, auth_headers, session_id, isolated)
        finally:
            if not isolated:
                with gateway._session_lock:
                    gateway._active_sessions.remove(session_id)

    def _run_chat(
        self, body: dict[str, Any], raw_body: bytes, auth_headers: dict[str, str], session_id: str, isolated: bool
    ) -> None:
        gateway: PluginGateway = self.server.gateway  # type: ignore[attr-defined]
        model = str(body.get("model") or "kvmem-local")
        want_stream = bool(body.get("stream"))
        ctx: dict[str, Any] = {
            "session_id": session_id,
            "model": model,
            "headers": dict(self.headers.items()),
            "isolated": isolated,
            "completion_limit": body.get("max_completion_tokens") or body.get("max_tokens"),
            "messages": list(body.get("messages")) if isinstance(body.get("messages"), list) else [],
            "tools": list(body.get("tools")) if isinstance(body.get("tools"), list) else [],
            "internal_round": 0,
            "state": {},
        }

        rounds: list[dict[str, Any] | None] = []
        last_completion: dict[str, Any] | None = None
        last_diagnostics: dict[str, Any] = {}

        while ctx["internal_round"] <= MAX_INTERNAL_TOOL_ROUNDS:
            before = gateway.runner.before_request(ctx)
            if before.get("stand_down"):
                self._proxy_passthrough(
                    "POST",
                    "/v1/chat/completions",
                    raw_body,
                    extra_response_headers={
                        "X-KVMem-Session-Id": session_id,
                        "X-KVMem-Plugin-Mode": "stand-down-passthrough",
                    },
                )
                return

            if before.get("deferred_passthrough") and ctx["internal_round"] == 0:
                self._proxy_passthrough(
                    "POST",
                    "/v1/chat/completions",
                    raw_body,
                    extra_response_headers={
                        "X-KVMem-Session-Id": session_id,
                        "X-KVMem-Plugin-Mode": "adaptive-deferred-passthrough",
                    },
                )
                return

            last_diagnostics = before.get("diagnostics") or {}
            upstream_payload = dict(body)
            upstream_payload["messages"] = ctx["messages"]
            upstream_payload["stream"] = False
            if ctx["tools"]:
                if ctx["internal_round"] >= MAX_INTERNAL_TOOL_ROUNDS:
                    # On the final allowed internal round, strip internal virtual tools so
                    # the model cannot emit live_compact_context and leak it to the client.
                    filtered_tools = [
                        t for t in ctx["tools"]
                        if not (
                            isinstance(t, dict)
                            and isinstance(t.get("function"), dict)
                            and t["function"].get("name") == "live_compact_context"
                        )
                    ]
                    # Only the outgoing copy receives this instruction, never the session prefix.
                    if len(filtered_tools) < len(ctx["tools"]):
                        reminder = (
                            "Internal archive recall is exhausted. Do not call live_compact_context "
                            "or print tool markup. Use the evidence already returned. "
                            "Follow the requested answer format. If evidence is insufficient, "
                            "state the limitation rather than inventing details."
                        )
                        if filtered_tools:
                            reminder += " Other client tools remain available."
                        upstream_payload["messages"] = [
                            *ctx["messages"], {"role": "user", "content": reminder}
                        ]
                    if filtered_tools:
                        upstream_payload["tools"] = filtered_tools
                    else:
                        upstream_payload.pop("tools", None)
                        upstream_payload.pop("tool_choice", None)
                        upstream_payload.pop("parallel_tool_calls", None)
                else:
                    upstream_payload["tools"] = ctx["tools"]

            try:
                status, result, ctype = self._call_upstream_json("/v1/chat/completions", upstream_payload, auth_headers)
            except (OSError, http.client.HTTPException, ValueError):
                if not isolated:
                    gateway.runner.on_abort(session_id)
                raise
            if status != 200 or not isinstance(result, dict):
                if not isolated:
                    gateway.runner.on_abort(session_id)
                raw_err = result.encode("utf-8") if isinstance(result, str) else json.dumps(result).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(raw_err)))
                self.send_header("Connection", "close")
                self.end_headers()
                self.wfile.write(raw_err)
                return

            last_completion = result
            rounds.append(result.get("usage") if isinstance(result.get("usage"), dict) else None)
            choices = result.get("choices") or []
            first = choices[0] if choices and isinstance(choices[0], dict) else {}
            assistant_msg = first.get("message") if isinstance(first.get("message"), dict) else {"role": "assistant", "content": ""}
            tool_calls = assistant_msg.get("tool_calls") if isinstance(assistant_msg.get("tool_calls"), list) else []

            def _is_virtual_lc(tc: Any) -> bool:
                fn = tc.get("function") if isinstance(tc, dict) else None
                return isinstance(fn, dict) and fn.get("name") == "live_compact_context"

            all_virtual = bool(tool_calls) and all(_is_virtual_lc(tc) for tc in tool_calls)
            has_virtual = bool(tool_calls) and any(_is_virtual_lc(tc) for tc in tool_calls)
            if has_virtual and not all_virtual:
                # Parallel mixed tool calls (real client tools + virtual live_compact_context):
                # strip the virtual calls before persisting/returning so client & session stay in sync.
                real_only = [tc for tc in tool_calls if not _is_virtual_lc(tc)]
                assistant_msg["tool_calls"] = real_only
                tool_calls = real_only

            gateway.runner.after_response(ctx, assistant_msg, result.get("usage"))

            if all_virtual and ctx["internal_round"] < MAX_INTERNAL_TOOL_ROUNDS:
                handled_count = 0
                had_error = False
                for tc in tool_calls:
                    tool_res = gateway.runner.on_tool_call(ctx, tc)
                    if tool_res.get("handled"):
                        handled_count += 1
                        if tool_res.get("is_error"):
                            had_error = True
                if handled_count > 0 and handled_count == len(tool_calls) and not (had_error and ctx["state"].get("failed_once")):
                    if had_error:
                        ctx["state"]["failed_once"] = True
                    ctx["internal_round"] += 1
                    continue

            if all_virtual:
                # A backend may request the private tool even after tool removal.
                # Never expose its call or keep the incomplete exchange for retries.
                if not isolated:
                    gateway.runner.on_abort(session_id)
                self._send_json(502, {"error": {"message": "Internal archive recall could not complete."}})
                return

            usage_summary = summarize_usage(rounds)
            if usage_summary["usage"]:
                last_completion["usage"] = usage_summary["usage"]
            lc_diag = last_diagnostics.get("live-compact") or {}
            diag = {
                "usage_complete": usage_summary["usage_complete"],
                "upstream_calls": usage_summary["upstream_calls"],
                "session_id": session_id,
                **lc_diag,
                "internal_tool_rounds": ctx["internal_round"],
                "plugins": list(last_diagnostics.keys()),
            }
            if want_stream:
                self._send_synthetic_sse(last_completion, diag)
            else:
                last_completion["kvmem_live_compact"] = diag
                self._send_json(
                    200,
                    last_completion,
                    extra_headers={
                        "X-KVMem-Session-Id": session_id,
                        "X-KVMem-Plugin-Mode": "live-compact-l1",
                    },
                )
            return

        if last_completion is not None:
            self._send_json(200, last_completion, extra_headers={"X-KVMem-Session-Id": session_id})

    def _dispatch(self, method: str) -> None:
        gateway: PluginGateway = self.server.gateway  # type: ignore[attr-defined]
        parsed = urlsplit(self.path)
        try:
            if method == "GET" and parsed.path in ("/api/plugins/status", "/live-compact/status"):
                auth_headers = {
                    k: v for k, v in self.headers.items()
                    if k.lower() in ("authorization", "x-api-key")
                }
                gateway.probe_props_once(auth_headers)
                self._send_json(200, gateway.status())
                return
            if method == "POST" and parsed.path == "/v1/chat/completions":
                self._handle_chat_completions()
                return
            body = None if method in ("GET", "HEAD", "DELETE") else self._read_body()
            self._proxy_passthrough(method, self.path, body)
        except ValueError as exc:
            self._send_json(400, {"error": {"message": str(exc)}})
        except (OSError, http.client.HTTPException) as exc:
            self._send_json(502, {"error": {"message": f"KVMem plugin gateway error: {exc}"}})

    def do_GET(self) -> None:
        self._dispatch("GET")

    def do_HEAD(self) -> None:
        self._dispatch("HEAD")

    def do_POST(self) -> None:
        self._dispatch("POST")

    def do_PUT(self) -> None:
        self._dispatch("PUT")

    def do_PATCH(self) -> None:
        self._dispatch("PATCH")

    def do_DELETE(self) -> None:
        self._dispatch("DELETE")

    def do_OPTIONS(self) -> None:
        self._dispatch("OPTIONS")


class PluginGateway:
    """Managed threaded HTTP gateway wrapping a single upstream KVMem worker."""

    def __init__(
        self,
        *,
        listen_host: str,
        listen_port: int,
        upstream_url: str,
        runner: PluginRunner,
        api_key: str = "",
    ) -> None:
        self.listen_host = listen_host
        self.listen_port = int(listen_port)
        self.upstream_url = upstream_url.rstrip("/")
        self.runner = runner
        self.api_key = api_key
        self._probed = False
        self._probe_lock = threading.Lock()
        self._session_lock = threading.Lock()
        self._active_sessions: set[str] = set()
        self._server: _GatewayThreadingServer | None = None
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        if self._server is not None:
            return
        self._server = _GatewayThreadingServer((self.listen_host, self.listen_port), _PluginGatewayHandler, self)
        self.listen_port = int(self._server.server_address[1])
        self._thread = threading.Thread(target=self._server.serve_forever, kwargs={"poll_interval": 0.25}, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        server = self._server
        thread = self._thread
        self._server = None
        self._thread = None
        if server is not None:
            try:
                server.shutdown()
            except OSError:
                pass
            try:
                server.server_close()
            except OSError:
                pass
        if thread is not None and thread.is_alive():
            thread.join(timeout=3.0)
        self.runner.close()

    def probe_props_once(self, auth_headers: dict[str, str] | None = None) -> None:
        if self._probed:
            return
        with self._probe_lock:
            if self._probed:
                return
            conn = None
            try:
                conn, base_path = _open_upstream(self.upstream_url, timeout=2.0)
                headers = dict(auth_headers or {})
                if self.api_key and "Authorization" not in headers and "authorization" not in headers:
                    headers["Authorization"] = f"Bearer {self.api_key}"
                conn.request("GET", base_path + "/props", headers=headers)
                resp = conn.getresponse()
                if resp.status == 200:
                    props = json.loads(resp.read().decode("utf-8", errors="replace"))
                    if isinstance(props, dict):
                        self.runner.on_props(props)
                        self._probed = True
            except (OSError, ValueError, http.client.HTTPException):
                # Upstream worker may still be loading; retry on next request.
                pass
            finally:
                if conn is not None:
                    try:
                        conn.close()
                    except OSError:
                        pass

    def status(self) -> dict[str, Any]:
        return {
            "enabled": True,
            "listen_host": self.listen_host,
            "listen_port": self.listen_port,
            "upstream_url": self.upstream_url,
            "active_plugins": self.runner.active_ids,
            "plugins": self.runner.get_status(),
        }


def find_free_loopback_port(exclude: set[int] | None = None) -> int:
    excluded = set(exclude or ())
    for _ in range(32):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.bind(("127.0.0.1", 0))
            port = int(sock.getsockname()[1])
        if port not in excluded:
            return port
    raise RuntimeError("Could not allocate a free loopback port for KVMem plugin upstream")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="KVMem Pure-Python Plugin Gateway (L1-only Live Compact)")
    parser.add_argument("--upstream", default="http://127.0.0.1:18201", help="Upstream KVMem server URL")
    parser.add_argument("--host", default="127.0.0.1", help="Gateway listen host")
    parser.add_argument("--port", type=int, default=18200, help="Gateway listen port")
    parser.add_argument("--no-budget-guard", action="store_true", help="Disable KVMem /props budget guard")
    parser.add_argument("--no-adaptive-l1", action="store_true", help="Always inject live_compact_context tool")
    parser.add_argument("--api-key", default="", help="Optional Bearer token for probing /props")
    args = parser.parse_args(argv)

    plugin = LiveCompactL1Plugin(
        kvmem_budget_guard=not args.no_budget_guard,
        adaptive_l1=not args.no_adaptive_l1,
    )
    runner = PluginRunner([plugin])
    gateway = PluginGateway(
        listen_host=args.host,
        listen_port=args.port,
        upstream_url=args.upstream,
        runner=runner,
        api_key=args.api_key,
    )
    gateway.start()
    gateway.probe_props_once()
    print(
        f"[kvmem-plugin-gateway] listening on http://{args.host}:{gateway.listen_port} -> {args.upstream} "
        f"| plugins={','.join(runner.active_ids)} | budget_guard={not args.no_budget_guard}",
        flush=True,
    )
    try:
        while True:
            time.sleep(3600)
    except KeyboardInterrupt:
        pass
    finally:
        gateway.stop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
