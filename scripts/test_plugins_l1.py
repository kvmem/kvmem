"""End-to-end tests for KVMem's pure-Python L1-only plugin runner & HTTP gateway."""
from __future__ import annotations

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import sys
import threading
import unittest
import urllib.error
import urllib.request

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from launcher.config import normalize
from plugins import PLUGIN_CATALOG, PluginRunner, build_plugin_runner, enabled_plugin_ids
from plugins.gateway import PluginGateway, find_free_loopback_port
from plugins.live_compact import LiveCompactL1Plugin
from plugins.usage import summarize_usage


def _http_json(url: str, method: str = "GET", payload: dict | None = None, headers: dict | None = None):
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    req_headers = {"Content-Type": "application/json"} if data is not None else {}
    if headers:
        req_headers.update(headers)
    req = urllib.request.Request(url, data=data, headers=req_headers, method=method)
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(req, timeout=10) as resp:
        return resp.status, dict(resp.headers.items()), json.loads(resp.read().decode("utf-8"))


def _http_raw(url: str, method: str = "GET", payload: dict | None = None, headers: dict | None = None):
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    req_headers = {"Content-Type": "application/json"} if data is not None else {}
    if headers:
        req_headers.update(headers)
    req = urllib.request.Request(url, data=data, headers=req_headers, method=method)
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(req, timeout=10) as resp:
        return resp.status, dict(resp.headers.items()), resp.read().decode("utf-8")


class _MockUpstreamServer:
    def __init__(self, chat_handler):
        self.chat_handler = chat_handler
        self.received_requests: list[dict] = []
        self.received_auth: list[str | None] = []

        outer = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format, *args):  # noqa: A002
                return

            def _send_json(self, code: int, obj: dict):
                raw = json.dumps(obj).encode("utf-8")
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.send_header("Connection", "close")
                self.end_headers()
                self.wfile.write(raw)

            def do_GET(self):
                outer.received_auth.append(self.headers.get("Authorization"))
                if self.path == "/health":
                    self._send_json(200, {"status": "ok"})
                elif self.path == "/props":
                    self._send_json(200, {
                        "kvmem": {"budget_tokens": 28672, "reserve_tokens": 2048},
                        "default_generation_settings": {"n_ctx": 131072},
                    })
                elif self.path == "/api/monitor/snapshot":
                    self._send_json(200, {"schema_version": 1, "active": [], "recent": []})
                else:
                    self._send_json(404, {"error": "not found"})

            def do_POST(self):
                outer.received_auth.append(self.headers.get("Authorization"))
                length = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(length).decode("utf-8"))
                outer.received_requests.append(body)
                if body.get("stream"):
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Connection", "close")
                    self.end_headers()
                    for chunk in outer.chat_handler(body):
                        self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode("utf-8"))
                        self.wfile.flush()
                    self.wfile.write(b"data: [DONE]\n\n")
                    self.wfile.flush()
                    return
                resp = outer.chat_handler(body)
                self._send_json(200, resp)

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.port = int(self.server.server_address[1])
        self.thread = threading.Thread(target=self.server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
        self.thread.start()

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    def close(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=2.0)


class TestKVMemPluginsL1(unittest.TestCase):
    def test_config_default_off_and_validation(self):
        base = {"schema_version": 1, "parameters": {"Backend": "ninfer"}}
        clean = normalize(base, ("ninfer", "llamacpp", "polystrata", "radiance"))
        self.assertEqual(enabled_plugin_ids(clean["parameters"]), [])
        self.assertIsNone(build_plugin_runner(clean["parameters"]))
        self.assertFalse(PLUGIN_CATALOG[0]["default_enabled"])

        enabled = {
            "schema_version": 1,
            "parameters": {
                "Backend": "polystrata",
                "PluginLiveCompact": True,
                "PluginLiveCompactBudgetGuard": False,
            },
        }
        clean_on = normalize(enabled, ("ninfer", "llamacpp", "polystrata", "radiance"))
        self.assertEqual(enabled_plugin_ids(clean_on["parameters"]), ["live-compact"])
        runner = build_plugin_runner(clean_on["parameters"])
        self.assertIsNotNone(runner)
        self.assertEqual(runner.active_ids, ["live-compact"])

        with self.assertRaises(ValueError):
            normalize(
                {"schema_version": 1, "parameters": {"Backend": "ninfer", "PluginLiveCompact": "yes"}},
                ("ninfer",),
            )

    def test_usage_aggregation(self):
        summary = summarize_usage([
            {"prompt_tokens": 1000, "completion_tokens": 40, "prompt_cache_hit_tokens": 700},
            {"prompt_tokens": 1200, "completion_tokens": 60, "prompt_cache_hit_tokens": 1000},
        ])
        self.assertTrue(summary["usage_complete"])
        self.assertEqual(summary["upstream_calls"], 2)
        self.assertEqual(summary["usage"]["prompt_tokens"], 2200)
        self.assertEqual(summary["usage"]["completion_tokens"], 100)
        self.assertEqual(summary["usage"]["total_tokens"], 2300)
        self.assertEqual(summary["usage"]["prompt_cache_hit_tokens"], 1700)
        self.assertEqual(summary["usage"]["prompt_cache_miss_tokens"], 500)

    def test_gateway_adaptive_deferred_and_stand_down_and_passthrough(self):
        def handler(body):
            if body.get("stream"):
                return [
                    {"id": "c1", "object": "chat.completion.chunk", "choices": [{"index": 0, "delta": {"role": "assistant", "content": "hi "}, "finish_reason": None}]},
                    {"id": "c1", "object": "chat.completion.chunk", "choices": [{"index": 0, "delta": {"content": "there"}, "finish_reason": "stop"}]},
                ]
            return {
                "id": "cmpl-1",
                "object": "chat.completion",
                "model": body.get("model", "test"),
                "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 12, "completion_tokens": 2, "prompt_cache_hit_tokens": 0},
            }

        upstream = _MockUpstreamServer(handler)
        gateway = PluginGateway(
            listen_host="127.0.0.1",
            listen_port=find_free_loopback_port(),
            upstream_url=upstream.url,
            runner=PluginRunner([LiveCompactL1Plugin()]),
        )
        gateway.start()
        try:
            base = f"http://127.0.0.1:{gateway.listen_port}"
            # 1) Non-chat route & auth forwarding
            code, _, health = _http_json(base + "/health", headers={"Authorization": "Bearer secret-123"})
            self.assertEqual(code, 200)
            self.assertEqual(health["status"], "ok")
            self.assertIn("Bearer secret-123", upstream.received_auth)

            # 2) Short streaming chat -> adaptive deferred passthrough (zero tool injection, live SSE)
            code, hdrs, sse_text = _http_raw(
                base + "/v1/chat/completions",
                method="POST",
                payload={"model": "glimmer", "stream": True, "messages": [{"role": "user", "content": "hello"}]},
            )
            self.assertEqual(code, 200)
            self.assertEqual(hdrs.get("X-KVMem-Plugin-Mode"), "adaptive-deferred-passthrough")
            self.assertIn("hi ", sse_text)
            self.assertIn("there", sse_text)
            self.assertIn("[DONE]", sse_text)
            self.assertNotIn("tools", upstream.received_requests[-1])

            # 3) Client already running live_compact_context -> Auto Stand-Down
            code, hdrs, resp = _http_json(
                base + "/v1/chat/completions",
                method="POST",
                payload={
                    "model": "glimmer",
                    "messages": [{"role": "user", "content": "check [shadow:ingress:existing_1]"}],
                    "tools": [{"type": "function", "function": {"name": "live_compact_context"}}],
                },
            )
            self.assertEqual(code, 200)
            self.assertEqual(hdrs.get("X-KVMem-Plugin-Mode"), "stand-down-passthrough")
            self.assertEqual(resp["choices"][0]["message"]["content"], "ok")
        finally:
            gateway.stop()
            upstream.close()

    def test_l1_offload_highlights_shadow_recall_and_isolation(self):
        big_lines = [f"INFO 2026-12-29 12:00:{i % 60:02d} worker={i % 4} status=ok latency_ms=12 payload=chunk-{i:04d}" for i in range(1, 1050)]
        big_lines[249] = "CRITICAL payment_gateway timeout_ms=9800 SECRET_NEEDLE=TOKEN-99421"
        big_lines[255] = "FAILED tests/test_cli.py::test_env_flags"
        big_lines[256] = "E   AssertionError: assert '--strict' == '--relaxed'"
        big_payload = "\n".join(big_lines)

        call_counter = {"n": 0}

        def handler(body):
            call_counter["n"] += 1
            msgs = body["messages"]
            # Verify L1-only schema: only read & grep_all, never fold/replace
            tools = body.get("tools") or []
            lc_tool = next((t for t in tools if t.get("function", {}).get("name") == "live_compact_context"), None)
            self.assertIsNotNone(lc_tool)
            self.assertEqual(lc_tool["function"]["parameters"]["properties"]["action"]["enum"], ["read", "grep_all"])

            # Round 1: verify offload preview + critical highlight + failing-test excerpt, then issue shadow read
            if call_counter["n"] == 1:
                tool_msg = next(m for m in msgs if m["role"] == "tool")
                self.assertIn("[shadow:ingress:call_big_1]", tool_msg["content"])
                self.assertIn("CRITICAL payment_gateway", tool_msg["content"])
                self.assertIn("FAILED tests/test_cli.py::test_env_flags", tool_msg["content"])
                self.assertLess(len(tool_msg["content"]), len(big_payload) // 2)
                return {
                    "id": "cmpl-r1",
                    "object": "chat.completion",
                    "model": body["model"],
                    "choices": [{
                        "index": 0,
                        "message": {
                            "role": "assistant",
                            "content": None,
                            "tool_calls": [{
                                "id": "lc_read_1",
                                "type": "function",
                                "function": {
                                    "name": "live_compact_context",
                                    "arguments": json.dumps({
                                        "action": "read",
                                        "target": "ingress:call_big_1",
                                        "query": "SECRET_NEEDLE",
                                    }),
                                },
                            }],
                        },
                        "finish_reason": "tool_calls",
                    }],
                    "usage": {"prompt_tokens": 1500, "completion_tokens": 25, "prompt_cache_hit_tokens": 900},
                }

            # Round 2: verify exact recalled line reached the model, then issue grep_all
            if call_counter["n"] == 2:
                lc_res = msgs[-1]
                self.assertEqual(lc_res["role"], "tool")
                self.assertEqual(lc_res["name"], "live_compact_context")
                parsed = json.loads(lc_res["content"])
                self.assertIn("TOKEN-99421", parsed["content"])
                return {
                    "id": "cmpl-r2",
                    "object": "chat.completion",
                    "model": body["model"],
                    "choices": [{
                        "index": 0,
                        "message": {
                            "role": "assistant",
                            "content": None,
                            "tool_calls": [{
                                "id": "lc_grep_1",
                                "type": "function",
                                "function": {
                                    "name": "live_compact_context",
                                    "arguments": json.dumps({"action": "grep_all", "query": "SECRET_NEEDLE"}),
                                },
                            }],
                        },
                        "finish_reason": "tool_calls",
                    }],
                    "usage": {"prompt_tokens": 1700, "completion_tokens": 20, "prompt_cache_hit_tokens": 1500},
                }

            # Round 3: verify grep_all exact match count, then return final answer
            grep_res = json.loads(msgs[-1]["content"])
            self.assertEqual(grep_res["grand_total_matches"], 1)
            return {
                "id": "cmpl-r3",
                "object": "chat.completion",
                "model": body["model"],
                "choices": [{
                    "index": 0,
                    "message": {"role": "assistant", "content": "Found TOKEN-99421 on line 250."},
                    "finish_reason": "stop",
                }],
                "usage": {"prompt_tokens": 1900, "completion_tokens": 15, "prompt_cache_hit_tokens": 1700},
            }

        upstream = _MockUpstreamServer(handler)
        plugin = LiveCompactL1Plugin(kvmem_budget_guard=True, adaptive_l1=True, enhanced_ingress=True)
        gateway = PluginGateway(
            listen_host="127.0.0.1",
            listen_port=find_free_loopback_port(),
            upstream_url=upstream.url,
            runner=PluginRunner([plugin]),
        )
        gateway.start()
        try:
            base = f"http://127.0.0.1:{gateway.listen_port}"
            req_payload = {
                "model": "glimmer",
                "messages": [
                    {"role": "system", "content": "You are a coding assistant."},
                    {"role": "user", "content": "Find the secret token in the logs."},
                    {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [{
                            "id": "call_big_1",
                            "type": "function",
                            "function": {"name": "shell", "arguments": "{\"cmd\":\"cat app.log\"}"},
                        }],
                    },
                    {"role": "tool", "tool_call_id": "call_big_1", "name": "shell", "content": big_payload},
                ],
            }
            code, hdrs, resp = _http_json(
                base + "/v1/chat/completions",
                method="POST",
                payload=req_payload,
                headers={"X-Session-Id": "sess-alpha"},
            )
            self.assertEqual(code, 200)
            self.assertEqual(hdrs.get("X-KVMem-Plugin-Mode"), "live-compact-l1")
            self.assertEqual(resp["choices"][0]["message"]["content"], "Found TOKEN-99421 on line 250.")
            # Verify full-chain usage sums all 3 upstream calls
            self.assertEqual(resp["usage"]["prompt_tokens"], 1500 + 1700 + 1900)
            self.assertEqual(resp["usage"]["completion_tokens"], 25 + 20 + 15)
            self.assertEqual(resp["usage"]["prompt_cache_hit_tokens"], 900 + 1500 + 1700)
            self.assertEqual(resp["kvmem_live_compact"]["upstream_calls"], 3)
            self.assertEqual(resp["kvmem_live_compact"]["internal_tool_rounds"], 2)

            # Verify live telemetry endpoint
            code, _, status = _http_json(base + "/api/plugins/status")
            self.assertEqual(code, 200)
            self.assertTrue(status["enabled"])
            lc = status["plugins"]["live-compact"]
            self.assertEqual(lc["layer"], "L1")
            self.assertEqual(lc["kvmem_budget"], 28672)
            self.assertEqual(lc["kvmem_reserve"], 2048)
            self.assertEqual(lc["total_offloads"], 1)
            self.assertEqual(lc["total_recalls"], 2)
            self.assertGreater(lc["total_saved_tokens"], 2000)

            # Verify session isolation: sess-beta cannot read sess-alpha's archive
            ctx_beta = {"session_id": "sess-beta", "internal_round": 0, "messages": [], "tools": [], "state": {}}
            res = plugin.on_tool_call(
                ctx_beta,
                {"id": "tc_cross", "function": {"name": "live_compact_context", "arguments": json.dumps({"action": "read", "target": "ingress:call_big_1"})}},
            )
            self.assertTrue(res["handled"])
            self.assertTrue(res["is_error"])
            self.assertIn("Archive not found", res["content"])

            # Verify unsupported L3 fold action is cleanly rejected
            res_fold = plugin.on_tool_call(
                {"session_id": "sess-alpha", "internal_round": 0, "messages": [], "tools": [], "state": {}},
                {"id": "tc_fold", "function": {"name": "live_compact_context", "arguments": json.dumps({"action": "fold", "changes": []})}},
            )
            self.assertTrue(res_fold["handled"])
            self.assertTrue(res_fold["is_error"])
            self.assertIn("Unsupported L1 action", res_fold["content"])
        finally:
            gateway.stop()
            upstream.close()

    def test_after_response_indexes_tool_calls_and_strips_reasoning(self):
        # Huge initial scan (>= 65% of 32K budget) triggers L1 offload, while a subsequent
        # focused read_file (<= 12 KB) must stay verbatim and reasoning_content must be stripped.
        big_scan = "\n".join(f"line {i}: {'x' * 110}" for i in range(720))
        focused_read = "\n".join(f"{i:03d} def fn_{i}(a, b): return a + b  # focused code" for i in range(1, 180))
        self.assertGreater(len(focused_read), 5000)
        self.assertLessEqual(len(focused_read), 12000)

        seen_turn2_msgs: list[dict] = []

        def handler(body):
            msgs = body["messages"]
            if len(msgs) <= 4:
                return {
                    "id": "cmpl-t1",
                    "object": "chat.completion",
                    "model": body["model"],
                    "choices": [{
                        "index": 0,
                        "message": {
                            "role": "assistant",
                            "content": None,
                            "reasoning_content": "Internal chain-of-thought that must NOT pollute persisted history.",
                            "tool_calls": [{
                                "id": "call_read_1",
                                "type": "function",
                                "function": {"name": "read_file", "arguments": "{\"path\":\"app.py\",\"start\":1}"},
                            }],
                        },
                        "finish_reason": "tool_calls",
                    }],
                    "usage": {"prompt_tokens": 1200, "completion_tokens": 60, "prompt_cache_hit_tokens": 0},
                }
            seen_turn2_msgs.extend(msgs)
            return {
                "id": "cmpl-t2",
                "object": "chat.completion",
                "model": body["model"],
                "choices": [{
                    "index": 0,
                    "message": {"role": "assistant", "content": "Applied fix cleanly."},
                    "finish_reason": "stop",
                }],
                "usage": {"prompt_tokens": 2600, "completion_tokens": 12, "prompt_cache_hit_tokens": 1200},
            }

        upstream = _MockUpstreamServer(handler)
        plugin = LiveCompactL1Plugin(kvmem_budget=32768, kvmem_reserve=4096, kvmem_budget_guard=True)
        gateway = PluginGateway(
            listen_host="127.0.0.1",
            listen_port=find_free_loopback_port(),
            upstream_url=upstream.url,
            runner=PluginRunner([plugin]),
        )
        gateway.start()
        try:
            base = f"http://127.0.0.1:{gateway.listen_port}"
            msgs = [
                {"role": "system", "content": "Fix bug."},
                {"role": "user", "content": "Repair app.py"},
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [{"id": "scan_1", "type": "function", "function": {"name": "bash", "arguments": "{}"}}],
                },
                {"role": "tool", "tool_call_id": "scan_1", "name": "bash", "content": big_scan},
            ]
            # Turn 1: client still receives reasoning_content intact
            code, _, resp1 = _http_json(
                base + "/v1/chat/completions",
                method="POST",
                payload={"model": "qwen4", "messages": msgs},
                headers={"X-Session-Id": "sess-q4"},
            )
            self.assertEqual(code, 200)
            self.assertIn("chain-of-thought", resp1["choices"][0]["message"]["reasoning_content"])

            # Turn 2: client appends assistant + tool result WITHOUT explicit "name" field (OpenAI standard)
            msgs.append({
                "role": "assistant",
                "content": None,
                "tool_calls": resp1["choices"][0]["message"]["tool_calls"],
            })
            msgs.append({"role": "tool", "tool_call_id": "call_read_1", "content": focused_read})
            code, _, resp2 = _http_json(
                base + "/v1/chat/completions",
                method="POST",
                payload={"model": "qwen4", "messages": msgs},
                headers={"X-Session-Id": "sess-q4"},
            )
            self.assertEqual(code, 200)
            self.assertEqual(resp2["choices"][0]["message"]["content"], "Applied fix cleanly.")

            # 1) Persisted assistant history must NOT carry reasoning_content across turns
            assistant_msgs = [m for m in seen_turn2_msgs if m.get("role") == "assistant"]
            for am in assistant_msgs:
                self.assertNotIn("reasoning_content", am)
                self.assertNotIn("reasoning", am)

            # 2) Focused read_file output (<= 12 KB) must be preserved verbatim, NOT offloaded as "shell"
            read_tool_msg = next(m for m in seen_turn2_msgs if m.get("tool_call_id") == "call_read_1")
            self.assertEqual(read_tool_msg["content"], focused_read)
            self.assertEqual(resp2["kvmem_live_compact"]["ingress_offloads"], 0)

            # 3) Moderate payload (~10K tokens, < 65% of 32K budget) stays inline via adaptive deferred passthrough
            moderate_scan = "\n".join(f"code line {i}: value = {i} * 2" for i in range(1100))
            code, hdrs, _ = _http_json(
                base + "/v1/chat/completions",
                method="POST",
                payload={
                    "model": "qwen4",
                    "messages": [
                        {"role": "system", "content": "Fix bug."},
                        {"role": "user", "content": "Repair mod.py"},
                        {
                            "role": "assistant",
                            "content": None,
                            "tool_calls": [{"id": "mod_scan", "type": "function", "function": {"name": "bash", "arguments": "{}"}}],
                        },
                        {"role": "tool", "tool_call_id": "mod_scan", "name": "bash", "content": moderate_scan},
                    ],
                },
                headers={"X-Session-Id": "sess-q4-moderate"},
            )
            self.assertEqual(code, 200)
            self.assertEqual(hdrs.get("X-KVMem-Plugin-Mode"), "adaptive-deferred-passthrough")
        finally:
            gateway.stop()
            upstream.close()

    def test_protocol_edge_cases_cors_mixed_tools_final_round_sse_concurrency(self):
        from concurrent.futures import ThreadPoolExecutor

        # 1) Session ID stability across turns & no collision on long shared preamble
        from plugins.live_compact import derive_session_id
        shared_sys = "SYS_PREAMBLE " + ("A" * 600)
        shared_env = "<env>os=linux repo=kvmem " + ("B" * 400) + "</env>\n"
        sid_a1 = derive_session_id({}, {"messages": [{"role": "system", "content": shared_sys}, {"role": "user", "content": shared_env + "Task A"}]})
        sid_a2 = derive_session_id({}, {"messages": [{"role": "system", "content": shared_sys}, {"role": "user", "content": shared_env + "Task A"}, {"role": "assistant", "content": "working"}]})
        sid_b1 = derive_session_id({}, {"messages": [{"role": "system", "content": shared_sys}, {"role": "user", "content": shared_env + "Task B"}]})
        self.assertEqual(sid_a1, sid_a2)
        self.assertNotEqual(sid_a1, sid_b1)

        # 2) Mock upstream supporting OPTIONS, mixed parallel tool calls, final-round tool strip,
        #    active-L1 synthetic SSE, malformed args, and concurrent requests.
        final_messages = []
        round_tools_seen: list[list[str]] = []

        def handler(body):
            msgs = body["messages"]
            tools = body.get("tools") or []
            tool_names = [t.get("function", {}).get("name", "") for t in tools if isinstance(t, dict)]
            tag = msgs[0]["content"]

            if tag == "FINAL_ROUND_TEST":
                round_tools_seen.append(tool_names)
                final_messages.append(msgs[-1].get("content") or "")
                if "live_compact_context" in tool_names:
                    return {
                        "id": "cmpl-loop",
                        "object": "chat.completion",
                        "model": body["model"],
                        "choices": [{
                            "index": 0,
                            "message": {
                                "role": "assistant",
                                "content": None,
                                "tool_calls": [{
                                    "id": f"lc_{len(round_tools_seen)}",
                                    "type": "function",
                                    "function": {"name": "live_compact_context", "arguments": json.dumps({"action": "read", "target": "ingress:big1", "offset": 1, "limit": 5})},
                                }],
                            },
                            "finish_reason": "tool_calls",
                        }],
                        "usage": {"prompt_tokens": 500, "completion_tokens": 10},
                    }
                return {
                    "id": "cmpl-done",
                    "object": "chat.completion",
                    "model": body["model"],
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": "Final answer without virtual tool"}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 520, "completion_tokens": 10},
                }

            if tag == "MIXED_TOOL_TEST":
                return {
                    "id": "cmpl-mixed",
                    "object": "chat.completion",
                    "model": body["model"],
                    "choices": [{
                        "index": 0,
                        "message": {
                            "role": "assistant",
                            "content": None,
                            "tool_calls": [
                                {"id": "real_1", "type": "function", "function": {"name": "search", "arguments": "{\"query\":\"foo\"}"}},
                                {"id": "virt_1", "type": "function", "function": {"name": "live_compact_context", "arguments": "{\"action\":\"grep_all\",\"query\":\"foo\"}"}},
                            ],
                        },
                        "finish_reason": "tool_calls",
                    }],
                    "usage": {"prompt_tokens": 600, "completion_tokens": 20},
                }

            # Default echo for synthetic SSE & concurrency
            return {
                "id": "cmpl-echo",
                "object": "chat.completion",
                "model": body["model"],
                "choices": [{"index": 0, "message": {"role": "assistant", "content": f"OK:{tag}"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 400, "completion_tokens": 8, "prompt_cache_hit_tokens": 200},
            }

        upstream = _MockUpstreamServer(handler)
        # Patch mock server to reply 204 to OPTIONS
        def _do_options(self):
            self.send_response(204)
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header("Content-Length", "0")
            self.end_headers()
        upstream.server.RequestHandlerClass.do_OPTIONS = _do_options

        plugin = LiveCompactL1Plugin(kvmem_budget=32768, kvmem_budget_guard=False, adaptive_l1=True)
        gateway = PluginGateway(
            listen_host="127.0.0.1",
            listen_port=find_free_loopback_port(),
            upstream_url=upstream.url,
            runner=PluginRunner([plugin]),
        )
        gateway.start()
        try:
            base = f"http://127.0.0.1:{gateway.listen_port}"
            big_text = "\n".join(f"INFO line {i}: {'y' * 80}" for i in range(400))

            # A) CORS OPTIONS preflight must succeed (204), not 501
            code, hdrs, _ = _http_raw(base + "/v1/chat/completions", method="OPTIONS")
            self.assertEqual(code, 204)
            self.assertEqual(hdrs.get("Access-Control-Allow-Origin"), "*")

            # B) Final internal round must strip live_compact_context so it can never leak
            code, _, resp = _http_json(
                base + "/v1/chat/completions",
                method="POST",
                payload={
                    "model": "test",
                    "messages": [
                        {"role": "system", "content": "FINAL_ROUND_TEST"},
                        {"role": "assistant", "content": None, "tool_calls": [{"id": "big1", "type": "function", "function": {"name": "bash", "arguments": "{}"}}]},
                        {"role": "tool", "tool_call_id": "big1", "name": "bash", "content": big_text},
                    ],
                },
                headers={"X-Session-Id": "sess-final-round"},
            )
            self.assertEqual(code, 200)
            self.assertEqual(resp["choices"][0]["message"]["content"], "Final answer without virtual tool")
            self.assertIn("archive recall is exhausted", final_messages[-1])
            self.assertFalse(any("archive recall is exhausted" in x for x in final_messages[:-1]))
            self.assertEqual(len(round_tools_seen), 4)  # rounds 0, 1, 2 had virtual tool; round 3 stripped it
            self.assertIn("live_compact_context", round_tools_seen[0])
            self.assertNotIn("live_compact_context", round_tools_seen[-1])

            # C) Mixed parallel tool calls must strip virtual live_compact_context cleanly
            code, _, resp_m = _http_json(
                base + "/v1/chat/completions",
                method="POST",
                payload={
                    "model": "test",
                    "tools": [{"type": "function", "function": {"name": "search", "parameters": {"type": "object"}}}],
                    "messages": [
                        {"role": "system", "content": "MIXED_TOOL_TEST"},
                        {"role": "assistant", "content": None, "tool_calls": [{"id": "big2", "type": "function", "function": {"name": "bash", "arguments": "{}"}}]},
                        {"role": "tool", "tool_call_id": "big2", "name": "bash", "content": big_text},
                    ],
                },
                headers={"X-Session-Id": "sess-mixed"},
            )
            self.assertEqual(code, 200)
            returned_tcs = resp_m["choices"][0]["message"]["tool_calls"]
            self.assertEqual([tc["function"]["name"] for tc in returned_tcs], ["search"])

            # D) Active L1 with stream=True must return valid OpenAI synthetic SSE chunks + [DONE]
            code, hdrs, sse = _http_raw(
                base + "/v1/chat/completions",
                method="POST",
                payload={
                    "model": "test",
                    "stream": True,
                    "messages": [
                        {"role": "system", "content": "SSE_ACTIVE"},
                        {"role": "assistant", "content": None, "tool_calls": [{"id": "big3", "type": "function", "function": {"name": "bash", "arguments": "{}"}}]},
                        {"role": "tool", "tool_call_id": "big3", "name": "bash", "content": big_text},
                    ],
                },
                headers={"X-Session-Id": "sess-sse-active"},
            )
            self.assertEqual(code, 200)
            self.assertIn("text/event-stream", hdrs.get("Content-Type", ""))
            self.assertIn("OK:SSE_ACTIVE", sse)
            self.assertIn("data: [DONE]", sse)

            # E) 6 concurrent sessions hitting gateway in parallel without cross-talk or race errors
            def _worker(idx: int) -> str:
                c, _, r = _http_json(
                    base + "/v1/chat/completions",
                    method="POST",
                    payload={
                        "model": "test",
                        "messages": [
                            {"role": "system", "content": f"CONC_{idx}"},
                            {"role": "assistant", "content": None, "tool_calls": [{"id": f"c_{idx}", "type": "function", "function": {"name": "bash", "arguments": "{}"}}]},
                            {"role": "tool", "tool_call_id": f"c_{idx}", "name": "bash", "content": big_text + f"\nNEEDLE_{idx}"},
                        ],
                    },
                    headers={"X-Session-Id": f"sess-conc-{idx}"},
                )
                self.assertEqual(c, 200)
                return r["choices"][0]["message"]["content"]

            with ThreadPoolExecutor(max_workers=6) as pool:
                outs = list(pool.map(_worker, range(6)))
            self.assertEqual(outs, [f"OK:CONC_{i}" for i in range(6)])

            # F) Duplicate recall deduplication + string /props coercion + prefix-rewrite reset
            plugin.on_props({"kvmem": {"budget_tokens": "32768", "reserve_tokens": "4096"}})
            self.assertEqual(plugin.kvmem_budget, 32768)
            self.assertEqual(plugin.kvmem_reserve, 4096)

            dup_ctx = {"session_id": "sess-conc-0", "internal_round": 0, "messages": [], "tools": [], "state": {}}
            tc_dup = {"id": "dup_1", "function": {"name": "live_compact_context", "arguments": json.dumps({"action": "read", "target": "ingress:c_0", "offset": 1, "limit": 5})}}
            r1 = plugin.on_tool_call(dup_ctx, tc_dup)
            r2 = plugin.on_tool_call(dup_ctx, tc_dup)
            self.assertFalse(r1["is_error"])
            self.assertFalse(r2["is_error"])
            self.assertTrue(json.loads(r2["content"]).get("duplicate"))
        finally:
            gateway.stop()
            upstream.close()

    def test_skydive_kvdive_passthrough_preserves_prefill_stream_and_cache_key(self):
        """Skydive / KV-Dive requests (prefill_only, kv_pin, kv_priority=interrupt/background,
        or dive-* lanes) must bypass L1 buffering & rewriting verbatim, while slow-brain
        requests with huge tool outputs still compact and preserve X-KV-Cache-Key."""
        seen: list[dict] = []

        def handler(body):
            seen.append(body)
            if body.get("prefill_only"):
                return {"status": "ok", "prefill_ms": 12, "cached_tokens": 1024}
            if body.get("stream"):
                return [{"id": "cmpl-sky", "choices": [{"index": 0, "delta": {"content": '{"action":"launch"}'}, "finish_reason": "stop"}]}]
            return {
                "id": "cmpl-sky",
                "object": "chat.completion",
                "model": body.get("model", "qwen4"),
                "choices": [{
                    "index": 0,
                    "message": {"role": "assistant", "content": '{"action":"click","target_id":101}'},
                    "finish_reason": "stop",
                }],
                "usage": {"prompt_tokens": 1200, "completion_tokens": 10},
            }

        upstream = _MockUpstreamServer(handler)
        plugin = LiveCompactL1Plugin(kvmem_budget=32768, kvmem_budget_guard=False, adaptive_l1=False)
        gateway = PluginGateway(
            listen_host="127.0.0.1",
            listen_port=find_free_loopback_port(),
            upstream_url=upstream.url,
            runner=PluginRunner([plugin]),
        )
        gateway.start()
        try:
            base = f"http://127.0.0.1:{gateway.listen_port}"
            huge_tool = "\n".join(f"line {i}: {'x' * 110}" for i in range(180))

            # 1) prefill_only=True must passthrough without rewriting or virtual tools
            c1, h1, r1 = _http_json(
                base + "/v1/chat/completions",
                method="POST",
                payload={
                    "model": "qwen4",
                    "prefill_only": True,
                    "kv_priority": "background",
                    "prompt_cache_key": "dive-compact",
                    "messages": [
                        {"role": "user", "content": "snapshot"},
                        {"role": "tool", "tool_call_id": "t1", "name": "uia", "content": huge_tool},
                    ],
                },
            )
            self.assertEqual(c1, 200)
            self.assertEqual(h1.get("X-KVMem-Plugin-Mode"), "skydive-prefill-only")
            self.assertEqual(r1.get("status"), "ok")
            self.assertEqual(seen[-1]["messages"][1]["content"], huge_tool)
            self.assertNotIn("tools", seen[-1])

            raw = {"model": "qwen4", "messages": [{"role": "tool", "name": "bash",
                   "tool_call_id": "doc", "content": huge_tool}]}
            code, headers, _ = _http_json(base + "/v1/chat/completions", method="POST",
                                         payload=raw, headers={"X-KVMem-L1": "OFF"})
            self.assertEqual(code, 200)
            self.assertEqual(headers.get("X-KVMem-Plugin-Mode"), "l1-bypass")
            self.assertEqual(seen[-1], raw)

            # 2) kv_pin=True + stream=True must NOT force stream=False (raw SSE passthrough)
            c2, h2, raw_sse = _http_raw(
                base + "/v1/chat/completions",
                method="POST",
                payload={
                    "model": "qwen4",
                    "kv_pin": True,
                    "stream": True,
                    "prompt_cache_key": "dive-fast",
                    "messages": [{"role": "user", "content": "open terminal"}],
                },
            )
            self.assertEqual(c2, 200)
            self.assertEqual(h2.get("X-KVMem-Plugin-Mode"), "skydive-kv-pin")
            self.assertIn("data:", raw_sse)
            self.assertTrue(seen[-1].get("stream"))

            # 3) dive-* lane via X-KV-Cache-Key header also bypasses cleanly
            c3, h3, _ = _http_json(
                base + "/v1/chat/completions",
                method="POST",
                payload={"model": "qwen4", "messages": [{"role": "user", "content": "cancel"}]},
                headers={"X-KV-Cache-Key": "dive-steer"},
            )
            self.assertEqual(c3, 200)
            self.assertEqual(h3.get("X-KVMem-Plugin-Mode"), "skydive-lane-passthrough")

            # 4) Non-Skydive slow-brain agent request STILL compacts normally!
            c4, h4, _ = _http_json(
                base + "/v1/chat/completions",
                method="POST",
                payload={
                    "model": "qwen4",
                    "prompt_cache_key": "external-slow-worker",
                    "messages": [
                        {"role": "system", "content": "Coding agent"},
                        {"role": "assistant", "content": None, "tool_calls": [{"id": "c_big", "type": "function", "function": {"name": "shell", "arguments": "{}"}}]},
                        {"role": "tool", "tool_call_id": "c_big", "name": "shell", "content": huge_tool},
                    ],
                },
            )
            self.assertEqual(c4, 200)
            self.assertEqual(h4.get("X-KVMem-Plugin-Mode"), "live-compact-l1")
            self.assertIn("live_compact_context", json.dumps(seen[-1].get("tools", [])))
        finally:
            gateway.stop()
            upstream.close()


if __name__ == "__main__":
    unittest.main()
