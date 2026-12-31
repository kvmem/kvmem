"""Regression tests at the Live Compact gateway boundary. Uses loopback, no model or GPU."""

from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sys
from threading import Event
import unittest
from unittest.mock import patch
from urllib.error import HTTPError

sys.path.insert(0, str(Path(__file__).resolve().parent))

from plugins import PluginRunner
from plugins.gateway import (
    MAX_INTERNAL_TOOL_ROUNDS,
    PluginGateway,
    _PluginGatewayHandler,
)
from plugins.live_compact import LiveCompactL1Plugin, estimate_message_tokens
from test_plugins_l1 import _MockUpstreamServer, _http_json


def tool_pair(name, call_id, text, **arguments):
    call = {
        "id": call_id,
        "type": "function",
        "function": {"name": name, "arguments": json.dumps(arguments)},
    }
    return [
        {"role": "assistant", "tool_calls": [call]},
        {"role": "tool", "tool_call_id": call_id, "content": text},
    ]


def completion(body, message=None):
    usage = {"prompt_tokens": 18, "completion_tokens": 2, "total_tokens": 20}
    message = message or {"role": "assistant", "content": "ok"}
    reason = "tool_calls" if message.get("tool_calls") else "stop"
    return {
        "choices": [{"index": 0, "message": message, "finish_reason": reason}],
        "usage": usage,
    }


class GatewayEdges(unittest.TestCase):
    def start(self, *plugins, respond=completion):
        self.upstream = _MockUpstreamServer(respond)
        self.addCleanup(self.upstream.close)
        self.gateway = PluginGateway(
            listen_host="127.0.0.1",
            listen_port=0,
            upstream_url=self.upstream.url,
            runner=PluginRunner(plugins),
        )
        self.gateway.start()
        self.addCleanup(self.gateway.stop)
        self.url = f"http://127.0.0.1:{self.gateway.listen_port}/v1/chat/completions"

    def check_abort(self, error):
        # Wait for
        # cleanup rather than racing the last HTTP write in the serving thread.
        aborted = Event()

        class Witness:
            name = "abort-witness"

            def on_abort(self, owner):
                if owner == "retry":
                    aborted.set()

        l1 = LiveCompactL1Plugin()
        self.start(l1, Witness())
        body = {
            "messages": [
                {"role": "user", "content": "Inspect the build."},
                *tool_pair("bash", "build", "build passing\n" * 9000, command="make"),
            ]
        }
        _http_json(self.url, "POST", body, {"X-Session-Id": "unrelated"})
        self.assertEqual(l1.get_status()["sessions"]["unrelated"]["archives"], 1)
        sent = []

        def fail_round(handler, path, payload, headers):
            sent.append(payload)
            if error == 500 and len(sent) == 2:
                return 500, "Upstream failed after internal recall", "text/plain"
            # A model may still request the internal tool on its final turn.
            call, _ = tool_pair(
                "live_compact_context",
                f"hidden-{len(sent)}",
                "",
                action="read",
                target="build",
                offset=len(sent),
                limit=1,
            )
            return 200, completion(payload, call), "application/json"

        retry_headers = {"X-Session-Id": "retry"}
        with patch.object(_PluginGatewayHandler, "_call_upstream_json", fail_round):
            with self.assertRaises(HTTPError) as exc:
                _http_json(self.url, "POST", body, retry_headers)
            with exc.exception as response:
                self.assertEqual(response.code, error)
                self.assertNotIn(b"hidden-", response.read())
        self.assertTrue(aborted.wait(2))
        self.assertEqual(len(sent), 2 if error == 500 else MAX_INTERNAL_TOOL_ROUNDS + 1)
        self.assertNotIn("retry", l1.get_status()["sessions"])
        self.assertIn("unrelated", l1.get_status()["sessions"])
        self.assertEqual(_http_json(self.url, "POST", body, retry_headers)[0], 200)
        resent = self.upstream.received_requests[-1]["messages"]
        self.assertEqual(resent, sent[0]["messages"])
        self.assertIn("[shadow:ingress:build]", resent[-1]["content"])
        self.gateway.stop()
        self.assertEqual(l1.get_status()["active_sessions"], 0)

    def test_upstream_failure_after_recall_does_not_poison_retry(self):
        self.check_abort(500)

    def test_exhausted_internal_tool_does_not_leave_an_unpaired_call(self):
        self.check_abort(502)

    def test_parallel_requests_with_a_shared_prefix_recall_their_own_logs(self):
        # Neither request supplies an explicit conversation id. Force the
        # second to finish while the first is waiting for upstream generation.
        entered = Event()
        release = Event()

        def respond(body):
            if body["messages"][-1]["role"] == "tool" and body["messages"][-1].get("tool_call_id") == "read":
                return completion(body, {"role": "assistant", "content": body["messages"][-1]["content"]})
            if "FIRST_LOG" in body["messages"][-1]["content"]:
                entered.set()
                if not release.wait(5):
                    return completion(body, {"role": "assistant", "content": "timeout"})
            limit = 1 if "FIRST_LOG" in body["messages"][-1]["content"] else 2
            call, _ = tool_pair("live_compact_context", "read", "", action="read", target="build", limit=limit)
            return completion(body, call)

        self.start(LiveCompactL1Plugin(), respond=respond)

        def send(label):
            messages = [
                {"role": "system", "content": "Read the log."},
                {"role": "user", "content": "What was built?"},
                *tool_pair("bash", "build", label + "\n" + "building target\n" * 8000),
            ]
            _, _, result = _http_json(self.url, "POST", {"messages": messages})
            return result["choices"][0]["message"]["content"]

        with ThreadPoolExecutor(max_workers=2) as pool:
            first = pool.submit(send, "FIRST_LOG")
            try:
                self.assertTrue(entered.wait(5))
                second = pool.submit(send, "SECOND_LOG").result(timeout=4)
            finally:
                release.set()
            self.assertIn("SECOND_LOG", second)
            self.assertIn("FIRST_LOG", first.result(timeout=5))

    def test_context_limit_reconsiders_an_earlier_inline_log(self):
        # A moderate tool result initially fits the working set, then a long
        # continuation would leave no room for the requested completion.
        plugin = LiveCompactL1Plugin()
        self.start(plugin)
        self.gateway.probe_props_once()
        plugin.on_props({"default_generation_settings": {"n_ctx": 262144}})
        history = [
            {"role": "user", "content": "Check the build."},
            *tool_pair("bash", "build", "compiling module\n" * 1800),
        ]
        _, headers, reply = _http_json(self.url, "POST", {"messages": history})
        self.assertEqual(headers["X-KVMem-Plugin-Mode"], "adaptive-deferred-passthrough")
        question = {"role": "user", "content": "detail " * 115000 + "What failed?"}
        history += [reply["choices"][0]["message"], question]
        size = sum(estimate_message_tokens(msg) for msg in history)
        self.assertLess(size, 262144)
        self.assertGreater(size + 4096, 262144)
        _, _, result = _http_json(self.url, "POST", {"messages": history, "max_tokens": 4096})
        sent = self.upstream.received_requests[-1]["messages"]
        self.assertLess(sum(estimate_message_tokens(msg) for msg in sent) + 4096, 262144)
        self.assertEqual(sent[-1], question)
        self.assertIn("[shadow:ingress:build]", sent[2]["content"])
        self.assertEqual(result["kvmem_live_compact"]["ingress_offloads"], 1)

    def test_context_pressure_preserves_protected_results_and_handles_edited_branches(self):
        plugin = LiveCompactL1Plugin()
        self.start(plugin)
        self.gateway.probe_props_once()
        plugin.on_props({"n_ctx": 32768})
        headers = {"X-Session-Id": "edit"}
        history = [
            {"role": "user", "content": "Check the build."},
            *tool_pair("bash", "build", "compiling module\n" * 8000),
        ]
        _http_json(self.url, "POST", {"messages": history}, headers)
        self.assertEqual(plugin.get_status()["sessions"]["edit"]["archives"], 1)
        # Editing a previously archived branch must use the new log. At the
        # exact boundary only the eligible result may be replaced.
        history = [
            history[0],
            *tool_pair("bash", "build", "new output\n" * 1800),
            *tool_pair("read_file", "focused", "exact text\n" * 950),
            *tool_pair("edit", "excluded", "applied\n" * 2000),
        ]
        remaining = 32768 - sum(estimate_message_tokens(msg) for msg in history)
        self.assertGreater(remaining, 1)
        payload = {"messages": history, "max_completion_tokens": remaining}
        _http_json(self.url, "POST", payload, headers)
        sent = self.upstream.received_requests[-1]["messages"]
        self.assertIn("new output", sent[2]["content"])
        self.assertIn("[shadow:ingress:build]", sent[2]["content"])
        self.assertEqual(sent[3:], history[3:])
        _http_json(self.url, "POST", dict(payload, max_completion_tokens=remaining - 1), {"X-Session-Id": "below"})
        self.assertEqual(self.upstream.received_requests[-1]["messages"], history)
        _http_json(self.url, "POST", payload, {"X-KVMem-L1": "off"})
        self.assertEqual(self.upstream.received_requests[-1]["messages"], history)
