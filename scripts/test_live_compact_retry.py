"""Regression tests at the Live Compact gateway boundary. Uses loopback, no model or GPU."""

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
from plugins.live_compact import LiveCompactL1Plugin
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
