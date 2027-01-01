import copy
import unittest
import sys
from pathlib import Path

if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from plugins import build_plugin_runner
from plugins.live_compact import LiveCompactL1Plugin
from launcher.config import normalize


def call(name, cid, path=""):
    return {
        "role": "assistant",
        "tool_calls": [
            {
                "id": cid,
                "type": "function",
                "function": {"name": name, "arguments": {"path": path}},
            }
        ],
    }


def result(cid, text):
    return {"role": "tool", "tool_call_id": cid, "content": text}


def seed():
    return [
        {"role": "system", "content": "repair"},
        {
            "role": "user",
            "content": "+++ tests/test_flag.py\n+ assert status_code() == 7",
        },
        call("bash", "a"),
        result("a", "build passing\n" * 3000),
        call("bash", "b"),
        result(
            "b",
            "===== app/state.py =====\n20 def status_code():\n21     return 3\n===== app/api.py =====\n4 result = status_code()",
        ),
    ]


def invoke(plugin, messages, key="task"):
    ctx = dict(session_id=key, messages=messages, tools=[], state={}, internal_round=0)
    res = plugin.before_request(ctx)
    return ctx["messages"], res["diagnostics"]


def failed(cid="fail", code=3):
    return [
        call("replace", cid, "app/models.py"),
        result(cid, "Applied to app/models.py"),
        {
            "role": "user",
            "content": f"pytest failed. Continue debugging.\napp/api.py:4: AssertionError\nE     assert {code} == 7\nFAILED tests/test_flag.py::test_status",
        },
    ]


class RecoveryTests(unittest.TestCase):
    def setUp(self):
        self.p = LiveCompactL1Plugin(failure_evidence=True)

    def test_new_data_only(self):
        a = seed()
        prev, _ = invoke(self.p, a)
        msgs = a + failed()
        untouched = copy.deepcopy(msgs)
        got, d = invoke(self.p, msgs)
        self.assertEqual(prev, got[: len(prev)])
        self.assertEqual(msgs, untouched)
        self.assertEqual(got[-1], msgs[-1])
        self.assertEqual(d["failure_evidence"], 1)
        self.assertLessEqual(d["evidence_tokens"], 563)
        for expected in (
            "def status_code",
            "app/api.py",
            "assert 3 == 7",
            "+ assert status_code() == 7",
        ):
            self.assertIn(expected, got[-2]["content"])
        self.assertEqual(invoke(self.p, msgs)[0], got)
        self.assertEqual(invoke(self.p, msgs + failed("f2"))[1]["failure_evidence"], 0)
        self.assertEqual(
            invoke(self.p, msgs + failed("f2") + failed("f3", 5))[1][
                "failure_evidence"
            ],
            1,
        )
        self.assertEqual(
            invoke(self.p, msgs + failed("f2") + failed("f3", 5) + failed("f4", 1))[1][
                "failure_evidence"
            ],
            0,
        )

    def test_pytest_tool_and_stale_source(self):
        m = seed()
        invoke(self.p, m)
        m += [
            call("edit", "c", "app/state.py"),
            result("c", "modified"),
            call("bash", "d"),
            result("d", "E    assert status_code() == 7\n1 failed in 0.33s"),
        ]
        out, d = invoke(self.p, m)
        self.assertEqual(d["failure_evidence"], 1)
        self.assertNotIn("return 3", out[-1]["content"])
        self.assertIn("app/api.py", out[-1]["content"])

    def test_no_cross_session_or_no_archive(self):
        invoke(self.p, seed())
        _, d = invoke(self.p, failed(), key="other")
        self.assertTrue(d["deferred_tool"])
        m = seed()
        m[1]["content"] = "unrelated"
        m[5]["content"] = "no sources"
        out, d = invoke(self.p, m + failed())
        self.assertEqual(d["failure_evidence"], 0)
        self.assertNotIn("status_code", str(out))

    def test_off_pass_and_budget(self):
        m = seed()
        for p in (
            LiveCompactL1Plugin(),
            LiveCompactL1Plugin(
                failure_evidence=True, kvmem_budget=4096, kvmem_reserve=4032
            ),
        ):
            invoke(p, m)
            self.assertEqual(invoke(p, m + failed())[1]["failure_evidence"], 0)
        invoke(self.p, m)
        self.assertEqual(
            invoke(self.p, m + [call("bash", "run"), result("run", "33 passed")])[1][
                "failure_evidence"
            ],
            0,
        )

    def test_config(self):
        c = {
            "schema_version": 1,
            "parameters": {
                "Backend": "polystrata",
                "PluginLiveCompact": True,
                "PluginLiveCompactFailureEvidence": True,
            },
        }
        self.assertTrue(
            build_plugin_runner(normalize(c, ("polystrata",))["parameters"])
            .plugins[0]
            .failure_evidence
        )
        self.assertFalse(
            build_plugin_runner({"PluginLiveCompact": True}).plugins[0].failure_evidence
        )

    def test_missed_lookup_recovers_but_does_not_echo_its_own_snapshot(self):
        m = seed()
        m[1]["content"] = (
            "Editable source paths: app/state.py, app/api.py\n" + m[1]["content"]
        )
        m[3]["content"] += (
            "\nE   assert 3 == 7\nFAILED tests/test_flag.py::test_status\n1 failed"
        )
        m.append({"role": "user", "content": "Please fix failing tests."})
        init, d = invoke(self.p, m)
        self.assertEqual(d["failure_evidence"], 0)
        m.extend(
            [
                call("read_file", "c", "tests/test_flag.py"),
                result("c", "File not found"),
            ]
        )
        got, d = invoke(self.p, m)
        self.assertEqual(d["failure_evidence"], 1)
        self.assertIn(
            "Editable paths only: app/state.py, app/api.py", got[-1]["content"]
        )
        self.assertIn("def status_code", got[-1]["content"])
        m.extend(
            [
                call("read_file", "d", "tests/test_flag.py"),
                result("d", "File not found"),
            ]
        )
        got, d = invoke(self.p, m)
        self.assertEqual(d["failure_evidence"], 0)
        self.assertEqual(got[-1], m[-1])
        self.assertEqual(got[: len(init)], init)

    def test_no_reuse_after_passing_test(self):
        m = seed() + failed()
        invoke(self.p, m)
        m.extend([call("test", "pass"), result("pass", "3 passed in 0.3s")])
        invoke(self.p, m)
        m.extend([call("search", "again"), result("again", "No matches.")])
        _, d = invoke(self.p, m)
        self.assertEqual(d["failure_evidence"], 0)

    def test_delayed_multiple_tool_calls_count_as_one_turn(self):
        p = LiveCompactL1Plugin(failure_evidence=True, delayed_evidence=True)
        m = seed()
        m[3]["content"] += (
            "\nE   assert 3 == 7\nFAILED tests/test_flag.py::test_status\n1 failed"
        )
        m.append({"role": "user", "content": "Please fix failing tests."})
        invoke(p, m)
        request = call("read_file", "m1", "notfound.py")
        request["tool_calls"].extend(
            call("read_file", "m2", "missing.py")["tool_calls"]
        )
        m.extend(
            [request, result("m1", "File not found"), result("m2", "No such file")]
        )
        self.assertEqual(invoke(p, m)[1]["failure_evidence"], 0)
        m.extend(
            [call("read_file", "m3", "notfound.py"), result("m3", "File not found")]
        )
        got, d = invoke(p, m)
        self.assertEqual(d["failure_evidence"], 1)
        self.assertIn("Repeated failed lookups", got[-1]["content"])
        self.assertLessEqual(d["evidence_tokens"], 500)

    def test_name_error_keeps_uses_together(self):
        p = build_plugin_runner(
            {
                "PluginLiveCompact": True,
                "PluginLiveCompactFailureEvidence": True,
                "PluginLiveCompactDelayedEvidence": True,
            }
        ).plugins[0]
        m = seed()
        invoke(p, m)
        m.extend(
            [
                call("bash", "t"),
                result(
                    "t", "E   NameError: name 'status_code' is not defined\n1 failed"
                ),
            ]
        )
        got, d = invoke(p, m)
        self.assertEqual(d["failure_evidence"], 1)
        self.assertIn("app/state.py:20", got[-1]["content"])
        self.assertIn("app/api.py:4", got[-1]["content"])

    def test_http_evidence_and_usage(self):
        from test_plugins_l1 import _MockUpstreamServer, _http_json
        from plugins.gateway import PluginGateway, find_free_loopback_port
        from plugins import PluginRunner

        def respond(body):
            return {
                "choices": [
                    {
                        "message": {"role": "assistant", "content": "ok"},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {
                    "prompt_tokens": 1300,
                    "completion_tokens": 2,
                    "total_tokens": 1302,
                },
            }

        server = _MockUpstreamServer(respond)
        gateway = PluginGateway(
            listen_host="127.0.0.1",
            listen_port=find_free_loopback_port(),
            upstream_url=server.url,
            runner=PluginRunner([self.p]),
        )
        gateway.start()
        try:
            url = f"http://127.0.0.1:{gateway.listen_port}/v1/chat/completions"
            m = seed()
            m[3]["content"] *= 3
            _, _, r = _http_json(
                url,
                method="POST",
                payload={"messages": m},
                headers={"X-Session-Id": "abc"},
            )
            _, _, r = _http_json(
                url,
                method="POST",
                payload={"messages": m + [r["choices"][0]["message"]] + failed()},
                headers={"X-Session-Id": "abc"},
            )
            self.assertEqual(len(server.received_requests), 2)
            self.assertEqual(r["usage"]["total_tokens"], 1302)
            self.assertEqual(r["kvmem_live_compact"]["failure_evidence"], 1)
            self.assertEqual(r["kvmem_live_compact"]["internal_tool_rounds"], 0)
            self.assertIn(
                "L1 pytest evidence",
                server.received_requests[-1]["messages"][-2]["content"],
            )
            self.assertEqual(self.p.get_status()["total_evidence_packets"], 1)
        finally:
            gateway.stop()
            server.close()


if __name__ == "__main__":
    unittest.main()
