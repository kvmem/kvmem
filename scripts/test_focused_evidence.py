"""B+ recovery gates. Fixtures use synthetic names and no benchmark identifiers."""

import unittest
from test_failure_evidence import call, result, seed, invoke, failed
from plugins import build_plugin_runner
from plugins.live_compact import LiveCompactL1Plugin
from launcher.config import normalize


def new_plugin():
    return LiveCompactL1Plugin(
        failure_evidence=True, delayed_evidence=True, focused_evidence=True
    )


def sample():
    m = seed()
    m[3]["content"] += (
        "\n    assert Widget.registry['value'].type is Widget\n"
        "E   AssertionError: assert <class 'example.Widget'> is <class 'example.build.<locals>.Widget'>\n"
        "FAILED tests/test_widget.py::test_registration\n1 failed\n"
    )
    m[5]["content"] = (
        "===== app/build.py =====\n20 inputs[name] = annotation\n"
        "21 cls.registry = factory(inputs)\n22 cls.register = register"
    )
    return m


def reject(cid):
    request = call("replace", cid, "app/empty.py")
    request["tool_calls"][0]["function"]["arguments"].update(old="", new="result = 2")
    return [request, result(cid, "Unknown operation or path.")]


class FocusedRecovery(unittest.TestCase):
    def test_identity_uses_original_delayed_behavior(self):
        orig = LiveCompactL1Plugin(failure_evidence=True, delayed_evidence=True)
        focused = new_plugin()
        raw = sample()
        for stage in (
            raw,
            raw + [call("pytest", "post"), result("post", raw[3]["content"][-280:])],
        ):
            actual, diag = invoke(focused, stage)
            expected, old = invoke(orig, stage)
            self.assertEqual(expected, actual)
            self.assertEqual(old["failure_evidence"], diag["failure_evidence"])
        self.assertEqual(diag["failure_evidence"], 1)

    def test_same_search_repeated_across_partially_successful_turns(self):
        p = new_plugin()
        m = seed()
        m[3]["content"] += "\nE   assert 2 == 3\nFAILED a.py::test_read\n1 failed"
        invoke(p, m)
        for n, flag in (("x", 0), ("y", 0), ("z", 1), ("q", 0)):
            a = call("search", n)
            a["tool_calls"][0]["function"]["arguments"] = {"query": "class Device"}
            a["tool_calls"] += call("search", n + "ok")["tool_calls"]
            m.extend(
                [
                    a,
                    result(n, "No literal matches."),
                    result(n + "ok", "app/api.py:42 Device.ready()"),
                ]
            )
            got, diag = invoke(p, m)
            self.assertEqual(diag["failure_evidence"], flag)
            if flag:
                self.assertIn("Repeated identical search", got[-1]["content"])
                self.assertLessEqual(diag["evidence_tokens"], 500)

    def test_rejected_edit_after_older_failure_obeys_recent_pass(self):
        for passed in (False, True):
            p = new_plugin()
            m = seed()
            m[3]["content"] += "\nE   assert 2 == 3\nFAILED a.py::test_read\n1 failed"
            invoke(p, m)
            for i in range(15):
                m.extend(
                    [
                        call("read_file", str(i), "src/impl.py"),
                        result(str(i), "42 value = 8"),
                    ]
                )
            if passed:
                m.extend([call("pytest", "rerun"), result("rerun", "15 passed")])
            invoke(p, m)
            self.assertEqual(
                invoke(p, m + reject("edit"))[1]["failure_evidence"], 0 if passed else 1
            )

    def test_no_identity_hint_on_mismatched_names_or_missing_assignment(self):
        m = sample()
        m[3]["content"] = m[3]["content"].replace("example.Widget", "example.Other")
        self.assertEqual(invoke(new_plugin(), m)[1]["failure_evidence"], 0)
        m = sample()
        m[5]["content"] = "===== a.py =====\n22 cls.registry == old"
        self.assertEqual(invoke(new_plugin(), m)[1]["failure_evidence"], 0)

    def test_partial_results_do_not_count_as_failed_turn(self):
        p = new_plugin()
        m = seed()
        m[3]["content"] += "\nE   assert 2 == 3\nFAILED a.py::test_read\n1 failed"
        invoke(p, m)
        for n in ("x", "y"):
            r = call("search", n, "a")
            r["tool_calls"] += call("read_file", n + "2", "app/api.py")["tool_calls"]
            m.extend(
                [
                    r,
                    result(n, "No literal matches."),
                    result(n + "2", "42 def status_code():"),
                ]
            )
            self.assertEqual(invoke(p, m)[1]["failure_evidence"], 0)
        for n, expected in (("q", 0), ("p", 1)):
            m.extend([call("read_file", n, "lost.py"), result(n, "File not found")])
            self.assertEqual(invoke(p, m)[1]["failure_evidence"], expected)

    def test_reject_requires_failure_and_empty_literal(self):
        p = new_plugin()
        m = seed()
        invoke(p, m)
        self.assertEqual(invoke(p, m + reject("a1"))[1]["failure_evidence"], 0)
        m += reject("a1") + failed()
        self.assertEqual(invoke(p, m)[1]["failure_evidence"], 0)
        denied = reject("e1")
        denied[0]["tool_calls"][0]["function"]["arguments"]["old"] = "name"
        m += denied
        self.assertEqual(invoke(p, m)[1]["failure_evidence"], 0)
        m += reject("e2")
        out, d = invoke(p, m)
        self.assertEqual(d["failure_evidence"], 1)
        self.assertIn("non-empty unique literal", out[-1]["content"])
        self.assertEqual(invoke(p, m + reject("e3"))[1]["failure_evidence"], 0)

    def test_preserve_name_error(self):
        p = new_plugin()
        m = seed()
        invoke(p, m)
        out, d = invoke(
            p,
            m
            + [
                call("bash", "x"),
                result(
                    "x", "E   NameError: name 'status_code' is not defined\n1 failed"
                ),
            ],
        )
        self.assertEqual(d["failure_evidence"], 1)
        self.assertIn("Check remaining uses", out[-1]["content"])

    def test_empty_reply_placeholder_does_not_reset_quota(self):
        p = new_plugin()
        raw = seed()
        raw[3]["content"] += "\nE   assert 2 == 3\nFAILED a.py::test_read\n1 failed"
        invoke(p, raw, "empty")
        raw += reject("empty-old")
        ctx = dict(
            session_id="empty", messages=raw, internal_round=0, tools=[], state={}
        )
        self.assertEqual(p.before_request(ctx)["diagnostics"]["failure_evidence"], 1)
        p.after_response(ctx, {"role": "assistant", "content": None}, None, None)
        supplied = raw + [
            {"role": "assistant", "content": "..."},
            {"role": "user", "content": "Continue the test"},
        ]
        invoke(p, supplied, "empty")
        self.assertIn(b"empty", p._sessions["empty"].failure_keys)
        # A change to an earlier client message is a real history fork.
        supplied[1] = {"role": "user", "content": "New unrelated task"}
        supplied[3] = result("a", "fresh unrelated log\n" * 1200)
        invoke(p, supplied, "empty")
        self.assertEqual(p._sessions["empty"].failure_keys, set())

    def test_configuration_and_budget_guard(self):
        args = dict(
            Backend="polystrata",
            PluginLiveCompact=True,
            PluginLiveCompactFailureEvidence=True,
            PluginLiveCompactFocusedEvidence=True,
        )
        self.assertFalse(build_plugin_runner(args).plugins[0].focused_evidence)
        args.update(PluginLiveCompactDelayedEvidence=True)
        args = normalize({"schema_version": 1, "parameters": args}, ("polystrata",))[
            "parameters"
        ]
        p = build_plugin_runner(args).plugins[0]
        self.assertTrue(p.get_status()["focused_evidence"])
        p.kvmem_budget = 150
        self.assertEqual(invoke(p, sample())[1]["failure_evidence"], 0)


if __name__ == "__main__":
    unittest.main()
