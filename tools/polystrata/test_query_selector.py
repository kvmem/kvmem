"""Caller-side selection must never rewrite the user's prompt."""
import json
import os
from pathlib import Path
import sys
import unittest
from unittest.mock import Mock

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, os.environ.get("POLYSTRATA_SOURCE", str(Path(__file__).resolve().parents[2] / "backends/polystrata/terminal")))
from query_selector import assist_query, assist_tokens, select_query


class SelectorTest(unittest.TestCase):
    def test_unicode_offsets_and_partial_first_line(self):
        prefix = "文档😀first "
        tail = "line\r\n  \r\n🍎 甲乙\r\n\r\nWhat are their prices?"
        text = prefix + tail
        msgs = [{"role": "system", "content": "Stay brief."}, {"role": "user", "content": text}]
        complete = Mock(return_value=" 1\n")
        spec = select_query(msgs, tail, complete)
        self.assertEqual(spec, dict(message=1, start=text.index("🍎"), end=len(text)))
        payload = json.loads(complete.call_args.args[0][1]["content"])
        self.assertEqual(payload, [[1, "🍎 甲乙"], [2, "What are their prices?"]])

    def test_untrusted_responses_and_timeout_fall_back(self):
        text = "one\n\ntwo"
        msgs = [{"role": "user", "content": text}]
        for reply in ["0", "3", "-1", "2.0", "2 then 1", "100000", "", "②", {}, None]:
            self.assertIsNone(select_query(msgs, text, Mock(return_value=reply)))
        for error in (TimeoutError(), ValueError(), ConnectionResetError()):
            self.assertIsNone(select_query(msgs, text, Mock(side_effect=error)))

    def test_ineligible_messages_never_call_model(self):
        complete = Mock()
        msg = {"role": "user", "content": "hello"}
        for msgs in [[], [msg, msg], [msg, {"role": "assistant"}, msg], [{"role": "tool", "content": "hello"}],
                     [{"role": "user", "content": [{"type": "text", "text": "hello"}]}]]:
            self.assertIsNone(select_query(msgs, "hello", complete))
        for tail in ["", "other", "lo"]:
            self.assertIsNone(select_query([msg], tail, complete))
        complete.assert_not_called()

    def test_hybrid_keeps_explicit_and_clear_tasks(self):
        complete = Mock()
        for task in ["Question: A17?\n\nNo prose.", "How much is B14?", "请列出 A17。", "问题：谁负责？"]:
            req = {"messages": [{"role": "user", "content": task}]}
            self.assertIs(assist_query(req, task, complete), req)
        req = {"messages": [{"role": "user", "content": "Unclear."}], "kvmem_query": {"tokens": [10, 14]}}
        self.assertIs(assist_query(req, "Unclear.", complete), req)
        complete.assert_not_called()

    def test_hybrid_adds_metadata_only(self):
        tail = "Archive\n\nOrders X and Y.\n\nWhat are their codes?\n\nNo prose."
        req = {"messages": [{"role": "user", "content": tail}], "temperature": 0}
        out = assist_query(req, tail, Mock(return_value="2"))
        self.assertNotIn("kvmem_query", req)
        self.assertEqual(out["kvmem_query"], dict(message=0, start=tail.index("Orders"), end=len(tail)))
        self.assertIs(out["messages"], req["messages"])
        self.assertIs(assist_query(req, tail, Mock(return_value="999")), req)

    def test_bounded_token_bytes_and_partial_unicode(self):
        tok = Mock()
        pieces = [b"skip", b"\xf0\x9f", b"\x8d\x8e\n", b"IDs A17 and B51.\n", b"What are their codes?"]
        tok.token_bytes.side_effect = pieces.__getitem__
        req = {"messages": [{"role": "user", "content": b"".join(pieces).decode()}]}
        result = assist_tokens(req, tok, list(range(5)), Mock(return_value="1"), window=3)
        self.assertEqual(result["kvmem_query"]["start"], len("skip🍎\n"))
        self.assertEqual(tok.token_bytes.call_count, 3)
        callback = Mock()
        self.assertIs(assist_tokens(req, tok, [0, 1, 2], callback, window=3), req)
        self.assertIs(assist_tokens(req, tok, [1, 2, 3, 0], callback, window=3), req)
        callback.assert_not_called()

    def test_do_not_follow_a_stale_example_over_a_new_imperative(self):
        tail = "Question: Old?\n\nReturn only the city for order A17."
        req = {"messages": [{"role": "user", "content": tail}]}
        complete = Mock(return_value="1")
        self.assertIs(assist_query(req, tail, complete), req)
        complete.assert_not_called()

    def test_lowercase_fragment_can_depend_on_previous_line(self):
        tail = "History.\r\n\r\nI am planning a trip\r\nto Oslo, any advice?\r\n\r\nNo prose."
        req = {"messages": [{"role": "user", "content": tail}]}
        complete = Mock(return_value="2")
        out = assist_query(req, tail, complete)
        self.assertEqual(out["kvmem_query"]["start"], tail.index("I am"))
        complete.assert_called_once()
        for sep in ("\n\n", "\r\n \r\n", "!\n"):
            text = "History" + sep + "what day?"
            req = {"messages": [{"role": "user", "content": text}]}
            self.assertIs(assist_query(req, text, complete), req)
        complete.assert_called_once()

    def test_skip_if_only_a_fence_survived_the_cut(self):
        text = "Find the code.\n~~~json\n{\"code\": \"...\"}\n~~~"
        req = {"messages": [{"role": "user", "content": text}]}
        complete = Mock()
        self.assertIs(assist_query(req, text[-10:], complete), req)
        complete.assert_not_called()


if __name__ == "__main__":
    unittest.main()
