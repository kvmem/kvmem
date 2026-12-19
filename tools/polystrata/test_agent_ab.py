"""Model-free checks for the 8-agent local benchmark."""
import json
from pathlib import Path
import tempfile
import unittest

try:
    from .agent_ab import Depot, summarize
except ImportError:
    from agent_ab import Depot, summarize


class AgentABTest(unittest.TestCase):
    def test_real_tool_chain(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            depot = Depot(root, 2)
            try:
                def run(name, **args):
                    call = dict(function=dict(name=name, arguments=json.dumps(args)))
                    return depot.execute(1, call)

                ref, bin_id, sku, units = depot.rows[1]
                self.assertIn("error", run("lookup", reference=depot.rows[2][0]))
                self.assertIn("error", run("file_report", reference="../other", sku=sku, units=units))
                self.assertEqual(run("lookup", reference=ref), dict(bin_id=bin_id))
                self.assertEqual(run("inspect_bin", bin_id=bin_id), dict(sku=sku, units=units))
                self.assertIn("error", run("file_report", reference=ref, sku=sku, units=units+1))
                answer = f"{ref} {sku} {units}"
                self.assertFalse(depot.passed(1, answer))
                self.assertTrue(run("file_report", reference=ref, sku=sku, units=units)["filed"])
                self.assertFalse(depot.passed(1, "done"))
                self.assertTrue(depot.passed(1, answer))
            finally:
                depot.db.close()

    def test_censor_frames_and_unfinished_response(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            trace = dict(batch=True, kind="decode_window", tokens=2, active_slots=1,
                         steps=1, cpu_ms=1.234)
            (root / "frames.txt").write_text(
                "9.0 T 2\n10.0 T 3\n10.1 BT 0 4\n10.2 BT 0 5\n"
                "10.3 BDONE 0 3 stop 300.0 drafts=1:1\n"
                f"10.4 TTRACE {json.dumps(trace)}\n"
                "11.0 T 4\n11.9 BT 1 8\n12.0 BT 1 9\n12.1 BDONE 1 3 stop 20.0 drafts=1:0\n",
                encoding="utf8")
            rows = [dict(event="request"), dict(event="request"),
                    dict(event="response", agent=1, tokens=3, ms=300, prompt=40,
                         timings={}, finish="stop")]
            result = summarize(root, 10, 2, rows)
            self.assertEqual(result["completed_tps"], 1.5)
            self.assertEqual(result["native_tps"], 2.5)
            self.assertEqual(result["open_requests"], 1)
            self.assertEqual(result["batch_decode_windows"]["steps"], 1)
            self.assertEqual(result["accepted"], 1)
            self.assertEqual(result["effective_length"], 2)
            self.assertEqual(result["native_errors"], 0)
