"""CPU-only checks for the PolyStrata multi-session benchmark and paired report."""
from concurrent.futures import ThreadPoolExecutor
from io import StringIO
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
try:
    import bench_polystrata_sessions as bench
finally:
    sys.path.pop(0)


def sample(variant="native", seconds=32):
    cmd = [variant, "--model", "test", "--serve", "--trace-events", "--eos-ids", "42"]
    if variant != "native":
        cmd += ["--kvmem-budget", "32768", "--kvmem-history-reuse", "--kvmem-host-mib", "8192"]
    config = dict(kind="config", variant=variant, binary_sha256=variant, inputs_sha256="fixture",
                  tokens=8, batch=2, command=cmd, cpus=[0, 1], options={})

    def row(ttft, tpot, new, cached, **extra):
        return dict(ttft_ms=ttft, tpot_ms=tpot, new_tokens=new, cached=cached, expected_cache=99, **extra)

    def wave(turn, rows):
        return dict(kind="wave", turn=turn, wall_s=10, rows=rows,
                    trace=dict(tokens=14, cpu_experts=3, swapped_experts=2, dur_ms=500))

    # Warmup and history setup have no measured-row metrics.
    waves = [wave(-1, [{}, {}]), wave(0, [{}, {}]),
             wave(1, [row(10000, 100, 12, 99, kvmem_ms=4), row(10001, 50, 100, 0)]),
             wave(2, [row(500, 101, 100, 80, kvmem_ms=8), row(200, 50, 4, 99)])]
    return dict(config=config, waves=waves, summary=dict(kind="summary", variant=variant, wall_s=seconds))


def parse(items):
    with patch.object(Path, "read_text", return_value="\n".join(map(json.dumps, items))):
        return list(bench.runs([Path("fixture.jsonl")]))


class SessionMetricsTest(unittest.TestCase):
    def test_recall_has_independent_slot_answers_and_full_context(self):
        tok = SimpleNamespace(encode=lambda text, **kwargs: SimpleNamespace(ids=list(map(ord, text))),
                              decode=lambda ids, **kwargs: "".join(map(chr, ids)))
        data = bench.recall_inputs(tok, -1)
        self.assertEqual(len(data["rows"]), 4)
        answers = set()
        for rows, probes in zip(data["rows"], data["probes"]):
            self.assertEqual([len(x) for x in rows], [256, 65536] + [1024]*5)
            self.assertEqual(len(probes), 6)
            history = tok.decode(rows[1])
            for turn, probe in zip(rows[2:], probes[1:]):
                self.assertEqual(probe["ids"], list(map(ord, probe["expected"])) + [-1])
                self.assertEqual(history.count(probe["expected"]), 1)
                self.assertIn(probe["project"], tok.decode(turn))
                self.assertNotIn(probe["expected"], tok.decode(turn))
                answers.add(probe["expected"])
        self.assertEqual(len(answers), 20)

    def test_recall_scoring_excludes_setup_and_refuses_mixed_results(self):
        run = sample()
        for wave in run["waves"]:
            for row in wave["rows"]:
                row["exact"] = True
        run["waves"][-1]["rows"][0]["exact"] = False
        stats = bench.summarize([run])
        self.assertEqual((stats["recall_hits"], stats["recall_total"]), (3, 4))
        with self.assertRaises(ValueError):
            bench.summarize([run, sample()])

    def test_weighted_rates_and_inclusive_slo(self):
        first, second = sample(), sample(seconds=96)
        second["waves"][1]["wall_s"] = 30
        stats = bench.summarize([first, second])
        # Two successes per run. Only their new input + output earns goodput.
        self.assertEqual((stats["requests"], stats["good"], stats["slo_pct"]), (8, 4, 50))
        self.assertEqual(stats["goodput_tps"], 2 * ((12 + 8) + (4 + 8)) / 128)
        self.assertEqual(stats["output_tps"], 8 * 8 / 128)
        self.assertEqual(stats["mean_history_setup_s"], 20)
        self.assertEqual((stats["full_reuse"], stats["cold_restarts"]), (4, 2))
        self.assertEqual(stats["mean_kvmem_ms"], 3)
        self.assertEqual((stats["cpu_experts"], stats["swapped_experts"], stats["decode_s"]), (12, 8, 2))

    def test_nearest_rank_p95_ignores_one_outlier_in_twenty(self):
        records = [sample() for _ in range(5)]
        records[0]["waves"][2]["rows"][0].update(ttft_ms=50000, tpot_ms=999)
        stats = bench.summarize(records)
        self.assertEqual((stats["ttft_p95_ms"], stats["tpot_p95_ms"]), (10001, 101))

    def test_admissions_cannot_reuse_a_prior_token_or_row(self):
        done = "DONE 1 3 5 0 length 0 0 2 0 0 0 0 0 1 0\n"
        prefix = "T 10\n" + done + "BADM 0 1\n"
        for suffix in (done, "T 20\nT 21\n", "T 20\nBADM 1 1\n", "T 20\n"+done*2, "BT 1 2\n"):
            engine = SimpleNamespace(stdin=StringIO(), stdout=StringIO(prefix+suffix))
            with self.subTest(suffix=suffix), ThreadPoolExecutor(1) as writer, self.assertRaises(RuntimeError) as caught:
                bench.wave(engine, writer, [[1, 2, 3], [4, 5, 6]], 3, True)
            self.assertNotIn("engine closed", str(caught.exception))

    def test_recall_checks_slot_identity_answer_and_hash_across_variants(self):
        def fixture(variant):
            run = sample(variant)
            for wave in run["waves"][1:]:
                for slot, row in enumerate(wave["rows"]):
                    ids = [wave["turn"], slot] + [1]*6
                    row.update(slot=slot, exact=True, probe={"ids": ids[:]}, output_ids=ids,
                               output_hash=bench.digest(ids))
            return run

        ref = fixture("native")
        bench.compare([ref, fixture("kvmem")], "native", "kvmem")
        for change in (dict(exact=False), dict(slot=1), dict(output_ids=[2]*8),
                       dict(output_hash="wrong"), dict(probe={"ids": [2]*8}, exact=False)):
            candidate = fixture("kvmem")
            candidate["waves"][2]["rows"][0].update(change)
            with self.subTest(change=change), self.assertRaises(ValueError):
                bench.compare([ref, candidate], "native", "kvmem")
        candidate = fixture("kvmem")
        del candidate["waves"][2]["rows"][0]["exact"]
        for other in (sample("kvmem"), candidate):
            with self.assertRaises(ValueError):
                bench.compare([ref, other], "native", "kvmem")

    def test_storage_excludes_setup_proposals_and_incomplete_logs(self):
        run = sample("kvmem")
        log = []
        for i, row in enumerate(row for w in run["waves"] for row in w["rows"]):
            row["prompt"] = 10 + i
            log.extend([f"KVMEM_QUERY source=tool_refresh frontier={9+i} recall={int(i!=5)} swapped_in=2 swapped_out=3",
                        f"KVMEM_NATIVE_IO view_h2d_bytes={20*i}", f"KVMEM_STORAGE errors={int(i==5)}"])
        def read(lines):
            return bench.storage_counters(run, SimpleNamespace(read_text=lambda: "\n".join(lines)))
        metrics = read(log)
        self.assertEqual((metrics["swap_in"], metrics["swap_out"], metrics["view_h2d_bytes"]), (6,9,80))
        self.assertEqual(metrics["errors"], 1)
        for broken in (log[:-1], log[1:], log[:-2]+log[-1:], log[:-3]+log[:3]):
            with self.assertRaises(ValueError):
                read(broken)

    def test_interleaved_admissions_and_reverse_completion(self):
        def trace():
            return "TTRACE " + json.dumps(dict(kind="decode_window", batch=True, cpu_experts=1,
                gpu_experts=2, swapped_experts=3, steps=1, tokens=2, dur_ms=5)) + "\n"

        lines = ("T 10\nDONE 1 3 5 0 length 0 0 2 0 0 0 0 0 1 0 kvmem_ms=2\nBADM 0 1\n"
                 "T 20\nDONE 1 3 6 0 length 0 0 0 0 0 0 0 0 3 0\nBADM 1 1\n"
                 "BT 0 11\nBT 1 21\n" + trace() +
                 "BT 1 22\nBDONE 1 3 length\nBT 0 12\nBDONE 0 3 length\n" + trace())
        engine = SimpleNamespace(stdin=StringIO(), stdout=StringIO(lines))
        with ThreadPoolExecutor(1) as writer, patch.object(bench.time, "perf_counter",
                side_effect=[1, 1.25, 1.375, 1.5, 1.625]):
            start, end, ids, rows, counts = bench.wave(engine, writer, [[1, 2, 3], [4, 5, 6]], 3, True)
        self.assertEqual(end - start, .625)
        self.assertEqual(ids, [[10, 11, 12], [20, 21, 22]])
        self.assertEqual([r["read"] for r in rows], [1, 3])
        self.assertEqual([r["ttft_ms"] for r in rows], [250, 375])
        self.assertEqual([r["tpot_ms"] for r in rows], [187.5, 62.5])
        self.assertEqual([r["slo"] for r in rows], [False, True])
        self.assertEqual((counts["tokens"], counts["steps"], counts["dur_ms"]), (4, 2, 10))


class SessionComparisonTest(unittest.TestCase):
    def test_parse_multiple_runs_and_reject_malformed_jsonl(self):
        record = sample()
        head, tail = record["config"], record["summary"]
        items = [head, *record["waves"], tail]
        self.assertEqual(parse(items * 2), [record, record])
        for invalid in (items[:-1], items[1:], items[:2] + items[3:], items[:2] + items[1:],
                        items[:-2] + [dict(items[-2], rows=[{}]), tail],
                        items[:-1] + [dict(tail, variant="other")]):
            with self.subTest(kinds=[i["kind"] for i in invalid]), self.assertRaises(ValueError):
                parse(invalid)

    def test_paired_deltas_and_zero_goodput(self):
        ref, candidate = sample(), sample("kvmem", seconds=16)
        result = bench.compare([candidate, ref], "native", "kvmem")
        self.assertEqual(result["delta_pct"], dict(goodput_tps=100, output_tps=100))
        for wave in ref["waves"][2:]:
            for row in wave["rows"]:
                row["ttft_ms"] = 10001
        result = bench.compare([ref, candidate], "native", "kvmem")
        self.assertIsNone(result["delta_pct"]["goodput_tps"])

    def test_unpaired_or_incomplete_runs(self):
        ref, candidate = sample(), sample("kvmem")
        for group in ([ref], [ref, ref, candidate]):
            with self.assertRaises(ValueError):
                bench.compare(group, "native", "kvmem")
        candidate["waves"][2]["trace"]["tokens"] -= 1
        with self.assertRaisesRegex(ValueError, "incomplete decode"):
            bench.compare([ref, candidate], "native", "kvmem")

    def test_full_graph_mismatch(self):
        native, managed = sample(), sample("managed")
        native["config"]["options"]["STRATA_POLY_FULL_GRAPH"] = "0"
        managed["config"]["options"]["STRATA_POLY_FULL_GRAPH"] = "1"
        with self.assertRaises(ValueError):
            bench.compare([native, managed], "native", "managed")

    def test_shared_options_include_flags_after_serve(self):
        for key, value in (("cpus", [2, 3]), ("inputs_sha256", "other"),
                           ("command", sample()["config"]["command"][:-1] + ["43"])):
            ref = sample()
            ref["config"][key] = value
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, "differ"):
                bench.compare([ref, sample("kvmem")], "native", "kvmem")

    def test_mixed_builds_settings_and_managed_budgets(self):
        for key, value in (("binary_sha256", "other"), ("options", {"mode": "changed"}),
                           ("command", sample("kvmem")["config"]["command"][:-1] + ["4096"])):
            changed = sample("kvmem")
            changed["config"][key] = value
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, "mixed builds or settings"):
                bench.compare([sample(), sample(), sample("kvmem"), changed], "native", "kvmem")
        old, new = sample("before"), sample("after")
        bench.compare([old, new], "before", "after")
        new["config"]["command"][new["config"]["command"].index("--kvmem-budget") + 1] = "16384"
        with self.assertRaisesRegex(ValueError, "differ"):
            bench.compare([old, new], "before", "after")


if __name__ == "__main__":
    unittest.main()
