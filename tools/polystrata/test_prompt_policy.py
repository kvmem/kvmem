"""KVMem prompt, reasoning history and truncation policies."""
import copy
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
import urllib.error
import urllib.request
from unittest import mock

SOURCE = Path(os.environ.get("POLYSTRATA_SOURCE", Path(__file__).resolve().parents[2] / "backends/polystrata/terminal"))
sys.path.insert(0, str(SOURCE))
from serve import frontend, kvmem, runconfig, server
from serve.frontend import ChatTemplate
from serve.kvmem import Prompt

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))


class PromptPolicy(unittest.TestCase):
    def setUp(self):
        self.tok = server.ByteTokenizer()
        self.engine = server.MockEngine(self.tok, "ok", max_context=512)
        self.svc = server.Service(self.engine, self.tok, ChatTemplate(SOURCE / "serve/chat_template.jinja"))
        self.addCleanup(self.svc.drop_embeddings)

    def test_working_set_exact_spans_and_continuation(self):
        self.engine.info = {"kvmem": 1, "pin_repair": 1}
        turns = [("user", "look at demo.py"), ("assistant", "read"), ("tool", "port=10870"),
                 ("assistant", "done"), ("user", "Which port?")]
        messages = [dict(role=role, content=body) for role, body in turns]
        messages[1]["tool_calls"] = [{"function": {"name": "read", "arguments": '{"path":"demo.py"}'}}]
        text = "".join(f"<|im_start|>{role}\n{body}<|im_end|>\n" for role, body in turns)
        ids = Prompt(self.tok.encode(text + "<|im_start|>assistant\n", parse_special=True), (0, 0), "alice")
        pins = kvmem.WorkingSet(self.tok, {"read_steps": 20})
        pins.attach(ids, messages)
        (b, e), = ids.kvmem_working_set
        self.assertEqual(self.tok.decode(ids[b:e]), "<|im_start|>tool\nport=10870<|im_end|>")
        self.assertEqual(ids[b:e].kvmem_working_set, ((0, e-b),))
        self.assertFalse(ids[b+1:].kvmem_working_set)
        self.engine.turn_ids = set()
        for continuation in (False, True):
            key = server.StrataEngine.turn_key(self.engine, ids + [1], continuation=continuation)
            self.assertIn(f" working_set=200000/-/{b}:{e}", key)
            self.assertNotIn("tool_result=1", key)
            self.assertNotIn(" pin_repair=", key)
        custom = kvmem.WorkingSet(self.tok, {"read_steps": 20, "cap_tokens": 8192, "ratio_ppm": 312500})
        custom.attach(ids, messages)
        self.assertEqual(ids[b:e].kvmem_pin_limits, (312500, 8192))
        self.assertIn(f" working_set=312500/8192/{b}:{e}", server.StrataEngine.turn_key(self.engine, ids + [2]))
        # A same-size history rewrite or unmatched markers must clear the old plan.
        messages[1]["tool_calls"][0]["function"]["name"] = "noop"
        pins.attach(ids, messages)
        self.assertFalse(ids.kvmem_working_set)
        pins.attach(ids, messages[:-2])
        self.assertFalse(ids.kvmem_working_set)

    def test_pin_repair_only_for_an_external_tool_return(self):
        self.engine.info = {"kvmem": 1, "pin_repair": 1}
        self.engine.turn_ids = set()
        messages = [{"role": "assistant", "tool_calls": [
            {"function": {"name": "read", "arguments": {"path": "test.py"}}}]},
            {"role": "tool"}, {"role": "assistant"}, {"role": "tool"}]
        text = "".join(f"<|im_start|>{m['role']}\nentry<|im_end|>\n" for m in messages)
        ids = Prompt(self.tok.encode(text, parse_special=True), (0, 0))
        kvmem.WorkingSet(self.tok, {"read_steps": 20}).attach(ids, messages)

        def key(prompt, **kwargs):
            return server.StrataEngine.turn_key(self.engine, prompt, **kwargs)

        self.assertIn(" pin_repair=1", key(ids + [2]))
        self.assertNotIn(" pin_repair=", key(ids[:-1]))
        self.assertNotIn(" pin_repair=", key(ids, continuation=True))
        self.assertNotIn(" pin_repair=", key(ids, prefill_resume=True))
        ids.kvmem_query = (1, 2)
        self.assertNotIn(" pin_repair=", key(ids))
        ids.kvmem_query = (0, 0)
        del self.engine.info["pin_repair"]
        self.assertNotIn(" pin_repair=", key(ids))
        self.assertIn(" working_set=", key(ids))

    def test_working_set_reads_wait_until_history_and_preserve_parallel_order(self):
        calls = [{"function": {"name": name, "arguments": {"file_path": "demo.py"}}}
                 for name in ("noop", "read")]
        messages = [{"role": "assistant", "tool_calls": calls}, {"role": "tool"}, {"role": "tool"}]
        text = "<|im_start|>assistant\ncalls<|im_end|>\n<|im_start|>tool\nfirst<|im_end|>\n<|im_start|>tool\nsecond<|im_end|>\n"
        ids = Prompt(self.tok.encode(text, parse_special=True), (0, 0))
        pins = kvmem.WorkingSet(self.tok, {"read_steps": 2})
        pins.attach(ids, messages)
        self.assertFalse(ids.kvmem_working_set)
        tail = self.tok.encode("<|im_start|>assistant\n<parameter=command>sed -i test</parameter><|im_end|>\n",
                               parse_special=True)
        ids += tail
        messages.append({"role": "assistant"})
        pins.attach(ids, messages)
        (b, e), = ids.kvmem_working_set
        self.assertIn("second", self.tok.decode(ids[b:e]))
        ids += tail
        messages.append({"role": "assistant"})
        pins.attach(ids, messages)
        self.assertFalse(ids.kvmem_working_set)


    def test_startup_and_model_switch_use_the_same_chat_template(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config = root / "run.json"
            custom = root / "custom template.jinja"
            custom.write_text("custom {{ messages|length }}", encoding="utf-8")
            default = root / "chat_template.jinja"
            default.write_text("default {{ messages|length }}", encoding="utf-8")
            for override, expected in ((True, custom), (False, default)):
                cfg = {"tokenizer": str(root)}
                if override:
                    cfg["kvmem_chat_template"] = str(custom)
                config.write_text(json.dumps(cfg), encoding="utf-8")
                with self.subTest(override=override), mock.patch.object(server, "Server"), \
                        mock.patch.object(server, "Service", side_effect=StopIteration) as service:
                    # Stop as soon as startup hands the real parsed template to Service.
                    with self.assertRaises(StopIteration):
                        server._main(["--engine", "mock", "--config", str(config)])
                    initial = service.call_args.args[2]
                    self.assertEqual(initial.source, expected.read_text(encoding="utf-8"))
                    with mock.patch.object(server, "load_tokenizer", return_value=self.tok):
                        switched = self.svc.model_config({"id": "next", "config": str(config)})[3]
                    self.assertEqual(switched.source, initial.source)

    def test_startup_settings_reject_even_lazy_kvmem(self):
        for lazy in (False, True):
            cfg = {"args": ["--kvmem-budget", "128"], "truncate_middle": True, "lazy_load": lazy}
            with self.subTest(lazy=lazy), self.assertRaisesRegex(ValueError, "truncate_middle.*KVMem"):
                server.model_settings(cfg)
        for value in (None, False):
            cfg = {"args": ["--kvmem-budget", "128"]}
            if value is not None:
                cfg["truncate_middle"] = value
            self.assertFalse(server.model_settings(cfg)["truncate_middle"])
        for args in ([], ["--kvmem-budget", "0"]):
            self.assertTrue(server.model_settings({"args": args, "truncate_middle": True})["truncate_middle"])

    def test_switch_rejects_before_unloading_current_worker(self):
        cfg = {"args": ["--kvmem-budget", "128"], "truncate_middle": True}
        before = self.svc.engine
        with mock.patch.object(server, "run_config", return_value=cfg), \
                mock.patch.object(server, "load_tokenizer") as tokenizer, \
                mock.patch.object(server, "start_model") as start, \
                mock.patch.object(self.engine, "unload", create=True) as unload:
            with self.assertRaisesRegex(ValueError, "truncate_middle.*KVMem"):
                self.svc._switch_to({"config": "unused.json", "id": "bad-config"})
            tokenizer.assert_not_called()
            start.assert_not_called()
            unload.assert_not_called()
        self.assertIs(self.svc.engine, before)

    def test_settings_application_is_atomic_and_can_disable(self):
        self.engine.info = {"kvmem": 1}
        before = self.svc.fit_max_tokens
        with self.assertRaisesRegex(ValueError, "truncate_middle.*KVMem"):
            self.svc.apply_settings({"fit_max_tokens": not before, "truncate_middle": True})
        self.assertEqual(self.svc.fit_max_tokens, before)
        self.assertFalse(self.svc.truncate_middle)
        self.svc.truncate_middle = True
        self.svc.apply_settings({"truncate_middle": False})
        self.assertFalse(self.svc.truncate_middle)

    def test_runtime_rejects_short_long_image_and_tool_requests_before_encoding(self):
        requests = [
            [{"role": "user", "content": "hi"}],
            [{"role": "user", "content": "x" * 800}],
            [{"role": "user", "content": [{"type": "text", "text": "read"},
                {"type": "image", "source": "https://example.invalid/image.png"}]}],
            [{"role": "tool", "content": "tool result", "tool_call_id": "call_1"}],
        ]
        self.svc.truncate_middle = True
        for info, spawn in (({"kvmem": 1}, None), ({"kvmem": "1"}, None),
                            ({}, ("worker", ["--kvmem-budget", "128"]))):
            self.engine.info, self.engine.spawn = info, spawn
            for messages in requests:
                with self.subTest(info=info, spawn=spawn, messages=messages), \
                        mock.patch.object(self.svc, "encode_prompt") as encode, \
                        mock.patch.object(self.svc, "_note_unreadable_tool_images") as fetch:
                    with self.assertRaisesRegex(ValueError, "truncate_middle.*KVMem"):
                        self.svc.prepare(messages, None, {}, 32)
                    encode.assert_not_called()
                    fetch.assert_not_called()
            with self.assertRaisesRegex(ValueError, "truncate_middle.*KVMem"):
                self.svc.truncate_prompt_middle([1, 2], 32)

    def test_disabled_preserves_query_and_rejects_overflow(self):
        self.engine.info = {"kvmem": 1}
        messages = [{"role": "user", "content": "question: CODE-7319?"}]
        for settings in ({}, {"truncate_middle": False}):
            self.svc.apply_settings(server.model_settings({"args": ["--kvmem-budget", "128"], **settings}))
            ids, _, _ = self.svc.prepare(messages, None, {}, 32)
            self.assertIsInstance(ids, Prompt)
            begin, end = ids.kvmem_query
            self.assertLess(begin, end)
            self.assertIn("CODE-7319", self.tok.decode(ids[begin:end]))
            with self.assertRaises(ValueError):
                self.svc.prepare([{"role": "user", "content": "x" * 800}], None, {}, 32)

    def test_native_truncation_keeps_exact_prefix_and_suffix(self):
        self.svc.truncate_middle = True
        messages = [{"role": "user", "content": "x" * 800}]
        original = self.svc.encode_prompt(messages, None, {})
        ids, _, _ = self.svc.prepare(messages, None, {}, 32)
        room = self.engine.max_context - server.CTX_SLACK - 32
        first, last = (room + 1) // 2, room // 2
        self.assertEqual(ids, original[:first] + original[-last:])

    def test_config_edit_rejects_and_allows_recovery(self):
        cfg = {"args": ["--kvmem-budget", "128"], "truncate_middle": False}
        original = json.dumps(cfg)
        with self.assertRaisesRegex(ValueError, "truncate_middle.*KVMem"):
            runconfig.apply(cfg, {"truncate_middle": True, "fit_max_tokens": True})
        self.assertEqual(json.dumps(cfg), original)
        for value in (False, None):
            new, _ = runconfig.apply({**cfg, "truncate_middle": True}, {"truncate_middle": value})
            self.assertFalse(new.get("truncate_middle", False))
        self.assertTrue(runconfig.apply({}, {"truncate_middle": True})[0]["truncate_middle"])

    def test_joined_config_args_follow_startup_interpretation(self):
        for arg in ("--kvmem-budget 128", "--kvmem-budget=128"):
            cfg = {"args": [arg], "truncate_middle": False}
            with self.subTest(arg=arg), self.assertRaisesRegex(ValueError, "truncate_middle.*KVMem"):
                runconfig.apply(cfg, {"truncate_middle": True})
            self.assertEqual(cfg, {"args": [arg], "truncate_middle": False})
            with tempfile.TemporaryDirectory(prefix="poly-config-") as directory:
                path = Path(directory) / "config.json"
                path.write_text(json.dumps({**cfg, "truncate_middle": True}))
                with self.assertRaisesRegex(ValueError, "truncate_middle.*KVMem"):
                    server.model_settings(server.run_config(path))


class SingleTurnQuery(unittest.TestCase):
    def setUp(self):
        self.tok = server.ByteTokenizer()
        self.engine = server.MockEngine(self.tok, "ok", max_context=4096)
        self.engine.info = dict(kvmem=1, recall_strategy="layerwise", kvmem_budget=512,
                                kvmem_reserve=192, kvmem_block_tokens=32, kvmem_sink_tokens=32,
                                max_evaluation_tokens=128)
        self.svc = server.Service(self.engine, self.tok, ChatTemplate(SOURCE / "serve/chat_template.jinja"))
        self.addCleanup(self.svc.drop_embeddings)

    def prepare(self, text, *, prefix=(), role="user", **options):
        messages = [*prefix, {"role": role, "content": text}]
        req = {"prompt_cache_key": "doc", **options}
        ids, _, _ = self.svc.prepare(messages, None, {"enable_thinking": False}, 32, req=req)
        return ids

    def query(self, ids):
        return self.tok.decode(ids[slice(*ids.kvmem_query)])

    def test_only_metadata_changes_and_explicit_query_wins(self):
        text = "x" * 900 + "\n\n请按顺序列出全部编号。"
        auto = self.prepare(text)
        whole = self.prepare(text, kvmem_query=dict(message=0, start=0, end=len(text)))
        self.assertEqual(self.query(whole), text)
        self.assertEqual(self.query(auto), "请按顺序列出全部编号。")
        self.assertEqual(auto, whole)
        self.assertEqual(auto.kvmem_owner, "doc")
        self.assertEqual(auto.kvmem_canonical_end, whole.kvmem_canonical_end)
        self.assertEqual(auto.kvmem_user_anchor_spans, whole.kvmem_user_anchor_spans)
        forced = self.prepare(text, kvmem_query={"tokens": [800, 807]})
        self.assertEqual(forced.kvmem_query, (800, 807))
        self.assertEqual(forced, auto)

    def test_task_boundaries_after_system_prefix(self):
        for separator, task in [("\n", "Who signed it?"), ("\n", "第几页？"),
                                ("\r\n", "Question: where?\r\nAnswer in JSON."),
                                ("\n", "问题：谁负责？\n只输出人名。"),
                                ("\r\n \r\n", "List the IDs.\nUse commas.")]:
            with self.subTest(task=task):
                text = "x" * 900 + separator + task
                ids = self.prepare(text, prefix=[{"role": "system", "content": "Be concise."}])
                self.assertEqual(self.query(ids), task)

    def test_format_suffix_does_not_hide_the_request(self):
        self.engine.info["max_evaluation_tokens"] = 256
        for task in (
            "Question: Which route for A17?\n\nReturn only the code.",
            "Which route for A17?\n\nPlease respond with JSON.\n\nNo explanation.",
            "问题：A17 走哪条路线？\r\n \r\n请只输出编号。\r\n\r\n无需说明。",
            "请找出 A17 的编号。\n\n回答格式：每行一个。",
            "Q: When was it sold?\n\nA:",
            "【任务】查找 A17。\n\n请只返回编号。",
            "**Query:** Which code?\n\nAnswer format: JSON",
            "## Question\n\nWho owns A17?\n\nOutput format: plain text",
            "Question: For A17,\nwhich route?\n\nNo markdown.",
            "What was the code assigned\nto the package?\n\nUse at most ten words.",
            "Question: Locate these two codes\nA17, B24\n\nThe response must be JSON.",
        ):
            with self.subTest(task=task):
                text = "x" * 900 + "\n" + task
                ids = self.prepare(text)
                self.assertEqual(self.query(ids), task)
                forced = self.prepare(text, kvmem_query={
                    "message": 0, "start": text.rindex("\n") + 1, "end": len(text)})
                self.assertEqual(self.query(forced), text.splitlines()[-1])
                self.assertEqual(ids, forced)

    def test_enumeration_and_fenced_schema(self):
        self.engine.info["max_evaluation_tokens"] = 256
        for task in (
            "## Task\n\nList codes in order:\n\n1. A17\n2. B13\n\nAnswer in two lines.",
            "Task: find the codes\n- A17\n- B13\n\nReturn only the codes.",
            "1. Who owns A17?\n2. Where is B13?\n\nNo explanations.",
            "Find A17.\n\nOutput schema:\n```yaml\nQuestion: example?\n```",
            "Question: Which code?\n\nAnswer format: JSON\n~~~json\n{}\n~~~\n\nNo prose.",
        ):
            with self.subTest(task=task):
                self.assertEqual(self.query(self.prepare("x" * 900 + "\n" + task)), task)

    def test_parallel_requests_keep_every_target_in_the_admitted_tail(self):
        self.engine.info["max_evaluation_tokens"] = 256
        for task in (
            "Which route for A17?\n\nWhich route for B23?\n\nReturn only the codes.",
            "A17 的路线是什么？\r\n\r\nB23 的路线是什么？\r\n\r\n只返回编号。\r\n\r\n不要解释。",
            "Who owns A17?\nWhere is B23?\n\nWhen did C42 arrive?",
            "Find the route for A17.\n\nList the stops for B23.\n\nNo markdown.",
            "请查找 A17 的编号。\n\n请列出 B23 的路线。\n\n只返回编号。",
            "Task 1: Check A17.\n\nTask 2: Check B23.\n\nReturn only the codes.",
            "问题一：查找 A17。\n\n问题二：查找 B23。\n\n不要解释。",
            "What was assigned\nto A17?\n\nWhat was assigned\nto B23?",
            "Which route for A17?\n\nWhich route for B23?\n\nOutput format:\n```json\n{}\n```",
        ):
            with self.subTest(task=task):
                prefix = "x" * 900 + "\n\n"
                text = prefix + task
                auto = self.prepare(text)
                explicit = self.prepare(text, kvmem_query=dict(
                    message=0, start=len(prefix), end=len(text)))
                self.assertEqual(self.query(auto), task)
                self.assertEqual(auto.kvmem_query, explicit.kvmem_query)
                self.assertEqual(auto, explicit)
                self.assertLessEqual(len(auto) - auto.kvmem_query[0] // 32 * 32, 256)

    def test_parallel_requests_stop_at_history_and_explicit_overrides_win(self):
        self.engine.info["max_evaluation_tokens"] = 256
        task = "What is A17?\n\nWhat is B23?"
        for prior in ("Answer: Old?", "Question: archived?", "Previous material.",
                      "> What is the example?", "~~~\nWho is fake?\n~~~"):
            with self.subTest(prior=prior):
                text = "x" * 900 + "\n\n" + prior + "\n\n" + task
                auto = self.prepare(text)
                self.assertEqual(self.query(auto), task)
                last = self.prepare(text, kvmem_query=dict(
                    message=0, start=text.index("What is B23?"), end=len(text)))
                self.assertEqual(self.query(last), "What is B23?")
                self.assertEqual(last, auto)

    def test_do_not_cross_another_task_or_unrelated_history(self):
        prefix = "x" * 900 + "\nQuestion: archived?\n\n"
        for tail, expected in [
            ("Who signed it?", "Who signed it?"),
            ("Question: New?", "Question: New?"),
            ("Other material.\n\nReturn only the ID.", "Return only the ID."),
            ("Return only the ID for A17.", "Return only the ID for A17."),
            ("Output format: CSV\nQuestion: New?", "Question: New?"),
            ("Answer: old.\n\nNo prose.", "No prose."),
            ("```\nQuestion: fake?\n```\n\nNo prose.", "No prose."),
        ]:
            with self.subTest(tail=tail):
                self.assertEqual(self.query(self.prepare(prefix + tail)), expected)
        self.assertEqual(self.query(self.prepare("Question: " + "x" * 900 + "\n\nReturn only the ID.")),
                         "Return only the ID.")

    def test_aligned_fallback_accounts_for_the_template_and_rolling_page(self):
        ids = self.prepare("x" * 900)
        begin, end = ids.kvmem_query
        self.assertGreaterEqual(begin, 512)
        self.assertEqual(begin % 32, 0)
        self.assertLess(end, len(ids))
        self.assertLessEqual(len(ids) - begin, 128)
        self.assertGreater(len(ids) - begin + 32, 128)
        self.engine.info["kvmem_sink_tokens"] = 448
        ids = self.prepare("x" * 900)
        begin, end = ids.kvmem_query
        self.assertEqual((end - 1) // 32, begin // 32)
        self.engine.info["max_evaluation_tokens"] = 16
        self.assertEqual(self.query(self.prepare("x" * 900)), "x" * 900)

    def test_keep_bpe_token_straddling_task_and_partial_utf8_at_tile_start(self):
        # The first byte in the tile completes a character from an earlier page.
        pieces = {0: b"x", 1: b"\x80", 2: b"\n\nWhat", 3: b"?"}
        tok = mock.Mock()
        tok.token_bytes.side_effect = pieces.__getitem__
        ids = Prompt([0] * 896 + [1] + [0] * 95 + [2, 3] + [0] * 30, (6, 994))
        kvmem.single_turn_query(tok, ids, self.engine.info)
        self.assertEqual(ids.kvmem_query, (992, 994))
        self.assertEqual(tok.token_bytes.call_count, 98)
        tok.encode.assert_not_called()

    def test_reasoning_wrap_cannot_extend_the_projection_past_the_worker_limit(self):
        text = "x" * 900 + "\n\nWho?"
        original = self.prepare(text)
        begin, end = original.kvmem_query
        room = begin // 32 * 32 + 128 - len(original)
        at_limit = original + [42] * room
        self.assertEqual(at_limit.kvmem_query, (begin, end))
        continuation = at_limit + [42]
        self.assertEqual(continuation.kvmem_query, (0, 0))
        self.assertEqual(continuation.kvmem_owner, original.kvmem_owner)
        self.assertIsNone(continuation.kvmem_query_limit)
        self.assertEqual(original.kvmem_query, (begin, end))
        explicit = self.prepare(text, kvmem_query={"tokens": [begin, end]})
        self.assertEqual((explicit + [42] * (room + 1)).kvmem_query, (begin, end))

    def test_short_multiturn_tool_and_legacy_are_unchanged(self):
        short = "x" * 550 + "\n\nWho?"
        self.assertEqual(self.query(self.prepare(short)), short)
        text = "x" * 900 + "\n\nWho?"
        prior = [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hello"}]
        self.assertEqual(self.query(self.prepare(text, prefix=prior)), text)
        self.assertEqual(self.prepare(text, prefix=prior, role="tool").kvmem_query, (0, 0))
        self.engine.info["recall_strategy"] = "legacy"
        self.assertEqual(self.query(self.prepare(text)), text)


class PromptPolicyHTTP(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory(prefix="poly-prompt-policy-")
        self.addCleanup(directory.cleanup)
        self.config = Path(directory.name) / "strata-test.json"
        tok = server.ByteTokenizer()
        self.engine = server.MockEngine(tok, "ok", max_context=256)
        self.engine.info = {"kvmem": 1}
        self.svc = server.Service(self.engine, tok, ChatTemplate(SOURCE / "serve/chat_template.jinja"))
        self.svc.config_path = str(self.config)
        self.httpd = server.serve(self.svc, port=0)
        self.addCleanup(self.httpd.server_close)
        self.addCleanup(self.httpd.shutdown)
        self.base = "http://127.0.0.1:" + str(self.httpd.server_address[1])

    def request(self, path, body):
        req = urllib.request.Request(self.base + path, data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        try:
            response = urllib.request.urlopen(req, timeout=10)
        except urllib.error.HTTPError as error:
            response = error
        with response:
            return response.code, json.load(response)

    def test_single_turn_task_reaches_engine_without_client_hint(self):
        self.engine.max_context = 4096
        self.engine.info.update(recall_strategy="layerwise", kvmem_budget=512, kvmem_reserve=192,
                                kvmem_block_tokens=32, kvmem_sink_tokens=32, max_evaluation_tokens=128)
        text = "x" * 900 + "\n\nList all names."
        messages = [{"role": "user", "content": text}]
        for path, request in (
            ("/v1/chat/completions", {"messages": messages, "max_tokens": 32}),
            ("/v1/messages", {"messages": messages, "max_tokens": 32}),
            ("/v1/responses", {"input": text, "store": False, "max_output_tokens": 32}),
        ):
            with self.subTest(path=path), mock.patch.object(self.engine, "generate", wraps=self.engine.generate) as run:
                status, response = self.request(path, request)
                self.assertEqual(status, 200, response)
                ids = run.call_args.args[0]
                self.assertIn(text, self.engine.tok.decode(ids))
                self.assertEqual(self.engine.tok.decode(ids[slice(*ids.kvmem_query)]), "List all names.")

    def test_config_rejection_does_not_write_config_or_backup(self):
        for args in ([], ["--kvmem-budget", "128"]):
            self.config.write_text(json.dumps({"args": args}), encoding="utf-8")
            before = self.config.read_bytes()
            status, body = self.request("/config", {"set": {"fit_max_tokens": True, "truncate_middle": True}})
            self.assertEqual(status, 400, body)
            self.assertIn("truncate_middle", body["error"]["message"])
            self.assertEqual(self.config.read_bytes(), before)
            self.assertEqual(list(self.config.parent.iterdir()), [self.config])
        for value in (False, None):
            self.config.write_text(json.dumps({"args": ["--kvmem-budget", "128"], "truncate_middle": True}))
            status, body = self.request("/config", {"set": {"truncate_middle": value}})
            self.assertEqual(status, 200, body)
            self.assertFalse(json.loads(self.config.read_text()).get("truncate_middle", False))

    def test_three_api_routes_return_400_for_stale_enabled_setting(self):
        self.svc.truncate_middle = True
        for path, body in (
            ("/v1/chat/completions", {"messages": [{"role": "user", "content": "hi"}]}),
            ("/v1/messages", {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 8}),
            ("/v1/responses", {"input": "hi", "store": False}),
        ):
            with self.subTest(path=path), mock.patch.object(self.engine, "generate") as generate:
                status, body = self.request(path, body)
                self.assertEqual(status, 400, body)
                self.assertIn("truncate_middle", body["error"]["message"])
                generate.assert_not_called()


class Qwen4History(unittest.TestCase):
    def setUp(self):
        self.tok = server.ByteTokenizer()
        engine = server.MockEngine(self.tok, "ok", max_context=131072)
        engine.info = {"kvmem": 1}
        template = frontend.ChatTemplate(SOURCE / "serve/fixtures/qwen4_template.jinja")
        self.svc = server.Service(engine, self.tok, template)
        self.addCleanup(self.svc.drop_embeddings)
        self.svc.client_reasoning_history = True
        self.svc.preserve_thinking = False
        self.messages = [
            dict(role="user", content="Keep <think>user sample</think> literal."),
            dict(role="assistant", content="Visible answer", reasoning_content="PAST-THOUGHT " * 512),
            dict(role="user", content="Read the report and return its status."),
            dict(role="assistant", content="", reasoning_content="TOOL-THOUGHT",
                 tool_calls=[dict(id="call_a", type="function",
                                  function=dict(name="read", arguments='{"path":"answer.txt"}'))]),
            dict(role="tool", tool_call_id="call_a", content="PASSED <think>tool sample</think>"),
        ]

    def prepare(self, messages, **kwargs):
        request = dict(messages=messages, chat_template_kwargs=kwargs)
        args = frontend.openai_to_messages(request)
        original = copy.deepcopy(args)
        ids, thinking, _ = self.svc.prepare(*args, 128, req=request)
        self.assertEqual(args, original)
        self.assertEqual(ids, self.svc.encode_prompt(*args, store=False))
        self.assertEqual(self.tok.decode(ids), self.svc.render_prompt(*args))
        return ids, thinking

    def test_tool_step_and_next_user_match_clean_input(self):
        for extra in ([], [dict(role="user", content="Now add 17 and 26.")]):
            messages = self.messages + extra
            clean = copy.deepcopy(messages)
            for msg in clean:
                msg.pop("reasoning_content", None)
            ids, thinking = self.prepare(messages)
            expected, _ = self.prepare(clean)
            self.assertTrue(thinking)
            self.assertEqual(ids, expected)
            self.assertEqual(ids.kvmem_query, expected.kvmem_query)
            self.assertEqual(ids.kvmem_canonical_end, expected.kvmem_canonical_end)
            self.assertEqual(ids.kvmem_user_anchor_spans, expected.kvmem_user_anchor_spans)
            text = self.tok.decode(ids)
            for value in ("Visible answer", "user sample", "answer.txt", "PASSED", "tool sample"):
                self.assertIn(value, text)
            if extra:
                a, b = ids.kvmem_query
                self.assertEqual(self.tok.decode(ids[a:b]), extra[0]["content"])
            else:
                self.assertEqual(ids.kvmem_query, (0, 0))

    def test_request_override_is_local_and_independent_of_new_thinking(self):
        for default in (False, True):
            self.svc.preserve_thinking = default
            for setting in (True, False, None):
                options = {} if setting is None else {"preserve_thinking": setting}
                ids, thinking = self.prepare(self.messages, **options)
                self.assertTrue(thinking)
                for value in ("PAST-THOUGHT", "TOOL-THOUGHT"):
                    self.assertEqual(value in self.tok.decode(ids), default if setting is None else setting)
        ids, thinking = self.prepare(self.messages, preserve_thinking=False, enable_thinking=False)
        self.assertFalse(thinking)
        self.assertNotIn("TOOL-THOUGHT", self.tok.decode(ids))

    def test_missing_kwarg_cannot_reenable_template_or_restoration(self):
        self.svc.client_reasoning_history = False
        with mock.patch.object(self.svc, "_restore_reasoning_and_digest", side_effect=AssertionError):
            ids, _ = self.prepare(self.messages)
        self.assertNotIn("THOUGHT", self.tok.decode(ids))

    def test_only_remove_leading_inline_assistant_thinking(self):
        self.messages[1].pop("reasoning_content")
        self.messages[1]["content"] = "  <think>INLINE</think> <think>INLINE2</think>Shown <think>literal</think>"
        ids, _ = self.prepare(self.messages)
        self.assertNotIn("INLINE", self.tok.decode(ids))
        self.assertIn("Shown <think>literal</think>", self.tok.decode(ids))
        ids, _ = self.prepare(self.messages, preserve_thinking=True)
        self.assertIn("INLINE", self.tok.decode(ids))

    def test_other_architectures_and_unmanaged_frontend_are_unchanged(self):
        for qwen4, managed, info in ((False, True, {"kvmem": 1}), (True, False, {})):
            self.svc.qwen4 = qwen4
            self.svc.client_reasoning_history = managed
            self.svc.engine.info = info
            messages, kwargs = kvmem.prompt_history(self.svc, self.messages, {})
            self.assertIs(messages, self.messages)
            self.assertEqual(kwargs, {})


if __name__ == "__main__":
    unittest.main()
