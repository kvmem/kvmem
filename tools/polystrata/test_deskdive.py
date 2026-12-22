"""DeskDive history tests against the prepared PolyStrata request and stream formats."""
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
import urllib.request

SOURCE = Path(os.environ.get("POLYSTRATA_SOURCE", Path(__file__).resolve().parents[2] / "backends/polystrata/terminal"))
sys.path.insert(0, str(SOURCE))
from serve.frontend import ChatTemplate, images_of, openai_to_messages
from serve.kvmem import Prompt
from serve.kvmem_deskdive import MARKER, OMITTED, ScreenHistory
from serve.server import ByteTokenizer, MockEngine, Service, StrataEngine, serve


JPEG = "data:image/jpeg;base64,"
TOOLS = [{"type": "function", "function": {"name": "wait", "parameters": {
    "type": "object", "properties": {"ms": {"type": "integer"}}, "required": ["ms"]}}}]


def observation(code, text=""):
    parts = [{"type": "text", "text": text}] if text else []
    return {"role": "user", "content": parts + [{"type": "image_url", "image_url": {"url": JPEG + code}}]}


def receipt(call_id):
    return {"role": "tool", "tool_call_id": call_id, "content": '{"status":"executed"}'}


def request(history, *messages, marker=MARKER, model="qwen4", domain=b"", owner=None):
    body = {"prompt_cache_key": marker, "messages": list(messages), "model": model, "tools": TOOLS}
    if owner:
        body["kvmem"] = {"conversation_id": owner}
    parsed, tools, _ = openai_to_messages(body)
    return history.begin(body, parsed, tools, domain)


def complete(turn, call_id, finish="tool_calls"):
    call = {"id": call_id, "type": "function", "function": {"name": "wait", "arguments": '{"ms":1000}'}}
    chunks = [{"choices": [{"delta": {"tool_calls": [call]}, "finish_reason": None}]},
              {"choices": [{"delta": {}, "finish_reason": finish}], "usage": {}}]
    list(turn.observe(c for c in chunks))
    return [{"role": "assistant", "content": "", "tool_calls": [call]}, receipt(call_id)]


class DeskDiveTest(unittest.TestCase):
    def setUp(self):
        self.history = ScreenHistory(3)
        self.first = observation("AAAA", "read item")
        self.text = {"role": "user", "content": "read item"}

    def test_both_opt_in_and_exact_link_required(self):
        self.assertIsNone(request(self.history, self.first, marker=None))
        turn = request(self.history, self.first)
        reply = complete(turn, "one")
        question = {"role": "user", "content": "What did it say?"}
        self.assertEqual(images_of(request(self.history, self.text, *reply, question).messages), [JPEG + "AAAA"])
        self.assertIsNone(request(self.history, self.text, *reply, question, model="other"))
        self.assertIsNone(request(self.history, self.text, *reply, question, domain=b"different"))
        self.assertIsNone(request(self.history, self.text, *reply, question, owner="other"))
        self.assertIsNone(request(self.history, self.first, domain=None))
        self.assertIsNone(request(self.history, self.text, *reply, question, marker=None))
        self.assertIsNone(request(self.history, question, *reply))
        self.assertIsNone(request(self.history, self.text, reply[0], receipt("two")))
        self.assertIsNone(request(self.history, self.first, *reply, observation("BBBB")))
        self.assertIsNone(request(self.history, self.text, *complete(turn, "partial", finish="length")))

    def test_parallel_chains_do_not_match_by_text(self):
        other = observation("BBBB", "read item")
        a = complete(request(self.history, self.first), "a")
        b = complete(request(self.history, other), "b")
        for reply, code in [(b, "BBBB"), (a, "AAAA")]:
            self.assertEqual(images_of(request(self.history, self.text, *reply).messages), [JPEG + code])

    def test_followup_after_terminal_answer_requires_completed_chain(self):
        first = complete(request(self.history, self.first), "one")
        second = request(self.history, self.text, *first, observation("BBBB"))
        previous = [self.text, *first, {"role": "user", "content": OMITTED}]
        answer = {"role": "assistant", "content": "Done."}
        query = {"role": "user", "content": "@screen:1 what was there?"}
        self.assertIsNone(request(self.history, *previous, answer, query))
        list(second.observe(c for c in [{"choices": [{"delta": {}, "finish_reason": "stop"}]}]))
        turn = request(self.history, *previous, answer, query)
        self.assertEqual(images_of(turn.messages), [JPEG + "AAAA", JPEG + "BBBB"])
        self.assertEqual(turn.priority, 1)
        previous[-1] = self.text
        self.assertIsNone(request(self.history, *previous, answer, query))

    def test_priority_is_for_fresh_queries_only(self):
        engine = MockEngine(ByteTokenizer(), "ok")
        engine.info = {"kvmem": 1, "media_priority": 1}
        engine.turn_ids = set()
        ids = Prompt([1, 2, 3], (1, 3))
        self.assertNotIn("media_priority", StrataEngine.turn_key(engine, ids))
        ids.kvmem_media_priority = 2
        self.assertIn(" media_priority=2", StrataEngine.turn_key(engine, ids))
        self.assertNotIn("media_priority", StrataEngine.turn_key(engine, ids, continuation=True))

    def test_compaction_and_exact_repeats(self):
        transcript = []
        for i, (code, expected) in enumerate([("A", "A"), ("A", "A"), ("B", "AB"), ("C", "ABC"),
                                               ("D", "AD"), ("E", "ADE")]):
            msg = observation(code) if i else observation(code, "read item")
            turn = request(self.history, *transcript, msg)
            self.assertEqual(images_of(turn.messages), [JPEG + x for x in expected])
            self.assertEqual(turn.stats["duplicate"], i == 1)
            self.assertEqual(turn.stats["dropped"], 2 if i == 4 else 0)
            if i == 1:
                self.assertEqual(turn.messages[-1]["role"], "tool")
                self.assertIn("same screenshot", turn.messages[-1]["content"])
            transcript.append({"role": "user", "content": OMITTED} if i else self.text)
            transcript.extend(complete(turn, str(i)))
        for number, priority in [(1, 1), (2, 1), (3, 0), (4, 0), (5, 2), (6, 3), (7, 0)]:
            followup = {"role": "user", "content": f"@screen:{number} read this"}
            turn = request(self.history, *transcript, followup)
            self.assertEqual(turn.priority, priority)
            self.assertEqual(turn.stats["reference"], "available" if priority else "unavailable")
        question = request(self.history, *transcript, observation("E", "new question"))
        self.assertFalse(question.stats["duplicate"])
        self.assertEqual(question.messages[-1]["content"][0]["text"], "new question")

    def test_expiry_and_byte_cap(self):
        expired = ScreenHistory(2, ttl=0)
        reply = complete(request(expired, self.first), "a")
        self.assertIsNone(request(expired, self.text, *reply))
        tiny = ScreenHistory(2, max_bytes=len(JPEG) + 4)
        reply = complete(request(tiny, self.first), "b")
        turn = request(tiny, self.text, *reply, observation("BBBB"))
        self.assertEqual(images_of(turn.messages), [JPEG + "BBBB"])
        complete(turn, "c")
        self.assertIsNone(request(tiny, self.text, *reply))
        self.assertIsNone(request(tiny, observation("OVERSIZE")))

    def test_http_stream_rehydrates_image_only_followup(self):
        tok = ByteTokenizer()
        engine = MockEngine(tok, ["<tool_call>\n<function=wait>\n<parameter=ms>\n1000\n</parameter>\n"
                                  "</function>\n</tool_call>", "done"])
        engine.info = {"kvmem": 1, "media_priority": 1}
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)

        class Reader:
            dir = Path(directory.name)

            def encode(self, source):
                path = self.dir / (source[-4:] + ".sve")
                path.write_bytes(source.encode())
                return path, 5

        service = Service(engine, tok, ChatTemplate(SOURCE / "serve/chat_template.jinja"), vision=Reader())
        service.deskdive_memory = self.history
        server = serve(service, port=0)
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)

        def send(messages):
            body = {"model": "qwen4", "messages": messages, "tools": TOOLS, "prompt_cache_key": MARKER,
                    "chat_template_kwargs": {"enable_thinking": False}, "stream": True,
                    "stream_options": {"include_usage": True}}
            req = urllib.request.Request(f"http://127.0.0.1:{server.server_port}/v1/chat/completions",
                                         data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=10) as response:
                return [json.loads(line[6:]) for line in response if line.startswith(b"data: {")]

        chunks = send([self.first])
        self.assertEqual(chunks[-1]["usage"]["deskdive"]["frames"], 1)
        call_id = next(c["id"] for chunk in chunks for item in chunk["choices"]
                       for c in item["delta"].get("tool_calls", []) if c.get("id"))
        assistant = {"role": "assistant", "content": "", "tool_calls": [
            {"id": call_id, "type": "function", "function": {"name": "wait", "arguments": '{"ms":1000}'}}]}
        prefix = [self.text, assistant, receipt(call_id)]
        chunks = send([*prefix, observation("BBBB")])
        self.assertEqual(chunks[-1]["usage"]["deskdive"]["frames"], 2)
        self.assertEqual(engine.last_prompt.count(tok.encode("<|image_pad|>", parse_special=True)[0]), 10)
        chunks = send([*prefix, {"role": "user", "content": OMITTED}, {"role": "assistant", "content": "done"},
                       observation("CCCC", "@screen:1 compare")])
        self.assertEqual(chunks[-1]["usage"]["deskdive"]["frames"], 3)
        self.assertEqual(chunks[-1]["usage"]["deskdive"]["media_priority"], 1)


if __name__ == "__main__":
    unittest.main()
