"""Exercise the public text API with a live GB10 worker under scripts/check."""

import contextlib
import json
import sys
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from http.server import HTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "chat"))
from document import CHUNK, prepare
from inkling import EOS, MODEL, TEXT, Session
from server import Handler

CHAT = "/v1/chat/completions"


def turn(text, limit=256, **opts):
    return dict(
        model=MODEL,
        messages=[dict(role="user", content=text)],
        max_tokens=limit,
        temperature=0,
        reasoning_effort="none",
        **opts,
    )


class Live(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.session = Session()
        cls.addClassCleanup(cls.session.close)
        cls.server = HTTPServer(("127.0.0.1", 0), Handler)
        cls.server.session = cls.session
        cls.addClassCleanup(cls.server.server_close)
        cls.base = "http://127.0.0.1:%d" % cls.server.server_port
        thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        thread.start()
        cls.addClassCleanup(thread.join, 2)
        cls.addClassCleanup(cls.server.shutdown)

    def request(self, path, body=None):
        payload = None if body is None else json.dumps(body).encode()
        with urllib.request.urlopen(self.base + path, payload, timeout=300) as response:
            if response.headers.get_content_type() == "text/event-stream":
                events = [
                    line.decode().removeprefix("data: ").strip()
                    for line in response
                    if line.startswith(b"data: ")
                ]
                self.assertEqual(events.pop(), "[DONE]")
                return [json.loads(x) for x in events]
            if path == "/metrics":
                return response.read().decode()
            return json.load(response)

    def test_metadata_and_errors(self):
        self.assertTrue(self.request("/health")["ready"])
        self.assertEqual(self.request("/v1/models")["data"][0]["id"], MODEL)
        body = turn("Give a one-word reply.")
        tok = self.request("/tokenize", body)
        self.assertEqual(tok["count"], len(tok["tokens"]))
        self.assertEqual(tok["tokens"], self.session.codec.render(body))
        for change in (
            {"max_tokens": 0},
            {"temperature": -1},
            {"n": 2},
            {"messages": []},
            {"messages": [{"role": "invalid", "content": "?"}]},
            {"top_p": 0.1},
        ):
            with self.assertRaises(urllib.error.HTTPError) as err:
                self.request(CHAT, {**body, **change})
            with contextlib.closing(err.exception):
                self.assertEqual(err.exception.code, 400)
        self.assertTrue(self.request("/health")["ready"])

    def test_rewind_and_stream(self):
        body = turn("Reply with just the single word BIRCH.")
        one = self.request(CHAT, {**body, "max_tokens": 1})
        self.assertEqual(one["usage"]["completion_tokens"], 1)
        stream = self.request(
            CHAT,
            {
                **body,
                "stream": True,
                "stream_options": {"include_usage": True, "continuous_usage_stats": True},
            },
        )
        text = "".join(e["choices"][0]["delta"].get("content", "") for e in stream if e["choices"])
        self.assertIn("BIRCH", text.upper())
        self.assertEqual(stream[-2]["choices"][0]["finish_reason"], "stop")
        self.assertEqual(text.strip().upper().strip(".`"), "BIRCH")
        self.assertEqual(stream[-1]["choices"], [])
        usage = stream[-1]["usage"]
        self.assertEqual(usage["prompt_tokens_details"]["cached_tokens"], usage["prompt_tokens"] - 1)
        counts = [e["usage"]["completion_tokens"] for e in stream if "usage" in e]
        self.assertEqual(counts, sorted(counts))
        self.assertLessEqual(counts[-1], body["max_tokens"])
        self.assertEqual(usage["total_tokens"], usage["completion_tokens"] + usage["prompt_tokens"])
        self.assertGreater(usage["step_stats"]["steps"], 0)
        self.assertIn("inkling_generated_tokens_total", self.request("/metrics"))

    def test_reuse_document(self):
        doc = "Notes from the expedition\n" + "Day 1. The sea was calm. We ate oats.\n" * 280
        first = self.request(CHAT, turn(doc + "What food is mentioned? Answer briefly."))
        self.assertGreater(first["usage"]["prompt_tokens"], 2048)
        next_reply = self.request(CHAT, turn(doc + "Give the state of the sea. Answer briefly."))
        hit = next_reply["usage"]["prompt_tokens_details"]["cached_tokens"]
        self.assertGreater(hit, first["usage"]["prompt_tokens"] - 150)
        # Even "none" permits a short reasoning segment. Budget for
        # it before checking the visible answer and the stop marker.
        self.assertEqual(next_reply["choices"][0]["finish_reason"], "stop")
        self.assertIn("calm", next_reply["choices"][0]["message"]["content"].lower())

    def test_reuse_document_before_long_questions(self):
        doc = dict(role="user", content="The team packed apples and oats.\n" * 600)
        last = 0
        for request in ("List all food. ", "Pick a fruit. "):
            body = turn(request * 160, limit=6)
            body["messages"].insert(0, doc)
            ids, boundary = self.session.codec.render_split(body)
            self.assertGreater(boundary, 2048)
            self.assertGreater(len(ids) - boundary, 512)
            usage = self.request(CHAT, body)["usage"]
            self.assertEqual(usage["prompt_tokens"], len(ids))
            self.assertEqual(self.session.saved, ids[:boundary])
            if last:
                self.assertEqual(usage["prompt_tokens_details"]["cached_tokens"], last - 1)
            last = boundary

    def test_changed_question_on_single_line_document(self):
        # Exercise both the CPU split and worker checkpoint on a long
        # message with neither a space nor a newline.
        doc = "图书馆的借阅记录已经按照时间顺序整理完成。" * 800
        seen = 0
        for question in ("这些记录来自哪里？", "这些记录按照什么顺序排列？"):
            body = turn(doc + question, limit=4)
            usage = self.request(CHAT, body)["usage"]
            self.assertGreater(usage["prompt_tokens"], 12000)
            exact = self.session.codec.tok.encode(doc + question, add_special_tokens=False).ids
            wire = self.request("/tokenize", body)["tokens"]
            self.assertEqual(wire[-1 - len(exact) : -1], exact)
            self.assertEqual(usage["prompt_tokens"], len(wire))
            if seen:
                self.assertGreater(usage["prompt_tokens_details"]["cached_tokens"], seen - 150)
            seen = usage["prompt_tokens"]

    def test_consecutive_trims(self):
        s = self.session
        for base in (0, 64):
            s.clear()
            ids = list(range(200, 328))
            if base:
                s.sync(ids[:base])
                s.mark()
            s.sync(ids)
            s.command("flush")
            self.assertEqual(s.sync(ids[:104]), 103)
            self.assertEqual(s.sync(ids[:88]), max(0, base - 1))
            self.assertEqual(s.history, ids[:88])
            self.assertIn("len=88 ", s.command("stats") + " ")
        s.clear()

    def test_append_one_turn(self):
        s = self.session
        base = s.codec.render(turn("Here are my notes. " * 210))
        question = [200000, TEXT, 25, 200010]
        s.sync(base)
        s.mark()
        s.sync(base + question, auto_mark=False)
        reference = list(s.stream(48, 719, 1.0, TEXT))
        s.reset()
        self.assertEqual(s.continue_with(question), len(base) - 1)
        self.assertEqual(s.history, base + question)
        self.assertEqual(list(s.stream(48, 719, 1.0, TEXT)), reference)

    def test_document_resume(self):
        s = self.session
        ids = s.codec.render(turn("Material for reading. " * 1400))
        self.assertTrue(CHUNK + 1 < len(ids) < 2 * CHUNK)

        def answer():
            s.sync(ids + [200000, TEXT, 25, 200010], auto_mark=False)
            return list(s.stream(10, 65, 0, TEXT))

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            prepare(s, ids, directory=root, interval=CHUNK, quiet=True)
            [image] = root.glob("*.img")
            first = answer()
            s.reset()
            self.assertEqual(ids, s.history)
            s.clear()
            # Overwriting the existing checkpoint would fail.
            prepare(s, ids, directory=root, interval=CHUNK, quiet=True)
            self.assertEqual([image], list(root.glob("*.img")))
            self.assertEqual(first, answer())
            self.assertIn(f"len={len(s.history)} ", s.command("stats"))
            # A valid but unrelated image under the expected name must fail.
            s.clear()
            s.sync([10, 11, 12])
            image.rename(root / "actual.img")
            s.store(image)
            with self.assertRaisesRegex(ValueError, "disagree"):
                prepare(s, ids, directory=root, interval=CHUNK, quiet=True)
        s.clear()

    def test_sampled_checkpoint(self):
        s = self.session
        s.clear()
        ids = s.codec.render(turn("Name three Japanese cities."))
        s.sync(ids)
        s.mark()
        with tempfile.TemporaryDirectory() as root:
            img = Path(root) / "conversation with spaces.img"
            s.store(img)
            self.assertEqual(img.stat().st_mode & 0o077, 0)
            with self.assertRaises(RuntimeError):
                s.store(img)

            def reply():
                return list(s.stream(32, 1729, 1.0, TEXT))

            tokens = reply()
            self.assertGreater(len(tokens), 1)
            s.reset()
            self.assertEqual(tokens, reply())
            s.load(img)
            self.assertEqual(s.history, ids)
            self.assertEqual(tokens, reply())
            self.assertTrue(s.history[-1] == EOS or len(tokens) == 32)

    def test_cancel_then_reuse(self):
        s = self.session
        prompt = s.codec.render(turn("Please count from one to five hundred, one number per line."))
        s.sync(prompt)
        stream = s.stream(2048, 7, 0)
        next(stream)
        s.cancel()
        s.cancel()
        list(stream)
        self.assertEqual(s.last_reason, "cancelled")
        self.assertLess(len(s.history), len(prompt) + 2048)
        self.assertIn(f"len={len(s.history)} ", s.command("stats"))
        s.cancel()
        s.sync(s.codec.render(turn("Write hello in French.")))
        self.assertTrue(list(s.stream(12, 7, 0)))
        self.assertNotEqual(s.last_reason, "cancelled")
        self.assertIn(f"len={len(s.history)} ", s.command("stats"))

    def test_tool_call(self):
        # Parse one local function call. Never execute model output.
        f = dict(
            name="lookup_weather",
            description="Look up today's weather in a city.",
            parameters={"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]},
        )
        answer = self.request(
            CHAT,
            turn(
                "Use lookup_weather to find today's weather in Kyoto.",
                160,
                tools=[dict(type="function", function=f)],
            ),
        )
        choice = answer["choices"][0]
        self.assertEqual(choice["finish_reason"], "tool_calls")
        tool = choice["message"]["tool_calls"][0]["function"]
        self.assertEqual(tool["name"], f["name"])
        self.assertIn("Kyoto", json.loads(tool["arguments"])["city"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
