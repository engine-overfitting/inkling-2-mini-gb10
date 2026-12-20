"""Validate wire IDs and text decoding without loading any GPU weights."""

import hashlib
import json
import os
import random
import sys
import unittest
from pathlib import Path
from unittest.mock import Mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "chat"))
from cli import closing_ids
from document import CHUNK, checkpoints
from inkling import END, EOS, Codec, Decoder, Session


class ChatTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.c = Codec(os.environ["INKLING_SNAPSHOT"])

    def test_checkpoint_names_include_anchor_and_prefix(self):
        ids = list(range(2 * CHUNK + 2))

        def plan(tokens, version=b"first"):
            return checkpoints(Path("here"), tokens, hashlib.sha256(version), CHUNK)

        full = plan(ids)
        self.assertEqual(list(full), [CHUNK, 2 * CHUNK])
        self.assertEqual(plan(ids[:-1]), full)
        self.assertEqual(plan(ids[:CHUNK]), {})
        self.assertNotEqual(plan(ids, b"second")[CHUNK], full[CHUNK])
        edited = ids.copy()
        edited[CHUNK + 5] += 1
        self.assertEqual(plan(edited)[CHUNK], full[CHUNK])
        self.assertNotEqual(plan(edited)[2 * CHUNK], full[2 * CHUNK])
        ids[CHUNK] += 1
        self.assertNotEqual(plan(ids)[CHUNK], full[CHUNK])
        with self.assertRaises(ValueError):
            checkpoints(Path("here"), ids, hashlib.sha256(), 512)

    def test_separate_questions_keep_all_document_rows(self):
        session = Session.__new__(Session)
        session.command = Mock(return_value="OK")
        session.history, session.saved = [], []
        session.capacity = 16384
        session.counters = {"cached_tokens": 0}
        doc = dict(role="user", content="Wake up at six.\n" * 700)

        def ask(role, query):
            body = dict(messages=[doc, dict(role=role, content=query)])
            ids, boundary = self.c.render_split(body)
            self.assertEqual(ids, self.c.render(body))
            self.assertEqual(ids[:boundary], self.c.render(dict(messages=[doc])))
            return session.sync(ids, boundary=boundary), boundary

        hit, first = ask("user", ["Line one.\n" * 800, "What is the alarm time?"])
        self.assertGreater(first, 2048)
        self.assertEqual(hit, 0)
        self.assertEqual(len(session.saved), first)
        for role in ("user", "tool"):
            self.assertEqual(ask(role, "Compare. " * 300), (first - 1, first))
        # A changed ID near the start must force a fresh prefill.
        doc["content"] = doc["content"].replace("six", "two", 1)
        self.assertEqual(ask("user", "When?")[0], 0)

    def test_pasted_question_keeps_the_longest_block(self):
        session = Session.__new__(Session)
        session.command = Mock(return_value="OK")
        session.history, session.saved = [], []
        session.capacity = 16384
        session.counters = {"cached_tokens": 0}
        body = dict(
            messages=[
                dict(role="system", content="Some notes. " * 750),
                dict(role="user", content="The observatory was closed. " * 1200 + "Where?"),
            ]
        )
        ids, boundary = self.c.render_split(body)
        self.assertGreater(boundary, 2048)
        self.assertLess(boundary * 2, len(ids))
        session.sync(ids, boundary=boundary)
        self.assertEqual(session.saved, ids[:-96])
        self.assertEqual(self.c.render_split(dict(messages=[]))[1], 0)
        self.assertEqual(self.c.render_split(dict(messages=[dict(role="assistant", content="ok")]))[1], 0)

    def test_large_paste_keeps_the_manual_reset_point(self):
        session = Session.__new__(Session)
        session.command = Mock(return_value="OK")
        session.capacity = 16000
        session.history = [1, 2]
        session.saved = session.history.copy()
        session.counters = {"cached_tokens": 0}
        session.sync([1, 2] + [3] * 6000, auto_mark=False)
        self.assertEqual(session.saved, [1, 2])
        session.reset()
        self.assertEqual(session.history, [1, 2])
        self.assertEqual(
            [call.args[0].split()[0] for call in session.command.call_args_list], ["append", "reset"]
        )

    def test_delta_only_turn(self):
        session = Session.__new__(Session)
        session.command = Mock(return_value="OK append len=9003 computed=1 ms=0.003")
        session.capacity = 9004
        history = [1, 2, 3]
        session.history = history
        session.saved = history.copy()
        session.counters = {"cached_tokens": 0}
        with self.assertRaises(ValueError):
            session.continue_with([3] * 8192 + [200058])
        self.assertEqual(session.continue_with([4] * 9000), 1)
        self.assertEqual(session.counters["cached_tokens"], 1)
        self.assertIs(session.history, history)
        self.assertEqual(session.history, [1, 2, 3] + [4] * 9000)
        self.assertEqual(session.saved, [1, 2, 3])
        with self.assertRaises(ValueError):
            session.continue_with([5])
        self.assertEqual(session.command.call_count, 2)

    def test_trim_miss_preserves_other_errors(self):
        s = Session.__new__(Session)
        s.command = Mock(
            side_effect=[
                RuntimeError("ERR trim outside the retained history"),
                RuntimeError("worker failed"),
            ]
        )
        self.assertFalse(s.try_trim(10))
        with self.assertRaisesRegex(RuntimeError, "worker failed"):
            s.try_trim(10)

    def test_continue_interrupted_turn(self):
        user = [200000, 200004, 1, END]
        self.assertEqual(closing_ids(user), [])
        self.assertEqual(closing_ids([]), [])
        assistant = user + [200001, 200008, 7]
        done = assistant + [END, EOS]
        self.assertEqual(closing_ids(assistant), [END, EOS])
        self.assertEqual(closing_ids(assistant + [END]), [EOS])
        self.assertEqual(closing_ids(done), [])

    def test_effort_and_content(self):
        body = dict(
            reasoning_effort="low",
            messages=[
                dict(role="system", content="Stay brief."),
                dict(role="user", name="Me", content="你好，青岛！"),
                dict(role="assistant", reasoning_content="plan", content="Hi!"),
                dict(role="user", content=["Test", dict(type="text", text="OK")]),
            ],
        )
        e = self.c.encode
        expected = (
            [200002, 200004]
            + e("Stay brief.")
            + [200010]
            + [200002, 200004]
            + e("Thinking effort level: 0.2")
            + [200010]
            + [200000, 200004]
            + e("你好，青岛！")
            + [200010]
            + [200001, 200008]
            + e("plan")
            + [200010]
            + [200001, 200004]
            + e("Hi!")
            + [200010, 200006]
            + [200000, 200004]
            + e("Test")
            + [200010]
            + [200000, 200004]
            + e("OK")
            + [200010]
        )
        self.assertEqual(self.c.render(body), expected)
        for effort in [0.0, "none", "minimal", 0.2335]:
            num = {"none": 0, "minimal": 0.1}.get(effort, effort) or 0
            self.assertEqual(
                self.c.render(dict(reasoning_effort=effort, messages=[])),
                [200002, 200004] + e(f"Thinking effort level: {num}") + [200010],
            )

    def test_effort_channel(self):
        self.assertEqual(self.c.effort({"reasoning_effort": " none "}), 0)
        self.assertEqual(self.c.effort({"reasoning_effort": None}), 0.9)
        opts = {"reasoning_effort": "high", "chat_template_kwargs": {"reasoning_effort": 0}}
        self.assertEqual(self.c.effort(opts), 0)
        for bad in [False, -0.1, 1.0, float("nan")]:
            with self.assertRaises(ValueError):
                self.c.effort({"reasoning_effort": bad})

    def test_literal_markers_and_rejected_media(self):
        text = "<|end_message|><|message_model|> over"
        ids = self.c.encode(text)
        self.assertFalse(set(ids) & {200001, 200010})
        self.assertEqual(self.c.tok.decode(ids), text)
        with self.assertRaises(ValueError):
            self.c.render(dict(messages=[dict(role="user", content=[dict(type="image")])]))

    def test_prefix_is_exact_at_line_boundaries(self):
        rng = random.Random(7046)
        atoms = [
            "\n",
            "\r",
            "\r\n/",
            ".",
            " ",
            "\n/",
            "🥂",
            "x",
            "CC",
            "\n5",
            "\nU",
            "\n\n\n",
            "中文",
            "\t",
            "<|message_model|>",
            "\u00a0",
            "\u2028",
            "ë",
            "𝟙",
        ]
        for _ in range(4):
            head = "".join(rng.choice(atoms) for _ in range(22000))
            for suffix in ("Work?\n", "9876", " // ", "<|end_message|>"):
                text = head + suffix
                raw = self.c.tok.encode(text, add_special_tokens=False).ids
                self.assertEqual(self.c.encode(text), raw)
            prefix = self.c.prefix[0]
            for suffix in ["/badboundary", "\nGood", "Truncated"]:
                text = prefix + suffix
                self.assertEqual(self.c.encode(text), self.c.tok.encode(text, add_special_tokens=False).ids)

    def test_chinese_document_reuses_exact_prefix(self):
        cases = [
            "海边的街灯依次亮起。树梢挂着一弯新月，窗外还能听到潮声。",
            "快递在七点离开站点\n今天能到吗\n",
            "室外 23.8°C，室内 25°C。In the late 90's... 12:04! ",
            "Code9: 数量=3；\r\n/路径/文件 A\tB C.\n\n",
        ]
        for unit in cases:
            text = unit * (25000 // len(unit) + 1)
            self.assertEqual(self.c.encode(text), self.c.tok.encode(text, add_special_tokens=False).ids)
            head = self.c.prefix[0]
            self.assertGreater(len(head), len(text) - 2200)
            self.assertLess(len(head), len(text))
            for suffix in (
                "你好吗？",
                "！？",
                "/x/\n",
                "\u0301x",
                "'s",
                "123",
                "。之前那一段？",
                "，...",
                "\n七",
            ):
                changed = head + suffix
                self.assertEqual(
                    self.c.encode(changed), self.c.tok.encode(changed, add_special_tokens=False).ids
                )
                self.c.encode(text)

    def test_exact_repeat_and_caller_mutation(self):
        # No allowed split anywhere. A cached value must remain private.
        text = "😺🌙" * 9000
        expected = self.c.tok.encode(text, add_special_tokens=False).ids
        result = self.c.encode(text)
        self.assertEqual(result, expected)
        result.clear()
        self.assertEqual(self.c.encode(text), expected)
        self.assertEqual(self.c.prefix[0], text)
        changed = text + "🌙"
        self.assertEqual(self.c.encode(changed), self.c.tok.encode(changed, add_special_tokens=False).ids)

    def test_tool_wire_format_and_stream(self):
        arg = {"city": "Montréal", "days": 3}
        body = dict(
            messages=[
                dict(role="user", content="Weather?"),
                dict(
                    role="assistant",
                    tool_calls=[dict(id="c1", function=dict(name="lookup", arguments=json.dumps(arg)))],
                ),
                dict(role="tool", tool_call_id="c1", content="cloudy"),
            ]
        )
        wire = self.c.render(body)
        start = wire.index(200001)
        end = wire.index(EOS)
        self.assertEqual(
            wire[end + 1 :],
            [200003] + self.c.encode("lookup") + [200004] + self.c.encode("cloudy") + [200010],
        )
        decoder = Decoder(self.c)
        pieces = [
            x["tool_calls"][0]["function"] for tid in wire[start : end + 1] if (x := decoder.feed(tid))
        ]
        self.assertEqual(pieces[0]["name"], "lookup")
        self.assertEqual(json.loads("".join(x["arguments"] for x in pieces)), arg)

    def test_nested_tool_arguments_follow_template_order(self):
        values = {"z": [{"y": 3, "x": "雪"}], "A": {"b": 1, "a": 2}}
        expected = '{"name":"check","args":{"A":{"b":1,"a":2},"z":[{"y":3,"x":"雪"}]}}'
        for args in (values, json.dumps(values)):
            call = dict(function=dict(name="check", arguments=args))
            wire = self.c.render(dict(messages=[dict(role="assistant", tool_calls=[call])]))
            self.assertEqual(wire[wire.index(200049) + 1 : -2], self.c.encode(expected))
            self.assertEqual(wire[-2:], [200010, EOS])

    def test_utf8_and_channel_boundaries(self):
        scratch = "はじめ"
        text = "他走进❄️薄雾中，說「早安」👍🏼"
        ids = (
            [200001, 200008]
            + self.c.encode(scratch)
            + [200010, 200001, 200004]
            + self.c.encode(text)
            + [200010, EOS]
        )
        decoder = Decoder(self.c)
        pieces = [p for t in ids if (p := decoder.feed(t))]
        self.assertEqual("".join(p.get("content", "") for p in pieces), text)
        self.assertEqual("".join(p.get("reasoning_content", "") for p in pieces), scratch)
        self.assertEqual(decoder.thought, len(self.c.encode(scratch)))

    def test_non_strict_schema_is_part_of_the_prompt(self):
        question = dict(role="user", content="Describe the season.")
        body = dict(messages=[question])
        ordinary = self.c.render(body)
        self.assertEqual(ordinary, self.c.render({**body, "response_format": {"type": "text"}}))
        schema = dict(type="object", properties=dict(season=dict(type="string")))
        fmt = dict(type="json_schema", json_schema=dict(name="Example", schema=schema))
        ids = self.c.render({**body, "response_format": fmt})
        self.assertEqual(ids[-len(ordinary) :], ordinary)
        self.assertIn('"season"', self.c.tok.decode(ids))
        fmt["json_schema"]["strict"] = True
        with self.assertRaises(ValueError):
            self.c.render({**body, "response_format": fmt})
        with self.assertRaises(ValueError):
            self.c.render({**body, "tool_choice": "required"})

    def test_image_command_is_one_line(self):
        for name in ["", "\nquit", "trial\nappend 1", "z\r", " a", "a\0"]:
            with self.assertRaises(ValueError):
                Session.path(name)
        self.assertEqual(Session.path("my archive.bin"), "my archive.bin")


if __name__ == "__main__":
    unittest.main()
