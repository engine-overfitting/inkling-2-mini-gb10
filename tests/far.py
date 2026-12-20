"""Exercise the far view of distant tiles (GB10_FAR) with live GB10 workers.

scripts/check runs this under the overfitting profile at GB10_CAP=65536.
The device suite's other tests stay below the first distant tile, which
needs 18,432 positions with the default 16,384-position hot window.
"""

import os
import random
import sys
import tempfile
import unittest
from contextlib import contextmanager
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "chat"))
from document import CHUNK
from inkling import MODEL, TEXT, Session

HOT = int(os.environ.get("GB10_HOT", 16384))
CITIES = "Lyon Porto Kyoto Quito Oslo Lagos Perth Delhi Cusco Dakar Hanoi Turin".split()
GOODS = "salt tea copper wool rice glass amber cloth paper cocoa".split()
# Greedy questions about records far behind the recent window.
ASK = [3, 41, 77, 150, 233, 310]
# Measured with these six greedy questions of 24 tokens (2026-12-20):
# the far replies matched the all-FP8 history (GB10_KV4=0) in all 24
# leading tokens of every question, and the screened packed path
# (GB10_FAR=0) in 10, 24, 24, 24, 24 and 24 (90% of tokens). The bounds
# leave room for near ties in either reference.
LEADING = 4
SHARE = 0.75


def frontier(pos):
    return (pos - HOT) // 1024 * 1024 if pos >= HOT else 0


def leading(a, b):
    n = 0
    for x, y in zip(a, b):
        if x != y:
            break
        n += 1
    return n


@contextmanager
def worker(**settings):
    saved = {k: os.environ.get(k) for k in settings}
    os.environ.update(settings)
    try:
        session = Session(diagnostics=False)
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
    try:
        yield session
    finally:
        session.close()


def body(doc, question):
    return dict(
        model=MODEL,
        messages=[dict(role="user", content=doc), dict(role="user", content=question)],
        max_tokens=24,
        temperature=0,
        reasoning_effort="none",
    )


def question(i):
    return f"In record {i:04d}, how many crates did the courier carry, of what, and for which city? Answer in one line."


@unittest.skipUnless(os.environ.get("GB10_FAR", "0") != "0", "the far view is off")
class Far(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng = random.Random(5)
        lines = [
            f"Record {i:04d}: the courier for {rng.choice(CITIES)} carried {rng.randint(2, 99)} crates of "
            f"{rng.choice(GOODS)}."
            for i in range(1, 1400)
        ]
        cls.doc = "Shipping ledger, one line per record.\n" + "\n".join(lines)
        cls.tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.tmp.cleanup)
        cls.root = Path(cls.tmp.name)
        cls.prefix_img = cls.root / "prefix.img"
        cls.grown_img = cls.root / "grown.img"

    def prompts(self, s):
        out = {}
        for i in ASK:
            ids, boundary = s.codec.render_split(body(self.doc, question(i)))
            out[i] = ids
        self.prefix = ids[:boundary]
        return out

    def answers(self, s, prompts):
        got = {}
        for i, ids in prompts.items():
            self.assertEqual(ids[: len(self.prefix)], self.prefix)
            s.sync(ids, auto_mark=False)
            got[i] = list(s.stream(24, 1, 0, TEXT))
            s.reset()
        return got

    def test_far_view(self):
        with worker() as s:
            self.assertGreaterEqual(s.capacity, 65536)
            prompts = self.prompts(s)
            prefix = self.prefix
            self.assertGreater(frontier(len(prefix)), 4096)
            self.assertLess(len(prefix) + 2048, s.capacity)
            # State A: grow the session in chunks. Each checkpoint encodes
            # the distant segment the frontier passed since the last one.
            s.clear()
            for row in [*range(CHUNK, len(prefix), CHUNK), len(prefix)]:
                pending = prefix[len(s.history) : row]
                s.append(pending)
                s.history.extend(pending)
                s.command("flush")
                if frontier(row) > 1024:
                    s.mark()
            a1 = self.answers(s, prompts)
            s.store(self.prefix_img)
            # Generate across a 1,024 boundary of the frontier so that a
            # segment is encoded inside verification rounds.
            ids, _ = s.codec.render_split(body(self.doc, "Copy records 0001 to 0300 exactly, one per line."))
            s.sync(ids, auto_mark=False)
            start = len(s.history)
            need = 1024 - (start - HOT) % 1024 + 48
            grown = list(s.stream(need, 1, 0, TEXT))
            self.assertEqual(len(grown), need, "the copy stopped before crossing a frontier boundary")
            self.assertGreater(frontier(len(s.history)), frontier(start))
            s.mark()
            a2 = list(s.stream(32, 1, 0, TEXT))
            s.reset()
            # Reset is clean: the same seeded sampled reply twice.
            sampled = list(s.stream(32, 1729, 1.0, TEXT))
            self.assertGreater(len(sampled), 1)
            s.reset()
            self.assertEqual(list(s.stream(32, 1729, 1.0, TEXT)), sampled)
            s.reset()
            s.store(self.grown_img)

        # State B: a fresh worker rebuilds the far view from canonical rows.
        with worker() as s:
            s.load(self.prefix_img)
            self.assertEqual(s.history, prefix)
            self.prompts(s)
            self.assertEqual(self.answers(s, prompts), a1)
            s.load(self.grown_img)
            self.assertEqual(list(s.stream(32, 1, 0, TEXT)), a2)
            s.reset()
            self.assertEqual(list(s.stream(32, 1729, 1.0, TEXT)), sampled)

        # The screened packed path and the all-FP8 history on the same image.
        for settings in (dict(GB10_FAR="0"), dict(GB10_KV4="0")):
            with self.subTest(**settings), worker(**settings) as s:
                s.load(self.prefix_img)
                self.prompts(s)
                ref = self.answers(s, prompts)
                counts = [leading(a1[i], ref[i]) for i in ASK]
                print(f"far against {settings}: leading tokens {counts}", file=sys.stderr, flush=True)
                self.assertGreaterEqual(min(counts), LEADING)
                self.assertGreaterEqual(sum(counts) / sum(len(a1[i]) for i in ASK), SHARE)


if __name__ == "__main__":
    unittest.main(verbosity=2)
