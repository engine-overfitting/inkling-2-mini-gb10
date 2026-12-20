"""Exercise the local window protocol over real HTTP without a GPU."""

import http.client
import json
import os
import sys
import threading
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "chat"))
from inkling import END, EOS, ROLES, TEXT, THINK, Codec, Session
from window import Conversation, Handler, Window


class Fake(Session):
    def __init__(self):
        self.codec = Codec(os.environ["INKLING_SNAPSHOT"])
        self.capacity = 1048576
        self.counters = {"cached_tokens": 0}
        self.saved = self.codec.render(dict(messages=[], reasoning_effort="low"))
        self.history = self.saved.copy()
        self.pause = threading.Event()
        self.pause.set()
        self.cancelled = False

    def command(self, line):
        return f"OK append len=0 computed={len(self.history) - 1} ms=0"

    def cancel(self):
        self.cancelled = True

    def stream(self, limit, seed, temperature, channel):
        self.cancelled = False
        data = (
            [ROLES["assistant"], THINK]
            + self.codec.encode("Unshown reasoning.")
            + [END, TEXT]
            + self.codec.encode("月光 <script>bad()</script> 🌕")
            + [END, EOS]
        )
        for token in data[:limit]:
            self.pause.wait(3)
            if self.cancelled:
                break
            self.history.append(token)
            yield token
        self.last_reason = "cancelled" if self.cancelled else "eos"
        self.last = dict(initial_tokens=1, draft_tokens=32, accepted_tokens=17, decode_s=0.34)


class Protocol(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.s = Fake()
        cls.server = Window(("127.0.0.1", 0), Handler)
        cls.host = f"127.0.0.1:{cls.server.server_port}"
        cls.worker = threading.Thread(target=cls.server.serve_forever, args=(0.025,))
        cls.worker.start()

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.worker.join()
        cls.server.server_close()

    def setUp(self):
        self.s.reset()
        self.chat = Conversation(self.s, "🌳.txt", "low")
        self.server.chat = self.chat

    def request(self, path, origin=None, **body):
        conn = http.client.HTTPConnection(self.host, timeout=5)
        self.addCleanup(conn.close)
        body.setdefault("revision", self.chat.revision)
        headers = {"Content-Type": "application/json", "Origin": origin or "http://" + self.host}
        conn.request("POST", path, json.dumps(body), headers)
        return conn.getresponse()

    def test_boundaries(self):
        self.assertEqual(self.request("/state", origin="http://localhost:8888").status, 403)
        self.assertEqual(self.request("/ask", question="").status, 400)
        self.assertEqual(self.request("/ask", question="a", temperature="nan").status, 400)
        self.assertEqual(self.request("/ask", question="a", limit=True).status, 400)
        self.assertEqual(self.request("/ask", question="a", limit=0).status, 400)
        self.assertEqual(self.request("/other").status, 404)
        self.assertEqual(self.s.history, self.s.saved)

    def test_two_turns_and_reset(self):
        initial = self.chat.revision
        for _ in range(2):
            old = len(self.s.history)
            reply = self.request("/ask", question="hello")
            self.assertEqual(reply.status, 200)
            events = [json.loads(line) for line in reply]
            self.assertEqual(events[0], {"start": True})
            self.assertEqual(events[-1]["stats"]["cached"], old - 1)
            self.assertEqual(events[-1]["used"], len(self.s.history))
            self.assertEqual("".join(d.get("thought", "") for d in events), "Unshown reasoning.")
            self.assertEqual("".join(d.get("answer", "") for d in events), "月光 <script>bad()</script> 🌕")
        self.assertEqual(self.request("/reset", revision=initial).status, 409)
        restored = json.load(self.request("/state"))
        self.assertEqual(len(restored["turns"]), 2)
        self.assertEqual(restored["turns"][0]["question"], "hello")
        self.assertEqual(json.load(self.request("/reset"))["used"], len(self.s.saved))
        self.assertEqual(json.load(self.request("/state"))["turns"], [])

    def test_release_before_final_response(self):
        # A loopback peer can issue its next request as soon as it sees a
        # complete response. Exercise the exact ordering without sleeps.
        holds = []
        snapshots = []
        reply, emit = Handler.reply, Handler.emit

        def observe(handler, data, code=200):
            holds.append((handler.path, self.chat.lock.locked()))
            if "turns" in data:
                snapshots.append(data)
            return reply(handler, data, code)

        def events(handler, data):
            if "start" in data or "stats" in data:
                holds.append(("end" if "stats" in data else "start", self.chat.lock.locked()))
            return emit(handler, data)

        with patch.object(Handler, "reply", observe), patch.object(Handler, "emit", events):
            self.request("/ask", question="hello").read()
            self.request("/reset", revision="stale").read()
            self.request("/state").read()
            self.request("/reset").read()
        self.assertEqual(
            holds,
            [("start", True), ("end", False), ("/reset", False), ("/state", False), ("/reset", False)],
        )
        self.assertEqual(len(snapshots[0]["turns"]), 1)
        self.assertEqual(self.chat.turns, [])

    def test_stop_and_drain(self):
        self.s.pause.clear()
        try:
            reply = self.request("/ask", question="Wait")
            self.assertEqual(reply.status, 200)
            self.assertEqual(self.request("/ask", question="conflict").status, 409)
            self.assertEqual(self.request("/reset").status, 409)
            self.assertFalse(json.load(self.request("/stop", revision="stale"))["stopped"])
            self.assertTrue(json.load(self.request("/stop"))["stopped"])
        finally:
            self.s.pause.set()
        result = [json.loads(line) for line in reply][-1]
        self.assertEqual(result["stats"]["reason"], "cancelled")
        next_reply = [json.loads(line) for line in self.request("/ask", question="Again")][-1]
        self.assertEqual(next_reply["stats"]["reason"], "eos")
        self.assertFalse(json.load(self.request("/stop"))["stopped"])


if __name__ == "__main__":
    unittest.main()
