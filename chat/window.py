"""A private loopback chat window. Only the new message crosses the wire."""

import argparse
import json
import math
import os
import secrets
import signal
import socket
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from cli import prepare_chat, user_turn
from inkling import EFFORT, TEXT, THINK, Decoder, Session, compact


class Conversation:
    def __init__(self, session, label, effort):
        self.session = session
        self.label = label
        self.effort = effort
        self.turns = []
        self.revision = secrets.token_hex(12)
        self.lock = threading.Lock()
        self.active = None

    def status(self):
        return dict(
            revision=self.revision,
            used=len(self.session.history),
            capacity=self.session.capacity,
        )

    def interrupt(self, revision):
        # The owner of the pipe drains the current round. A stale stop can
        # set an old Event but cannot interrupt the next question.
        active = self.active
        if active and active[0] == revision:
            active[1].set()
            return True
        return False

    def ask(self, body, send):
        text = body.get("question")
        if not isinstance(text, str) or not text.strip():
            raise ValueError("Enter a question.")
        temperature = float(body.get("temperature", 1))
        if not math.isfinite(temperature) or not 0 <= temperature <= 2 or 0 < temperature < 0.001:
            raise ValueError("Choose a temperature from 0 to 2.")
        limit = body.get("limit", 4096)
        if type(limit) is not int or not 1 <= limit <= self.session.capacity:
            raise ValueError("Invalid token limit.")
        s = self.session
        start = time.perf_counter()
        decoder = Decoder(s.codec)
        cached = s.continue_with(user_turn(s, text))
        stop = threading.Event()
        self.active = (self.revision, stop)
        channel = TEXT if self.effort == "none" else THINK
        parts, thought = [], []
        first = first_text = None
        n = 0

        def write(event):
            try:
                send(event)
            except OSError:
                stop.set()

        # Once the worker has started a reply, the pipe must be read to
        # DONE even if the tab is closed or the network goes away.
        try:
            write({"start": True})
            for token in s.stream(limit, secrets.randbits(64), temperature, channel):
                n += 1
                if first is None:
                    first = time.perf_counter() - start
                if stop.is_set():
                    s.cancel()
                delta = decoder.feed(token)
                if not delta:
                    continue
                if "reasoning_content" in delta:
                    thought.append(delta["reasoning_content"])
                    write({"thought": thought[-1]})
                else:
                    if first_text is None:
                        first_text = time.perf_counter() - start
                    parts.append(delta["content"] if "content" in delta else compact(delta))
                    write({"answer": parts[-1]})
        finally:
            self.active = None
            self.revision = secrets.token_hex(12)
        stats = dict(
            first=first,
            text=first_text,
            count=n,
            cached=cached,
            reason=s.last_reason,
            **s.last,
        )
        self.turns.append(
            dict(
                question=text,
                answer="".join(parts),
                thought="".join(thought),
                stats=stats,
            )
        )
        return dict(stats=stats, **self.status())


class Handler(BaseHTTPRequestHandler):
    # Allow parallel stop and idle browser sockets. Only the lock owner
    # below can run a command or read session state.
    timeout = 15

    def log_message(self, *args):
        pass

    def headers_for(self, kind, status=200, size=None):
        self.send_response(status)
        self.send_header("Content-Type", kind + "; charset=utf-8")
        if size is not None:
            self.send_header("Content-Length", str(size))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header(
            "Content-Security-Policy",
            "default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; "
            "connect-src 'self'; frame-ancestors 'none'; base-uri 'none'; form-action 'none'",
        )
        self.end_headers()

    def reply(self, data, code=200):
        raw = compact(data).encode()
        self.headers_for("application/json", code, len(raw))
        self.wfile.write(raw)

    def emit(self, data):
        if not self.started:
            self.connection.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            self.headers_for("application/x-ndjson")
            self.started = True
        self.wfile.write((compact(data) + "\n").encode())
        self.wfile.flush()

    def do_GET(self):
        if self.path != "/":
            return self.reply({}, 404)
        raw = Path(__file__).with_name("window.html").read_bytes()
        self.headers_for("text/html", 200, len(raw))
        self.wfile.write(raw)

    def do_POST(self):
        # Same-origin fetch only. The local port can differ across an SSH tunnel.
        host = self.headers.get("Host", "")
        if (
            host.split(":")[0] not in ("localhost", "127.0.0.1")
            or self.headers.get("Origin") != "http://" + host
            or self.headers.get_content_type() != "application/json"
        ):
            return self.reply({"error": "Open the loopback URL in a browser."}, 403)
        chat = self.server.chat
        self.started = False
        try:
            length = int(self.headers.get("Content-Length", 0))
            if not 0 < length <= 4 * 1024 * 1024:
                raise ValueError("Use --document on the server for large files.")
            body = json.loads(self.rfile.read(length))
            if not isinstance(body, dict):
                raise ValueError("Expected an object.")
            revision = body.get("revision")
            if self.path == "/stop":
                return self.reply({"stopped": chat.interrupt(revision)})
            if not chat.lock.acquire(blocking=False):
                return self.reply({"error": "A reply is in progress. Retry in a moment."}, 409)
            # Snapshot the response while holding the conversation. Release
            # before sending any terminal bytes, even for a rejected revision.
            # A peer that sees those bytes can already send its next request.
            try:
                code = 200
                if self.path == "/state":
                    result = dict(
                        **chat.status(),
                        turns=chat.turns.copy(),
                        label=chat.label,
                        effort=chat.effort,
                        profile=os.getenv("GB10_PROFILE", "raw"),
                    )
                elif revision != chat.revision:
                    result = {"error": "Conversation changed. Reload to see the last turn."}
                    code = 409
                elif self.path == "/reset":
                    chat.session.reset()
                    chat.turns.clear()
                    chat.revision = secrets.token_hex(12)
                    result = chat.status()
                elif self.path == "/ask":
                    result = chat.ask(body, self.emit)
                else:
                    result = {"error": "Unknown endpoint."}
                    code = 404
            finally:
                chat.lock.release()
            if self.started:
                self.emit(result)
            else:
                self.reply(result, code)
        except (ValueError, RuntimeError, TypeError, OverflowError, RecursionError) as error:
            if self.started:
                self.emit({"error": str(error)})
            else:
                self.reply({"error": str(error)}, 400)
        except OSError:
            self.close_connection = True


class Window(ThreadingHTTPServer):
    daemon_threads = False


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--port", type=int, default=8842)
    ap.add_argument("--effort", choices=list(EFFORT), default="low")
    ap.add_argument("--system")
    ap.add_argument("--document", type=Path)
    ap.add_argument("--checkpoint-dir", type=Path)
    ap.add_argument("--load", type=Path)
    a = ap.parse_args()
    if a.load and (a.document or a.system):
        ap.error("the mounted image already has a prompt")
    if a.checkpoint_dir and not a.document:
        ap.error("--checkpoint-dir requires --document")
    a.checkpoint_every = None
    a.quiet = False
    s = Session(diagnostics=False)
    try:
        prepare_chat(s, a)
        if not s.saved:
            s.mark()
        source = a.load or a.document
        with Window(("127.0.0.1", a.port), Handler) as server:
            server.chat = Conversation(s, source.name if source else "", a.effort)
            print(f"Ready at http://127.0.0.1:{server.server_port}/", flush=True)
            signal.signal(signal.SIGTERM, signal.default_int_handler)
            try:
                server.serve_forever()
            except KeyboardInterrupt:
                server.chat.interrupt(server.chat.revision)
    finally:
        s.close()


if __name__ == "__main__":
    main()
