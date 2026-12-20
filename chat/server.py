"""One loopback client, one session, the OpenAI chat streaming subset."""

import argparse
import json
import secrets
import signal
import socket
import time
from http.server import BaseHTTPRequestHandler, HTTPServer

from inkling import EOS, MODEL, TEXT, THINK, Decoder, Session, compact


class Handler(BaseHTTPRequestHandler):
    def json(self, value, status=200):
        data = compact(value).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path == "/v1/models":
            self.json(
                {
                    "object": "list",
                    "data": [{"id": MODEL, "object": "model", "owned_by": "thinkingmachines"}],
                }
            )
        elif self.path == "/health":
            ready = self.server.session.p.poll() is None
            self.json({"ready": ready}, 200 if ready else 503)
        elif self.path == "/metrics":
            counters = self.server.session.counters
            data = "".join(
                f"# TYPE inkling_{k}_total counter\ninkling_{k}_total {v}\n" for k, v in counters.items()
            ).encode()
            self.send_response(200)
            self.send_header("Content-Type", "text/plain; version=0.0.4; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
        else:
            self.json({"error": "unknown endpoint"}, 404)

    def do_POST(self):
        self.streaming = False
        self.gone = False
        try:
            n = int(self.headers.get("Content-Length", "0"))
            if not 0 < n <= 64 * 1024 * 1024:
                raise ValueError("invalid body length")
            body = json.loads(self.rfile.read(n))
            if not isinstance(body, dict):
                raise ValueError("expected a JSON object")
            s = self.server.session
            if self.path in ("/tokenize", "/v1/tokenize"):
                ids = s.codec.render(body) if "messages" in body else s.codec.encode(body["prompt"])
                self.json({"count": len(ids), "tokens": ids, "max_model_len": s.capacity})
            elif self.path == "/v1/chat/completions":
                self.chat(body, s)
            else:
                self.json({"error": "unknown endpoint"}, 404)
        except (BrokenPipeError, ConnectionResetError):
            pass
        except (
            KeyError,
            ValueError,
            TypeError,
            RuntimeError,
            OverflowError,
            AttributeError,
            RecursionError,
        ) as error:
            if self.streaming:
                self.event({"error": str(error)})
            else:
                self.json(
                    {"error": {"message": str(error)}}, 500 if isinstance(error, RuntimeError) else 400
                )

    def event(self, obj):
        if self.gone:
            return
        try:
            data = obj if isinstance(obj, str) else compact(obj)
            self.wfile.write(f"data: {data}\n\n".encode())
            self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError):
            # Ask for a stop at the next round and still drain the line
            # protocol. Its committed suffix belongs to this one request.
            self.gone = True
            self.server.session.cancel()

    def chat(self, body, session):
        for key, default in (
            ("n", 1),
            ("top_p", 1),
            ("frequency_penalty", 0),
            ("presence_penalty", 0),
            ("stop", None),
            ("logprobs", False),
            ("logit_bias", None),
            ("top_k", -1),
            ("min_p", 0),
            ("repetition_penalty", 1),
        ):
            if body.get(key, default) not in (None, default):
                raise ValueError(f"unsupported {key}")
        if not isinstance(body.get("stream", False), bool):
            raise ValueError("stream must be a boolean")
        temperature = float(body.get("temperature", 1.0))
        if temperature != 0 and not 0.001 <= temperature <= 100:
            raise ValueError("invalid temperature")
        limit = body.get("max_completion_tokens", body.get("max_tokens", 2048))
        if not isinstance(limit, int) or isinstance(limit, bool) or not 0 < limit <= 2**63 - 1:
            raise ValueError("invalid output token limit")
        seed = int(body.get("seed", secrets.randbits(64))) % (1 << 64)
        if not isinstance(body.get("messages"), list) or not body["messages"]:
            raise ValueError("expected a nonempty list of chat messages")
        if body.get("stream_options") and not isinstance(body["stream_options"], dict):
            raise ValueError("expected an object for stream_options")
        ids, boundary = session.codec.render_split(body)
        cached = session.sync(ids, boundary=boundary)
        meta = dict(
            id="chatcmpl-" + secrets.token_hex(10), model=body.get("model", MODEL), created=int(time.time())
        )
        stream = body.get("stream", False)
        if stream:
            self.connection.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()
            self.streaming = True
        decode = Decoder(session.codec)
        output = {"role": "assistant", "content": ""}
        n = 0
        finish = "length"

        def chunk(delta, reason=None):
            return {
                **meta,
                "object": "chat.completion.chunk",
                "choices": [{"index": 0, "delta": delta, "finish_reason": reason}],
            }

        def usage():
            return {
                "prompt_tokens": len(ids),
                "completion_tokens": n,
                "total_tokens": n + len(ids),
                "prompt_tokens_details": {"cached_tokens": cached},
                "completion_tokens_details": {"reasoning_tokens": decode.thought},
                **({"step_stats": session.last} if session.last else {}),
            }

        if stream:
            self.event(chunk({"role": "assistant"}))
        channel = THINK if session.codec.effort(body) else TEXT
        for token in session.stream(limit, seed, temperature, channel):
            if self.gone:
                session.cancel()
            n += 1
            if token in (EOS, 199999):
                finish = "tool_calls" if decode.call >= 0 else "stop"
            delta = decode.feed(token)
            if not delta:
                continue
            if stream:
                data = chunk(delta)
                if (body.get("stream_options") or {}).get("continuous_usage_stats"):
                    data["usage"] = usage()
                self.event(data)
            elif "tool_calls" in delta:
                calls = output.setdefault("tool_calls", [])
                tool = delta["tool_calls"][0]
                idx = tool.pop("index")
                if idx == len(calls):
                    calls.append(tool)
                else:
                    calls[idx]["function"]["arguments"] += tool["function"]["arguments"]
            else:
                for k, v in delta.items():
                    output[k] = output.get(k, "") + v
        if stream:
            self.event(chunk({}, finish))
            if (body.get("stream_options") or {}).get("include_usage"):
                self.event({**meta, "object": "chat.completion.chunk", "choices": [], "usage": usage()})
            self.event("[DONE]")
        else:
            self.json(
                {
                    **meta,
                    "object": "chat.completion",
                    "usage": usage(),
                    "choices": [{"index": 0, "message": output, "finish_reason": finish}],
                }
            )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--port", type=int, default=8841)
    args = ap.parse_args()
    with HTTPServer(("127.0.0.1", args.port), Handler) as server:
        server.session = Session()

        def stop(signum, frame):
            raise KeyboardInterrupt

        signal.signal(signal.SIGTERM, stop)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            server.session.close()
