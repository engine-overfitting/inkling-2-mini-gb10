"""Text chat framing and a synchronous client for the Rust process."""

import json
import os
import re
import secrets
import subprocess
import sys
import time
from pathlib import Path

from tokenizers import Tokenizer
from tokenizers.decoders import DecodeStream

MODEL = "thinkingmachines/Inkling-2-Mini"
ROOT = Path(__file__).resolve().parent.parent
ROLES = {"user": 200000, "assistant": 200001, "system": 200002, "developer": 200002, "tool": 200003}
EFFORT = {"none": 0, "minimal": 0.1, "low": 0.2, "medium": 0.7, "high": 0.9, "xhigh": 0.99, "max": 0.99}
TEXT, THINK, END, EOS, XML, INVOKE = 200004, 200008, 200010, 200006, 200024, 200049


def compact(x):
    return json.dumps(x, ensure_ascii=False, separators=(",", ":"), sort_keys=True, allow_nan=False)


# For the pinned Split regex, a word or number cannot cross a line
# break, or absorb any of these separators on its right. Including the
# separator in the suffix is important. It may belong to the next word.
_ALNUM = r"0-9A-Za-z\u4e00-\u9fff"
_CUT = re.compile(rf"(?<=\n)[{_ALNUM}]|(?<=[{_ALNUM}])[ \t\r\n,.;:!?。！？，、：；]")


class Codec:
    def __init__(self, directory):
        self.tok = Tokenizer.from_file(str(Path(directory) / "tokenizer.json"))
        # Literal marker spellings in a user's message stay ordinary text.
        self.tok.encode_special_tokens = True
        self.prefix = ("", [])

    def encode(self, text):
        if not isinstance(text, str):
            raise ValueError("expected text")
        if len(text) < 16384:
            return self.tok.encode(text, add_special_tokens=False).ids
        head, ids = self.prefix
        if head and text.startswith(head):
            if len(text) == len(head):
                return ids.copy()
            if _CUT.match(text, len(head)):
                return ids + self.tok.encode(text[len(head) :], add_special_tokens=False).ids
        # Keep one document. Search a bounded tail for a stable split to
        # reuse when just the question changes. Check the boundary again
        # on the next request, which may replace its first suffix byte.
        end = len(text) - 1024
        match = _CUT.search(text, max(len(text) // 2, end - 1024), end)
        if match is None:
            ids = self.tok.encode(text, add_special_tokens=False).ids
            self.prefix = (text, ids)
            return ids.copy()
        head = text[: match.start()]
        ids = self.tok.encode(head, add_special_tokens=False).ids
        self.prefix = (head, ids)
        return ids + self.tok.encode(text[len(head) :], add_special_tokens=False).ids

    @staticmethod
    def effort(body):
        effort = (body.get("chat_template_kwargs") or {}).get(
            "reasoning_effort", body.get("reasoning_effort", "high")
        )
        if effort is None:
            effort = EFFORT["high"]
        if isinstance(effort, str):
            effort = EFFORT[effort.strip()]
        if isinstance(effort, bool) or not isinstance(effort, (int, float)):
            raise ValueError("expected a numeric effort or a level")
        if not 0 <= effort <= 0.99:
            raise ValueError("effort must be in [0, 0.99]")
        return effort

    def render(self, body):
        return self.render_split(body)[0]

    def render_split(self, body):
        """Return wire IDs and the boundary before a final user or tool message."""
        effort = self.effort(body)
        ids = []
        names = {}

        def block(role, kind, text, author=""):
            ids.append(ROLES[role])
            if author:
                ids.extend(self.encode(author))
            ids.append(kind)
            ids.extend(self.encode(text))
            ids.append(END)

        # The model accepts tool declarations directly in its chat wire
        # format. A non-strict JSON response uses an ordinary instruction.
        # Do not silently claim unsupported grammar or tool constraints.
        choice = body.get("tool_choice")
        if choice not in (None, "none", "auto"):
            raise ValueError("only auto and none tool selection are supported")
        if body.get("tools") and choice != "none":
            specs = []
            for entry in body["tools"]:
                if entry.get("type", "function") != "function":
                    raise ValueError("only function definitions are supported")
                f = entry.get("function", entry)
                specs.append(
                    dict(
                        description=f.get("description") or "",
                        name=f["name"],
                        parameters=f.get("parameters") or {},
                        type="function",
                    )
                )
            block("system", XML, compact(specs), "tool_declare")
        fmt = body.get("response_format")
        if fmt is not None:
            kind = fmt.get("type")
            if kind == "json_schema":
                spec = fmt.get("json_schema") or {}
                if spec.get("strict"):
                    raise ValueError("strict schema decoding is unavailable")
                if not isinstance(spec.get("schema"), dict):
                    raise ValueError("expected a JSON schema")
                block(
                    "system",
                    TEXT,
                    "Answer with a single JSON value matching the following schema. "
                    "Omit code fences and commentary.\n" + compact(spec["schema"]),
                )
            elif kind != "text":
                raise ValueError("supported response formats are text and non-strict json_schema")
        control = f"Thinking effort level: {float(effort) if effort else 0}"
        boundary = 0
        for msg in body["messages"]:
            if not isinstance(msg, dict):
                raise ValueError("expected message objects")
            role = msg["role"]
            if role not in ROLES:
                raise ValueError("unknown chat role")
            if control and role not in ("system", "developer"):
                block("system", TEXT, control)
                control = ""
            boundary = len(ids) if role in ("user", "tool") else 0
            author = (msg.get("name") or "") if role in ("assistant", "tool") else ""
            if role == "tool":
                author = author or names.get(msg.get("tool_call_id"), "")
            reasoning = msg.get("reasoning_content") or msg.get("reasoning")
            if reasoning and role == "assistant":
                block(role, THINK, reasoning, author)
            calls = msg.get("tool_calls") or []
            if calls and role != "assistant":
                raise ValueError("tool calls require an assistant message")
            text = msg.get("content")
            if isinstance(text, str):
                if text or not (calls or reasoning):
                    block(role, TEXT, text, author)
            elif isinstance(text, list):
                for part in text:
                    if isinstance(part, str):
                        block(role, TEXT, part, author)
                    elif isinstance(part, dict) and part.get("type", "text") in ("text", "input_text"):
                        block(role, TEXT, part.get("text", ""), author)
                    else:
                        raise ValueError("only text parts are supported")
            elif text is not None or (not calls and not reasoning):
                raise ValueError("missing or invalid message content")
            for call in calls:
                f = call["function"]
                name = f["name"]
                if not isinstance(name, str) or (author and author != name):
                    raise ValueError("invalid tool name")
                if call.get("id"):
                    names[call["id"]] = name
                args = f.get("arguments") or {}
                if isinstance(args, str):
                    args = json.loads(args)
                if not isinstance(args, dict):
                    raise ValueError("tool arguments must be an object")
                # The checkpoint template sorts the argument names once.
                # Values keep nested object order, including objects inside lists.
                payload = json.dumps(
                    dict(sorted(args.items())), ensure_ascii=False, separators=(",", ":"), allow_nan=False
                )
                block(role, INVOKE, '{"name":' + compact(name) + ',"args":' + payload + "}", name)
            if role == "assistant":
                ids.append(EOS)
        if control:
            block("system", TEXT, control)
        return ids, boundary


class Decoder:
    """Turn wire tokens into streamed text, reasoning or function deltas."""

    def __init__(self, codec):
        self.tok = codec.tok
        self.stream = DecodeStream(skip_special_tokens=False)
        self.channel = None
        self.thought = 0
        self.name = ""
        self.call = -1
        self.pending = ""
        self.started = False

    def feed(self, token):
        if token == ROLES["assistant"]:
            self.name = ""
            self.channel = None
        elif token in (END, EOS, 199999):
            last = None
            if self.channel == "tool" and self.started:
                tail = self.pending.removesuffix("}")
                if tail:
                    last = self.function(tail)
            self.channel = None
            return last
        elif token in (TEXT, THINK, INVOKE):
            self.channel = {TEXT: "content", THINK: "reasoning_content", INVOKE: "tool"}[token]
            if token == INVOKE:
                self.pending = ""
                self.started = False
                self.call += 1
        elif token < 199998:
            if self.channel == "reasoning_content":
                self.thought += 1
            text = self.stream.step(self.tok, token)
            if not text:
                return None
            if self.channel is None:
                self.name += text
            elif self.channel == "tool":
                self.pending += text
                if not self.started:
                    _, sep, after = self.pending.partition('"args":')
                    if sep:
                        self.started = True
                        self.pending = after
                        return self.function("", first=True)
                elif len(self.pending) > 1:
                    data, self.pending = self.pending[:-1], self.pending[-1:]
                    return self.function(data)
            else:
                return {self.channel: text}
        return None

    def function(self, arguments, first=False):
        fn = {"arguments": arguments}
        entry = {"index": self.call, "function": fn}
        if first:
            fn["name"] = self.name
            entry.update(id=f"call_{secrets.token_hex(6)}", type="function")
        return {"tool_calls": [entry]}


class Session:
    def __init__(self, diagnostics=True):
        self.diagnostics = diagnostics
        self.codec = Codec(os.environ["INKLING_SNAPSHOT"])
        binary = os.environ.get("INKLING_BIN", ROOT / "runtime/target/release/inkling-gb10")
        self.binary = binary
        self.p = subprocess.Popen([binary], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
        line = self.read()
        if not line.startswith("READY "):
            raise RuntimeError(line)
        if self.diagnostics:
            print(line, file=sys.stderr, flush=True)
        self.startup = dict(word.split("=", 1) for word in line.split()[1:])
        self.capacity = int(line.split("capacity=")[1].split()[0])
        self.history = []
        self.saved = []
        self.last = {}
        self.streaming = False
        self.last_reason = None
        self.prefill_s = 0.0
        self.counters = dict(
            requests=0, steps=0, draft_tokens=0, accepted_tokens=0, generated_tokens=0, cached_tokens=0
        )

    def close(self):
        if self.p.poll() is None:
            try:
                # Drain any in-flight token stream if the UI was interrupted.
                self.p.communicate("quit\n", timeout=5)
            except subprocess.TimeoutExpired:
                self.p.terminate()
                try:
                    self.p.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    self.p.kill()
                    self.p.wait()
        self.p.wait()

    def read(self):
        line = self.p.stdout.readline()
        if not line or line.startswith("ERR"):
            raise RuntimeError(line.strip() or f"engine closed (exit={self.p.poll()})")
        return line.strip()

    def send(self, line):
        print(line, file=self.p.stdin, flush=True)

    def command(self, line):
        self.send(line)
        response = self.read()
        if not response.startswith("OK "):
            raise RuntimeError(response)
        return response

    def append(self, ids):
        reply = None
        for i in range(0, len(ids), 8192):
            reply = self.command("append " + " ".join(map(str, ids[i : i + 8192])))
        return reply

    def continue_with(self, ids):
        """Add a known suffix in place, leaving the manual reset point alone."""
        start = time.perf_counter()
        if not ids or len(self.history) + len(ids) >= self.capacity:
            raise ValueError(f"new input must leave room for a reply ({self.capacity} tokens total)")
        if any(type(t) is not int or not 0 <= t < 200058 for t in ids):
            raise ValueError("invalid token")
        reply = self.append(ids)
        self.history.extend(ids)
        self.prefill_s = time.perf_counter() - start
        # Appending queues new tokens. Count only rows already materialized.
        cached = int(reply.split("computed=")[1].split()[0])
        self.counters["cached_tokens"] += cached
        return cached

    @staticmethod
    def path(name):
        name = str(name)
        if not name.strip() or name[0].isspace() or "\n" in name or "\r" in name or "\0" in name:
            raise ValueError("invalid session image path")
        return name

    def load(self, name):
        self.command("mount " + self.path(name))
        self.send("tokens")
        ids = []
        while True:
            line = self.read()
            if line.startswith("OK tokens "):
                break
            if not line.startswith("IDS "):
                raise RuntimeError(line)
            ids.extend(map(int, line.split()[1:]))
        self.saved = ids
        self.history = ids.copy()

    def store(self, name):
        return self.command("save " + self.path(name))

    def mark(self):
        self.command("base")
        self.saved = self.history.copy()

    def reset(self):
        self.command("reset")
        self.history = self.saved.copy()

    def clear(self):
        self.command("clear")
        self.saved = []
        self.history = []
        self.codec.prefix = ("", [])

    def try_trim(self, length):
        try:
            self.command(f"trim {length}")
        except RuntimeError as error:
            # Several small edits can cumulatively cross the worker's
            # rewind floor. Only this miss can fall back to a checkpoint.
            if str(error) != "ERR trim outside the retained history":
                raise
            return False
        return True

    def sync(self, ids, *, auto_mark=True, boundary=0):
        """Prefer a direct continuation, then the last prompt checkpoint."""
        start = time.perf_counter()
        if not ids:
            raise ValueError("empty input")
        if len(ids) >= self.capacity:
            raise ValueError(f"prompt must leave room for a reply ({self.capacity} tokens total)")
        if self.history and ids[: len(self.history)] == self.history:
            cached = len(self.history)
        elif (
            self.history
            and len(self.saved) <= len(ids) < len(self.history)
            and len(self.history) - len(ids) <= 32
            and self.history[: len(ids)] == ids
            and self.try_trim(len(ids))
        ):
            cached = len(ids)
        elif self.saved and ids[: len(self.saved)] == self.saved:
            self.command("reset")
            cached = len(self.saved)
        else:
            self.command("clear")
            cached = 0
            self.saved.clear()
        # Keep a long document sent separately from its question. For a
        # single pasted document with a question at the end, leave a small
        # tail outside the checkpoint. The next hit still checks every ID.
        prefix = len(ids) - 96
        if 2048 <= boundary < len(ids) and boundary * 2 >= len(ids):
            prefix = boundary
        if auto_mark and len(ids) > 2048 and prefix > cached and (cached == 0 or prefix - cached > 2048):
            self.append(ids[cached:prefix])
            self.command("base")
            self.saved = ids[:prefix]
            self.append(ids[prefix:])
        else:
            self.append(ids[cached:])
        self.history = list(ids)
        self.prefill_s = time.perf_counter() - start
        self.counters["cached_tokens"] += max(0, cached - 1)
        return max(0, cached - 1)

    def cancel(self):
        """Finish the current verification round. Drain stream() through DONE."""
        if self.streaming and self.startup.get("stop") == "1":
            self.send("stop")
            self.streaming = False

    def stream(self, limit, seed, temperature, channel=THINK):
        self.last = {}
        self.streaming = True
        if os.getenv("GB10_FRAME", "0") == "1" and self.history[-1] == END:
            self.send(f"ask {limit} {seed} {temperature} {channel} {EOS} 199999")
        else:
            self.send(f"gen {limit} {seed} {temperature} {EOS} 199999")
        while True:
            line = self.read()
            if line.startswith("T "):
                tid = int(line.split()[1])
                self.history.append(tid)
                yield tid
            elif line.startswith("DONE "):
                fields = dict(item.split("=", 1) for item in line.split()[1:])
                self.streaming = False
                self.last_reason = fields["reason"]
                self.last = dict(
                    steps=int(fields["rounds"]),
                    draft_tokens=int(fields["sub"]),
                    accepted_tokens=int(fields["accepted"]),
                    initial_tokens=int(fields.get("initial", 1)),
                    decode_s=float(fields["rest_ms"]) / 1000,
                    prefill_s=self.prefill_s + float(fields["ttft_ms"]) / 1000,
                )
                for k in ["steps", "draft_tokens", "accepted_tokens"]:
                    self.counters[k] += self.last[k]
                self.counters["generated_tokens"] += int(fields["n"])
                self.counters["requests"] += 1
                if self.diagnostics:
                    print(line, file=sys.stderr, flush=True)
                break
            elif not line.startswith("R "):
                raise RuntimeError(line)
