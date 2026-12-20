"""First replies. Each turn restores the document's end, before the question."""

import argparse
import hashlib
import json
import os
import shlex
import subprocess
import time
from pathlib import Path

from mixed_summary import channels
from tokenizers import Tokenizer

TASKS = {
    "chat": "I'm moving to a new city for my first job. How should I make new friends if I am quite introverted? Give me a practical plan for my first month.",
    "prose": "Write a short detective story about a clockmaker and an undelivered letter. Give it a vivid setting and a surprising ending.",
    "code": "Implement a bounded blocking queue in Python, including timeout, shutdown, and a small concurrent test. Explain what can race.",
    "reasoning": "A beetle starts at a corner of a cube. Each second it moves to a random adjacent corner. Find and justify the expected time to first reach the opposite corner.",
    "summarize": "Summarise the attached document in plain English. Group the most important details by subject, citing examples.",
    "extract": "Extract the first ten named entities and the facts associated with each in the document. Reproduce the relevant original lines as evidence.",
    "quote": "Quote the first complete section of the attached document verbatim. Preserve all punctuation and whitespace.",
    "edit": "Rewrite the first complete section of the document verbatim, replacing every lowercase occurrence of 'the' with 'THE'. Keep the rest identical.",
}


def visible(tok, ids, direct=False):
    """Score only the first text block, even if another thought follows it."""
    if direct:
        body = ids
    elif 200004 in ids:
        body = ids[ids.index(200004) + 1 :]
    else:
        return ""
    end = next((i for i, v in enumerate(body) if v in {200010, 200006, 199999, 200001, 200008}), len(body))
    return tok.decode(body[:end], skip_special_tokens=False).strip()


class Pipe:
    def __init__(self, cmd):
        self.p = subprocess.Popen(
            shlex.split(cmd), stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True
        )
        self.ready = self.read("READY")

    def read(self, expect):
        while True:
            line = self.p.stdout.readline()
            if not line or line.startswith("ERR"):
                raise RuntimeError(line or f"server closed pipe, exit={self.p.poll()}")
            if line.startswith(expect):
                return line.strip()

    def send(self, line):
        print(line, file=self.p.stdin, flush=True)

    def command(self, line):
        self.send(line)
        return self.read("OK")

    def append(self, ids):
        for i in range(0, len(ids), 8192):
            self.command("append " + " ".join(map(str, ids[i : i + 8192])))

    def gen(self, args, seed):
        self.send(f"gen {args.tokens} {seed} {args.temp} 200006 199999")
        ids, times = [], []
        while True:
            line = self.read(("T ", "DONE"))
            if line.startswith("DONE"):
                return ids, times, line
            times.append(time.perf_counter())
            ids.append(int(line.split()[1]))

    def close(self):
        if self.p.poll() is None:
            self.send("quit")
        if self.p.wait() != 0:
            raise RuntimeError("server failed")


def run(args):
    from speedbench.longdoc import document

    tok = Tokenizer.from_file(str(Path(os.environ["INKLING_SNAPSHOT"]) / "tokenizer.json"))
    tok.encode_special_tokens = True

    def enc(s):
        return tok.encode(s, add_special_tokens=False).ids

    intro = [200002, 200004] + enc("Thinking effort level: 0.2") + [200010, 200000, 200004]
    intro += enc("Reference document (use only for questions about this document)\n\n")
    # Use fixed chunks so the short prefixes do not depend on the largest requested length.
    doc = intro[:]
    i = 0
    required = 1048575 if args.boundary else max(args.sizes)
    while len(doc) < required:
        doc += enc(document(60000, seed=i + 71, salt=f"gb10-{i + 71}"))
        i += 1

    def image_path(n):
        directory = Path(args.image_dir)
        directory.mkdir(parents=True, exist_ok=True)
        sig = hashlib.sha256(str(doc[:n]).encode()).hexdigest()
        return directory / f"prefix-{n}-{sig[:16]}.img"

    if args.resume and args.boot_image:
        args.command += " --image " + shlex.quote(str(image_path(args.resume)))
    questions = {task: enc("\n\n---\n\n" + TASKS[task]) + [200010] for task in args.tasks}
    print(json.dumps(dict(event="config", questions=questions, **vars(args))), flush=True)
    start = time.perf_counter()
    p = Pipe(args.command)
    print(json.dumps(dict(event="ready", s=time.perf_counter() - start, info=p.ready)), flush=True)
    prev = 0
    try:
        if args.resume:
            t = time.perf_counter()
            note = "startup" if args.boot_image else p.command(f"mount {image_path(args.resume)}")
            print(
                json.dumps(dict(event="mount", ctx=args.resume, wall=time.perf_counter() - t, note=note)),
                flush=True,
            )
        cursor = args.resume
        for n in args.sizes:
            if prev:
                p.command("reset")
            t0 = time.perf_counter()
            writes = 0
            while cursor < n:
                boundary = (cursor // args.interval + 1) * args.interval if args.interval else n
                end = min(boundary, n)
                p.append(doc[cursor:end])
                cursor = end
                if args.image_dir and not args.boot_image:
                    p.command("flush")
                print(
                    json.dumps(dict(event="progress", ctx=cursor, wall=time.perf_counter() - t0)),
                    flush=True,
                )
                if args.image_dir and (cursor == n or cursor == boundary):
                    path = image_path(cursor)
                    if not path.exists():
                        now = time.perf_counter()
                        stamp = p.command(f"save {path}")
                        elapsed = time.perf_counter() - now
                        writes += elapsed
                        print(
                            json.dumps(
                                dict(event="image", ctx=cursor, wall=elapsed, note=stamp, path=str(path))
                            ),
                            flush=True,
                        )
            note = p.command("base")
            print(
                json.dumps(
                    dict(
                        event="base",
                        ctx=n,
                        delta=n - (prev or args.resume),
                        wall=time.perf_counter() - t0,
                        note=note,
                        image_seconds=writes,
                        digest=hashlib.sha256(str(doc[:n]).encode()).hexdigest(),
                    )
                ),
                flush=True,
            )
            prev = n
            for seed in args.seeds:
                for task in args.tasks:
                    q = questions[task]
                    p.command("reset")
                    t0 = time.perf_counter()
                    p.append(q)
                    ids, times, info = p.gen(args, seed)
                    if len(ids) < 2:
                        raise ValueError(info)
                    first = channels(ids)["first_text"]
                    print(
                        json.dumps(
                            dict(
                                event="reply",
                                text_s=times[first] - t0 if first is not None else None,
                                ctx=n + len(q),
                                base=n,
                                task=task,
                                seed=seed,
                                tokens=len(ids),
                                ttft=times[0] - t0,
                                s=times[-1] - times[0],
                                tps=(len(ids) - 1) / (times[-1] - times[0]),
                                info=info,
                                ids=ids,
                                text=tok.decode(ids, skip_special_tokens=False),
                            )
                        ),
                        flush=True,
                    )
        if args.boundary:
            p.command("reset")
            p.append(doc[cursor:1048575])
            p.send("gen 2 41 0")
            first = p.read("T ")
            done = p.read("DONE ")
            if "reason=capacity n=1 " not in done or "len=1048576 " not in done:
                raise RuntimeError(done)
            p.send("append 1")
            error = p.p.stdout.readline().strip()
            if not error.startswith("ERR "):
                raise RuntimeError("overflow accepted")
            note = p.command("stats")
            print(
                json.dumps(dict(event="boundary", first=first, done=done, reject=error, stats=note)),
                flush=True,
            )
    finally:
        p.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--command", required=True)
    parser.add_argument("--sizes", nargs="+", type=int, default=[4096, 32768, 131072, 245760, 1046000])
    parser.add_argument("--tokens", type=int, default=256)
    parser.add_argument("--temp", type=float, default=1.0)
    parser.add_argument("--seeds", type=int, nargs="+", default=[17, 29, 43])
    parser.add_argument("--tasks", choices=list(TASKS), nargs="+", default=list(TASKS))
    parser.add_argument("--image-dir", help="write private KV images at selected prefixes")
    parser.add_argument(
        "--interval", type=int, default=0, help="also save at every multiple of this token count"
    )
    parser.add_argument("--resume", type=int, default=0, help="restore the specified prefix length")
    parser.add_argument(
        "--boot-image", action="store_true", help="use the reference server's --image argument"
    )
    parser.add_argument(
        "--boundary", action="store_true", help="reach exactly 1,048,576 and test one-token overflow"
    )
    args = parser.parse_args()
    if args.sizes != sorted(set(args.sizes)) or min(args.sizes) < 128:
        parser.error("use ascending distinct sizes >= 128")
    if (
        args.resume < 0
        or args.resume > args.sizes[0]
        or args.interval < 0
        or (args.resume or args.interval)
        and not args.image_dir
    ):
        parser.error("check image arguments")
    if max(args.sizes) > 1048575 or args.tokens < 2:
        parser.error("invalid capacity or generated token count")
    run(args)
