"""Measure successive user turns in a single live session.

Supply a JSON list of strings. With --prefix-dir use images from the
first-replies workload. They end inside a user document, so close that
block before sending the first new turn. Do not use arbitrary chat images.
"""

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "chat"))
from cli import user_turn
from inkling import END, THINK, Decoder, Session


def record(event, **fields):
    print(json.dumps(dict(event=event, **fields), ensure_ascii=False), flush=True)


def run(session, questions, options):
    for size in options.sizes:
        start = time.perf_counter()
        if size:
            (image,) = options.prefix_dir.glob(f"prefix-{size}-*.img")
            session.load(image)
            if len(session.history) != size:
                raise ValueError("wrong image length")
        else:
            session.clear()
            session.sync(session.codec.render(dict(messages=[], reasoning_effort="low")))
        record("start", prefix=size, startup_s=time.perf_counter() - start)
        for i, text in enumerate(questions):
            start = time.perf_counter()
            suffix = user_turn(session, text)
            if size and i == 0:
                suffix.insert(0, END)
            prompt_tokens = len(session.history) + len(suffix)
            if session.capacity - prompt_tokens < options.tokens:
                raise ValueError("leave space for all turns and their delimiters")
            reused = session.continue_with(suffix)
            decode = Decoder(session.codec)
            times = []
            words = []
            first_text = None
            visible = 0
            for token in session.stream(options.tokens, options.seed + i, options.temperature, THINK):
                times.append(time.perf_counter())
                delta = decode.feed(token)
                if token < 199998 and decode.channel == "content":
                    visible += 1
                if delta and delta.get("content"):
                    if first_text is None:
                        first_text = time.perf_counter() - start
                    words.append(delta["content"])
            elapsed = time.perf_counter() - start
            if not times:
                raise ValueError("no stream output")
            seconds = times[-1] - times[0]
            record(
                "turn",
                prefix=size,
                turn=i + 1,
                seed=options.seed + i,
                prompt_tokens=prompt_tokens,
                reused=reused,
                output=len(times),
                visible=visible,
                thought=decode.thought,
                first_s=times[0] - start,
                text_s=first_text,
                wall_s=elapsed,
                stream_s=seconds,
                tok_s=(len(times) - 1) / seconds if seconds else None,
                reason=session.last_reason,
                steps=session.last,
                **({"text": "".join(words)} if options.include_text else {}),
            )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("questions", type=Path)
    p.add_argument("--prefix-dir", type=Path)
    p.add_argument("--sizes", nargs="+", type=int, default=[0])
    p.add_argument("--tokens", type=int, default=512)
    p.add_argument("--temperature", type=float, default=1)
    p.add_argument("--seed", type=int, default=47)
    p.add_argument("--include-text", action="store_true", help="store visible responses in the log")
    opts = p.parse_args()
    if any(n < 0 or (n and not opts.prefix_dir) for n in opts.sizes):
        p.error("use --prefix-dir for first-reply image sizes or zero for a clean chat")
    questions = json.loads(opts.questions.read_text(encoding="utf-8"))
    if (
        not isinstance(questions, list)
        or not questions
        or not all(isinstance(t, str) and t for t in questions)
    ):
        p.error("expected a nonempty list of user messages")
    if opts.tokens <= 0 or not 0 <= opts.seed < 2**64 - len(questions) + 1:
        p.error("invalid budget or seed")
    if opts.temperature != 0 and not 0.001 <= opts.temperature <= 100:
        p.error("temperature out of range")
    record("config", effort="low", temperature=opts.temperature, tokens=opts.tokens, turns=len(questions))
    session = Session()
    try:
        run(session, questions, opts)
    finally:
        session.close()


if __name__ == "__main__":
    main()
