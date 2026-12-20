"""Interactive text chat or one turn, keeping one live token history."""

import argparse
import os
import secrets
import signal
import sys
import time
from pathlib import Path

from document import INTERVAL, prepare
from inkling import EFFORT, END, EOS, ROLES, TEXT, THINK, Decoder, Session, compact


def arguments():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("prompt", nargs="?", help="use the whole string as one question")
    p.add_argument("--temperature", "-t", default=1.0, type=float)
    p.add_argument("--seed", type=int)
    p.add_argument("--effort", default="low", choices=list(EFFORT))
    p.add_argument("--max-tokens", "-n", type=int, default=4096)
    p.add_argument("--quiet", "-q", action="store_true", help="omit per-turn timing statistics")
    p.add_argument("--show-reasoning", action="store_true", help="include the model's reasoning channel")
    p.add_argument("--system", type=str, help="initial system message")
    p.add_argument("--document", type=Path, help="read a UTF-8 document once, then take questions")
    p.add_argument("--checkpoint-dir", type=Path, help="save and reuse partial document images here")
    p.add_argument(
        "--checkpoint-every", type=int, help="rows per image, a multiple of 4096 (default 262144)"
    )
    p.add_argument("--load", type=Path, help="mount a local session image")
    p.add_argument("--save", type=Path, help="write a new image when the session finishes")
    p.add_argument("--interactive", "-i", action="store_true", help="keep chatting after the first turn")
    a = p.parse_args()
    if a.load and (a.document or a.system):
        p.error("a mounted image already has a prompt")
    if a.checkpoint_dir and not a.document:
        p.error("--checkpoint-dir requires --document")
    if a.checkpoint_every is not None and (
        not a.checkpoint_dir or a.checkpoint_every < 4096 or a.checkpoint_every % 4096
    ):
        p.error("--checkpoint-every needs --checkpoint-dir and a positive multiple of 4096")
    if a.max_tokens <= 0 or a.temperature != 0 and not 0.001 <= a.temperature <= 100:
        p.error("invalid token limit or temperature")
    if a.save and a.save.exists():
        p.error("choose a new path for the image")
    if not os.getenv("INKLING_SNAPSHOT"):
        p.error("set INKLING_SNAPSHOT to the model directory")
    if not sys.stdin.isatty() and not a.interactive and a.prompt is None:
        a.prompt = sys.stdin.read().strip() or None
    return a


def reply_tokens(s, a, seed):
    stopping = False

    def interrupt(sig, frame):
        nonlocal stopping
        if stopping:
            raise KeyboardInterrupt
        stopping = True

    old = signal.signal(signal.SIGINT, interrupt)
    try:
        channel = TEXT if a.effort == "none" else THINK
        for token in s.stream(a.max_tokens, seed, a.temperature, channel):
            if stopping:
                s.cancel()
            yield token
    finally:
        signal.signal(signal.SIGINT, old)


def closing_ids(prefix):
    """Close an interrupted assistant message, including one restored from disk."""
    if not prefix or prefix[-1] in (EOS, 199999):
        return []
    roles = set(ROLES.values())
    role = next((i for i in reversed(prefix) if i in roles), None)
    if role != ROLES["assistant"]:
        return []
    return [EOS] if prefix[-1] == END else [END, EOS]


def user_turn(s, text):
    return closing_ids(s.history) + [ROLES["user"], TEXT] + s.codec.encode(text) + [END]


def answer(s, text, a, turn):
    start = time.perf_counter()
    cached = s.continue_with(user_turn(s, text))
    count = 0
    first_text = None
    dec = Decoder(s.codec)
    channel = None
    seed = secrets.randbits(64) if a.seed is None else (a.seed + turn) % (1 << 64)
    for token in reply_tokens(s, a, seed):
        count += 1
        delta = dec.feed(token)
        if not delta:
            continue
        name, text = next(iter(delta.items()))
        if name == "reasoning_content" and not a.show_reasoning:
            continue
        if first_text is None:
            first_text = time.perf_counter() - start
        if name != channel and channel is not None:
            print()
        channel = name
        print(text if isinstance(text, str) else compact(delta), end="", flush=True)
    print()
    if not a.quiet:
        duration = s.last["decode_s"]
        timed = count - s.last["initial_tokens"]
        rate = f"{timed / duration:.1f} tok/s" if duration and timed else "single step"
        first = f", first displayed text {first_text:.3f} s" if first_text is not None else ""
        print(
            f"[{count} tokens, {rate}{first}, {cached} cached, {len(s.history):,} in context]",
            file=sys.stderr,
        )
    if s.last_reason == "cancelled":
        print("[stopped]", file=sys.stderr)
        return
    if s.history[-1] not in (EOS, 199999):
        print("[token limit reached]", file=sys.stderr)
    if channel is None and dec.thought:
        print("[no visible answer yet, increase --max-tokens or lower --effort]", file=sys.stderr)


def prepare_chat(s, a):
    if a.load:
        s.load(a.load)
    else:
        messages = []
        if a.system:
            messages.append(dict(role="system", content=a.system))
        if a.document:
            messages.append(
                dict(role="user", content="Reference document\n\n" + a.document.read_text(encoding="utf-8"))
            )
        ids = s.codec.render(dict(messages=messages, reasoning_effort=a.effort))
        if a.document:
            prepare(
                s, ids, directory=a.checkpoint_dir, interval=a.checkpoint_every or INTERVAL, quiet=a.quiet
            )
        else:
            s.sync(ids, auto_mark=False)


def run(s, a):
    prepare_chat(s, a)
    initial = s.history.copy()
    turn = 0

    def ask(text):
        nonlocal turn
        answer(s, text, a, turn)
        turn += 1

    if a.prompt:
        ask(a.prompt)
    if a.interactive or (not a.prompt and sys.stdin.isatty() and not a.save):
        print(
            "Ctrl-C stops a reply. Commands   /mark   /reset   /save FILE   /load FILE   /stats   /quit",
            file=sys.stderr,
        )
        while True:
            try:
                line = input("> ").strip()
            except EOFError:
                break
            try:
                if line in ("/quit", "/exit"):
                    break
                if line == "/stats":
                    print(f"{len(s.history)} / {s.capacity} tokens", s.counters, file=sys.stderr)
                elif line == "/mark":
                    s.mark()
                    initial = s.history.copy()
                    turn = 0
                    print(f"[reset point at {len(initial):,} tokens]", file=sys.stderr)
                elif line == "/reset":
                    if s.saved:
                        s.reset()
                    else:
                        s.sync(initial, auto_mark=False)
                    turn = 0
                elif line.startswith("/save "):
                    print(s.store(line[6:]), file=sys.stderr)
                elif line.startswith("/load "):
                    s.load(line[6:])
                    initial = s.history.copy()
                    turn = 0
                elif line:
                    ask(line)
            except (ValueError, RuntimeError) as e:
                if s.p.poll() is not None:
                    raise
                print(e, file=sys.stderr)
    if a.save:
        print(s.store(a.save), file=sys.stderr)


def main():
    a = arguments()
    session = Session(diagnostics=False)
    if not a.quiet:
        print(
            f"[ready in {float(session.startup['ms']) / 1000:.2f} s, "
            f"{session.capacity:,} tokens, draft {session.startup.get('drafter', 'auto')}]",
            file=sys.stderr,
        )
    try:
        run(session, a)
    finally:
        session.close()


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        sys.exit(130)
    except (ValueError, RuntimeError, OSError) as error:
        sys.exit(str(error))
