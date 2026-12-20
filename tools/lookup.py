"""Ask for unknown numbers from a real, already-filled speedbench document.

Choose unambiguous rows near evenly spaced depths of the saved prompt. Do
not put the missing field in the question. Score the first number in the
visible answer only. This is a diagnostic, separate from speedbench.
"""

import argparse
import json
import os
import re
import struct
from collections import Counter
from pathlib import Path

from mixed import Pipe, visible
from tokenizers import Tokenizer

LINE = re.compile(r"^(\d\d:\d\d:\d\d [^\n]*?status=\d+ latency_ms=)(\d+)( [^\n]+)$", re.M)


def questions(doc, n):
    rows = [(m.start(), m[1] + "?" + m[3], m[2]) for m in LINE.finditer(doc)]
    freq = Counter(row for _, row, _ in rows)
    unique = [r for r in rows if freq[r[1]] == 1]
    if len(unique) < n:
        raise ValueError("not enough unambiguous log lines for this request")
    for i in range(n):
        depth = (i + 0.5) / n
        best = min(unique, key=lambda r: abs(r[0] / len(doc) - depth))
        unique.remove(best)
        yield best[0] / len(doc), best[1], best[2]


def score(reply, expected):
    first = re.search(r"[0-9]+", reply)
    return first is not None and first[0] == expected


def ask(args):
    tok = Tokenizer.from_file(str(Path(os.environ["INKLING_SNAPSHOT"]) / "tokenizer.json"))
    tok.encode_special_tokens = True
    with args.image.open("rb") as f:
        magic, size, digest = struct.unpack("<8sQQ", f.read(24))
        if magic != b"GB10I001" or not 1 <= size <= 1048576:
            raise ValueError("expected an Inkling GB10 prefix image")
        prefix = list(struct.unpack(f"<{size}i", f.read(size * 4)))
    doc = tok.decode(prefix, skip_special_tokens=False)
    cases = list(questions(doc, args.count))
    print(json.dumps(dict(event="input", size=size, digest=digest, cases=len(cases))), flush=True)
    if not args.command:
        for depth, row, expected in cases:
            print(json.dumps(dict(depth=depth, row=row, expected=expected)))
        return
    p = Pipe(args.command)
    correct = answered = truncated = 0
    suffix = [200010, 200001, 200004] if args.direct else [200010]
    try:
        p.command(f"mount {args.image}")
        p.command("base")
        for depth, row, expected in cases:
            prompt = (
                "\n\n---\n\nFind this exact line in the production logs above. "
                "What number replaces the question mark in latency_ms=? "
                "Reply with just the missing number.\n\n" + row
            )
            p.command("reset")
            p.append(tok.encode(prompt, add_special_tokens=False).ids + suffix)
            ids, _, note = p.gen(args, 1027)
            text = visible(tok, ids, args.direct)
            answered += bool(text)
            truncated += "reason=max" in note
            ok = score(text, expected)
            correct += ok
            print(
                json.dumps(
                    dict(
                        event="reply",
                        depth=depth,
                        row=row,
                        expected=expected,
                        ok=ok,
                        answer=text,
                        ids=ids,
                        full=tok.decode(ids, skip_special_tokens=False),
                        note=note,
                    )
                ),
                flush=True,
            )
        print(
            json.dumps(
                dict(
                    event="result",
                    correct=correct,
                    answered=answered,
                    truncated=truncated,
                    total=len(cases),
                    direct=args.direct,
                )
            )
        )
    finally:
        p.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument("--command", help="omit to print the chosen rows without loading a model")
    parser.add_argument("--count", type=int, default=12)
    parser.add_argument("--tokens", type=int, default=1024)
    parser.add_argument(
        "--direct", action="store_true", help="supply the assistant text header and score direct completion"
    )
    parser.add_argument("--temp", type=float, default=0.0)
    ask(parser.parse_args())
