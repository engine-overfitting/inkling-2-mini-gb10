"""Retrieve independently generated codes at known depths in real token prefixes.

The model receives one question per branch. Generate the reference once
for all context lengths and restore it between questions, with all earlier
records still present. Score the visible channel only. No answer is forced.
This is a local diagnostic, separate from community benchmarks.
"""

import argparse
import hashlib
import json
import os
import random
import re
import struct
import time
from pathlib import Path

from mixed import Pipe, visible
from tokenizers import Tokenizer


def report(event, **fields):
    print(json.dumps(dict(event=event, **fields)), flush=True)


def build(tok, sizes, count, seed):
    from speedbench.longdoc import document

    def encode(s):
        return tok.encode(s, add_special_tokens=False).ids

    ids = [200002, 200004] + encode("Thinking effort level: 0.2") + [200010, 200000, 200004]
    ids += encode("Reference document. Use the records inside it to answer the question below.\n\n")
    i = 0
    while len(ids) < max(sizes):
        text = document(64000, seed=seed + i, salt=f"case-file-{seed}-{i}")
        ids += encode(text)
        i += 1
    rng = random.Random(seed)
    used = set()
    records = {}
    for size in sizes:
        records[size] = []
        for j in range(count):
            offset = int(size * (j + rng.uniform(0.25, 0.75)) / count)
            if any(abs(k - offset) < 160 for k in used):
                raise ValueError("records too close, choose another seed or a smaller count")
            # Use printable ASCII. The two numbers share no data source
            # with the document generator or the model's sampling seed.
            ticket = f"BOX-{rng.getrandbits(36):09X}"
            code = f"{rng.getrandbits(24):06X}-{rng.getrandbits(24):06X}"
            insert = encode(f"\n\nArchive record {ticket}\nThe access code for {ticket} is {code}.\n\n")
            if offset < 128 or offset + len(insert) >= size:
                raise ValueError("record crosses a context boundary")
            ids[offset : offset + len(insert)] = insert
            used.add(offset)
            records[size].append(dict(offset=offset, ticket=ticket, code=code))
    text = tok.decode(ids[: max(sizes)], skip_special_tokens=False)
    for group in records.values():
        for record in group:
            if text.count(record["code"]) != 1 or text.count(record["ticket"]) != 2:
                raise ValueError("ambiguous record")
    return ids, records


def grade(body, expected):
    found = re.findall(r"(?<![0-9A-Za-z])[0-9A-Fa-f]{6}-[0-9A-Fa-f]{6}(?![0-9A-Za-z])", body)
    return len(found) == 1 and found[0].upper() == expected


def main(args):
    tok = Tokenizer.from_file(str(Path(os.environ["INKLING_SNAPSHOT"]) / "tokenizer.json"))
    tok.encode_special_tokens = True
    ids, records = build(tok, args.sizes, args.count, args.seed)
    report(
        "plan",
        sizes=args.sizes,
        seed=args.seed,
        count=args.count,
        tokens=args.tokens,
        temperature=args.temp,
        records=records,
    )
    if not args.command:
        return
    p = Pipe(args.command)
    prev = 0
    try:
        for size, group in records.items():
            digest = hashlib.sha256(struct.pack(f"<{size}i", *ids[:size])).hexdigest()
            start = time.perf_counter()
            name = f"needles-{size}-{digest[:16]}.img"
            if args.mount:
                p.command(f"mount {args.mount.resolve() / name}")
            else:
                if prev:
                    p.command("reset")
                p.append(ids[prev:size])
            note = p.command("base")
            elapsed = time.perf_counter() - start
            if args.save:
                args.save.mkdir(parents=True, exist_ok=True)
                p.command(f"save {args.save.resolve() / name}")
            report(
                "prefix",
                size=size,
                delta=size - prev,
                sha256=digest,
                seconds=elapsed,
                restored=bool(args.mount),
                note=note,
            )
            prev = size
            correct = exact = displayed = capped = 0
            for record in group:
                p.command("reset")
                text = (
                    "\n\n---\n\nWhat is the access code for archive record "
                    + record["ticket"]
                    + "? Copy the code exactly, with the hyphen. Respond with just the code."
                )
                q = tok.encode(text, add_special_tokens=False).ids + [200010]
                p.append(q)
                start = time.perf_counter()
                reply, t, note = p.gen(args, args.seed + record["offset"])
                body = visible(tok, reply)
                ok = grade(body, record["code"])
                correct += ok
                exact += body == record["code"]
                displayed += bool(body)
                capped += "reason=max" in note
                report(
                    "reply",
                    size=size,
                    prompt_tokens=size + len(q),
                    **record,
                    answer=body,
                    correct=ok,
                    ttft=t[0] - start,
                    count=len(reply),
                    tokens=reply,
                    note=note,
                )
            report(
                "result",
                size=size,
                total=len(group),
                correct=correct,
                exact=exact,
                visible=displayed,
                truncated=capped,
            )
    finally:
        p.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--command", help="omit for a CPU-only check of record placement")
    p.add_argument("--sizes", nargs="+", type=int, default=[32768, 131072, 245760, 1046000])
    p.add_argument("--count", type=int, default=8)
    p.add_argument("--tokens", type=int, default=1024)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--temp", type=float, default=0.0)
    choice = p.add_mutually_exclusive_group()
    choice.add_argument("--save", type=Path)
    choice.add_argument("--mount", type=Path)
    args = p.parse_args()
    if (
        args.sizes != sorted(set(args.sizes))
        or min(args.sizes) < 4096
        or max(args.sizes) + args.tokens + 128 > 1048576
    ):
        p.error("use unique increasing context sizes with room left for a full reply")
    if not 1 <= args.count <= 64 or args.tokens < 1:
        p.error("invalid count or reply limit")
    main(args)
