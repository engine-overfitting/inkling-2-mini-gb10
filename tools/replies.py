"""Teacher-force complete reply prefixes, including their real question and role.

Input is a KV image and the matching mixed.py report. Use --replay to
rebuild the entire prefix from tokens in every arm. Without it, the KV
before the question is fixed across arms. No splice between answers.
"""

import argparse
import hashlib
import json
import os
import struct
from pathlib import Path

from mixed import TASKS
from tokenizers import Tokenizer


def read_prefix(image, rows):
    with image.open("rb") as f:
        magic, size, _ = struct.unpack("<8sQQ", f.read(24))
        if magic != b"GB10I001" or not 2 <= size <= 1048576:
            raise ValueError("bad prefix image")
        prefix = list(struct.unpack(f"<{size}i", f.read(4 * size)))
    base = [r for r in rows if r["event"] == "base" and r["ctx"] == size]
    if len(base) != 1 or hashlib.sha256(str(prefix).encode()).hexdigest() != base[0]["digest"]:
        raise ValueError("the report and image must have the same token prefix")
    return prefix


def plan(image, rows, tok, seed, count, pattern, replay=False):
    prefix = read_prefix(image, rows)
    size = len(prefix)
    if count <= 0 or min(pattern) < 1 or max(pattern) > 16:
        raise ValueError("invalid length or width")
    last = prefix.pop()
    if replay:
        for start in range(0, len(prefix), 4096):
            yield "- 0 " + " ".join(map(str, prefix[start : start + 4096]))
    else:
        path = image.resolve()
        if any(c.isspace() for c in str(path)):
            raise ValueError("image path cannot contain whitespace")
        yield f"mount {path}"
    yield "mark"
    found = set()
    for record in rows:
        if record["event"] != "reply" or record["base"] != size or record["seed"] != seed:
            continue
        task = record["task"]
        if task in found:
            raise ValueError(f"duplicated task {task}")
        found.add(task)
        question = tok.encode("\n\n---\n\n" + TASKS[task], add_special_tokens=False).ids
        prompt = [last] + question + [200010]
        if size + len(prompt) - 1 != record["ctx"]:
            raise ValueError("prompt token count mismatch")
        if len(record["ids"]) < count or record["ctx"] + count > 1048576:
            raise ValueError("not enough reply tokens or context space")
        yield "rewind"
        # Match the original prompt chunk including the final pending token.
        yield f"@{task}-0000 1 " + " ".join(map(str, prompt))
        start = i = 0
        while start < count - 1:
            take = min(pattern[i % len(pattern)], count - 1 - start)
            ids = record["ids"][start : start + take]
            yield f"@{task}-{start + 1:04d} {take} " + " ".join(map(str, ids))
            start += take
            i += 1
    if found != TASKS.keys():
        raise ValueError(f"missing tasks {sorted(TASKS.keys() - found)}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("image", type=Path)
    p.add_argument("report", type=Path)
    p.add_argument("--seed", type=int, default=17)
    p.add_argument("--count", type=int, default=64, help="aligned rows per task")
    p.add_argument("--width", nargs="+", type=int, default=[4, 8, 2, 3, 1, 5, 6, 3])
    p.add_argument("--replay", action="store_true")
    a = p.parse_args()
    tok = Tokenizer.from_file(str(Path(os.environ["INKLING_SNAPSHOT"]) / "tokenizer.json"))
    tok.encode_special_tokens = True
    with a.report.open() as src:
        data = [json.loads(line) for line in src]
    for line in plan(a.image, data, tok, a.seed, a.count, a.width, a.replay):
        print(line)
