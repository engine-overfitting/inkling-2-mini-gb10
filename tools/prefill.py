"""Alternate prompt kernels on identical token chunks and hash the last logits of every chunk."""

import argparse
import hashlib
import json
import os
import subprocess
import tempfile
from pathlib import Path

from speedbench.longdoc import document
from tokenizers import Tokenizer


def prompt(lengths, seed):
    encoder = Tokenizer.from_file(str(Path(os.environ["INKLING_SNAPSHOT"]) / "tokenizer.json"))
    ids = encoder.encode(document(8 * sum(lengths), seed=seed, salt=f"prompt-{seed}")).ids
    if len(ids) < sum(lengths) or min(lengths) < 1 or max(lengths) > 4096:
        raise ValueError("expected 1 to 4096 tokens per chunk, and enough document tokens")
    chunks = []
    at = 0
    for k, n in enumerate(lengths):
        chunks.append(f"@p{k:04d} 1 " + " ".join(map(str, ids[at : at + n])))
        at += n
    lines = "\n".join(chunks) + "\n"
    return lines, hashlib.sha256(lines.encode()).hexdigest()


def execute(binary, settings, example, lengths):
    lines, digest = example
    with tempfile.TemporaryDirectory() as tmp:
        result = subprocess.run(
            [binary, "--probe"],
            cwd=tmp,
            env={**os.environ, **settings},
            text=True,
            capture_output=True,
            input=lines,
            check=False,
        )
        if result.returncode:
            raise RuntimeError(result.stderr)
        times = []
        hashes = []
        for line in result.stdout.splitlines():
            if not line.startswith("@p"):
                continue
            name, _, ms, unit = line.split()
            if unit != "ms" or name != f"@p{len(hashes):04d}":
                raise RuntimeError(line)
            data = Path(tmp, name + ".f32").read_bytes()
            if len(data) != 4 * 200058:
                raise ValueError("bad logits length")
            hashes.append(hashlib.sha256(data).hexdigest())
            times.append(float(ms))
    if len(times) != len(lengths):
        raise RuntimeError("missing prompt chunk")
    return dict(
        config=settings,
        digest=digest,
        lengths=lengths,
        ms=times,
        hashes=hashes,
        milliseconds=sum(times),
        tok_s=sum(lengths) * 1000 / sum(times),
    )


def main(a):
    binary = Path(os.environ["INKLING_BIN"]).resolve(strict=True)
    for rep in range(a.reps):
        text = prompt(a.chunks, 100 + rep)
        reference = None
        for arm in a.settings[:: (-1 if rep % 2 else 1)]:
            options = dict(v.split("=", 1) for v in arm.split(","))
            trial = execute(binary, options, text, a.chunks)
            if reference is None:
                reference = trial["hashes"]
            same = reference == trial["hashes"]
            print(json.dumps(dict(rep=rep, same=same, **trial)), flush=True)
            if not same and not a.allow_drift:
                raise ValueError("changed aligned logits")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--chunks", type=int, nargs="+", default=[4096, 4096, 4096, 1024, 257])
    p.add_argument("--reps", type=int, default=2)
    p.add_argument("--allow-drift", action="store_true")
    p.add_argument("settings", nargs="+")
    main(p.parse_args())
