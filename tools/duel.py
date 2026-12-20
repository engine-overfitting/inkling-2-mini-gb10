"""Alternate kernel choices on identical token sequences. Run via scripts/gpu-run.

Time only the verifier, including the full configured greedy head and the
copy back of its top token at every position. Capture a digest for each
arm. This is diagnostic data; the reply benchmark is tools/mixed.py.
"""

import argparse
import hashlib
import json
import os
import statistics
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def benchmark(binary, lines, arm):
    settings = dict(item.split("=", 1) for item in arm.split(",") if item)
    run = subprocess.run(
        [binary, "--probe"],
        input=lines,
        capture_output=True,
        text=True,
        check=False,
        env={**os.environ, **settings},
    )
    if run.returncode:
        raise RuntimeError(run.stderr)
    rows = {}
    data = []
    digest = hashlib.sha256()
    for line in run.stdout.splitlines():
        if line.startswith("! "):
            tokens, ms, unit = line[2:].rsplit(" ", 2)
            if unit != "ms":
                raise ValueError("unexpected timing unit")
            n = len(json.loads(tokens))
            digest.update(tokens.encode())
            if n in rows:
                rows[n].append(float(ms))
                data.append((n, float(ms)))
            else:
                rows[n] = []  # skip first capture of each width
    if not data:
        raise RuntimeError(run.stdout)
    return dict(
        config=settings,
        tokens=digest.hexdigest(),
        mean_ms=statistics.mean(ms for n, ms in data),
        median_by_width_ms={n: statistics.median(v) for n, v in rows.items()},
        times=data,
    )


def main(a):
    if a.from_log:
        inputs = [i for item in a.from_log.read_text().splitlines() for i in json.loads(item)["ids"]]
    else:
        from speedbench.longdoc import document
        from tokenizers import Tokenizer

        t = Tokenizer.from_file(str(Path(os.environ["INKLING_SNAPSHOT"]) / "tokenizer.json"))
        want = (a.prefix + sum(a.width) * (a.rounds + 1)) * 10
        inputs = t.encode(document(want, seed=42, salt="cost")).ids
    chunks = []
    start = 0
    while start < a.prefix:
        end = min(a.prefix, start + 4096)
        chunks.append("- 0 " + " ".join(map(str, inputs[start:end])))
        start = end
    for width in a.width * (a.rounds + 1):
        end = start + width
        if end > len(inputs):
            raise ValueError("not enough input tokens")
        chunks.append(f"! {width} " + " ".join(map(str, inputs[start:end])))
        start = end
    lines = "\n".join(chunks) + "\n"
    for rep in range(a.reps):
        for arm in a.arms[::-1] if rep % 2 else a.arms:
            print(json.dumps(dict(rep=rep, **benchmark(a.binary, lines, arm))), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--from-log", type=Path)
    p.add_argument(
        "--binary", default=os.getenv("INKLING_BIN", ROOT / "runtime/target/release/inkling-gb10")
    )
    p.add_argument("--rounds", type=int, default=24)
    p.add_argument("--width", type=int, nargs="+", default=[1, 2, 3, 4, 5, 6, 7, 8])
    p.add_argument("--prefix", type=int, default=0)
    p.add_argument("--reps", type=int, default=2)
    p.add_argument("arms", nargs="+", help="comma-separated environment overrides, one argument per arm")
    main(p.parse_args())
