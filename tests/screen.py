"""Compare the greedy readout with the full head at aligned positions.

In the overfitting profile greedy decoding screens the vocabulary with a two-bit
proxy and rescores a shortlist (GB10_GREEDY_SCREEN). In fp8 and bf16 a
bound skips head tiles that cannot win (GB10_GUARD). Neither may change
the chosen token. Run under scripts/gpu-run with one of these profiles
loaded; scripts/check does this.

One worker process in --probe mode reads every case. Each case is read
twice from the same checkpoint in groups of 16 rows: once through the
full head (positive-temperature path, logits written to a file) and once
through the greedy path. Both passes see the same history and the same
row grouping, so only the head readout differs. The fed tokens are the
greedy path's own continuation, or fixed text for flatter distributions.

A position passes when the greedy token equals the full head's argmax,
or when both tokens have bitwise equal full logits (an exact tie, where
either index is a valid argmax). Any other difference fails the test and
is listed with its logit margins. There is no tolerance: the screen and
the guard are meant to be exact, and the audit found no difference in
8,068 positions.
"""

import os
import subprocess
import sys
import tempfile
import time
from array import array
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "chat"))
from inkling import MODEL, Codec  # noqa: E402

VOCAB = 200058
GROUP = 16
STEPS = 6  # groups of 16 rows per case

QUESTIONS = [
    "Explain in four sentences why the sky is blue.",
    "Write a Python function that returns the n-th Fibonacci number iteratively, with a docstring.",
    "用三句话介绍一下长城的历史。",
    "What is 37 * 48 + 1250 / 5? Show each step.",
    "Return five prime numbers greater than 100 as a JSON array and nothing else.",
]

# Fed verbatim instead of the model's own reply: a flatter distribution.
FIXED = (
    "def merge(a, b):\n    out = []\n    i = j = 0\n    while i < len(a) and j < len(b):\n"
    "        if a[i] <= b[j]:\n            out.append(a[i]); i += 1\n        else:\n"
    "            out.append(b[j]); j += 1\n    return out + a[i:] + b[j:]\n\n"
    "秋天的早晨，雾气还没有散去，河边的柳树静静地站着。The ledger closed at 4,217.38 after "
    "a quiet session, and the committee postponed its decision until March."
)


def document():
    lines = [
        f"Record {i}: station {i * 7 % 101} measured {i * 37 % 997} units on day {i % 28 + 1}."
        for i in range(240)
    ]
    return (
        "Read the records below.\n\n"
        + "\n".join(lines)
        + "\n\nWhich station measured 518 units, and on which day?"
    )


def chat(codec, text):
    body = dict(model=MODEL, messages=[dict(role="user", content=text)], reasoning_effort="none")
    return codec.render(body)


class Probe:
    def __init__(self, binary, cwd):
        self.p = subprocess.Popen(
            [binary, "--probe"], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, cwd=cwd
        )
        self.cwd = Path(cwd)
        ready = self.p.stdout.readline()
        if not ready.startswith("READY"):
            raise RuntimeError(f"probe did not start: {ready!r}")
        print(ready.strip(), file=sys.stderr, flush=True)

    def send(self, line):
        self.p.stdin.write(line + "\n")
        self.p.stdin.flush()
        reply = self.p.stdout.readline()
        if not reply:
            raise RuntimeError(f"probe exited ({self.p.wait()}) after {line[:40]!r}")
        return reply.strip()

    def read(self, ids):
        for k in range(0, len(ids), 4096):
            self.send("- 0 " + " ".join(map(str, ids[k : k + 4096])))

    def greedy(self, ids):
        reply = self.send(f"! {len(ids)} " + " ".join(map(str, ids)))
        return [int(x) for x in reply[3 : reply.index("]")].split(",")]

    def full(self, name, ids):
        self.send(f"@{name} {len(ids)} " + " ".join(map(str, ids)))
        path = self.cwd / f"@{name}.f32"
        # The worker replies before it writes the file.
        size = len(ids) * VOCAB * 4
        deadline = time.monotonic() + 60
        while not path.exists() or path.stat().st_size < size:
            if time.monotonic() > deadline:
                raise RuntimeError(f"incomplete logits in {path}")
            time.sleep(0.005)
        data = array("f")
        with open(path, "rb") as f:
            data.fromfile(f, len(ids) * VOCAB)
        path.unlink()
        if sys.byteorder != "little":
            data.byteswap()
        return [data[r * VOCAB : (r + 1) * VOCAB] for r in range(len(ids))]

    def close(self):
        self.p.stdin.write("quit\n")
        self.p.stdin.close()
        if self.p.wait(timeout=60):
            raise RuntimeError("probe failed")


def top_two(row):
    best = max(row)
    i = row.index(best)
    rest = row[:i] + row[i + 1 :]
    return i, best, max(rest)


def compare(probe, name, prompt, fixed=None):
    """Read 'prompt' and compare both readouts on its continuation."""
    head, pending = prompt[:-1], prompt[-1]
    probe.read(head)
    probe.send("mark")
    if fixed is None:
        cont, last = [], pending
        for _ in range(GROUP * STEPS):
            last = probe.greedy([last])[0]
            cont.append(last)
        probe.send("rewind")
    else:
        cont = fixed[: GROUP * STEPS]
    tail = [pending] + cont[:-1]
    groups = [tail[k : k + GROUP] for k in range(0, len(tail), GROUP)]
    rows = []
    for g, ids in enumerate(groups):
        rows += probe.full(f"g{g}", ids)
    probe.send("rewind")
    picks = []
    for ids in groups:
        picks += probe.greedy(ids)
    bad, ties, margins = [], 0, []
    for i, (row, pick) in enumerate(zip(rows, picks, strict=True)):
        best, top, second = top_two(row)
        margins.append(top - second)
        if pick == best:
            continue
        if row[pick] == top:
            ties += 1
            continue
        bad.append((name, i, pick, best, top - row[pick], top - second))
    if fixed is None and picks != cont:
        # One-row and grouped forwards round differently, which can move a
        # near tie. Both readouts above use the same grouped forward.
        moved = [margins[i] for i, (a, b) in enumerate(zip(picks, cont, strict=True)) if a != b]
        print(
            f"{name}: {len(moved)} grouped picks differ from the one-row continuation, "
            f"largest grouped top-two margin there {max(moved):.4g}",
            file=sys.stderr,
        )
    # Keep the state committed: the next case continues this history.
    probe.read([cont[-1]])
    return len(rows), bad, ties, margins


def main():
    screen = int(os.environ.get("GB10_GREEDY_SCREEN", "0"))
    guard = os.environ.get("GB10_GUARD", "0") not in ("", "0")
    if not screen and not guard:
        sys.exit("tests/screen.py needs GB10_GREEDY_SCREEN or GB10_GUARD: load scripts/profile.sh")
    mode = f"screen={screen}" if screen else "guard"
    binary = os.environ.get("INKLING_BIN", str(ROOT / "runtime/target/release/inkling-gb10"))
    codec = Codec(os.environ["INKLING_SNAPSHOT"])
    cases = [(f"question{k}", chat(codec, q), None) for k, q in enumerate(QUESTIONS)]
    cases.append(("document", chat(codec, document()), None))
    cases.append(("fixed", chat(codec, "Repeat the following text."), codec.encode(FIXED)))
    total, ties, bad, margins = 0, 0, [], []
    with tempfile.TemporaryDirectory() as cwd:
        probe = Probe(binary, cwd)
        try:
            for name, prompt, fixed in cases:
                n, wrong, tied, gaps = compare(probe, name, prompt, fixed)
                total += n
                ties += tied
                bad += wrong
                margins += gaps
                print(
                    f"{name}: positions={n} mismatches={len(wrong)} ties={tied} min_margin={min(gaps):.4g}"
                )
            probe.close()
        finally:
            # Never leave a second engine behind on a failed case.
            if probe.p.poll() is None:
                probe.p.kill()
                probe.p.wait()
    small = sum(m < 0.05 for m in margins)
    print(
        f"greedy {mode} head={os.environ.get('GB10_HEAD', '16')}: positions={total} mismatches={len(bad)} "
        f"exact_ties={ties} top_two_margin_below_0.05={small} smallest={min(margins):.4g}"
    )
    for name, i, pick, best, loss, gap in bad:
        print(
            f"MISMATCH {name} row={i} greedy={pick} full={best} full_logit_loss={loss:.5g} full_top_two={gap:.5g}"
        )
    if bad:
        sys.exit(1)
    if total < 600:
        sys.exit("too few positions compared")


if __name__ == "__main__":
    main()
