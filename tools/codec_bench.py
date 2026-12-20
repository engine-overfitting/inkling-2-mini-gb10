"""Time the CPU encoding step on follow-ups to a resident text.

No CUDA, faked worker, or model generation. All IDs must match full
tokenization. Both arms include materializing the output token list.
"""

import argparse
import json
import os
import statistics
import sys
from pathlib import Path
from time import perf_counter

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "chat"))
from inkling import Codec

CHINESE = "沿江的图书馆每周三整理旧报纸。七点整，门口的灯亮了，远处传来轮船的汽笛声。"
ENGLISH = "At seven, the lights came on. The last ferry was already at the pier."
SECTIONS = {
    "han": CHINESE,
    "lines": CHINESE + "\n",
    "english": ENGLISH + " ",
}


def trial(encode, text):
    start = perf_counter()
    ids = encode(text)
    return ids, (perf_counter() - start) * 1000


def measure(codec, style, target, reps):
    def whole(text):
        return codec.tok.encode(text, add_special_tokens=False).ids

    unit = SECTIONS[style]
    # Measure token density on a block to avoid counting the joins as
    # separate tokens. Report actual prompt length for every comparison.
    n = int((target - 64) * 256 / len(whole(unit * 256)))
    doc = unit * n
    codec.prefix = ("", [])
    first = doc + "\n\nQuestion 0?"
    initial, first_ms = trial(codec.encode, first)
    if initial != whole(first):
        raise ValueError("initial split changed input")
    splits = len(codec.prefix[1])
    if not 0 < splits < len(initial):
        raise ValueError("choose a longer prompt for this tokenizer")
    clocks = {"whole": [], "reuse": []}
    lengths = []
    for i in range(reps):
        # Deliberately change the final question. Construct each
        # request before starting the clock, as on a decoded HTTP body.
        text = doc + f"\n\nQuestion {i + 1}?"
        expected = None
        for side in ("whole", "reuse") if i % 2 == 0 else ("reuse", "whole"):
            ids, elapsed = trial(whole if side == "whole" else codec.encode, text)
            if expected is not None and ids != expected:
                raise ValueError("incremental split changed input")
            clocks[side].append(elapsed)
            expected = ids
        lengths.append(len(expected))
    return dict(
        style=style,
        tokens=lengths,
        prefix_tokens=splits,
        initial_ms=first_ms,
        whole_ms=statistics.median(clocks["whole"]),
        reuse_ms=statistics.median(clocks["reuse"]),
        times_ms=clocks,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--reps", type=int, default=4)
    p.add_argument("--sizes", type=int, nargs="+", default=[32768, 131072, 1046000])
    p.add_argument("--styles", choices=SECTIONS, nargs="+", default=list(SECTIONS))
    a = p.parse_args()
    if a.reps < 2 or a.reps % 2 or min(a.sizes) < 32768 or max(a.sizes) > 1048576:
        p.error("use an even number of repetitions and sizes between 32768 and 1048576")
    codec = Codec(os.environ["INKLING_SNAPSHOT"])
    for target in a.sizes:
        for style in a.styles:
            print(json.dumps(measure(codec, style, target, a.reps)), flush=True)
