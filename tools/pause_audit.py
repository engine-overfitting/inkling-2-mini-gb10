"""Find speedbench c1 jobs that could have overlapped a host cooling pause.

Pass both interleaved results with a single device trace. When checking a
standalone run pass only its own result. Retain all timings for the primary
result. This is a sensitivity check, without any clock correction.
"""

import argparse
import csv
import json
from datetime import datetime
from pathlib import Path

from paired_summary import requests, stats, timing
from telemetry import pause_windows, summarize


def assess(docs, rows, warm):
    if not 1 <= len(docs) <= 2:
        raise ValueError("expected one or two arms")
    base = docs[0]
    for doc in docs:
        if doc["settings"]["conc"] != 1:
            raise ValueError("expected a single in-flight request")
        if doc["session_id"] != base["session_id"] or doc["started"] != base["started"]:
            raise ValueError("only pass arms from the same session")
    if len(docs) != len(base["arms_in_session"]) or {d["label"] for d in docs} != set(
        base["arms_in_session"]
    ):
        raise ValueError("pass all arms from this run")
    summary = summarize(rows, warm)
    start = datetime.fromisoformat(base["started"]).timestamp()
    stop = start + max(d["elapsed_s"] for d in docs)
    events = sorted(
        ((start + r["t_wall"], d["label"], r) for d in docs for r in d["requests"]),
        key=lambda item: item[0],
    )
    if not events or events[0][0] < rows[0][0] - 1 or events[-1][0] > rows[-1][0] + 1:
        raise ValueError("trace does not cover this run")
    # The origin is truncated to seconds. The relative start is rounded
    # to 10 ms and the elapsed time to 100 ms. Include request priming,
    # host work up to the next job, and a margin for trace rounding.
    windows = [(a, b) for a, b in pause_windows(rows, warm) if a <= stop + 1.06 and b >= start - 0.02]
    suspect = set()
    by_arm = {d["label"]: [] for d in docs}
    for i, (stamp, label, r) in enumerate(events):
        if r["kind"] != "measure":
            continue
        end = events[i + 1][0] + 1.02 if i + 1 < len(events) else stop + 1.06
        if any(a <= end and b >= stamp - 0.02 for a, b in windows):
            by_arm[label].append(r["key"])
            suspect.add((r["key"], r["repeat"]))
    result = dict(
        warm_c=summary["warm_c"],
        common_exclusions=len(suspect),
        affected=by_arm,
        possible_pauses=len(windows),
        observed_hold_s=sum(b - a for a, b in windows),
    )
    if len(docs) == 2:
        result["sensitivity"] = sensitivity(*docs, suspect)
    return result


def sensitivity(a, b, exclude):
    left, right = requests(a), requests(b)
    if left.keys() != right.keys() or not set(exclude).issubset(left):
        raise ValueError("incompatible request keys")
    for k in left:
        if left[k].get("boundary") != right[k].get("boundary"):
            raise ValueError("timing boundaries differ")
    return stats([dict(a=timing(x), b=timing(right[k])) for k, x in left.items() if k not in exclude])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("trace", type=Path)
    p.add_argument("arms", nargs="+", type=Path)
    p.add_argument("--warm", type=int, required=True)
    opt = p.parse_args()
    with opt.trace.open() as f:
        rows = [list(map(float, row)) for row in csv.reader(f) if row]
    docs = [json.loads(path.read_text()) for path in opt.arms]
    print(json.dumps(assess(docs, rows, opt.warm), indent=2))
