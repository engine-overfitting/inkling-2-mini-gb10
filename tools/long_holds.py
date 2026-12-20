"""Bracket pauses in a serialized long-pair run, without crediting back any time.

The long-pair logs omit the client's absolute send times. Bound each using
an event known to occur during the request and the client's elapsed clock.
Propagate constraints from the order of requests, then drop a *pair* from
the sensitivity calculation if either decode may touch a watchdog hold.
"""

import argparse
import csv
import json
import math
import re
import statistics as st
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from telemetry import pause_windows, settings

# The local GB10 HTTP server logs status when writing the headers, before
# the first chunk. Frank logs completion after parsing the last model token
# and before sending the final usage and DONE events (chat_server.cpp).
STATUS = re.compile(r'\[([^\]]+)\] "POST /v1/chat/completions HTTP/[0-9.]+?" 200')
FINISH = re.compile(
    r"^(.{23}).* prompt=(\d+) completion=(\d+) finish=\S+ .*ttft=([0-9.]+)s decode=([0-9.]+) tok/s", re.M
)
END = re.compile(r"^DONE .*? n=(\d+) .*? len=(\d+) ", re.M)


def serial(rows):
    """Tighten possible send times. No jobs overlap at concurrency one."""
    end = -math.inf
    for r in rows:
        r["early"] = max(end, r["early"])
        end = r["early"] + r["total"]
    start = math.inf
    for r in reversed(rows):
        r["late"] = start = min(r["late"], start - r["total"])
        if r["early"] > r["late"]:
            raise ValueError("clocks disagree with request order")


def locate(records, frank, gb, zone, slack):
    def stamp(s, fmt):
        return datetime.strptime(s, fmt).replace(tzinfo=zone).timestamp()

    count = len(records)
    # Omit warmup. Match every remaining input and output length.
    done = FINISH.findall(frank)[-count:]
    headers = STATUS.findall(gb)[-count:]
    observed = END.findall(gb)[-count:]
    if not count or len(done) != count or len(headers) != count or len(observed) != count:
        raise ValueError("missing request timestamps")
    timeline = []
    for i, r in enumerate(records):
        pos = done[i]
        t = stamp(pos[0], "%Y-%m-%d %H:%M:%S,%f")
        h = stamp(headers[i], "%d/%b/%Y %H:%M:%S")
        for side in r["order"]:
            request = r[side]
            total = request["total_s"]
            first = request["ttft_s"]
            duration = request["decode_s"]
            length = request["completion_tokens"]
            if not request["ok"] or not 0 < first < first + duration <= total + 1e-6:
                raise ValueError("invalid stream")
            if side == "a":
                if (int(pos[1]), int(pos[2])) != (r["prompt_tokens"], length):
                    raise ValueError("wrong reference log")
                # Frank reports TTFT after submission and (n-1) tokens per
                # server decode second. Lower bounds allow for log rounding.
                minimum = float(pos[3]) - 0.0005 + (length - 1) / (float(pos[4]) + 0.05)
                lo = t - total
                hi = t + 0.001 - minimum
            else:
                if (int(observed[i][0]), int(observed[i][1])) != (length, r["prompt_tokens"] + length):
                    raise ValueError("wrong worker log")
                lo = h - first
                hi = h + 1
            timeline.append(
                dict(
                    pair=i,
                    side=side,
                    early=lo - slack,
                    late=hi + slack,
                    total=total,
                    first=first,
                    decode=duration,
                )
            )
    serial(timeline)
    return timeline


def inspect(records, timeline, holds, slack):
    for t in timeline:
        begin = t["early"] + t["first"]
        end = t["late"] + t["first"] + t["decode"]
        t["collisions"] = sum(lo - slack < end and hi + slack > begin for lo, hi in holds)
    excluded = {t["pair"] for t in timeline if t["collisions"]}
    out = []
    for context, temp in sorted({(r["context"], r["temperature"]) for r in records}):
        all_pairs = [
            i for i, r in enumerate(records) if (r["context"], r["temperature"]) == (context, temp)
        ]
        keep = [i for i in all_pairs if i not in excluded]
        metric = dict(context=context, temperature=temp, pairs=len(all_pairs), clear=len(keep))
        for key in ("a", "b"):
            metric[key + "_exposed"] = sum(
                t["pair"] in all_pairs and t["side"] == key and t["collisions"] > 0 for t in timeline
            )
            if keep:
                metric[key] = st.geometric_mean(records[i][key]["tok_s"] for i in keep)
        if keep:
            metric["ratio"] = metric["b"] / metric["a"]
        out.append(metric)
    return out


def audit(path, trace, tz, slack=0.05):
    if not math.isfinite(slack) or slack < 0:
        raise ValueError("invalid clock allowance")
    requests = json.loads((path / "long-pair.json").read_text())["requests"]
    frank = path / "reference.log"
    if not frank.exists():
        frank = path / "frank.log"
    timeline = locate(requests, frank.read_text(), (path / "gb10.log").read_text(), ZoneInfo(tz), slack)
    with trace.open() as f:
        rows = [list(map(float, r)) for r in csv.reader(f) if r]
    if timeline[0]["early"] < rows[0][0] - 1 - slack or timeline[-1]["late"] > rows[-1][0] + 1 + slack:
        raise ValueError("check the timezone or capture file")
    holds = list(pause_windows(rows, settings(path / "settings.env")))
    return dict(
        windows=len(holds),
        clock_allowance_s=slack,
        summary=inspect(requests, timeline, holds, slack),
        timeline=timeline,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("trace", type=Path)
    parser.add_argument(
        "--timezone", required=True, help="server log timezone, for example America/Detroit"
    )
    parser.add_argument("--slack", type=float, default=0.05)
    parser.add_argument("--brief", action="store_true")
    args = parser.parse_args()
    doc = audit(args.folder, args.trace, args.timezone, args.slack)
    if args.brief:
        del doc["timeline"]
    print(json.dumps(doc, indent=2))
