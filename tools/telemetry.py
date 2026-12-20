"""Summarize a single scripts/gpu-run capture.

Pass the original settings.env to reconstruct the watchdog transitions.
Timestamps are sampled and leave out the edges of the run. Power is
the value reported by nvidia-smi. Use it only as a device sensor reading.
"""

import argparse
import csv
import json
import math
import statistics
from pathlib import Path


def settings(path):
    env = dict(line.split("=", 1) for line in path.read_text().splitlines() if "=" in line)
    return int(env.get("GB10_WARM_C", 80))


def pause_windows(rows, warm):
    """Reconstruct half-open host holds. The last sample bounds an open hold."""
    warm = min(84, warm)
    cool = min(73, warm - 5)
    start = None
    for stamp, _, temp, *_ in rows[:-1]:
        if start is None and temp >= warm:
            start = stamp
        elif start is not None and temp <= cool:
            yield start, stamp
            start = None
    if start is not None:
        yield start, rows[-1][0]


def summarize(rows, warm):
    if len(rows) < 2:
        raise ValueError("two or more samples required")
    if any(len(r) != 6 or not all(map(math.isfinite, r)) for r in rows):
        raise ValueError("expect six finite fields per device sample")
    time, available, temp, clock, power, busy = zip(*rows, strict=True)
    intervals = [b - a for a, b in zip(time[:-1], time[1:], strict=True)]
    if min(intervals) <= 0:
        raise ValueError("expected increasing timestamps")
    seconds = time[-1] - time[0]
    energy = sum(dt * (p + q) / 2 for dt, p, q in zip(intervals, power[:-1], power[1:], strict=True))
    report = dict(
        samples=len(rows),
        seconds=seconds,
        gap_max_s=max(intervals),
        min_available_gib=min(available),
        peak_c=max(temp),
        max_sm_mhz=max(clock),
        median_sm_mhz=statistics.median(clock),
        max_gpu_util_percent=max(busy),
        mean_reported_w=energy / seconds,
        sensor_joules=energy,
    )
    if warm is not None:
        warm = min(84, warm)
        cool = min(73, warm - 5)
        windows = list(pause_windows(rows, warm))
        # An in-flight CUDA kernel can still run during a host pause.
        paused = sum(end - start for start, end in windows)
        report.update(warm_c=warm, cool_c=cool, pauses=len(windows), host_pause_s=paused)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    opt = parser.add_mutually_exclusive_group()
    opt.add_argument("--settings", type=Path)
    opt.add_argument("--warm", type=int)
    args = parser.parse_args()
    warm = settings(args.settings) if args.settings else args.warm
    with args.trace.open() as stream:
        data = [list(map(float, row)) for row in csv.reader(stream) if row]
    print(json.dumps(summarize(data, warm), indent=2))
