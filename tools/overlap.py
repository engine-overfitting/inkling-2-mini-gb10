"""Estimate draft temperature effects from fixed, width-seven proposals.

Run with GB10_OVERLAP=1, GB10_WIDTH=7, GB10_COPY=0 and GB10_AUTO=0 at
temperature 1. Each line contains a step, the selected atom's index,
the 16 conditional proposal masses and the corresponding target masses.
All target masses include the full-vocabulary normalizer.

This reports a conditional expectation at the recorded round starts.
Timings and effects on future histories still require a live run.
"""

import argparse

import numpy as np


def blocks(lines):
    pending = []
    for line in lines:
        if not line.startswith("OVERLAP "):
            continue
        row = np.fromstring(line[8:], sep=" ")
        if row.shape != (34,):
            raise ValueError("bad overlap record")
        if row[0] == 0:
            pending = []
        if row[0] != len(pending):
            raise ValueError("missing proposal row")
        pending.append(row)
        if len(pending) == 7:
            yield pending
            pending = []


def estimate(q, p, index, temp):
    trial = q ** (1.0 / temp)
    trial /= trial.sum(2, keepdims=True)
    common = np.minimum(p, trial)
    local = common.sum(2)

    def sampled(v):
        return np.take_along_axis(v, index, axis=2)[..., 0]

    ratio = sampled(common) / sampled(q)
    # Each previous sampled path must reach this step under q'. For
    # this step integrate over all 16 atoms, not just the one drawn.
    previous = np.ones_like(local)
    previous[:, 1:] = np.cumprod(ratio[:, :-1], axis=1)
    expected = (local * previous).mean(axis=0)
    eligible = (local * previous).sum(0) / previous.sum(0)
    return 1.0 + expected.sum(), eligible


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log")
    args = parser.parse_args()
    with open(args.log) as f:
        data = np.array(list(blocks(f)))
    if not len(data):
        raise ValueError("no complete rounds")
    q, p = data[:, :, 2:18], data[:, :, 18:]
    index = data[:, :, 1:2].astype(int)
    if not np.allclose(q.sum(2), 1, atol=1.0e-5) or p.sum(2).max() > 1.0001:
        raise ValueError("invalid probabilities")
    print(f"recorded {len(data)} complete sampled rounds")
    print("temp  expected commits   conditional acceptance by position")
    for temp in [0.55, 0.70, 0.8, 0.85, 0.9, 0.95, 1.0, 1.05, 1.10, 1.20, 1.35, 1.5, 1.8]:
        total, parts = estimate(q, p, index, temp)
        print(f"{temp:4.2f}  {total:8.4f}          " + " ".join(f"{v:.4f}" for v in parts))
