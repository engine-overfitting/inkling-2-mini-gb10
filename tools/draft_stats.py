"""Compare proposals at *identical* anchors. Estimates only.

Read the plan from draft_input.py and results from draft_probe. This
does not run a verifier. Width only changes where the replay resumes
in the recorded transcript. A live run may generate a different reply.
"""

import argparse
import json
import statistics as st
from itertools import accumulate
from operator import mul
from pathlib import Path


def plan(path):
    with path.open() as f:
        prefix = list(map(int, next(f).split()))
        cases = {}
        for line in f:
            key, n, *rest = line.split()
            if key in cases:
                raise ValueError("duplicate branch")
            ids = list(map(int, rest))
            cases[key] = (ids, int(n))
    return prefix, cases


def load(path, cases):
    result = {k: [] for k in cases}
    for line in path.read_text().splitlines():
        key, anchor, t, rest = line.split(" ", 3)
        proposed, probs = json.loads("[" + rest.replace("] [", "], [") + "]")
        if int(anchor) != len(result[key]) or len(proposed) != 7 or len(probs) != 7:
            raise ValueError("out of order or incomplete prediction")
        result[key].append((int(t) / 1000, proposed, probs))
    if any(len(result[key]) != len(tokens) - q - 1 for key, (tokens, q) in cases.items()):
        raise ValueError("incomplete trajectory")
    return result


def matches(ids, proposal):
    n = 0
    for a, b in zip(ids, proposal, strict=False):
        if a != b:
            break
        n += 1
    return n


def describe(results, cases, keys, cutoffs):
    times = []
    first = []
    all_matches = []
    confidence = []
    for k in keys:
        tokens, q = cases[k]
        for i, (t, proposal, probs) in enumerate(results[k]):
            if i:
                times.append(t)
            right = matches(tokens[q + i + 1 :], proposal)
            first.append(right > 0)
            if q + i + 7 < len(tokens):
                all_matches.append(right)
                confidence.append(sum(accumulate(probs, mul)))
    statistics = dict(
        anchors=len(first),
        median_ms=st.median(times),
        first=st.mean(first),
        full_match=st.mean(all_matches),
        mean_predicted=st.mean(confidence),
    )
    for cutoff in cutoffs:
        lengths = []
        commits = []
        for k in keys:
            data = results[k]
            idx = 0
            tokens, q = cases[k]
            while idx < len(data):
                _, proposal, probs = data[idx]
                n = min(len(data) - idx - 1, sum(p >= cutoff for p in accumulate(probs, mul)))
                committed = 1 + matches(tokens[q + idx + 1 :], proposal[:n])
                lengths.append(1 + n)
                commits.append(committed)
                idx += committed
        statistics[str(cutoff)] = dict(groups=len(lengths), width=st.mean(lengths), commit=st.mean(commits))
    return statistics


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("plan", type=Path)
    p.add_argument("predictors", type=Path, nargs="+")
    p.add_argument("--cutoff", nargs="+", type=float, default=[0, 0.30, 0.40, 0.47, 0.60])
    p.add_argument("--per-task", action="store_true")
    args = p.parse_args()
    _, cases = plan(args.plan)
    for path in args.predictors:
        data = load(path, cases)
        groups = {"all": list(cases)}
        if args.per_task:
            for name in cases:
                groups.setdefault(name.split("-", 2)[-1], []).append(name)
        for group, keys in groups.items():
            print(
                json.dumps(dict(draft=path.stem, suite=group, **describe(data, cases, keys, args.cutoff)))
            )
