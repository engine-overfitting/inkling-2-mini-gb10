"""Estimate the effect of a greedy draft policy on fixed transcripts.

Use draft_input.py, the draft_probe example and the tabular output of
tools/ledger.py. The readout is estimated ms per committed token. Replay
assumes the verifier always agrees with the recorded target transcript.
It does not reproduce width-dependent changes in the model's arithmetic.
"""

import argparse
import json
import math
import statistics as st
from collections import Counter
from itertools import pairwise
from pathlib import Path

from draft_stats import load, matches, plan


def price(path, add_ms):
    with path.open() as f:
        header = next(f).split()
        column = header.index("verify")
        times = {int(r[0]): float(r[column]) + add_ms for r in map(str.split, f) if r}
    if not {1, 16} <= set(times) or not all(0 < t < math.inf for t in times.values()):
        raise ValueError("costs should include width one and sixteen")
    measured = sorted(times)
    for low, high in pairwise(measured):
        for i in range(low + 1, high):
            fraction = (i - low) / (high - low)
            times[i] = times[low] + (times[high] - times[low]) * fraction
    return times


def replay(prefix, bank, case, data, cost, draft, match, threshold, extend):
    ids, q = case
    tokens = prefix + ids
    if q < 0 or q + 1 >= len(ids):
        raise ValueError("expected an anchor and continuation")
    start = len(prefix) + q + 1
    # MatchIndex indexes windows that already have a continuation.
    prev = max(8, len(prefix))
    recent = {}
    carry = None
    elapsed = 0
    pos = start
    while pos < len(tokens):
        while prev < pos:
            recent[tuple(tokens[prev - match : prev])] = prev
            prev += 1

        def source(suffix, pos=pos):
            if pos < 8:
                return None
            key = tuple((tokens[pos - match : pos] + suffix)[-match:])
            return recent.get(key, bank.get(key))

        limit = len(tokens) - pos - 1
        old = source([])
        n = 0 if old is None else min(pos - old, limit, 15 if carry == old else 7)
        if n >= 4:
            offers = tokens[old : old + n]
        else:
            old = None
            offers = []
            if limit:
                elapsed += draft
                _, proposed, probs = data[pos - start]
                chance = 1
                for token, p in zip(proposed[:limit], probs[:limit], strict=True):
                    chance *= p
                    if chance < threshold / (1 + (pos - 1) / 520000):
                        break
                    offers.append(token)
                if extend and offers:
                    where = source(offers)
                    if where is not None:
                        n = min(15 - len(offers), limit - len(offers), pos - where)
                        if n >= 3:
                            old = where - len(offers)
                            offers += tokens[where : where + n]
        elapsed += cost[len(offers) + 1]
        commit = 1 + matches(tokens[pos : pos + len(offers)], offers)
        carry = old + commit if old is not None and commit == len(offers) + 1 else None
        pos += commit
    return elapsed / (pos - start)


def run(args):
    prefix, cases = plan(args.plan)
    data = load(args.proposals, cases)
    if any(not 0 <= p <= 1 for rows in data.values() for _, _, values in rows for p in values):
        raise ValueError("invalid probability in draft trace")
    cost = price(args.ledger, args.history_ms)
    draft = st.median(t for branch in data.values() for t, *_ in branch)
    if not 0 < draft < math.inf:
        raise ValueError("invalid draft timing")
    scores = {}
    # Each arm is (matched suffix length, threshold in percent, extend).
    default = (8, 40, True)
    for match in range(4, 9):
        bank = {tuple(prefix[i - match : i]): i for i in range(8, len(prefix))}
        for threshold in range(24, 61, 2):
            for extend in (False, True):
                arm = (match, threshold, extend)
                scores[arm] = {
                    k: replay(prefix, bank, c, data[k], cost, draft, match, threshold / 100, extend)
                    for k, c in cases.items()
                }
    # draft_input uses report-seed-task keys. Exclude the task across
    # reports and seeds when picking a policy for its held-out traces.
    groups = {k: k.split("-", 2)[-1] for k in cases}
    if len(set(groups.values())) < 2:
        raise ValueError("need at least two task groups")

    def best(exclude=None):
        return min(scores, key=lambda arm: sum(v for k, v in scores[arm].items() if groups[k] != exclude))

    leaders = {g: best(g) for g in sorted(set(groups.values()))}
    held = {k: scores[leaders[g]][k] for k, g in groups.items()}
    reference = st.mean(scores[default].values())
    leader = best()
    report = dict(
        anchors=sum(map(len, data.values())),
        branches=len(data),
        groups=len(leaders),
        draft_ms=draft,
        history_ms=args.history_ms,
        grid=len(scores),
        default_ms=reference,
        selected=leader,
        selected_ms=st.mean(scores[leader].values()),
        heldout_ms=st.mean(held.values()),
        heldout_cost_ratio=st.mean(held.values()) / reference,
        selection_counts=Counter(str(a) for a in leaders.values()),
        same_threshold={str(i): st.mean(scores[(i, 40, True)].values()) for i in range(4, 9)},
        same_suffix={str(i): st.mean(scores[(8, i, True)].values()) for i in range(24, 61, 2)},
    )
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("plan", "proposals", "ledger"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--history-ms", type=float, default=0, help="extra verifier cost, per round")
    run(parser.parse_args())
