"""Fit and replay stopping rules for learned proposals on traced rounds.

A trace is a result directory of scripts/first-replies at temperature 1 with
GB10_TRACE=1 and GB10_OVERLAP=1. GB10_AUTO=0, GB10_WIDTH=7 and GB10_EXTEND=0
offer all seven positions in every learned round, so that every shorter chain
can be replayed. The target probability at each drawn atom replaces the
accept-or-reject coin: a chain cut after m proposals commits
1 + sum(k <= m) prod(i <= k) min(1, p_i / q_i) tokens on average.

--cost names traces taken with a stopping rule. Their mean verification time
by row count prices the replayed rounds. Copy rounds keep their rows and time.

The replay scores the recorded round starts. A shorter chain would move later
starts, which only a live run measures.
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

K = 7
DISTANT = 18432


def records(folder, overlap=True):
    """Rounds of one trace with their task and seed. Prices need no overlap records."""
    folder = Path(folder)
    rounds, atoms = [], []
    for line in (folder / "worker.log").read_text().splitlines():
        if line.startswith("OVERLAP "):
            row = np.array(line.split()[1:], float)
            if row.shape != (34,) or row[0] not in (0, len(atoms)):
                raise ValueError("bad overlap record")
            atoms = [] if row[0] == 0 else atoms
            atoms.append(row)
        elif line.startswith("TRACE "):
            head, stats = line[6:].split("[", 1)
            pos, rows, committed, temp, draft, verify = map(float, head.split())
            stats = np.array(json.loads("[" + stats) or np.zeros((0, 3)), float)
            r = dict(pos=int(pos), rows=int(rows), committed=int(committed), draft=draft, verify=verify)
            r["stats"] = stats
            n = len(stats)
            if n and overlap:
                if temp != 1 or len(atoms) != n:
                    raise ValueError("expected one overlap record per learned proposal at temperature 1")
                a = np.array(atoms)
                q, p = a[:, 2:18], a[:, 18:]
                i = a[:, 1].astype(int)
                each = np.arange(n)
                r["accept"] = np.minimum(1, p[each, i] / q[each, i])
                r["step"] = np.minimum(p, q).sum(1)
            rounds.append(r)
            atoms = []
    at = 0
    for line in (folder / "replies.jsonl").read_text().splitlines():
        reply = json.loads(line)
        if reply.get("event") != "reply":
            continue
        count = int(dict(kv.split("=") for kv in reply["info"].split()[1:])["rounds"])
        for r in rounds[at : at + count]:
            r["task"], r["seed"] = reply["task"], reply["seed"]
        at += count
    if at != len(rounds):
        raise ValueError(f"{folder}: {len(rounds)} rounds, {at} in the replies")
    return rounds


def costs(rounds):
    """Mean verification ms by rows, with a pooled slope where rounds are few."""
    by = defaultdict(list)
    for r in rounds:
        by[r["rows"]].append(r["verify"])
    price = {n: float(np.mean(v)) for n, v in by.items() if len(v) >= 12 and n <= 8}
    for n in range(1, 9):
        if n not in price:
            known = sorted(price, key=lambda k: abs(k - n))[:2]
            low, high = min(known), max(known)
            slope = (price[high] - price[low]) / (high - low)
            price[n] = price[low] + slope * (n - low)
    return np.array([price[n] for n in range(1, 9)]), {n: len(v) for n, v in by.items()}


class Trace:
    def __init__(self, folder, price):
        rounds = records(folder)
        self.price = price
        self.tasks = sorted({r["task"] for r in rounds})
        fixed = [r for r in rounds if not len(r["stats"])]
        chains = [r for r in rounds if len(r["stats"])]
        self.fixed = {t: np.zeros(2) for t in self.tasks}
        for r in fixed:
            self.fixed[r["task"]] += [r["committed"], r["draft"] + r["verify"]]
        n = len(chains)
        self.n = np.array([len(r["stats"]) for r in chains])
        self.task = np.array([r["task"] for r in chains])
        self.pos = np.array([r["pos"] for r in chains])
        # A slow first draft of a reply is not a property of the rule.
        self.draft = np.array([r["draft"] for r in chains])
        self.stats = np.zeros((n, K, 3))
        self.accept, self.step = np.zeros((n, K)), np.zeros((n, K))
        for i, r in enumerate(chains):
            m = self.n[i]
            self.stats[i, :m], self.accept[i, :m], self.step[i, :m] = r["stats"], r["accept"], r["step"]
        self.reach = np.cumprod(self.accept, 1)
        self.prior = np.concatenate([np.ones((n, 1)), self.reach[:, :-1]], 1)
        self.valid = np.arange(K) < self.n[:, None]

    def kept(self, survival, cutoff):
        """Chain lengths when a chain ends before the first survival below its cutoff."""
        return np.cumprod((survival >= cutoff) & self.valid, 1).sum(1)

    def score(self, kept, only=None):
        """Committed tokens, ms, rows and rounds, per task."""
        gain = np.concatenate([np.ones((len(kept), 1)), 1 + np.cumsum(self.reach, 1)], 1)
        tokens = gain[np.arange(len(kept)), kept]
        ms = self.draft + self.price[kept]
        out = {}
        for t in self.tasks if only is None else only:
            mask = self.task == t
            out[t] = np.array([tokens[mask].sum(), ms[mask].sum(), (kept[mask] + 1).sum(), mask.sum()])
            out[t][:2] += self.fixed[t]
        return out


def rate(score):
    total = sum(score.values())
    return total[0] / total[1]


def current(trace, threshold=0.40, floor=0.26, sixth=0.50):
    """Survival and cutoffs of the default rule (session.rs)."""
    c, drawn = trace.stats[..., 0], trace.stats[..., 2]
    chance = c + (1 - c) * 0.25
    penalty = np.exp(-0.25 * np.minimum(drawn, 6))
    before = np.cumprod(np.concatenate([np.ones((len(c), 1)), (chance * penalty)[:, :-1]], 1), 1)
    adaptive = threshold / (1 + trace.pos / 520000)
    cut = np.repeat(np.maximum(adaptive, floor)[:, None], K, 1)
    deep = (adaptive < floor) & (trace.pos >= DISTANT)
    cut[deep, 4:] = np.maximum(cut[deep, 4:], sixth)
    return before * chance, cut


def logit(p):
    return np.log(p) - np.log1p(-p)


def features(trace, drawn):
    """Per-step inputs, in the order of `calibrated` in session.rs.

    `drawn` adds the loss of the draw at the step itself, for later steps only.
    """
    odds = logit(np.clip(trace.stats[..., 0], 1e-3, 1 - 1e-3))
    loss = np.minimum(trace.stats[..., 2], 6)
    depth = np.broadcast_to(np.arange(K), odds.shape)

    def earlier(x):
        return np.concatenate([np.zeros((len(x), 1)), x[:, :-1]], 1)

    parts = [np.ones_like(odds), odds, (depth > 0) * 1.0, np.log1p(depth), earlier(odds), earlier(loss)]
    return np.stack(parts + [loss] * drawn, -1)


def logistic(x, y, w, ridge=0.01):
    """Weighted logistic fit to labels between 0 and 1 (Newton steps)."""
    b = np.zeros(x.shape[1])
    for _ in range(50):
        p = 1 / (1 + np.exp(-x @ b))
        g = x.T @ (w * (y - p)) - ridge * b
        h = (x * (w * p * (1 - p))[:, None]).T @ x + ridge * np.eye(len(b))
        d = np.linalg.solve(h, g)
        b += d
        if abs(d).max() < 1e-8:
            break
    return b


def fit(traces, leave=None):
    """(coefficients before the draw, coefficients after it)."""
    out = []
    for drawn in (False, True):
        xs, ys, ws = [], [], []
        for t in traces:
            keep = t.valid & (t.task != leave)[:, None]
            xs.append(features(t, drawn)[keep])
            ys.append((t.accept if drawn else t.step)[keep])
            ws.append(t.prior[keep])
        out.append(logistic(np.concatenate(xs), np.concatenate(ys), np.concatenate(ws)))
    return out


def calibrated(trace, model):
    before, after = (
        1 / (1 + np.exp(-features(trace, d) @ b)) for d, b in zip((False, True), model, strict=True)
    )
    prior = np.cumprod(np.concatenate([np.ones((len(before), 1)), after[:, :-1]], 1), 1)
    return prior * before


def marginal(price, token_ms):
    """Cutoff per proposal: the row's ms over the ms of a committed token."""
    return np.diff(price) / token_ms


def solve(trace, survival, leave=None):
    """Token cost at which the cost rule's own ms per token equals the cost it assumes."""
    tasks = [t for t in trace.tasks if t != leave]
    c = trace.price[3] / 3
    for _ in range(20):
        c = 1 / rate(trace.score(trace.kept(survival, marginal(trace.price, c)), tasks))
    return c


def shipped(trace, far=True):
    """Cutoffs of row_prices in session.rs at scale 1."""
    cut = np.repeat((0.28 - 0.05 * np.minimum(trace.pos / 1e6, 1))[:, None], K, 1)
    if far:
        cut[:, 4] += np.where(trace.pos >= DISTANT, 0.11 * np.minimum(trace.pos / 1e6, 1), 0)
    return cut


def report(name, score, reference):
    tokens, ms, rows, rounds = sum(score.values())
    change = 100 * (tokens / ms / reference - 1)
    print(f"  {name:34s} {change:+6.2f}%   rows {rows / rounds:.2f}   ms per token {ms / tokens:.3f}")


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("trace", nargs="+", help="fixed-width traces, one per session length")
    parser.add_argument("--cost", nargs="+", required=True, help="one trace with a stopping rule per trace")
    args = parser.parse_args()
    if len(args.cost) != len(args.trace):
        parser.error("give one --cost trace per trace")
    traces = []
    for folder, priced in zip(args.trace, args.cost, strict=True):
        price, counts = costs(records(priced, False))
        print(
            f"{Path(folder).name}: ms by rows 1-8 {price.round(2).tolist()}, rounds {dict(sorted(counts.items()))}"
        )
        traces.append(Trace(folder, price))
    model = fit(traces)
    for name, b in zip(("before the draw", "after the draw"), model, strict=True):
        print(f"{name}: {b.round(3).tolist()}")
    without = {task: fit(traces, task) for t in traces for task in t.tasks}
    for folder, t in zip(args.trace, traces, strict=True):
        old, cut = current(t)
        reference = rate(t.score(t.kept(old, cut)))
        new = calibrated(t, model)
        print(f"{Path(folder).name}: {len(t.n)} learned rounds")
        print("  proposal, accepted through it, default estimate, calibrated estimate")
        for k in range(K):
            v = t.valid[:, k]
            print(f"  {k + 1}  {t.reach[v, k].mean():.3f}  {old[v, k].mean():.3f}  {new[v, k].mean():.3f}")
        report("default rule", t.score(t.kept(old, cut)), reference)
        for c in np.arange(0.32, 0.561, 0.04):
            report(
                f"default estimate, cutoff {c:.2f}", t.score(t.kept(old, np.full_like(cut, c))), reference
            )
        token_ms = solve(t, new)
        own = marginal(t.price, token_ms)
        report("calibrated, cost cutoffs", t.score(t.kept(new, own)), reference)
        print(f"    cutoffs {own.round(3).tolist()}")
        held, fixed = {}, {}
        for task in t.tasks:
            s = calibrated(t, without[task])
            held |= t.score(t.kept(s, marginal(t.price, solve(t, s, task))), [task])
            fixed |= t.score(t.kept(s, shipped(t)), [task])
        report("the same, one task left out", held, reference)
        report("calibrated, shipped cutoffs", t.score(t.kept(new, shipped(t))), reference)
        report("the same, one task left out", fixed, reference)


if __name__ == "__main__":
    main()
