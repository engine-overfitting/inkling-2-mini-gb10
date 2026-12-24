"""Would a second candidate at one chain position (a small draft tree) pay?

Replays logs of fixed width-seven proposals (see tools/overlap.py for the settings
and the record format). Each chain is cut where the current policy would have
stopped it. A sibling at position k is a second atom drawn without replacement
from the same 16 proposals. It is tried when the chain's own atom at k is rejected,
against the residual target, as in multi-draft speculative sampling. An accepted
sibling adds one committed token, the bonus from its own row, and costs one row.

Values are conditional expectations given the logged masses, so they carry no
acceptance noise. Three selection rules are priced:
  known   the true expected gain, which only the finished verification reveals: a
          bound no real rule can pass
  path    a threshold on the sibling's estimated path probability, from the
          proposal alone, with the threshold chosen on this log; "survival only"
          leaves out the sibling's own share, "linear fit" is a cross-fitted
          regression of the gain on the proposal's statistics
  held    the same, with the threshold chosen on the other half of the log
Copied and extended rounds are not in such a log. They would dilute every gain.
"""

import argparse
import csv

import numpy as np
from overlap import blocks

DEEP = 4


def prices(path, length):
    """Mean verification ms by rows, interpolated where a width is missing."""
    known = {}
    with open(path) as f:
        for r in csv.DictReader(f):
            if "verify_ms_mean" in r and int(r["length"]) == length:
                known[int(r["rows"])] = float(r["verify_ms_mean"])
            elif "verify" in r and int(r["prefix"]) == length:
                known[int(r["width"])] = float(r["verify"])
    if len(known) < 2:
        raise ValueError(f"no row prices for {length} in {path}")
    rows = np.array(sorted(known))
    return np.interp(np.arange(17), rows, [known[r] for r in rows])


def chain(q, index, cutoff, deep):
    """Kept offers and the survival estimate before each position's test."""
    n = len(q)
    survival, alive, kept = np.ones(n), np.ones(n, bool), np.zeros(n, int)
    before = np.zeros((n, 7))
    for k in range(7):
        top = q[:, k].max(1)
        before[:, k] = survival
        survival = survival * (top + (1 - top) * 0.25)
        alive &= survival >= cutoff
        if k >= DEEP:
            alive &= survival >= deep
        kept += alive
        drawn = np.take_along_axis(q[:, k], index[:, k], 1)[:, 0]
        gap = np.log(top / np.maximum(drawn, 1e-30))
        survival = survival * np.exp(-0.25 * np.minimum(gap, 6))
    return kept, before


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("log", nargs="+")
    parser.add_argument(
        "--prices", required=True, help="measurements/rounds.csv or measurements/cutoff-rows.csv"
    )
    parser.add_argument("--length", type=int, required=True)
    parser.add_argument("--draft-ms", type=float, required=True)
    parser.add_argument("--cutoff", type=float, required=True)
    parser.add_argument("--row-ms", type=float, help="price every sibling row at this instead of the table")
    parser.add_argument("--deep", type=float, default=0, help="cutoff from the sixth row on")
    args = parser.parse_args()
    data = []
    for path in args.log:
        with open(path) as f:
            data += list(blocks(f))
    data = np.array(data)
    n = len(data)
    index = data[:, :, 1:2].astype(int)
    q, p = data[:, :, 2:18].astype(float), data[:, :, 18:].astype(float)
    cost = prices(args.prices, args.length)

    drawn_q = np.take_along_axis(q, index, 2)[..., 0]
    drawn_p = np.take_along_axis(p, index, 2)[..., 0]
    accept = np.minimum(1, drawn_p / np.maximum(drawn_q, 1e-30))
    reach = np.ones((n, 8))
    reach[:, 1:] = np.cumprod(accept, 1)
    # Residual target after the chain's atom failed, and the second draw.
    refused = 1 - np.minimum(p, q).sum(2, keepdims=True)
    residual = np.where(refused > 1e-6, np.maximum(p - q, 0) / np.maximum(refused, 1e-6), 0)
    second = np.where(np.arange(16) == index, 0, q)
    second /= np.maximum(second.sum(2, keepdims=True), 1e-30)
    taken = np.minimum(second, residual).sum(2)
    gain = reach[:, :7] * (1 - accept) * taken

    if args.row_ms is not None:
        print(f"sibling rows priced at {args.row_ms} ms each")

    def committed(kept):
        return 1 + (reach[:, 1:] * (np.arange(7) < kept[:, None])).sum(1)

    def spent(rows, extra):
        if args.row_ms is None:
            return args.draft_ms + cost[rows + extra]
        return args.draft_ms + cost[rows] + args.row_ms * extra

    def rate(tokens, rows, extra=0, pick=slice(None)):
        ms = np.broadcast_to(spent(rows, extra), tokens.shape)
        return tokens[pick].sum() / ms[pick].sum()

    kept, before = chain(q, index, args.cutoff, args.deep)
    base = committed(kept)
    now = rate(base, kept + 1)
    print(
        f"{n} rounds, {base.mean():.3f} committed, {kept.mean() + 1:.2f} rows, {1000 * now:.2f} tok/s modeled"
    )
    print("ms by rows: " + " ".join(f"{v:.1f}" for v in cost[1:12]))
    print("position          " + " ".join(f"{k + 1:6d}" for k in range(7)))
    inside = np.arange(7) < kept[:, None]
    for name, v in [
        ("rounds with it", inside),
        ("reached", reach[:, :7]),
        ("accepted", accept),
        ("sibling taken", taken),
    ]:
        shown = v.mean(0) if v is inside else (v * inside).sum(0) / np.maximum(inside.sum(0), 1)
        print(f"{name:17s} " + " ".join(f"{x:6.3f}" for x in shown))
    shown = (gain * inside).sum(0) / np.maximum(inside.sum(0), 1)
    print("sibling gain      " + " ".join(f"{x:6.3f}" for x in shown))

    def grow(kept, value, limit, most):
        """Add up to `most` siblings to chains of `kept` offers by falling value, while the
        value exceeds the limit or, without one, while it pays at the current rate."""
        value = np.where(np.arange(7) < kept[:, None], value, 0)
        order = np.argsort(-value, 1)
        tokens, rows, count = committed(kept), kept + 1, np.zeros(n, int)
        for j in range(most):
            k = order[:, j]
            v, g = value[np.arange(n), k], gain[np.arange(n), k]
            room = rows + count < 16
            more = np.minimum(count + 1, 16 - rows)
            add = room & (v > (now * (spent(rows, more) - spent(rows, count)) if limit is None else limit))
            tokens, count = tokens + g * add, count + add
        return tokens, rows, count

    # Path probability of the second draw: the chain's survival estimate up to
    # k, times the chance that the chain's atom fails, times the best atom left.
    top = q.max(2)
    chance = (top + (1 - top) * 0.25) * np.exp(
        -0.25 * np.minimum(np.log(top / np.maximum(drawn_q, 1e-30)), 6)
    )
    path = before * (1 - chance) * second.max(2)
    other = before * (1 - chance)

    # A linear fit of the gain to the proposal's own statistics, each half of
    # the log predicted from the other.
    half = np.arange(n) * 8 // n % 2
    order = np.sort(q, 2)[..., ::-1]
    basis = [
        before,
        chance,
        second.max(2),
        drawn_q,
        order[..., 0],
        order[..., 1],
        (q * np.log(q + 1e-30)).sum(2),
    ]
    wide = [np.ones_like(before), *basis]
    wide += [basis[i] * basis[j] for i in range(len(basis)) for j in range(i + 1)]
    wide += [a * path for a in basis] + [
        np.broadcast_to(np.arange(7) == k, before.shape) * path for k in range(7)
    ]
    wide = np.stack(wide, 2).astype(float)
    fitted = np.zeros((n, 7))
    for side in [0, 1]:
        use = (half != side)[:, None] & inside
        a = wide[use]
        ridge = a.T @ a + 1e-3 * len(a) * np.diag((a * a).mean(0))
        fitted[half == side] = wide[half == side] @ np.linalg.solve(ridge, a.T @ gain[use])
    grid = np.concatenate([np.linspace(0.01, 0.6, 60), [2.0]])
    for most in [1, 2, 4]:
        run = grow(kept, gain, None, most)
        share = 100 * (run[2] > 0).mean()
        print(
            f"up to {most}: known {100 * (rate(*run) / now - 1):+.2f}%, sibling in {share:.1f}% of rounds"
        )
        for name, value in [("path", path), ("survival only", other), ("linear fit", fitted)]:
            runs = [grow(kept, value, x, most) for x in grid]
            best = max(range(len(grid)), key=lambda i: rate(*runs[i]))
            tokens, ms = 0, 0
            for side in [0, 1]:
                fit = max(range(len(grid)), key=lambda i: rate(*runs[i], half != side))
                pick = half == side
                tokens += runs[fit][0][pick].sum()
                ms += spent(*runs[fit][1:])[pick].sum()
            print(
                f"         {name:13s} {100 * (rate(*runs[best]) / now - 1):+.2f}% at {grid[best]:.2f}, sibling in "
                f"{100 * (runs[best][2] > 0).mean():.1f}% of rounds, held {100 * (tokens / ms / now - 1):+.2f}%"
            )
    # For scale: what the same rows buy by moving the chain's own cutoff.
    trials, joint = [], []
    for cut in np.arange(0.1, 0.81, 0.02):
        for deep in [0, args.deep, 0.5, 0.6]:
            other_kept, _ = chain(q, index, cut, deep)
            trials.append((rate(committed(other_kept), other_kept + 1), cut, deep))
            joint.append((rate(*grow(other_kept, gain, None, 1)), cut, deep))
    for name, runs in [("best chain cutoff on this log", trials), ("same with one known sibling", joint)]:
        best = max(runs)
        print(f"{name} {best[1]:.2f}, sixth row {best[2]:.2f}: {100 * (best[0] / now - 1):+.2f}%")


if __name__ == "__main__":
    main()
