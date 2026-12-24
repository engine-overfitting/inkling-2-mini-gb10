"""Compare two DRAFT_DUMP files of the draft_probe example, anchor by anchor."""

import argparse
from pathlib import Path

import numpy as np

TABLE = np.dtype([("ids", "<i4", (7, 16)), ("scores", "<f4", (7, 16, 16))])


def chain(table):
    """Greedy chain of every table: IDs of the best candidate given its predecessor."""
    n = len(table)
    rows, prev, out = np.arange(n), np.zeros(n, int), []
    for i in range(7):
        prev = table["scores"][rows, i, prev].argmax(1)
        out.append(table["ids"][rows, i, prev])
    return np.stack(out, 1)


def main(args):
    a, b = (np.frombuffer(p.read_bytes(), TABLE) for p in (args.old, args.new))
    if len(a) != len(b) or not len(a):
        raise SystemExit("the dumps hold different anchors")
    # The first position has one predecessor, the anchor, in all sixteen rows.
    order = [np.argsort(t["ids"], axis=2) for t in (a, b)]
    ids = [np.take_along_axis(t["ids"], o, 2) for t, o in zip((a, b), order, strict=True)]
    same = (ids[0] == ids[1]).all(2)
    pairs = zip(a["ids"].reshape(-1, 16), b["ids"].reshape(-1, 16), strict=True)
    shared = np.mean([len(np.intersect1d(x, y)) for x, y in pairs])
    print(f"anchors {len(a)}, positions {same.size}, identical dumps {a.tobytes() == b.tobytes()}")
    print(f"identical top candidate {(a['ids'][:, :, 0] == b['ids'][:, :, 0]).mean():.5f}")
    print(f"identical set of 16     {same.mean():.5f}   mean shared of 16: {shared:.4f}")
    x, y = chain(a), chain(b)
    print(
        f"identical greedy token  {(x == y).mean():.5f}   identical 7-token chain: {(x == y).all(1).mean():.5f}"
    )
    # Scores of equal (predecessor, candidate) pairs, where both sets agree.
    diff = []
    for i in range(7):
        ok = same[:, i] & (same[:, i - 1] if i else True)
        tables = []
        for t, o in zip((a, b), order, strict=True):
            s = np.take_along_axis(t["scores"][:, i], o[:, i][:, None, :], 2)
            if i:
                s = np.take_along_axis(s, o[:, i - 1][:, :, None], 1)
            tables.append(s[ok])
        diff.append(np.abs(tables[0] - tables[1]).ravel())
    diff = np.concatenate(diff)
    print(
        f"score difference        median {np.median(diff):.4f}  p99 {np.quantile(diff, 0.99):.4f}  max {diff.max():.4f}"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("old", type=Path)
    p.add_argument("new", type=Path)
    main(p.parse_args())
