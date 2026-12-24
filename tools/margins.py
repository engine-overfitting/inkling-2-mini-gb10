"""Can per-visit tier margins read fewer far-view bytes at no worse error?

Input: GB10_SCREEN_CENSUS files, one per context length, taken with the same arm
list (GB10_CENSUS_ARMS). Every arm is evaluated on the same query rows and errors
add over visits, so any table that gives each visit its own arm can be scored from
one census. The search keeps tables whose pooled error and whose worst visit (as a
ratio to the screened packed path) are no worse than the default arm at every
length, and reports the one that saves most bytes at the length that saves least.
"""

import argparse
import itertools
import math

import numpy as np

DEFAULT = (9.5, 5.0, 3, 2, 0)
FULL, SCREEN = 2624, {2: 544, 3: 800}


def tier1(flags):
    """Extra bytes of a tier-1 tile: third key plane, then the planes the flags select."""
    return 256 + 256 * (flags & 1) + 512 + 32 + (0 if flags & 2 else 256)


def load(path):
    error, tiles, arms, reference = {}, {}, [], None
    with open(path) as f:
        for line in f:
            part = line.split()
            if line.startswith("# error"):
                packed, far = line.split(", then far (t1,t2,k1,screen)")
                names = packed.split("(refine,skip)")[1].split()
                reference = 2 + names.index("0,12")
                skip = 2 + len(names)
                for name in far.split("(sums")[0].split():
                    v = [float(x) for x in name.split(",")]
                    arms.append((v[0], v[1], int(v[2]), int(v[3]), int(v[4]) if len(v) > 4 else 0))
            elif part[0] == "error":
                error[int(part[1])] = [float(x) for x in part[2:]]
            elif part[0] == "far":
                tiles[int(part[1]), int(part[2])] = [int(x) for x in part[3:]]
    raw = np.array([error[v] for v in range(8)])
    size = np.zeros((8, len(arms)))
    for (v, a), (n, one, two) in tiles.items():
        first = SCREEN[arms[a][3]]
        size[v, a] = first + (one * tier1(arms[a][2]) + two * (FULL - first - tier1(arms[a][2]))) / n
    count = np.array([tiles[v, 0][0] for v in range(8)], float)
    return arms, raw[:, 0], raw[:, reference], raw[:, skip:], size, count / count.sum()


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("census", nargs="+")
    parser.add_argument("--flags", type=int, nargs="+", default=[1, 2, 3], help="arms the search may use")
    parser.add_argument("--quiet", action="store_true", help="do not list the global arms")
    args = parser.parse_args()
    runs = [load(p) for p in args.census]
    arms = runs[0][0]
    if any(r[0] != arms for r in runs):
        raise ValueError("the census files hold different arms")
    base = arms.index(DEFAULT)
    use = [i for i, a in enumerate(arms) if a[2] in args.flags and a[4] == 0 and arms.index(a) == i]
    pooled = [lambda pick, r=r: math.sqrt(r[3][range(8), pick].sum() / r[1].sum()) for r in runs]
    worst = [lambda pick, r=r: math.sqrt((r[3][range(8), pick] / r[2]).max()) for r in runs]
    mean = [lambda pick, r=r: float((r[4][range(8), pick] * r[5]).sum()) for r in runs]
    same = [base] * 8
    if not args.quiet:
        print("arm (t1,t2,flags,bits,hot): pooled error, worst visit, bytes per tile, at each length")
        for i, a in enumerate(arms):
            one = [i] * 8
            text = "  ".join(
                f"{100 * e(one):.3f}% {w(one):.3f} {b(one):6.0f}"
                for e, w, b in zip(pooled, worst, mean, strict=True)
            )
            print(f"{','.join(f'{x:g}' for x in a):16s} {text}")
    limits = [
        (e(same) * (1 + 1e-9), w(same) * (1 + 1e-9), b(same))
        for e, w, b in zip(pooled, worst, mean, strict=True)
    ]

    def allowed(pick):
        return all(
            e(pick) <= m[0] and w(pick) <= m[1] for e, w, m in zip(pooled, worst, limits, strict=True)
        )

    def saved(pick):
        return min(1 - b(pick) / m[2] for b, m in zip(mean, limits, strict=True))

    fits = np.array([[all(math.sqrt(r[3][v, a] / r[2][v]) <= m[1] for r, m in zip(runs, limits, strict=True)) for a in use]
                     for v in range(8)])  # fmt: skip
    best = (0.0, same)
    # Lagrangian sweep over the error prices and byte weights of the lengths,
    # then single-visit changes until none helps.
    grid = [0, *np.geomspace(1e-2, 1e4, 49)]
    share = [(1.0,)] if len(runs) == 1 else [(w, 1 - w) for w in np.linspace(0, 1, 11)]
    for price in itertools.product(grid, repeat=len(runs)):
        lift = sum(x * r[3][:, use] / r[1].sum() * 1e3 for x, r in zip(price, runs, strict=True))
        for weight in share:
            value = lift + sum(w * r[4][:, use] * r[5][:, None] for w, r in zip(weight, runs, strict=True))
            pick = [use[i] for i in np.where(fits, value, np.inf).argmin(1)]
            if allowed(pick) and saved(pick) > best[0]:
                best = (saved(pick), pick)
    improved = True
    while improved:
        improved = False
        for v, w in itertools.combinations(range(8), 2):
            for a, b in itertools.product(use, use):
                pick = list(best[1])
                pick[v], pick[w] = a, b
                if saved(pick) > best[0] + 1e-9 and allowed(pick):
                    best, improved = (saved(pick), pick), True
    print("best table: " + "; ".join(",".join(f"{x:g}" for x in arms[i][:3]) for i in best[1]))
    for path, e, w, b, m in zip(args.census, pooled, worst, mean, limits, strict=True):
        print(
            f"{path}: error {100 * m[0]:.3f} -> {100 * e(best[1]):.3f}%, worst visit {m[1]:.3f} -> {w(best[1]):.3f}, "
            f"bytes {m[2]:.0f} -> {b(best[1]):.0f} ({100 * (b(best[1]) / m[2] - 1):+.2f}%)"
        )


if __name__ == "__main__":
    main()
