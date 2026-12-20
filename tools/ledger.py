"""Logical byte floors for the single-session verifier.

Read stderr from GB10_TRAFFIC=1 GB10_TRACE=1. The per-expert batch counts
come from the router. These are demanded bytes and a DRAM lower-bound
model. Dense reads use one weight copy even over eight rows. A copy
proposal can reread weights. This ignores stores and temporaries. The
calculation counts distinct active expert batches, not traffic measured
by a memory controller.

With --far the distant rows behind the recent window use the far view
(GB10_FAR, the overfitting default): per 16-position tile and KV head a
warp reads 544 bytes always, 1,056 more when the tile reaches tier 1 and
1,024 more for tier 2, plus 768 bytes of block means per 1,024 positions.
The tier shares are fractions of warp-tile visits. Give them with
--far-tiers, read them from a census file (GB10_SCREEN_CENSUS with
GB10_FAR=1) with --far-census, or use the measured defaults: tier 1 on
46.6% and tier 2 on 8.0% at 245,760 positions, 26.6% and 3.5% at
1,046,000, interpolated in log position and held constant outside.
Shares are averages over warps. With more than 16 rows a tier is fetched
once for both stripe warps when either needs it, so the model can
undercount those rounds slightly.
"""

import argparse
import csv
import math
import statistics
from collections import defaultdict

D = 2304
V = 201024
FFN = 1152
H = 3072
K = 1024
S = 48

# Far view bytes per tile and KV head: screen, tier 1, tier 2; block means.
FAR_SCREEN, FAR_TIER1, FAR_TIER2, FAR_MEANS = 544, 1056, 1024, 768
# Measured (prefix length, tier-1 share, tier-2 share), default arm.
FAR_SHARES = [(245760, 0.466, 0.080), (1046000, 0.266, 0.035)]


def far_shares(pos, table=FAR_SHARES):
    """Tier shares at a prefix length from the measured table."""
    if pos <= table[0][0]:
        return table[0][1:]
    if pos >= table[-1][0]:
        return table[-1][1:]
    for (a, *u), (b, *v) in zip(table, table[1:]):
        if a <= pos <= b:
            t = math.log(pos / a) / math.log(b / a)
            return tuple(x + t * (y - x) for x, y in zip(u, v))
    raise AssertionError("unsorted far share table")


def census_shares(path, arm=2):
    """Pooled tier shares of one far arm from a census file."""
    tiles = first = second = 0
    with open(path) as f:
        for line in f:
            if line.startswith("far "):
                _, _, a, t, t1, t2 = line.split()
                if int(a) == arm:
                    tiles, first, second = tiles + int(t), first + int(t1), second + int(t2)
    if not tiles:
        raise ValueError(f"no far arm {arm} in {path}")
    return first / tiles, second / tiles


def demanded(
    pos,
    n,
    four,
    eight,
    dense=8,
    head=8,
    kv=8,
    keep=0,
    mx=8,
    hot=None,
    scale6=False,
    cold_bits=4,
    refine=0,
    far=None,
):
    expert = D * (D + FFN)
    front = (2 * H + 2 * K + 384 + 24) * D
    output = D * H
    linear = (front + output) * S + 64 * D * 8
    ctrl = 24 * 4 * (2 * D * 64 + 2 * 64 * D)
    router = S * 128 * D

    # Grouped projections carry a BF16 scale per 64 columns.
    def weights(elements, bits):
        if bits == 12:
            # 96 words per 16x16 BF16 tile plus one origin. Escapes can
            # incur additional reads from the canonical tensor.
            return elements // 256 * 97 * 4
        return elements * bits // 8 + (elements // 32 if 4 <= bits <= 6 else 0)

    global_rows = pos + n
    local_rows = min(n + 1023, global_rows)
    cold_rows = 0
    if hot is not None:
        if kv != 8:
            raise ValueError("KV4 requires an FP8 master cache")
        cold_rows = max(0, ((pos - hot) // 1024) * 1024 - 1024)
    # Each of eight global visits stores two FP16 scales per group
    # of 32 channels (one for K, one for V). One pair costs one bit
    # in scales per channel in addition to the two signed codes.
    key = cold_bits if cold_bits < 10 else cold_bits // 10
    value = cold_bits % 10
    full = 8 * (global_rows - cold_rows) + 40 * local_rows
    cache = K * 2 * full * kv // 8 + K * cold_rows * (key + value + 1)
    if far is not None:
        # Far view: (tier-1 share, tier-2 share) per warp-tile visit,
        # 8 visits x 8 KV heads per 16-position tile.
        first, second = far
        tile = FAR_SCREEN + first * FAR_TIER1 + second * FAR_TIER2
        cache = K * 2 * full * kv // 8 + round(cold_rows * 4 * tile) + cold_rows // 1024 * 64 * FAR_MEANS
    # Greedy screens start with a two-bit proxy. Positive temperature
    # keeps the full score array. Both can reread a BF16 shortlist.
    initial = D * V // 4 + V * 4 if keep else weights(D * V, head)
    recheck = n * 256 * (keep or refine) * D * 2
    coeff = expert // 16
    if scale6:
        # A fourth word fits into three. The 18-step projection keeps
        # the last two words in full.
        coeff = (D * D // 16) * 3 // 4 + (FFN * D // 16) * 14 // 18
    return {
        "FP4": four * (expert // 2 + coeff),
        "MX": eight * expert * (mx * 4 + 1) // 32,
        "dense": weights(linear, dense),
        "controls": 2 * (ctrl + router),
        "head": initial + recheck,
        "KV": cache,
    }


def read(lines, opts):
    data = defaultdict(list)
    record = None
    far = getattr(opts, "far", False)
    fixed = None
    if far and getattr(opts, "far_census", None):
        fixed = census_shares(opts.far_census, getattr(opts, "far_arm", 2))
    elif far and getattr(opts, "far_tiers", None):
        fixed = tuple(float(x) for x in opts.far_tiers.split(","))
        if len(fixed) != 2 or not all(0 <= x <= 1 for x in fixed) or fixed[1] > fixed[0]:
            raise ValueError("expected --far-tiers T1,T2 with 0 <= T2 <= T1 <= 1")
    for line in lines:
        if line.startswith("TRAFFIC "):
            record = tuple(map(int, line.split()[1:]))
        if line.startswith("TRACE "):
            if record is None:
                raise ValueError("missing TRAFFIC record for verifier step")
            _, pos, n, comm, temp, draft, verify, _ = line.strip().split(" ", 7)
            if (int(pos), int(n)) != record[:2]:
                raise ValueError("unaligned diagnostic stream")
            loc = record[1]
            if (
                len(record) != 4
                or int(pos) < 0
                or not 1 <= int(comm) <= loc <= 16
                or any(not 0 <= float(v) < math.inf for v in (draft, verify, temp))
                or not 44 * 8 <= record[2] <= 44 * 8 * loc
                or not 4 * 8 <= record[3] <= 4 * 8 * loc
            ):
                raise ValueError("invalid verifier counters")
            row = demanded(
                *record,
                opts.dense,
                opts.head,
                opts.kv,
                opts.keep if float(temp) == 0 else 0,
                opts.mx,
                opts.hot,
                opts.scale6,
                opts.cold_bits,
                opts.refine,
                (fixed or far_shares(int(pos))) if far else None,
            )
            if opts.temp is not None and float(temp) != opts.temp:
                record = None
                continue
            data[loc].append(
                {
                    **{k: v / (opts.gb_s * 1e6) for k, v in row.items()},
                    "floor": sum(row.values()) / (opts.gb_s * 1e6),
                    "verify": float(verify),
                    "draft": float(draft),
                    "commit": int(comm),
                }
            )
            record = None
    return data


def summarize(data):
    """Means by verification width. Each group carries the weight for pooling."""
    for n, steps in sorted(data.items()):
        values = {k: statistics.mean(r[k] for r in steps) for k in steps[0]}
        yield dict(width=n, rounds=len(steps), **values, excess=values["verify"] - values["floor"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("path")
    p.add_argument("--dense", default=8, type=int)
    p.add_argument("--head", default=8, type=int)
    p.add_argument("--kv", default=8, type=int)
    p.add_argument("--keep", default=0, type=int, choices=[0, 2, 4, 8, 16])
    p.add_argument("--scale6", action="store_true")
    p.add_argument("--mx", default=8, type=int, choices=[5, 6, 8])
    p.add_argument("--hot", type=int, help="specify the recent FP8 span only when using KV4")
    p.add_argument("--cold-bits", default=4, type=int, choices=[3, 4, 43, 34])
    p.add_argument("--refine", default=0, type=int, choices=[0, 2, 4, 8, 16])
    p.add_argument("--far", action="store_true", help="distant rows through the far view (needs --hot)")
    p.add_argument("--far-tiers", help="tier-1 and tier-2 shares of warp-tile visits, e.g. 0.266,0.035")
    p.add_argument("--far-census", help="read the tier shares from a GB10_SCREEN_CENSUS file")
    p.add_argument("--far-arm", default=2, type=int, help="far census arm (2 is the default setting)")
    p.add_argument("--temp", type=float, help="filter by logged temperature")
    p.add_argument("--gb-s", default=231.0, type=float)
    p.add_argument("--csv", help="write a new file with means per width")
    opts = p.parse_args()
    if not 0 < opts.gb_s < math.inf:
        p.error("expected a positive finite read bandwidth")
    if opts.far and opts.hot is None:
        p.error("--far reads the distant rows behind --hot")
    with open(opts.path) as f:
        data = read(f, opts)
    if not data:
        p.error("no matched TRACE and TRAFFIC records")
    print("rows runs " + " ".join("%8s" % k for k in next(iter(data.values()))[0]) + "   excess")
    rows = list(summarize(data))
    if opts.csv:
        with open(opts.csv, "x", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=tuple(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    for row in rows:
        n, count, *values = row.values()
        print(f"{n:4d} {count:4d} " + " ".join(f"{v:8.3f}" for v in values))
