"""Pool scripts/compare-layers captures by operation and input block."""

import argparse
import csv
import json
import math
import statistics as st
import struct
from pathlib import Path

# Pin the list to the 48 visits. An omitted buffer can otherwise make a
# comparison look better by removing an operation or an entire layer.
DENSE = "attn_conv_out attn_core attn_in attn_out conv_k conv_v k moe_in moe_out q rel_q v"
OPERATIONS = [*DENSE.split(), "expert_weights", "experts", "partial", "router_logits"]
SINGLE = ("embed", "final_hidden")


def visits(name):
    if name in SINGLE:
        return (99,)
    if name == "messages":
        return range(18, 42)
    return range(48)


def summarize(records):
    buffers = {op: {} for op in [*OPERATIONS, "messages", *SINGLE]}
    out = {}
    for r in records:
        n = int(r["n"])
        match = n * float(r["equal"])
        if (
            n <= 0
            or not 0 <= match <= n
            or not math.isclose(round(match), match, abs_tol=1e-6)
            or not all(0 <= r[k] < math.inf for k in ("maxabs", "rel"))
        ):
            raise ValueError("invalid element counts or distance")
        if r["name"] == "logits":
            if (
                out
                or n != 8 * 200058
                or r["rows"] != 8
                or not 0 <= r["top1"] <= 1
                or not (8 * float(r["top1"])).is_integer()
                or not 0 <= r["tv"] <= 1
                or not 0 <= r["kl"] <= r["max_kl"] < math.inf
            ):
                raise ValueError("invalid logit comparison")
            out = {k: r[k] for k in ("rows", "top1", "kl", "max_kl", "tv")}
            continue
        visit, op, dtype = r["name"].split("-")
        if op not in buffers or int(visit) in buffers[op]:
            raise ValueError("unrecognized or repeated buffer")
        buffers[op][int(visit)] = dict(
            dtype=dtype, n=n, matches=round(match), rel=r["rel"], maxabs=r["maxabs"]
        )
    if not out:
        raise ValueError("missing distribution comparison")
    for op, group in buffers.items():
        dtypes = {a["dtype"] for a in group.values()}
        if set(group) != set(visits(op)) or len(dtypes) != 1 or dtypes - {"Bf16", "F32", "I32"}:
            raise ValueError(f"incomplete {op} capture")
        rows = list(group.values())
        yield dict(
            operation=op,
            format=next(iter(dtypes)),
            tensors=len(rows),
            elements=sum(r["n"] for r in rows),
            equal=sum(r["matches"] for r in rows),
            largest_abs=max(r["maxabs"] for r in rows),
            largest_relative_l2=max(r["rel"] for r in rows),
        )
    yield dict(operation="logits", **out)


def routing(folder, mode, block):
    """Count per-token set intersection separately from equal ranks."""
    count = ordered = overlap = whole = winner = 0
    first = None
    for visit in range(48):

        def read(arm, visit=visit):
            raw = (folder / arm / block / f"{visit}-experts-I32").read_bytes()
            if len(raw) != (8 if block == "first" else 9) * 32:
                raise ValueError("unexpected expert shape")
            return struct.iter_unpack("<8i", raw)

        for a, b in zip(read("reference"), read(mode), strict=True):
            if any(len(set(ids)) != 8 or not 0 <= min(ids) <= max(ids) < 128 for ids in (a, b)):
                raise ValueError("invalid top-eight expert IDs")
            count += 8
            ordered += sum(x == y for x, y in zip(a, b, strict=True))
            winner += a[0] == b[0]
            whole += set(a) == set(b)
            overlap += len(set(a) & set(b))
            if first is None and set(a) != set(b):
                first = visit
    return dict(
        elements=count,
        equal=ordered,
        common_ids=overlap,
        same_set=whole,
        same_first=winner,
        first_changed_set=first,
    )


def reduce(folder):
    counts = {}
    for mode in ("local", "accumulated"):
        for block in ("first", "second"):
            with (folder / mode / (block + ".jsonl")).open() as f:
                for row in summarize(map(json.loads, f)):
                    op = row["operation"]
                    if op != "logits":
                        shape = row["format"], row["tensors"], row["elements"]
                        if counts.setdefault((block, op), shape) != shape:
                            raise ValueError("probe shapes changed across modes")
                    if op == "experts":
                        stats = routing(folder, mode, block)
                        if any(row[k] != stats[k] for k in ("equal", "elements")):
                            raise ValueError("inconsistent expert summary")
                        row.update(stats)
                    yield dict(mode=mode, block=block, **row)


# Each recorded row predicts the next ID. Include assistant message markers,
# including EOS, and omit row 16 which is already part of the greeting.
# tools/opening.py verifies these intervals against the rendered transcript.
ANSWER_ROWS = frozenset((*range(17, 29), *range(81, 151), *range(164, 248)))
# opening.csv calls the overfitting arm by its earlier name.
EARLIER = {"fast8": "overfitting8"}


def opening(rows):
    """Summarize all aligned rows, retaining the cold 16-position probe on its own."""
    pairs = [
        ("port1", "wide1"),
        ("wide1", "noise1"),
        ("port8", "wide8"),
        ("wide8", "noise8"),
        ("port1", "port8"),
        ("wide1", "wide8"),
        ("wide8", "overfitting8"),
    ]
    positions = set(range(273)) - {8}
    data = {pair: {} for pair in pairs}
    for r in rows:
        pair = tuple(EARLIER.get(r[k], r[k]) for k in ("reference", "candidate"))
        i = int(r["position"])
        if pair not in data or i not in positions or i in data[pair]:
            raise ValueError("invalid or repeated opening comparison")
        kl, tv, agree = float(r["kl"]), float(r["tv"]), int(r["top1"])
        if not 0 <= kl < math.inf or not 0 <= tv <= 1 or agree not in (0, 1):
            raise ValueError("invalid opening metrics")
        data[pair][i] = (kl, tv, agree)
    for pair in pairs:
        if set(data[pair]) != positions:
            raise ValueError("incomplete opening experiment")
        tail = set(range(17, 273))
        for region, selected in (
            ("opening", positions - tail),
            ("all", tail),
            ("assistant", ANSWER_ROWS),
            ("other", tail - ANSWER_ROWS),
        ):
            values = [data[pair][i] for i in sorted(selected)]
            kl, tv, agree = zip(*values, strict=True)
            yield dict(
                reference=pair[0],
                candidate=pair[1],
                region=region,
                positions=len(values),
                same_top1=sum(agree),
                kl=st.mean(kl),
                median_kl=st.median(kl),
                max_kl=max(kl),
                tv=st.mean(tv),
            )


def output(rows, stream):
    keys = list(dict.fromkeys(k for r in rows for k in r))
    w = csv.DictWriter(stream, fieldnames=keys, lineterminator="\n")
    w.writeheader()
    w.writerows(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--csv", type=Path)
    a = p.parse_args()
    rows = list(reduce(a.folder))
    if a.csv:
        with a.csv.open("x", newline="") as stream:
            output(rows, stream)
    for row in rows:
        if row["operation"] == "experts":
            print(
                f"{row['mode']:12} {row['block']:7} ordered {row['equal']}/{row['elements']}   common {row['common_ids']}",
                end="   ",
            )
        if row["operation"] == "logits":
            print(f"top1 {int(row['top1'] * 8)}/8   KL {row['kl']:.6g}   TV {row['tv']:.6g}")


if __name__ == "__main__":
    main()
