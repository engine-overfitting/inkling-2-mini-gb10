"""Summarize a CUDA-only Nsight Systems sqlite export by proposal or prompt chunk."""

import argparse
import collections
import csv
import sqlite3
from pathlib import Path

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("database", type=Path)
p.add_argument("--prefill", action="store_true", help="group by 4096-row prompt chunks")
p.add_argument("--shapes", action="store_true", help="split by x and y grid and block dimensions")
p.add_argument("--csv", type=Path, help="also write a table of kernel durations")
args = p.parse_args()
conn = sqlite3.connect(args.database.resolve().as_uri() + "?mode=ro", uri=True)
query = """SELECT k.start, k.end, s.value, k.gridX,k.gridY,k.blockX,k.blockY
FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds s ON s.id=k.shortName ORDER BY k.start"""
fill = args.prefill
rounds = 0
active = False
total = collections.defaultdict(list)
timeline = []
for start, end, name, n, m, tx, ty in conn.execute(query):
    if fill:
        if name == "embedding":
            active = n == 4096
            rounds += int(active)
    elif name in ("start_block", "open_block"):
        rounds += 1
        active = True
    if active:
        tag = (name, n, m, tx, ty) if args.shapes else (name,)
        total[tag].append((end - start) * 1e-3)
        timeline.append((start, end))
conn.close()
if not rounds:
    raise SystemExit("No relevant kernels in trace")
print(
    "chunks" if fill else "rounds",
    rounds,
    "ms per group",
    round((timeline[-1][1] - timeline[0][0]) / 1e6 / rounds, 3),
    "kernel ms",
    round(sum(t for rows in total.values() for t in rows) * 1.0e-3 / rounds, 3),
)
label = "chunk" if fill else "round"
print(f"  ms/{label}   n/{label}    us/call  kernel")
ordered = sorted(total.items(), key=lambda x: -sum(x[1]))
if args.csv:
    with args.csv.open("x", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        shape = ["grid_x", "grid_y", "block_x", "block_y"] if args.shapes else []
        writer.writerow(["unit", "groups", "calls", "total_us", "kernel", *shape])
        for tag, times in ordered:
            writer.writerow([label, rounds, len(times), round(sum(times), 3), *tag])
for tag, times in ordered:
    print(
        f"{sum(times) * 1e-3 / rounds:10.3f} {len(times) / rounds:9.2f} {sum(times) / len(times):10.2f}",
        *tag,
    )
