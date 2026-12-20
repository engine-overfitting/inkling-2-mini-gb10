"""Aggregate aligned, teacher-forced valid-vocabulary distributions."""

import json
import sys
from pathlib import Path

from compare import distribution, load


def folder(arm):
    # Runs recorded before the rename keep the overfitting arm in fast/.
    if arm == "overfitting" and not (root / arm).exists():
        return root / "fast"
    return root / arm


root = Path(sys.argv[1])
ref = sys.argv[2]
for arm in sys.argv[3:]:
    samples = []
    files = sorted(folder(ref).glob("@*.f32"))
    if {p.name for p in files} != {p.name for p in folder(arm).glob("@*.f32")}:
        raise ValueError("different teacher-forced rows")
    for p in files:
        scores = distribution(load(p), load(folder(arm) / p.name))
        samples.append({"file": p.name, **scores})
    n = sum(r["rows"] for r in samples)
    assert n > 0
    means = {k: sum(r[k] * r["rows"] for r in samples) / n for k in ["kl", "tv", "top1"]}
    print(json.dumps({"reference": ref, "candidate": arm, "rows": n, **means}, sort_keys=True))
    (root / f"{ref}-{arm}.json").write_text(json.dumps(samples, indent=2) + "\n")
