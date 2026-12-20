"""Compare two teacher-forced traces and/or the resulting logits."""

import argparse
import json
from pathlib import Path

import numpy as np


def load(path):
    if path.name.endswith("Bf16"):
        return (np.fromfile(path, "<u2").astype("<u4") << 16).view("<f4")
    if path.name.endswith("I32"):
        return np.fromfile(path, "<i4")
    return np.fromfile(path, "<f4")


def compare(a, b):
    if a.shape != b.shape:
        raise ValueError(f"shape mismatch {a.shape}, {b.shape}")
    if not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("nonfinite result")
    diff = a.astype(np.float64) - b
    return dict(
        n=a.size,
        equal=float(np.mean(a == b)),
        maxabs=float(abs(diff).max()),
        rel=float(np.linalg.norm(diff) / max(np.linalg.norm(a.astype(float)), 1e-24)),
    )


def logprob(x):
    x = x.astype(np.float64).reshape(-1, 200058)
    x -= x.max(1, keepdims=True)
    return x - np.log(np.exp(x).sum(1, keepdims=True))


def distribution(a, b):
    if a.shape != b.shape or a.size == 0 or a.size % 200058:
        raise ValueError("invalid distribution shape")
    if not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("nonfinite logits")
    p, q = map(logprob, (a, b))
    kl = (np.exp(p) * (p - q)).sum(1)
    tv = np.abs(np.exp(p) - np.exp(q)).sum(1) * 0.5
    return dict(
        rows=len(p),
        top1=float((p.argmax(1) == q.argmax(1)).mean()),
        kl=float(kl.mean()),
        max_kl=float(kl.max()),
        tv=float(tv.mean()),
    )


def run(a, b):
    if a.is_dir():
        # The control can expose extra intermediates. Every captured
        # candidate tensor must have a corresponding reference tensor.
        expected = {p.name for p in b.iterdir() if p.is_file()}
        if not expected or any(not (a / name).is_file() for name in expected):
            raise ValueError("empty capture or missing reference tensor")
        for path in sorted(a.iterdir()):
            other = b / path.name
            if other.is_file():
                print(json.dumps(dict(name=path.name, **compare(load(path), load(other)))))
        a, b = Path(str(a) + ".f32"), Path(str(b) + ".f32")
    p, q = map(load, (a, b))
    print(json.dumps(dict(name="logits", **compare(p, q), **distribution(p, q))))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("candidate", type=Path)
    a = parser.parse_args()
    run(a.reference, a.candidate)
