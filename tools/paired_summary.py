"""Audit and redact a speedbench single-stream interleaved comparison.

Use speedbench compare for its own confidence intervals and verdict.
This companion emits token counts and timings with no prompts, replies,
hostnames or hardware identifiers. Keep exclusions in the report.
"""

import argparse
import json
import math
import statistics as st
from pathlib import Path


def requests(doc):
    rows = {}
    for request in doc["requests"]:
        if request["kind"] != "measure":
            continue
        key = (request["key"], request["repeat"])
        if key in rows:
            raise ValueError(f"duplicate request {key}")
        rows[key] = request
    if len(rows) != doc["settings"]["expected_jobs"]:
        raise ValueError("missing requests")
    return rows


def cadence(request):
    """Use the recorded client events. Chunks can carry many tokens or only part of one."""
    chunks = request.get("chunks")
    if chunks is None:
        return {}
    if len(chunks) < 2 or request.get("n_chunks", len(chunks)) != len(chunks):
        raise ValueError("missing response events")
    times = [t for t, _, _, channel in chunks if channel and not set(channel) - set("crt")]
    if len(times) != len(chunks) or any(not math.isfinite(t) or t < 0 for t in times):
        raise ValueError("invalid event time or channel")
    gaps = [b - a for a, b in zip(times, times[1:], strict=False)]
    start = 1000 * request["ttft_s"]
    stop = start + 1000 * request["decode_s"]
    # speedbench writes milliseconds to 0.01 ms. Multiple chunks can tie.
    if min(gaps) < 0 or abs(start - times[0]) > 0.00501 or abs(stop - times[-1]) > 0.00501:
        raise ValueError("inconsistent event clocks")
    first = next(((t, k) for t, _, _, k in chunks if "c" in k or "t" in k), None)
    if bool(first) != has_output(request):
        raise ValueError("event channels disagree with response counters")
    # At a uniformly random moment between first and last events, a gap
    # of duration d is selected in proportion to d. Mean time left is d/2.
    span = times[-1] - times[0]
    return dict(
        first_output_ms=first[0] if first else None,
        output_channel=first[1] if first else None,
        max_gap_ms=round(max(gaps), 2),
        residual_ms=sum(d * d for d in gaps) / (2 * span) if span else 0,
    )


def timing(r):
    if not (r.get("ok") and r.get("valid_decode")):
        return dict(valid=False, reason="request" if not r.get("ok") else "decode")
    if r.get("prime") and not r["prime"].get("ok"):
        raise ValueError(f"failed prime for {r['key']}")
    if not math.isclose(r["tok_s"], r["decode_tokens"] / r["decode_s"], rel_tol=1e-6):
        raise ValueError(f"bad decode time for {r['key']}")
    return dict(
        valid=True,
        tps=r["tok_s"],
        decode_s=r["decode_s"],
        decode_tokens=r["decode_tokens"],
        ttft_ms=r["ttft_s"] * 1000,
        completion=r["completion_tokens"],
        finish=r["finish_reason"],
        cached=r["cached_tokens"],
        content_chars=r.get("content_chars"),
        reasoning_chars=r.get("reasoning_chars"),
        tool_calls=r.get("tool_calls"),
        first_chunk_tokens=r.get("first_chunk_tokens"),
        last_chunk_tokens=r.get("last_chunk_tokens"),
        **cadence(r),
    )


def has_output(record):
    """At least one content character or tool call. This does not establish quality."""
    return bool(record.get("content_chars") or record.get("tool_calls"))


def stats(rows):
    valid = [r for r in rows if r["a"]["valid"] and r["b"]["valid"]]
    if not valid:
        return dict(jobs=len(rows), paired=0)

    def arm(name):
        data = [r[name] for r in valid]
        values = dict(
            geomean=st.geometric_mean(r["tps"] for r in data),
            harmonic=st.harmonic_mean(r["tps"] for r in data),
            median=st.median(r["tps"] for r in data),
            median_ttft_ms=st.median(r["ttft_ms"] for r in data),
            tokens=sum(r["completion"] for r in data),
            with_output=sum(map(has_output, data)),
        )
        if all("first_output_ms" in r for r in data):
            latency = [r["first_output_ms"] for r in data if has_output(r)]
            values.update(
                median_first_output_ms=st.median(latency) if latency else None,
                within_second=sum(t <= 1000 for t in latency),
                median_max_gap_ms=st.median(r["max_gap_ms"] for r in data),
                median_residual_ms=st.median(r["residual_ms"] for r in data),
            )
        return values

    ratios = [r["b"]["tps"] / r["a"]["tps"] for r in valid]
    summary = dict(
        jobs=len(rows),
        paired=len(valid),
        a=arm("a"),
        b=arm("b"),
        ratio=st.geometric_mean(ratios),
        wins=sum(x > 1 for x in ratios),
    )
    if all(side.get("first_output_ms") is not None for row in valid for side in (row["a"], row["b"])):
        summary["earlier_output"] = sum(
            r["b"]["first_output_ms"] < r["a"]["first_output_ms"] for r in valid
        )
    return summary


def audit(a, b):
    for key in ("schema", "tool_version", "session_id", "settings", "prompt_set"):
        if a[key] != b[key]:
            raise ValueError(f"incompatible {key}")
    if not a["session_id"] or a["settings"]["conc"] != 1 or a["label"] == b["label"]:
        raise ValueError("expected different arms interleaved at concurrency 1")
    left, right = requests(a), requests(b)
    if not left or left.keys() != right.keys():
        raise ValueError("no matching jobs")
    pairs = []
    for key in sorted(left):
        x, y = left[key], right[key]
        for field in ("id", "category", "seed", "repeat", "variant"):
            if x[field] != y[field]:
                raise ValueError(f"mismatched {field} on {key}")
        if x.get("ok") and y.get("ok"):
            for field in ("prompt_tokens", "boundary"):
                if x[field] != y[field]:
                    raise ValueError(f"mismatched {field} on {key}")
        pairs.append(
            dict(
                key=x["key"],
                repeat=x["repeat"],
                prompt=x["id"],
                category=x["category"],
                seed=x["seed"],
                prompt_tokens=x.get("prompt_tokens"),
                boundary=x.get("boundary"),
                a=timing(x),
                b=timing(y),
            )
        )

    def arm(doc):
        result = dict(label=doc["label"])
        if doc.get("guard"):
            result["guard"] = {k: doc["guard"][k] for k in ("version", "passed", "total", "truncated")}
        return result

    config = (
        "mode",
        "max_tokens",
        "temperature",
        "seeds",
        "effort",
        "repeats",
        "conc",
        "prime",
        "warmup_prefill",
    )
    categories = sorted({row["category"] for row in pairs})
    return dict(
        benchmark=a["prompt_set"],
        version=a["tool_version"],
        settings={k: a["settings"][k] for k in config},
        a=arm(a),
        b=arm(b),
        totals=stats(pairs),
        both_with_output=stats([r for r in pairs if has_output(r["a"]) and has_output(r["b"])]),
        categories={name: stats([r for r in pairs if r["category"] == name]) for name in categories},
        pairs=pairs,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("a", type=Path)
    p.add_argument("b", type=Path)
    p.add_argument("--brief", action="store_true")
    p.add_argument("--require-boundary", choices=["assumed", "exact"])
    args = p.parse_args()
    report = audit(json.loads(args.a.read_text()), json.loads(args.b.read_text()))
    if args.require_boundary:
        bad = [
            r["key"]
            for r in report["pairs"]
            if r["a"]["valid"] and r["b"]["valid"] and r["boundary"] != args.require_boundary
        ]
        if bad:
            p.error(f"expected {args.require_boundary} usage in all valid pairs, check {bad[0]}")
    if args.brief:
        del report["pairs"]
    print(json.dumps(report, indent=2, allow_nan=False))
