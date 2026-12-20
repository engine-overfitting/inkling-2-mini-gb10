"""Summarize first replies without pooling tokens from easier tasks."""

import argparse
import json
import math
import random
import statistics as st
from pathlib import Path


def channels(ids):
    """Count ordinary token IDs in assistant text and thinking. Offsets are zero based."""
    content, thought, first = 0, 0, None
    mode = None
    for pos, token in enumerate(ids):
        if not 0 <= token < 200058:
            raise ValueError("invalid generated ID")
        if token >= 199998:
            mode = token
        elif mode == 200004:
            if first is None:
                first = pos
            content += 1
        elif mode == 200008:
            thought += 1
    return dict(
        text_tokens=content, thought_tokens=thought, first_text=first, stopped=ids[-1] in (200006, 199999)
    )


def load(paths):
    rows = {}
    prefix = {}
    design = {}
    for path in paths:
        config = {}
        expected = set()
        for line in path.read_text().splitlines():
            item = json.loads(line)
            if item["event"] == "config":
                if config:
                    raise ValueError(f"multiple runs in {path}")
                config = item
                expected = {
                    (n, task, seed)
                    for n in config["sizes"]
                    for task in config["tasks"]
                    for seed in config["seeds"]
                }
            if item["event"] == "base":
                n = item["ctx"]
                if n in prefix and item["digest"] != prefix[n]["digest"]:
                    raise ValueError(f"different documents at {n}")
                prefix[n] = item
            if item["event"] != "reply":
                continue
            key = item["base"], item["task"], item["seed"]
            if key in rows:
                raise ValueError(f"duplicate trial {key}")
            if key not in expected:
                raise ValueError(f"unexpected trial {key}")
            expected.remove(key)
            design[key] = (config["tokens"], config["temp"], config.get("questions", {}).get(item["task"]))
            if item["tokens"] > config["tokens"] or item["s"] <= 0 or not math.isfinite(item["s"]):
                raise ValueError(f"invalid trial {key}")
            if item["tokens"] < 2 or item["tokens"] != len(item["ids"]):
                raise ValueError(f"bad completion length {key}")
            if not math.isclose((item["tokens"] - 1) / item["s"], item["tps"], rel_tol=1.0e-6):
                raise ValueError(f"inconsistent elapsed time {key}")
            rows[key] = item
        if not config or expected:
            raise ValueError(f"incomplete run in {path} ({len(expected)} trials missing)")
    return rows, prefix, design


def summarize(paths, baseline):
    data, prefix, design = load(paths)
    reference, rprefix, controls = load(baseline)
    if not data:
        raise ValueError("no replies")
    settings = {v[:2] for v in design.values()}
    if len(settings) != 1:
        raise ValueError("inconsistent temperature or generation limit")
    limit, temp = settings.pop()
    for k, (_, _, question) in design.items():
        if baseline:
            if k not in controls or controls[k][:2] != (limit, temp):
                raise ValueError(f"missing or incompatible reference for {k}")
            other = controls[k][2]
            if question is not None and other is not None and question != other:
                raise ValueError(f"question IDs differ for {k}")
    tasks = sorted({key[1] for key in data})
    seeds = sorted({key[2] for key in data})
    table = {}
    for n in sorted({key[0] for key in data}):
        keys = [(n, t, s) for t in tasks for s in seeds]
        if not all(k in data for k in keys):
            raise ValueError(f"incomplete grid at {n}")
        rows = [data[k] for k in keys]
        blocks = [channels(r["ids"]) for r in rows]
        summary = dict(
            reached_text=sum(bool(b["text_tokens"]) for b in blocks),
            stopped=sum(b["stopped"] for b in blocks),
            tasks={t: st.harmonic_mean(data[n, t, s]["tps"] for s in seeds) for t in tasks},
            trials=len(keys),
            tokens=sum(r["tokens"] for r in rows),
            speed=st.harmonic_mean(r["tps"] for r in rows),
            median_ttft=st.median(r["ttft"] for r in rows),
            digest=prefix[n]["digest"],
            base_tokens_added=prefix[n].get("delta"),
            base_seconds=prefix[n].get("wall"),
            image_seconds=prefix[n].get("image_seconds", 0),
        )
        stats = [dict(field.split("=", 1) for field in r["info"].split()[1:] if "=" in field) for r in rows]
        if all("initial" in a and "rounds" in a for a in stats):
            rounds = sum(int(a["rounds"]) for a in stats)
            emitted = summary["tokens"] - sum(int(a["initial"]) for a in stats)
            if rounds:
                summary.update(rounds=rounds, committed_per_round=emitted / rounds)
        if baseline:
            summary["compared_question_ids"] = all(
                design[k][2] is not None and controls[k][2] is not None for k in keys
            )
            if rprefix[n]["digest"] != summary["digest"]:
                raise ValueError(f"unpaired documents at {n}")
            if any(reference[k]["ctx"] != data[k]["ctx"] for k in keys):
                raise ValueError(f"unpaired questions at {n}")
            old = [reference[k]["tps"] for k in keys]
            summary["reference_speed"] = st.harmonic_mean(old)
            summary["reference_median_ttft"] = st.median(reference[k]["ttft"] for k in keys)
            summary["ratio"] = summary["speed"] / summary["reference_speed"]
            # Fixed task mix. Resample paired seeds within each task.
            rng = random.Random(6194)
            samples = []
            for _ in range(5000):
                chosen = [(n, t, rng.choice(seeds)) for t in tasks for _ in seeds]
                samples.append(
                    sum(1 / reference[k]["tps"] for k in chosen) / sum(1 / data[k]["tps"] for k in chosen)
                )
            samples.sort()
            summary["paired_seed_interval"] = [samples[125], samples[-126]]
        table[str(n)] = summary
    return dict(seeds=seeds, temperature=temp, limit=limit, table=table)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("runs", nargs="+", type=Path)
    p.add_argument("--reference", nargs="+", default=[], type=Path)
    args = p.parse_args()
    print(json.dumps(summarize(args.runs, args.reference), indent=2))
