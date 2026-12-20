"""Check and reduce the published, text-free measurements using only Python.

A CSV rate with no corresponding time and count is easy to misinterpret.
Recalculate the rates before displaying them. This checks the recorded
workloads, not the identity or correctness of a server.
"""

import argparse
import csv
import hashlib
import math
import random
import statistics as st
from itertools import product
from pathlib import Path

import layers
import turn_summary

LENGTHS = (4096, 32768, 131072, 245760, 1046000)
SEEDS = (17, 29, 43)
TASKS = ("chat", "prose", "code", "summarize", "reasoning", "quote", "extract", "edit")
# The published records call the overfitting profile by its earlier name.
EARLIER = {"fast": "overfitting"}


def read(folder, name):
    with (folder / (name + ".csv")).open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def rate(row, side, tokens):
    seconds = float(row[side + "_decode_s"])
    speed = float(row[side + "_tps"])
    delay = float(row[side + "_ttft_ms"])
    if not (tokens > 0 and seconds > 0 and speed > 0 and delay > 0):
        raise ValueError("empty timing interval")
    if not all(map(math.isfinite, (seconds, speed, delay))):
        raise ValueError("nonfinite timing")
    if not math.isclose(speed, tokens / seconds, rel_tol=1e-6):
        raise ValueError("mismatched decode count, time and rate")
    return speed


def report(label, trials, average):
    rows = list(trials)
    a = average(t[0] for t in rows)
    b = average(t[1] for t in rows)
    wins = sum(y > x for x, y in rows)
    print(f"{label:<23} {wins:>3}/{len(rows):<3} {a:8.2f} {b:8.2f} {b / a - 1:+8.2%}", end="")
    return a, b


def arrivals(rows):
    """Read event summaries. Content or a tool can first appear after many reasoning steps."""
    output = []
    per_arm = []
    for side in ("reference_", "gb10_"):
        first, gaps, residuals = [], [], []
        for row in rows:
            start = float(row[side + "ttft_ms"])
            span = 1000 * float(row[side + "decode_s"])
            gap = float(row[side + "max_gap_ms"])
            wait = float(row[side + "residual_ms"])
            if not 0 <= gap <= span + 0.011 or not 0 <= wait <= gap / 2 + 0.001:
                raise ValueError("invalid inter-event times")
            event, channel = row[side + "first_output_ms"], row[side + "output_channel"]
            appeared = bool(int(row[side + "content_chars"]) or int(row[side + "tool_calls"]))
            if appeared != bool(event) or appeared != bool(channel):
                raise ValueError("missing output clock or incorrect output count")
            if event:
                if not (set(channel) & set("ct")) or set(channel) - set("crt"):
                    raise ValueError("invalid first output channel")
                if not start - 0.006 <= float(event) <= start + span + 0.006:
                    raise ValueError("output arrived outside the timed stream")
            first.append(float(event) if event else None)
            gaps.append(gap)
            residuals.append(wait)
        output.append(first)
        per_arm.append(
            (sum(t is not None and t <= 1000 for t in first), st.median(gaps), st.median(residuals))
        )
    both = [(a, b) for a, b in zip(*output, strict=True) if a is not None and b is not None]
    if both:
        a, b = (st.median(t) for t in zip(*both, strict=True))
        earlier = sum(y < x for x, y in both)
        print(f"  first text/tool (ms)  {earlier:>3}/{len(both):<3} {a:8.2f} {b:8.2f}")
    (na, ga, ra), (nb, gb, rb) = per_arm
    print(f"  by 1s                 {na:>3}/{len(rows):<3} {nb:>4}/{len(rows):<3}")
    print(f"  max gap / wait (ms)   {ga:.2f} / {ra:.2f}    {gb:.2f} / {rb:.2f}")


def last_events(rows, limit=256):
    """Compare send to last nonempty event for matched full-length streams."""
    paired = []
    for r in rows:
        if not all(int(r[s + "_completion"]) == limit for s in ("reference", "gb10")):
            continue
        times = []
        for side in ("reference_", "gb10_"):
            first = float(r[side + "ttft_ms"]) / 1000
            span = float(r[side + "decode_s"])
            if not (0 < first < first + span < math.inf):
                raise ValueError("invalid event times")
            times.append(first + span)
        paired.append(times)
    if not paired:
        return None
    a, b = zip(*paired, strict=True)
    return dict(
        count=len(paired),
        earlier=sum(y < x for x, y in paired),
        reference_s=st.median(a),
        gb10_s=st.median(b),
    )


def stream(name, rows):
    pairs, full, with_output = {}, [], []
    seen = dict(reference=0, gb10=0)
    expected = {str(i) for i in SEEDS} if name == "paired-sampled" else {""}
    for r in rows:
        key = (r["prompt"], r["seed"])
        if key in pairs or int(r["repeat"]) != 0:
            raise ValueError("unexpected repeated request")
        both = []
        output = []
        for side in ("reference", "gb10"):
            counts = [int(r[side + "_" + k]) for k in ("content_chars", "reasoning_chars", "tool_calls")]
            if min(counts) < 0:
                raise ValueError("invalid response counters")
            output.append(bool(counts[0] or counts[2]))
            seen[side] += output[-1]
            both.append(
                stream_rate(
                    {
                        "completion_tokens": r[side + "_completion"],
                        "decode_tokens": r[side + "_decode_tokens"],
                        "decode_s": r[side + "_decode_s"],
                        "valid_decode": r[side + "_valid"],
                        "ttft_s": float(r[side + "_ttft_ms"]) * 1e-3,
                        "tok_s": r[side + "_tps"],
                        "first_chunk_tokens": r.get(side + "_first_chunk_tokens"),
                        "last_chunk_tokens": r.get(side + "_last_chunk_tokens"),
                        "boundary": r["boundary"],
                    }
                )
            )
        pairs[key] = tuple(both)
        if all(output):
            with_output.append(both)
        if r["reference_completion"] == r["gb10_completion"] == "256":
            full.append(both)
    prompts = {x for x, _ in pairs}
    if len({r["boundary"] for r in rows}) != 1:
        raise ValueError("mixed stream boundaries")
    if len(prompts) != 73 or set(pairs) != set(product(prompts, expected)):
        raise ValueError("incomplete stream experiment")
    report(name, pairs.values(), st.geometric_mean)
    print()
    if full:
        report("  both reached 256", full, st.geometric_mean)
        print()
        interval = last_events(rows)
        print(
            f"  last event (s)        {interval['earlier']:>3}/{interval['count']:<3} {interval['reference_s']:8.3f} {interval['gb10_s']:8.3f}"
        )
    if with_output:
        report("  both text or tool", with_output, st.geometric_mean)
        print(f"  counts {seen['reference']} / {seen['gb10']}")
    arrivals(rows)
    if name == "paired-sampled":
        for category in sorted({r["category"] for r in rows}):
            selected = [r for r in rows if r["category"] == category]
            sample = [pairs[r["prompt"], r["seed"]] for r in selected]
            lengths = [int(r["prompt_tokens"]) for r in selected]
            report("  " + category, sample, st.geometric_mean)
            print(f"   input {min(lengths)}–{max(lengths)}")
    return prompts


def seed_interval(trials, n):
    """Paired seed resampling within each of eight equally weighted tasks."""
    rng = random.Random(6194)
    ratios = []
    for _ in range(5000):
        sample = [trials[n, task, rng.choice(SEEDS)] for task in sorted(TASKS) for _ in SEEDS]
        ratios.append(sum(1 / a for a, _ in sample) / sum(1 / b for _, b in sample))
    ratios.sort()
    return ratios[125] - 1, ratios[-126] - 1


def replies(rows):
    trials = {}
    for r in rows:
        key = int(r["prefix"]), r["task"], int(r["seed"])
        if key in trials or r["completion"] != "256" or r["reference_completion"] != "256":
            raise ValueError("incomplete or duplicate reply")
        if not key[0] < int(r["input"]) <= 1048576 - 256:
            raise ValueError("bad question length")
        if not 0 <= int(r["accepted"]) <= int(r["proposals"]):
            raise ValueError("bad proposal accounting")
        trials[key] = (rate(r, "reference", 255), rate(r, "gb10", 255))
    if set(trials) != set(product(LENGTHS, TASKS, SEEDS)):
        raise ValueError("incomplete first-reply experiment")
    for n in LENGTHS:
        keys = list(product([n], sorted(TASKS), SEEDS))
        report(f"{n:,} prefix", (trials[k] for k in keys), st.harmonic_mean)
        low, high = seed_interval(trials, n)
        print(f"    [{low:+.1%}, {high:+.1%}]")

    for side in ("reference", "gb10"):
        count = stopped = 0
        for r in rows:
            text = int(r[side + "_text_tokens"])
            thought = int(r[side + "_thought_tokens"])
            index = r[side + "_first_text"]
            if min(text, thought) < 0 or text + thought > 256 or bool(text) != bool(index):
                raise ValueError("bad channel accounting")
            if index and not 0 <= int(index) <= 256 - text:
                raise ValueError("invalid start of text")
            if r[side + "_stopped"] not in ("True", "False"):
                raise ValueError("missing reply termination flag")
            count += text > 0
            stopped += r[side + "_stopped"] == "True"
        print(f"{side:>10} reached text {count:3}/{len(rows)}, ended {stopped:3}/{len(rows)}")

    def wait(r, side, full):
        first = float(r[side + "_ttft_ms"]) / 1000
        return first + float(r[side + "_decode_s"]) if full else first

    for token in (1, 256):
        count = sum(wait(r, "gb10", token > 1) < wait(r, "reference", token > 1) for r in rows)
        print(f"Earlier to token {token:>3}    {count:3}/{len(rows)}")


def extended_chat(rows):
    """Check each emitted length, time to first text and end-of-turn accounting."""
    groups = {}
    for r in rows:
        name, n, seed = r["engine"], int(r["prefix"]), int(r["seed"])
        group = groups.setdefault((name, n), {})
        if name not in ("gb10", "port") or n not in LENGTHS or seed not in SEEDS or seed in group:
            raise ValueError("invalid or duplicate extended trial")
        total = int(r["output"])
        first, elapsed, stream = (float(r[k]) for k in ("first_s", "last_s", "stream_s"))
        if not 0 < first < elapsed < math.inf or not math.isclose(first + stream, elapsed, abs_tol=1e-7):
            raise ValueError("bad reply latency")
        if not math.isclose(float(r["tok_s"]) * stream, total - 1, rel_tol=1e-6):
            raise ValueError("bad extended rate")
        if not 1 < total <= 2304 or not n < int(r["prompt"]) <= 1048576 - total:
            raise ValueError("bad token budget")
        if not 0 <= int(r["overlap"]) <= min(256, total):
            raise ValueError("invalid initial overlap count")
        if r["stopped"] != "True" and (r["stopped"] != "False" or total != 2304):
            raise ValueError("unexpected early stop")
        text, thought = int(r["text_tokens"]), int(r["thought_tokens"])
        if min(text, thought) < 0 or text + thought > total:
            raise ValueError("invalid channel counts")
        if text:
            if (
                not 0 <= int(r["first_text"]) <= total - text
                or not first <= float(r["text_s"]) <= elapsed + 1e-7
            ):
                raise ValueError("invalid first text time or token")
        elif r["first_text"] or r["text_s"]:
            raise ValueError("text arrival reported without text")
        group[seed] = r
    if {n for name, n in groups if name == "gb10"} != set(LENGTHS) or any(
        set(g) != set(SEEDS) for g in groups.values()
    ):
        raise ValueError("incomplete chat series")
    for (name, n), by_seed in sorted(groups.items()):
        trials = list(by_seed.values())
        text = [float(r["text_s"]) for r in trials if r["text_s"]]
        rate = sum(int(r["output"]) - 1 for r in trials) / sum(float(r["stream_s"]) for r in trials)
        yield (
            name,
            n,
            len(text),
            sum(r["stopped"] == "True" for r in trials),
            st.median(text) if text else None,
            st.median(float(r["last_s"]) for r in trials),
            rate,
            sum(int(r["text_tokens"]) for r in trials) / sum(float(r["last_s"]) for r in trials),
        )


def check_inputs(stages, devices, replies):
    """Check document identity and recompute total time spent on questions."""
    plan = {"gb10": LENGTHS, "port-short": LENGTHS[:-1], "port-long": LENGTHS[-1:]}
    ids, totals = {}, {}
    for launch, lengths in plan.items():
        records = [r for r in stages if r["launch"] == launch]
        if [int(r["prefix"]) for r in records] != list(lengths):
            raise ValueError("wrong input stages")
        side = "gb10" if launch == "gb10" else "reference"
        total = n = 0
        for r in records:
            n += int(r["added"])
            t = float(r["stage_s"])
            saved = float(r["save_s"])
            if int(r["prefix"]) != n or not 0 <= saved < t < math.inf:
                raise ValueError("inconsistent input stage")
            digest = r["ids_sha256"]
            if len(digest) != 64 or ids.setdefault(n, digest) != digest:
                raise ValueError("different input prefixes")
            seconds = sum(
                float(q[side + "_ttft_ms"]) / 1000 + float(q[side + "_decode_s"])
                for q in replies
                if int(q["prefix"]) == n
            )
            if not math.isclose(seconds, float(r["questions_s"]), abs_tol=1e-6):
                raise ValueError("inconsistent total reply time")
            total += seconds
        totals[launch] = total
    if len(stages) != sum(map(len, plan.values())) or len(devices) != len(plan):
        raise ValueError("incomplete input experiment")
    for d in devices:
        duration = totals.pop(d["launch"], None)
        if duration is None or not math.isclose(duration, float(d["time_all_replies_s"]), abs_tol=1e-6):
            raise ValueError("wrong launch telemetry")
        if int(d["holds"]) and float(d["s_after_last_hold"]) <= duration:
            raise ValueError("check for cooling during timed generations")


def restores(rows, stages):
    """Match each independent mount to the IDs from the original fill."""
    digests = {int(r["prefix"]): r["ids_sha256"] for r in stages if r["launch"] == "gb10"}
    if tuple(int(r["prefix"]) for r in rows) != LENGTHS:
        raise ValueError("incomplete restore grid")
    previous = 0
    for r in rows:
        n, size = int(r["prefix"]), int(r["image_bytes"])
        if r["prompt_sha256"] != digests.get(n) or not previous < size:
            raise ValueError("wrong image identity or size")
        ready, load = float(r["worker_ready_s"]), float(r["mount_s"])
        if not 0 < ready < math.inf or not 0 < load < math.inf:
            raise ValueError("invalid restore timing")
        yield n, size / 2**30, ready, load
        previous = size


def profile_launches(rows, images, stages):
    """Check that both profile runs mounted the same saved documents."""
    if len(rows) != 2 * len(LENGTHS):
        raise ValueError("missing profile launches")
    sizes = {int(r["prefix"]): int(r["image_bytes"]) for r in images}
    for profile in ("fp8", "q5"):
        group = [r for r in rows if r["profile"] == profile]
        for r, (n, _, ready, mount) in zip(group, restores(group, stages), strict=True):
            if int(r["image_bytes"]) != sizes[n]:
                raise ValueError("different image size")
            pool, free, peak = (float(r[k]) for k in ("pool_gib", "min_available_gib", "peak_c"))
            pauses = int(r["pauses"])
            same, short = int(r["same_256"]), int(r["same_64"])
            median = float(r["median_common"])
            if not (0 < pool < math.inf and 0 < free < math.inf and 0 < peak < math.inf and pauses >= 0):
                raise ValueError("invalid device counters")
            if not (0 <= same <= short <= 24 and 0 <= median <= 256):
                raise ValueError("invalid reply overlap")
            yield profile, n, ready, mount, pool, free, peak, pauses, median, same


def stream_rate(r):
    """Verify one timed interval including the stream boundary convention."""
    count = int(r["completion_tokens"])
    n = int(r["decode_tokens"])
    if r["boundary"] == "exact":
        first, last = int(r["first_chunk_tokens"]), int(r["last_chunk_tokens"])
        if not 0 < first < last <= count or last - first != n:
            raise ValueError("incorrect per-chunk usage")
    elif r["boundary"] != "assumed" or n != count - 1:
        raise ValueError("unknown or inconsistent timing boundary")
    seconds, delay, speed = (float(r[k]) for k in ("decode_s", "ttft_s", "tok_s"))
    if (
        r["valid_decode"] != "True"
        or not 1 <= n < count <= 256
        or not all(math.isfinite(v) and v > 0 for v in (seconds, delay, speed))
        or not math.isclose(speed, n / seconds, rel_tol=1e-6)
    ):
        raise ValueError("incorrect request timing")
    return speed


def standalone(name, rows, expected):
    if len(rows) != len(expected) or {r["prompt"] for r in rows} != expected:
        raise ValueError("standalone prompt set mismatch")
    boundaries = sorted({r["boundary"] for r in rows})
    gm = st.geometric_mean(map(stream_rate, rows))
    ttft = 1000 * st.median(float(r["ttft_s"]) for r in rows)
    print(f"{name:<23} {len(rows):3}    {gm:8.2f} tok/s    {ttft:6.2f} ms    {', '.join(boundaries)}")


def visible_arrivals(arms, channel):
    """Keep the full success count separate from waits on a matched subset."""
    if channel not in ("content", "either") or not arms:
        raise ValueError("invalid stream selection")
    clocks, lengths = {}, {}
    for name, rows in arms.items():
        clocks[name], lengths[name] = {}, {}
        for row in rows:
            k = row["prompt"]
            if k in clocks[name]:
                raise ValueError("duplicate prompt")
            lengths[name][k] = int(row["prompt_tokens"])
            start = 1000 * float(row["ttft_s"])
            end = start + 1000 * float(row["decode_s"])
            events = []
            for kind, count in (("content", "content_chars"), ("tool", "tool_calls")):
                raw = row[f"first_{kind}_ms"]
                if bool(raw) != (int(row[count]) > 0) or int(row[count]) < 0:
                    raise ValueError("channel event disagrees with output")
                if raw:
                    ms = float(raw)
                    if not start - 0.006 <= ms <= end + 0.006:
                        raise ValueError("event outside stream")
                    if kind == channel or channel == "either":
                        events.append(ms)
            clocks[name][k] = min(events, default=None)
    keys = next(iter(clocks.values())).keys()
    if not keys or any(c.keys() != keys for c in clocks.values()):
        raise ValueError("mismatched prompts")
    common = [
        k
        for k in keys
        if all(c[k] is not None for c in clocks.values()) and len({p[k] for p in lengths.values()}) == 1
    ]
    return {
        name: dict(
            total=len(keys),
            observed=sum(t is not None for t in c.values()),
            within_1s=sum(t is not None and t <= 1000 for t in c.values()),
            common=len(common),
            median_ms=st.median(c[k] for k in common) if common else None,
        )
        for name, c in clocks.items()
    }


def same_lengths(reference, overfitting):
    """Sensitivity to different prompt lengths and token caps across launches."""
    arms = [{r["prompt"]: r for r in rows} for rows in (reference, overfitting)]
    a, b = arms
    if a.keys() != b.keys() or len(a) != len(reference) or len(b) != len(overfitting):
        raise ValueError("mismatched launch prompts")
    equal = [k for k in a if int(a[k]["prompt_tokens"]) == int(b[k]["prompt_tokens"])]
    capped = [k for k in equal if int(a[k]["completion_tokens"]) == int(b[k]["completion_tokens"]) == 256]
    for label, keys in (("same input length", equal), ("also 256 outputs", capped)):
        if not keys:
            continue
        # With different burst conventions use elapsed event time alone.
        arrivals = [
            st.median(float(arm[k]["ttft_s"]) + float(arm[k]["decode_s"]) for k in keys) for arm in arms
        ]
        rates = None
        if len({arm[k]["boundary"] for k in keys for arm in arms}) == 1:
            rates = [st.geometric_mean(stream_rate(arm[k]) for k in keys) for arm in arms]
        yield label, len(keys), arrivals, rates


def documents(rows):
    groups = {}
    seen = set()
    questions = {f"doc-{j}" for j in range(6)}
    by_doc = {}
    visible = [0, 0]
    capped = [0, 0]
    for i, r in enumerate(rows):
        n, temp = int(r["context"]), float(r["temperature"])
        doc = (r["name"], n, int(r["rep"]))
        if r["order"] != ("ab" if i % 2 == 0 else "ba") or r["prompt_sha256"] in seen:
            raise ValueError("duplicate prompt or broken alternation")
        seen.add(r["prompt_sha256"])
        q = r["question"]
        if (
            q not in questions | set(TASKS)
            or temp != float(q in TASKS)
            or r["first"] != str(q == "doc-0")
            or not n < int(r["prompt_tokens"]) <= n + 256
        ):
            raise ValueError("document design changed")
        by_doc.setdefault(doc, []).append(q)
        trials = []
        for index, side in enumerate(("reference", "gb10")):
            clock = {k.removeprefix(side + "_"): v for k, v in r.items() if k.startswith(side + "_")}
            clock["boundary"] = "assumed"
            speed = stream_rate(clock)
            if min(int(clock[k]) for k in ("content_chars", "reasoning_chars", "tool_calls")) < 0:
                raise ValueError("negative document response count")
            visible[index] += int(clock["content_chars"]) > 0
            capped[index] += clock["finish_reason"] == "length"
            trials.append((speed, float(clock["ttft_s"]), float(clock["total_s"])))
        groups.setdefault((n, temp), []).append((trials, r["first"] == "True"))
    if not by_doc or any(len(q) != 14 or set(q) != questions | set(TASKS) for q in by_doc.values()):
        raise ValueError("incomplete document suite")
    for (n, temp), group in sorted(groups.items()):
        report(f"{n:,} T={temp:g}", ((a[0], b[0]) for (a, b), _ in group), st.geometric_mean)
        medians = [st.median(pair[side][1] for pair, first in group if not first) for side in (0, 1)]
        print(f"    {medians[0]:6.3f} / {medians[1]:.3f}")
    print(
        f"  first content         {visible[0]}/{len(rows)} reference, {visible[1]}/{len(rows)} overfitting"
    )
    print(f"  length finishes       {capped[0]}/{len(rows)} reference, {capped[1]}/{len(rows)} overfitting")
    return set(by_doc)


def long_context(rows):
    """Reduce speedbench longctx, retaining the actual median token count."""
    by_run, by_key = {}, {}
    for r in rows:
        key = (r["engine"], int(r["context"]), int(r["rep"]), r["kind"])
        if key in by_key:
            raise ValueError("duplicate longctx request")
        by_key[key] = r
        if key[1] not in (8192, 32768, 131072) or key[3] not in ("cold", "cached"):
            raise ValueError("unexpected longctx key")
        by_run.setdefault(key[:2], []).append(r)
    if not by_run:
        raise ValueError("empty longctx run")
    summaries = {}
    for (engine, n), trials in by_run.items():
        if {(int(r["rep"]), r["kind"]) for r in trials} != set(product(range(2), ("cold", "cached"))):
            raise ValueError("expected two trials with one follow-up each")
        ok = [r for r in trials if r["ok"] == "True"]
        if any(int(r["prompt_tokens"]) <= 0 or not 0 < float(r["ttft_s"]) < math.inf for r in ok):
            raise ValueError("invalid longctx timing")
        for r in ok:
            total = float(r["total_s"])
            if not float(r["ttft_s"]) + float(r["decode_s"]) <= total + 1e-6 < math.inf:
                raise ValueError("total time shorter than recorded stream")
        if engine == "gb10-matched":
            for r in ok:
                other = by_key[("frank-fp8", n, int(r["rep"]), r["kind"])]
                if any(r[k] != other[k] for k in ("boundary", "prompt_tokens", "salt_nonce")):
                    raise ValueError("reconstructed prompts or clocks differ")

        def median(kind, field, ok=ok):
            values = [float(r[field]) for r in ok if r["kind"] == kind and r[field] not in (None, "")]
            return st.median(values) if values else None

        clocks = {r["boundary"] for r in ok}
        speeds = [stream_rate(r) for r in ok if r["valid_decode"] == "True" and n != 8192]
        summaries.setdefault(engine, []).append(
            dict(
                context=n,
                n_ok=len(ok),
                two_requests_s=sum(float(r["total_s"]) for r in ok) / 2 if len(ok) == 4 else None,
                n_failed=len(trials) - len(ok),
                boundary=",".join(sorted(clocks)),
                prompt_tokens=median("cold", "prompt_tokens"),
                ttft_cold_s=median("cold", "ttft_s"),
                ttft_cached_s=median("cached", "ttft_s"),
                cached_tokens=median("cached", "cached_tokens"),
                n_rates=len(speeds),
                decode_tok_s=st.geometric_mean(speeds) if speeds else None,
            )
        )
    for summary in summaries.values():
        summary.sort(key=lambda r: r["context"])
        if len(summary) != 3:
            raise ValueError("missing longctx size")
    return summaries


def print_long_context(rows):
    print("\nIndependent longctx         input   cold s   next s   both s      rate       n   boundary")
    for name, group in long_context(rows).items():
        for result in group:
            label = f"{name} {result['context'] // 1024}K"
            display = [
                f"{v:8.{d}f}" if v is not None else "       -"
                for v, d in (
                    (result["prompt_tokens"], 0),
                    (result["ttft_cold_s"], 3),
                    (result["ttft_cached_s"], 3),
                    (result["two_requests_s"], 3),
                    (result["decode_tok_s"], 2),
                )
            ]
            print(f"{label:<24} {' '.join(display)} t/s    {result['n_ok']}/4  {result['boundary']}")


def lookup(rows, limit=1024):
    """Check one code retrieval at each of eight stratified offsets."""
    cases = {}
    for row in rows:
        n, pos = int(row["size"]), int(row["offset"])
        key = n, 8 * pos // n if n > 0 else -1
        count, delay = int(row["tokens"]), float(row["ttft_ms"])
        flags = [row[s] for s in ("correct", "exact", "visible", "ended_at_limit")]
        if not set(flags) <= {"True", "False"}:
            raise ValueError("invalid lookup outcome")
        correct, exact, visible, capped = (flag == "True" for flag in flags)
        if (
            n not in LENGTHS[1:]
            or key in cases
            or not n < int(row["prompt_tokens"]) <= 1048576 - limit
            or not 0 < count <= limit
            or not 0 < delay < math.inf
            or (capped and count != limit)
            or (exact and not correct)
            or (correct and not visible)
        ):
            raise ValueError("invalid retrieval result")
        cases[key] = (pos, correct, exact, visible, capped)
    if set(cases) != set(product(LENGTHS[1:], range(8))):
        raise ValueError("incomplete retrieval test")
    return cases


def print_lookups(root):
    positions = None
    print("\nLookup                  prefix    found    exact   visible   capped")
    for name in ("first", "fp8", "more"):
        file = f"retrieval-{name}"
        if not (root / (file + ".csv")).exists():
            continue
        cases = lookup(read(root, file), 2304 if name == "more" else 1024)
        offsets = {k: v[0] for k, v in cases.items()}
        if positions is not None and offsets != positions:
            raise ValueError("retrieval offsets changed")
        positions = offsets
        for n in LENGTHS[1:]:
            totals = [sum(cases[n, i][j] for i in range(8)) for j in range(1, 5)]
            print(f"{file:<19} {n:>10,} " + "".join(f"  {v:>5}/8" for v in totals))


def compare_profiles(rows, baseline, sizes):
    """Pair only identical tasks and complete replies at each requested size."""

    def key(r):
        return (int(r["prefix"]), r["task"], int(r["seed"]))

    first = {key(r): r for r in baseline}
    trials = {}
    for r in rows:
        k = key(r)
        if k not in first or k in trials or r["input"] != first[k]["input"] or r["completion"] != "256":
            raise ValueError("incompatible first reply")
        arm = {"alt_" + f: r[f] for f in ("decode_s", "ttft_ms", "tps")}
        trials[k] = rate(first[k], "gb10", 255), rate(arm, "alt", 255)
    if set(trials) != set(product(sizes, TASKS, SEEDS)):
        raise ValueError("incomplete profile comparison")
    return trials


def profile_cost(rows, prefix):
    """Decompose a 24-request fixed-length run into rounds and time per round.

    Only for the native replies with one initial ID. The client timer includes
    pipe overhead. The draft and verification timers are inside the worker.
    """
    remaining = set(product(TASKS, SEEDS))
    steps = proposals = accepted = reached = 0
    elapsed = draft = verify = 0.0
    for r in rows:
        if int(r["prefix"]) != prefix:
            continue
        key = r["task"], int(r["seed"])
        if key not in remaining:
            raise ValueError("unexpected profile row")
        remaining.remove(key)
        turns, attempts, kept = (int(r[k]) for k in ("rounds", "proposals", "accepted"))
        if not (0 < turns <= 255 and 0 <= kept <= attempts and turns + kept == 255):
            raise ValueError("round counters do not explain 255 post-first tokens")
        tag = "gb10_" if "gb10_decode_s" in r else ""
        text, thought = (int(r[tag + k]) for k in ("text_tokens", "thought_tokens"))
        pos = r[tag + "first_text"]
        if (
            int(r["completion"]) != 256
            or r[tag + "stopped"] != "False"
            or min(text, thought) < 0
            or text + thought > 256
            or bool(pos) != bool(text)
            or (pos and not 0 <= int(pos) <= 256 - text)
        ):
            raise ValueError("invalid first-reply channels or termination")
        d, v, t = (float(r[k]) for k in ("draft_ms", "verify_ms", tag + "decode_s"))
        if not (0 < d < math.inf and 0 < v < math.inf and 0 < t < math.inf):
            raise ValueError("missing profile timing")
        elapsed += 1000 * t
        draft += d
        verify += v
        steps += turns
        proposals += attempts
        accepted += kept
        reached += text > 0
    if remaining or not proposals:
        raise ValueError("incomplete speculative profile")
    return dict(
        rounds=steps,
        commits=1 + accepted / steps,
        acceptance=accepted / proposals,
        draft_ms=draft / steps,
        verify_ms=verify / steps,
        client_ms=elapsed / steps,
        reached=reached,
    )


def print_profiles(root, baseline):
    costs = [("overfitting", n, profile_cost(baseline, n)) for n in LENGTHS]
    print("\nOther profiles          wins overfitting    other   change     seed interval")
    for label, sizes in (
        ("wide", LENGTHS),
        ("frontier", (4096, 32768, 1046000)),
        ("extension", (131072, 245760)),
    ):
        if (root / f"replies-{label}.csv").exists():
            rows = read(root, "replies-" + label)
            trials = compare_profiles(rows, baseline, sizes)
            for n in sizes:
                costs.append((label, n, profile_cost(rows, n)))
                report(f"{label} {n:,}", (v for k, v in trials.items() if k[0] == n), st.harmonic_mean)
                low, high = seed_interval(trials, n)
                print(f"    [{low:+.2%}, {high:+.2%}]")

    print("\nAfter first ID             steps   ID/step   accept   draft ms  verify ms  client ms   text")
    for label, n, r in costs:
        print(
            f"{label + ' ' + format(n, ','):<24}{r['rounds']:>7}  {r['commits']:>8.3f} "
            f"{r['acceptance']:>8.2%}  {r['draft_ms']:>9.3f}  {r['verify_ms']:>9.3f}"
            f"  {r['client_ms']:>9.3f}   {r['reached']:>2}/24"
        )


def aligned(rows):
    """Pool task-level KL and TV on the same 64 positions for each task."""
    groups = {}
    for row in rows:
        ref, candidate = (EARLIER.get(row[k], row[k]) for k in ("reference", "candidate"))
        key = row["mode"], int(row["prefix"]), ref, candidate
        group = groups.setdefault(key, {})
        n, same = int(row["positions"]), int(row["same_top1"])
        kl, tv, peak = (float(row[name]) for name in ("kl", "tv", "max_kl"))
        if (
            key[0] not in ("mount", "replay", "sweep")
            or key[1] not in LENGTHS
            or key[2] == key[3]
            or row["task"] in group
            or n != 64
            or not 0 <= same <= n
            or not 0 <= tv <= 1
            or not 0 <= kl <= peak < math.inf
            or tv * tv * 2 > kl + 2e-9
        ):
            raise ValueError("invalid aligned distribution measurement")
        group[row["task"]] = n, same, kl, tv, peak
    if not groups:
        raise ValueError("empty aligned measurements")
    for (mode, prefix, ref, candidate), group in sorted(groups.items()):
        if group.keys() != set(TASKS):
            raise ValueError("incomplete continuation set")
        n, same, kl, tv, peak = zip(*group.values(), strict=True)
        yield dict(
            mode=mode,
            prefix=prefix,
            reference=ref,
            candidate=candidate,
            positions=sum(n),
            top1=sum(same) / sum(n),
            kl=st.mean(kl),
            tv=st.mean(tv),
            max_kl=max(peak),
        )


def print_aligned(rows):
    print("\nAligned replies          reference   profile         KL        TV   agreement")
    for r in aligned(rows):
        if r["reference"] == "wide" and r["candidate"] in {"noise", "overfitting", "candidate"}:
            print(
                f"{r['mode']:<8} {r['prefix']:>8,}        {r['reference']:<11} "
                f"{r['candidate']:<11} {r['kl']:8.5f}  {r['tv']:8.5f}   {r['top1']:7.2%}"
            )


def quality(seeds, items):
    ids = None
    for row in seeds:
        series = [r for r in items if r["seed"] == row["seed"]]
        group = {r["id"] for r in series}
        if (
            len(series) != 295
            or len(group) != len(series)
            or int(row["total"]) != len(series)
            or (ids is not None and group != ids)
            or row["conc"] != "1"
        ):
            raise ValueError("InkQC item set changed")
        ids = group
        if len(series) != sum(r["finish"] in ("stop", "length") for r in series) or int(
            row["failed_requests"]
        ):
            raise ValueError("incomplete InkQC responses")
        empty = [r for r in series if r["empty_content"] == "True"]
        if (
            len(empty) != int(row["empty_content"])
            or sum(r["ok"] == "True" for r in empty) != int(row["empty_passes"])
            or sum(r["ok"] == "True" and r["finish"] == "length" for r in series)
            != int(row["length_passes"])
        ):
            raise ValueError("InkQC visible answer mismatch")
        if sum(int(r["completion_tokens"]) for r in series) != int(row["completion_tokens"]):
            raise ValueError("InkQC token count changed")
        for family, total in (("gsm8k", 200), ("qeval", 75), ("lc", 20)):
            tasks = [r for r in series if r["family"] == family]
            if len(tasks) != total or sum(r["ok"] == "True" for r in tasks) != int(row[family]):
                raise ValueError("InkQC family mismatch")
        correct = sum(r["ok"] == "True" for r in series)
        if correct != int(row["correct"]) or sum(r["finish"] == "length" for r in series) != int(
            row["length_finishes"]
        ):
            raise ValueError("InkQC total mismatch")
        print(
            f"seed {row['seed']}    {correct}/295   {correct / 295:.2%}     {row['length_finishes']} at limit     {len(empty)} empty"
        )
    if len(seeds) * 295 != len(items) or len({r["seed"] for r in seeds}) != len(seeds):
        raise ValueError("duplicate seed or missing items")


def response_matches(left, right):
    """Compare hashes of all output channels. The prompts must be paired."""
    groups = []
    for rows in (left, right):
        keyed = {}
        for r in rows:
            prompt = r["prompt"]
            values = r["reference_sha256"], r["gb10_sha256"]
            if prompt in keyed or any(len(v) != 64 or set(v) - set("0123456789abcdef") for v in values):
                raise ValueError("bad response fingerprint")
            keyed[prompt] = values
        groups.append(keyed)
    a, b = groups
    if not a or a.keys() != b.keys():
        raise ValueError("response sets differ")
    return tuple(sum(a[k][side] == b[k][side] for k in a) for side in range(2))


def launches(rows):
    """Compare speedbench response hashes and server-side costs with a solo run."""
    by_name = {}
    for r in rows:
        group = by_name.setdefault(r["launch"], {})
        if r["prompt"] in group or len(r["sha256"]) != 64:
            raise ValueError("duplicate prompt or missing output hash")
        int(r["sha256"], 16)
        if not 0 <= int(r["cached"]) <= int(r["prompt_tokens"]):
            raise ValueError("invalid cache count")
        if not 0 < float(r["worker_s"]) < math.inf or int(r["steps"]) < 1:
            raise ValueError("invalid worker counters")
        group[r["prompt"]] = r
    if "solo" not in by_name:
        raise ValueError("missing solo run")
    base = by_name["solo"]
    for name, group in by_name.items():
        if group.keys() != base.keys():
            raise ValueError("unmatched launches")
        if len({(r["capacity"], r["cublas"]) for r in group.values()}) != 1:
            raise ValueError("mixed launch settings")
        for key, r in group.items():
            if any(r[f] != base[key][f] for f in ("prompt_tokens", "cached")):
                raise ValueError("different input or hit lengths")
        matching = sum(r["sha256"] == base[key]["sha256"] for key, r in group.items())
        steps = sum(int(r["steps"]) for r in group.values())
        sec = sum(float(r["worker_s"]) for r in group.values())
        yield name, len(group), matching, steps, sec


def raw_records(manifest, directory):
    """Compare sha256sum lines with files under directory. Return ok, missing and changed paths."""
    ok, missing, changed = [], [], []
    for line in manifest.read_text(encoding="utf-8").splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        digest, name = line.split(None, 1)
        name = name.lstrip("*")
        if len(digest) != 64 or Path(name).is_absolute() or ".." in Path(name).parts:
            raise ValueError("invalid manifest line: " + line)
        path = directory / name
        if not path.is_file():
            missing.append(name)
            continue
        h = hashlib.sha256()
        with path.open("rb") as f:
            for block in iter(lambda: f.read(1 << 20), b""):
                h.update(block)
        (ok if h.hexdigest() == digest else changed).append(name)
    return ok, missing, changed


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "folder", nargs="?", type=Path, default=Path(__file__).resolve().parents[1] / "measurements"
    )
    p.add_argument(
        "--raw",
        type=Path,
        metavar="DIR",
        help="also check raw.sha256 against the development records in DIR",
    )
    args = p.parse_args()
    root = args.folder
    tables(root)
    if args.raw:
        ok, missing, changed = raw_records(root / "raw.sha256", args.raw)
        print(f"\nRaw records    {len(ok)} match    {len(missing)} missing    {len(changed)} changed")
        for label, names in (("missing", missing), ("changed", changed)):
            for name in names:
                print(f"  {label} {name}")
        if missing or changed:
            raise SystemExit(1)


def tables(root):
    print("Single-stream HTTP         wins       ref     GB10   change")
    sets = [
        stream(name, read(root, name))
        for name in ("first-pilot", "native-control", "paired-greedy", "paired-sampled")
    ]
    for name in ("paired-bit225", "paired-bit225-host"):
        if (root / (name + ".csv")).exists():
            sets.append(stream(name, read(root, name)))
    if (root / "paired-bit225-host.csv").exists():
        ref, overfitting = response_matches(read(root, "paired-bit225"), read(root, "paired-bit225-host"))
        print(
            f"  between gr8 launches, same response hashes    gr8 {ref}/{len(sets[0])}"
            f"    overfitting {overfitting}/{len(sets[0])}"
        )
    if not all(prompts == sets[0] for prompts in sets):
        raise ValueError("prompt sets differ")
    if (root / "launches.csv").exists():
        print("\nGreedy launches         same as solo   rounds   worker s")
        for name, count, same, steps, sec in launches(read(root, "launches")):
            if count != len(sets[0]):
                raise ValueError("incomplete launch")
            print(f"{name:<24}   {same:2}/{count}    {steps:7}    {sec:7.2f}")
    print("\nFirst replies              wins       ref     GB10   change       seed interval")
    first = read(root, "first-replies")
    replies(first)
    check_inputs(read(root, "input-stages"), read(root, "input-device"), first)
    if (root / "restores.csv").exists():
        print("\nImage restore      GiB     ready s     mount s")
        for n, gib, ready, load in restores(read(root, "restores"), read(root, "input-stages")):
            print(f"{n:>10,}  {gib:9.3f}    {ready:8.3f}    {load:8.3f}")
    if (root / "profile-launches.csv").exists():
        print(
            "\nProfile restores    ready s    mount s   pool GiB   free GiB  peak C  holds  common   same"
        )
        for p, n, ready, mount, pool, free, temp, pauses, median, same in profile_launches(
            read(root, "profile-launches"), read(root, "restores"), read(root, "input-stages")
        ):
            print(
                f"{p:<4} {n:>10,}   {ready:>8.3f}   {mount:>8.3f}   {pool:>8.3f}   {free:>8.3f}"
                f"   {temp:>5.0f}  {pauses:>5}  {median:>6.1f}  {same:>2}/24"
            )
    if (root / "extended-chat.csv").exists():
        print("\nLonger chat at T=1           text    stop   first text    last    tok/s  text/s")
        for arm, n, started, ended, text, last, speed, visible in extended_chat(
            read(root, "extended-chat")
        ):
            wait = "-" if text is None else f"{text:.2f}"
            print(
                f"{arm:<6} {n:>9,}           {started}/3     {ended}/3      {wait:>6}   {last:6.2f}   {speed:6.2f}  {visible:6.2f}"
            )
    for t, name in enumerate(("greedy", "trace")):
        fn = "conversation-" + name
        if (root / (fn + ".csv")).exists():
            print(f"\nContinuous chat at T={t}    tok/s     text   median first text    wall s     recall")
            for n, rate, visible, delay, wall, recall in turn_summary.conversation(
                read(root, fn), (0, *LENGTHS[1:])
            ):
                latency = f"{delay:.2f}" if delay is not None else "-"
                print(
                    f"{n:>11,}            {rate:6.2f}      {visible}/4       {latency:>6}         {wall:7.2f}     {recall}"
                )
    if (root / "branches.csv").exists():
        policy = turn_summary.branches(read(root, "branches"))
        print(
            f"Branch test   {policy['equal_outputs']}/4 identical ID sequences   "
            f"follow-up median {policy['tail']:.3f} s (tail) / {policy['message']:.3f} s (message)"
        )
    if (root / "proposal-cost.csv").exists():
        print("\nProposal cost, 4K     tok/s      IDs/round   draft ms    verify ms")
        for t, arm, rate, ids, draft, verify in turn_summary.proposals(read(root, "proposal-cost"), TASKS):
            print(f"T={t} {arm:<13} {rate:8.2f}    {ids:8.2f}    {draft:7.2f}     {verify:7.2f}")
    if (root / "kernels.csv").exists():
        kernels = list(turn_summary.kernels(read(root, "kernels")))
        print("\nShort kernel trace   calls/round   ms/round   kernel share")
        for name, calls, ms, share in kernels[:4]:
            print(f"{name:<21}{calls:9.1f}   {ms:8.3f}      {share:7.2%}")
        print(f"  all kernels       {sum(r[1] for r in kernels):10.1f}   {sum(r[2] for r in kernels):8.3f}")
    if (root / "rounds.csv").exists():
        print("\nTraffic at T=1    steps   rows    commit    read ms   verify ms   draft ms")
        for n, count, width, commit, floor, verify, draft in turn_summary.traffic(
            read(root, "rounds"), LENGTHS
        ):
            print(
                f"{n:>11,}      {count:5}   {width:4.2f}    {commit:5.2f}     {floor:6.2f}      {verify:6.2f}     {draft:6.2f}"
            )
    if any(root.glob("replies-*.csv")):
        print_profiles(root, first)
    print("\nSeparate HTTP runs        n       rate             TTFT     boundary")
    solo = read(root, "standalone")
    standalone("standalone", solo, sets[0])
    for name in ("bit225", "sglang", "vllm"):
        if (root / (name + ".csv")).exists():
            ref = read(root, name)
            standalone(name, ref, sets[0])
            for label, count, (a, b), rates in same_lengths(ref, solo):
                detail = f", {rates[0]:.2f} / {rates[1]:.2f} tok/s" if rates else ""
                print(f"  {label:<21} {count:3}  ref / overfitting last event {a:.3f} / {b:.3f} s{detail}")
    files = ("standalone", "bit225", "vllm", "sglang")
    if all((root / (f + ".csv")).exists() for f in files):
        streams = {f: read(root, f) for f in files}
        for channel in ("content", "either"):
            print(f"\nFirst {channel:<7}           seen    by 1s   common   median ms on common")
            for name, group in visible_arrivals(streams, channel).items():
                delay = group["median_ms"]
                ms = f"{delay:8.2f}" if delay is not None else "   -"
                print(
                    f"{name:<22} {group['observed']:4}   {group['within_1s']:4}     {group['common']:4}    {ms}"
                )
    if (root / "documents.csv").exists():
        print("\nSame documents             wins       ref     GB10   change    follow-up TTFT s")
        records = read(root, "documents")
        documents(records)
        if "worker_initial" in records[0]:
            print("  after first burst     rounds  commit/round  accepted   draft ms  verify ms  copies")
            for n, t, steps, commits, hit, draft, verify, copies in turn_summary.document_costs(records):
                print(
                    f"  {n:>7,} T={t:g}        {steps:7}  {commits:12.3f}  {hit:8.2%}   {draft:8.3f}  {verify:9.3f}  {copies:6}"
                )
        print("\nTotal wait per document     requests    earlier     ref s    GB10 s   time change")
        for r in turn_summary.cumulative(records):
            if r["requests"] in (1, 2, 14):
                print(
                    f"{r['context']:>13,}              {r['requests']:>5}       {r['earlier']}/{r['docs']}     {r['reference_s']:7.2f}   {r['gb10_s']:7.2f}   {r['ratio'] - 1:+8.2%}"
                )
        if (root / "document-holds.csv").exists():
            print("\nNo possible decode hold      slack ms   retained    ref    GB10    change")
            for n, t, ms, count, a, b in turn_summary.sensitivity(records, read(root, "document-holds")):
                print(
                    f"{n:>10,} T={t:g}             {ms:>7}     {count:>4}   {a:7.2f} {b:7.2f}   {b / a - 1:+8.2%}"
                )
    if (root / "longctx.csv").exists():
        print_long_context(read(root, "longctx"))
    if (root / "retrieval-first.csv").exists():
        print_lookups(root)
    if (root / "opening.csv").exists():
        print(
            "\nOpening comparisons           region      rows       KL   median KL    max KL       TV     top 1"
        )
        for s in layers.opening(read(root, "opening")):
            print(
                f"{s['reference']:>7} vs {s['candidate']:<12}   {s['region']:<9} {s['positions']:>4}    {s['kl']:7.5f}   {s['median_kl']:7.5f}   {s['max_kl']:7.5f}  {s['tv']:7.5f}   {s['same_top1'] / s['positions']:6.2%}"
            )
    if (root / "aligned.csv").exists():
        print_aligned(read(root, "aligned"))
    if (root / "inkqc.csv").exists():
        print("\nInkQC")
        quality(read(root, "inkqc"), read(root, "inkqc-items"))


if __name__ == "__main__":
    main()
