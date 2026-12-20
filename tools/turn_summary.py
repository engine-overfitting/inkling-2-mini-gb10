"""Cross-check continuous chat, drafter controls and traced verification rounds.

Speeds here are decode rates. The time to first content is a separate
measurement and can be missing in a truncated response.
"""

import math
import statistics as st
from itertools import product


def conversation(rows, sizes):
    """The session appends each new user turn after the last committed reply."""
    if [(int(r["prefix"]), int(r["turn"])) for r in rows] != list(product(sizes, range(1, 5))):
        raise ValueError("missing, repeated or out-of-order turns")
    for n in sizes:
        end = n
        text = []
        trials = [r for r in rows if int(r["prefix"]) == n]
        for i, r in enumerate(trials):
            prompt, used, total = (int(r[k]) for k in ("prompt_tokens", "reused", "output"))
            if int(r["seed"]) != 47 + i or not end < prompt <= 1048576 - 512 or not 1 < total <= 512:
                raise ValueError("invalid turn or budget")
            if not 0 <= used < prompt or (i and used != end - 1):
                raise ValueError("conversation prefix was recomputed or overwritten")
            if r["reason"] != "eos" and (r["reason"] != "max" or total < 512):
                raise ValueError("unexpected stop in conversation")
            end = prompt + total
            first, stream, wall, rate = (float(r[k]) for k in ("first_s", "stream_s", "wall_s", "tok_s"))
            if (
                not 0 < first < wall < math.inf
                or not 0 < stream <= wall - first + 1e-7
                or not math.isclose(rate * stream, total - 1, rel_tol=1e-6)
            ):
                raise ValueError("inconsistent conversation clocks")
            visible, thought = int(r["visible"]), int(r["thought"])
            if min(visible, thought) < 0 or visible + thought > total:
                raise ValueError("inconsistent conversation channel counts")
            if r["text_s"]:
                latency = float(r["text_s"])
                if not first <= latency <= wall or not visible:
                    raise ValueError("invalid conversation text time")
                text.append(latency)
            if (i < 3 and r["recall"]) or (i == 3 and r["recall"] not in ("True", "False")):
                raise ValueError("only the fourth turn tests recall")
        yield (
            n,
            sum(int(r["output"]) - 1 for r in trials) / sum(float(r["stream_s"]) for r in trials),
            len(text),
            st.median(text) if text else None,
            sum(float(r["wall_s"]) for r in trials),
            trials[-1]["recall"],
        )


def branches(rows):
    """Check token digests and cache counters for the two HTTP branch policies."""
    cases = list(product(("tail", "message"), range(4)))
    if [(r["mode"], int(r["index"])) for r in rows] != cases:
        raise ValueError("missing or repeated branch")
    prompts, outputs, first = [], [], {"tail": [], "message": []}
    for (mode, i), r in zip(cases, rows, strict=True):
        for key in ("sha", "output"):
            if len(r[key]) != 64 or set(r[key]) - set("0123456789abcdef"):
                raise ValueError("invalid digest")
        if (int(r["boundary"]), int(r["prompt"]), int(r["returned"])) != (34458, 35338, 8):
            raise ValueError("unexpected branch lengths")
        cached = 34457 if (mode == "message" and i) else 0
        if int(r["cached"]) != cached:
            raise ValueError("unexpected branch reuse")
        t = float(r["first_s"])
        if not 0 < t <= float(r["total_s"]) < math.inf:
            raise ValueError("invalid first event")
        prompts.append(r["sha"])
        outputs.append(r["output"])
        if i:
            first[mode].append(t)
    if prompts[:4] != prompts[4:] or len(set(prompts)) != 4:
        raise ValueError("unmatched branch prompts")
    return dict(
        equal_outputs=sum(a == b for a, b in zip(outputs[:4], outputs[4:], strict=True)),
        tail=st.median(first["tail"]),
        message=st.median(first["message"]),
    )


def kernels(rows):
    """Short learned-draft trace with one grouped expert pair per target visit."""
    times = {}
    groups = None
    for r in rows:
        n, count = int(r["groups"]), int(r["calls"])
        us, name = float(r["total_us"]), r["kernel"]
        if r["unit"] != "round" or n < 1 or count < 1 or not 0 < us < math.inf:
            raise ValueError("invalid kernel duration or count")
        if name in times or groups not in (None, n):
            raise ValueError("inconsistent kernel groups")
        groups = n
        times[name] = (count, us)
    if (
        not groups
        or times.get("start_block", (0,))[0] != groups
        or times.get("multiply", (0,))[0] != 96 * groups
    ):
        raise ValueError("incomplete draft or target trace")
    total = sum(t for _, t in times.values())
    for name, (count, us) in sorted(times.items(), key=lambda item: -item[1][1]):
        yield name, count / groups, us / (1000 * groups), us / total


def document_costs(rows):
    """Normalize the worker timers by the rounds that contributed to them."""
    groups = {}
    for r in rows:
        initial, rounds, proposed, accepted, copied = (
            int(r["worker_" + k]) for k in ("initial", "rounds", "sub", "accepted", "copy_rounds")
        )
        n = int(r["gb10_completion_tokens"])
        # Two accepted role/channel proposals plus one target ID in the prefill.
        if initial != 3 or n != 256 or rounds + accepted != n or not 2 <= accepted <= proposed:
            raise ValueError("document reply or proposal counts changed")
        draft, verify, rest = (float(r["worker_" + k]) for k in ("draft_ms", "verify_ms", "rest_ms"))
        if not 0 < draft < draft + verify <= rest + 0.02 < math.inf or not 0 <= copied < rounds:
            raise ValueError("invalid worker timers or copy count")
        group = groups.setdefault((int(r["context"]), float(r["temperature"])), [])
        group.append((n - initial, rounds - 1, accepted - 2, proposed - 2, draft, verify, copied))
    for key, trials in sorted(groups.items()):
        tokens, steps, hits, offers, draft, verify, copied = map(sum, zip(*trials, strict=True))
        if not steps or not offers:
            raise ValueError("no document proposals")
        yield *key, steps, tokens / steps, hits / offers, draft / steps, verify / steps, copied


def proposals(rows, tasks):
    """Check that trials use the same questions and count only verified tokens."""
    arms = ("none", "dspark", "dflash2")
    index = {(int(r["temperature"]), r["drafter"], r["task"]): r for r in rows}
    if len(index) != len(rows) or set(index) != set(product((0, 1), arms, tasks)):
        raise ValueError("drafter comparison grid mismatch")
    for temp, arm in product((0, 1), arms):
        trials = [index[temp, arm, t] for t in tasks]
        for r in trials:
            if int(r["prefix"]) != 4096 or int(r["seed"]) != 67:
                raise ValueError("changed proposal trial")
            total, rounds, candidates, accepted, copy, extended = (
                int(r[k])
                for k in ("completion", "rounds", "proposed", "accepted", "copy_rounds", "extended")
            )
            if not (
                1 < total <= 160
                and 0 < rounds == total - 1 - accepted
                and 0 <= accepted <= candidates <= 15 * rounds
                and 0 <= copy <= rounds
                and 0 <= extended <= rounds
                and (arm != "none" or not candidates)
            ):
                raise ValueError("invalid proposal counts")
            ttft, s, rate, draft, verify = (
                float(r[k]) for k in ("ttft_ms", "decode_s", "tok_s", "draft_ms", "verify_ms")
            )
            if (
                not 0 < ttft < math.inf
                or not 0 < s < math.inf
                or not 0 <= draft < math.inf
                or not 0 < verify < math.inf
                or not math.isclose(s * rate, total - 1, rel_tol=1e-6)
            ):
                raise ValueError("invalid drafter timing")
        rounds = sum(int(r["rounds"]) for r in trials)
        yield (
            temp,
            arm,
            st.harmonic_mean(float(r["tok_s"]) for r in trials),
            sum(int(r["completion"]) - 1 for r in trials) / rounds,
            sum(float(r["draft_ms"]) for r in trials) / rounds,
            sum(float(r["verify_ms"]) for r in trials) / rounds,
        )


def traffic(rows, sizes):
    """Merge the width bins by round count. Milliseconds assume a 231 GB/s read rate."""
    k = {(int(r["prefix"]), int(r["width"])) for r in rows}
    if {n for n, _ in k} != set(sizes) or len(k) != len(rows):
        raise ValueError("incomplete traffic grid")
    for n in sizes:
        group = [r for r in rows if int(r["prefix"]) == n]
        for r in group:
            width, count, avg = int(r["width"]), int(r["rounds"]), float(r["commit"])
            if (
                not 1 <= avg <= width <= 16
                or count < 1
                or not math.isclose(round(avg * count), avg * count, abs_tol=1e-5)
            ):
                raise ValueError("invalid verification group")
            floor, verify, draft, extra = (float(r[k]) for k in ("floor", "verify", "draft", "excess"))
            parts = [float(r[k]) for k in ("FP4", "MX", "dense", "controls", "head", "KV")]
            if (
                not all(0 < x < math.inf for x in [*parts, verify])
                or not 0 <= draft < math.inf
                or not math.isclose(sum(parts), floor, abs_tol=1e-6)
                or not math.isclose(verify - floor, extra, abs_tol=1e-6)
            ):
                raise ValueError("invalid verifier cost model")
        count = sum(int(r["rounds"]) for r in group)

        def mean(key, group=group, count=count):
            return sum(float(r[key]) * int(r["rounds"]) for r in group) / count

        if not math.isclose(mean("commit") * count, 4 * 159, abs_tol=1e-5):
            raise ValueError("missing verified reply tokens")
        yield (n, count, mean("width"), mean("commit"), mean("floor"), mean("verify"), mean("draft"))


def cumulative(rows):
    """Observed waiting time for first one, two, ... fourteen requests per document.

    Keep complete request times. No time is imputed to a cache hit or subtracted
    for a thermal hold. Each document gets the same weight.
    """
    order = [f"doc-{i}" for i in range(6)] + [
        "chat",
        "prose",
        "code",
        "reasoning",
        "summarize",
        "extract",
        "quote",
        "edit",
    ]
    columns = ("reference", "gb10")
    documents = {}
    for r in rows:
        key = int(r["context"]), r["name"], int(r["rep"])
        record = documents.setdefault(key, [])
        if len(record) >= len(order) or r["question"] != order[len(record)]:
            raise ValueError("document question out of order")
        totals = {}
        for side in columns:
            delay, decode, total = (float(r[f"{side}_{k}_s"]) for k in ("ttft", "decode", "total"))
            hit = int(r[side + "_cached_tokens"])
            if (
                not 0 < delay < delay + decode <= total + 1e-6
                or not math.isfinite(total)
                or not 0 <= hit < int(r["prompt_tokens"])
            ):
                raise ValueError("invalid document turnaround time or reuse")
            totals[side] = (record[-1][side] if record else 0) + total
        record.append(totals)
    if not documents or any(len(d) != len(order) for d in documents.values()):
        raise ValueError("incomplete question sequence")
    for n in sorted({k[0] for k in documents}):
        series = [d for (size, _, _), d in documents.items() if size == n]
        for i, question in enumerate(order):
            a, b = (st.mean(d[i][side] for d in series) for side in columns)
            wins = sum(d[i]["gb10"] < d[i]["reference"] for d in series)
            yield dict(
                context=n,
                requests=i + 1,
                task=question,
                docs=len(series),
                reference_s=a,
                gb10_s=b,
                ratio=b / a,
                earlier=wins,
            )


def sensitivity(rows, checks):
    """Pool within the same size, temperature and timing allowance only."""
    coverage = {}
    for r in rows:
        key = r["name"], int(r["context"]), float(r["temperature"])
        coverage[key] = coverage.get(key, 0) + 1
    groups = {}
    seen = set()
    for r in checks:
        k = r["name"], int(r["context"]), float(r["temperature"])
        ms = int(r["allowance_ms"])
        clear, pairs, a, b = (int(r[x]) for x in ("retained", "pairs", "reference_exposed", "gb10_exposed"))
        if (
            coverage.get(k) != pairs
            or ms not in (50, 200)
            or (k, ms) in seen
            or not 0 <= clear <= pairs
            or min(a, b) < 0
            or not max(a, b) <= pairs - clear <= a + b
        ):
            raise ValueError("inconsistent document timing coverage")
        seen.add((k, ms))
        g = groups.setdefault((*k[1:], ms), [])
        rates = r["reference_tok_s"], r["gb10_tok_s"]
        if clear:
            x, y = map(float, rates)
            if not 0 < min(x, y) <= max(x, y) < math.inf or not math.isfinite(x + y):
                raise ValueError("invalid rate in timing check")
            g.extend([(x, y)] * clear)
        elif any(rates):
            raise ValueError("no retained pairs for reported rates")
    if seen != set(product(coverage, (50, 200))):
        raise ValueError("missing timing check")
    for (n, t, ms), group in sorted(groups.items()):
        if group:
            x, y = map(st.geometric_mean, zip(*group, strict=True))
            yield n, t, ms, len(group), x, y
