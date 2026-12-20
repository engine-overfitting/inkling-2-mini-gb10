"""kinds.py RUN...   per-kind first-reply table for one run per document length.

Each RUN is a directory with replies.jsonl from scripts/first-replies. Prints a Markdown table: one row
per kind of question, one column per length, pooled tokens/s per kind (tokens after the first one divided
by the time from the first to the last token, over all seeds), the balanced rate (harmonic mean over
kinds), and round statistics.
"""

import json
import re
import sys
from collections import defaultdict
from pathlib import Path

ORDER = ["chat", "prose", "code", "summarize", "reasoning", "quote", "extract", "edit"]


def field(key, row):
    # The word boundary keeps rounds= from matching copy_rounds=.
    return float(re.search(r"\b" + key + r"=([\d.]+)", row["info"]).group(1))


def column(run):
    """Return the document length of one run and its statistics."""
    run = Path(run)
    with (run / "replies.jsonl").open() as f:
        rows = [x for x in map(json.loads, f) if x.get("event") == "reply"]
    size = rows[0]["base"]
    kinds = defaultdict(lambda: [0, 0.0])
    for x in rows:
        kinds[x["task"]][0] += x["tokens"] - 1
        kinds[x["task"]][1] += x["s"]
    rate = {k: n / s for k, (n, s) in kinds.items()}
    rounds = sum(field("rounds", x) for x in rows)
    tokens = sum(x["tokens"] - 1 for x in rows)
    ttft = sorted(field("ttft_ms", x) for x in rows)
    log = run / "worker.log"
    return size, dict(
        rate=rate,
        balanced=len(rate) / sum(1 / v for v in rate.values()),
        pooled=tokens / sum(x["s"] for x in rows),
        replies=len(rows),
        text=sum(1 for x in rows if x.get("text_s") is not None),
        stopped=sum(1 for x in rows if "reason=max" not in x["info"]),
        committed=tokens / rounds,
        verify=sum(field("verify_ms", x) for x in rows) / rounds,
        draft=sum(field("draft_ms", x) for x in rows) / rounds,
        ttft=ttft[len(ttft) // 2],
        first_ttft=field("ttft_ms", rows[0]),
        pauses=log.read_text().count("Thermal pause") if log.exists() else None,
        run=run.name,
    )


def table(runs):
    """Yield the Markdown lines, one column per document length."""
    cols = dict(map(column, runs))
    sizes = sorted(cols)
    yield "| kind of text | " + " | ".join(f"{n:,}" for n in sizes) + " |"
    yield "|---|" + "---:|" * len(sizes)
    for k in ORDER:
        if all(k in cols[n]["rate"] for n in sizes):
            yield f"| {k} | " + " | ".join(f"{cols[n]['rate'][k]:.1f}" for n in sizes) + " |"
    for label, key, fmt in [
        ("**balanced** (equal tokens per kind)", "balanced", "**{:.1f}**"),
        ("pooled", "pooled", "{:.2f}"),
        ("committed tokens per round", "committed", "{:.3f}"),
        ("verification ms per round", "verify", "{:.2f}"),
        ("draft ms per round", "draft", "{:.2f}"),
        ("median time to first token, ms", "ttft", "{:.0f}"),
        ("first reply after mount, ms", "first_ttft", "{:.0f}"),
        ("replies", "replies", "{}"),
        ("replies that reached text", "text", "{}"),
        ("replies that ended before the limit", "stopped", "{}"),
        ("thermal pauses", "pauses", "{}"),
        ("run", "run", "{}"),
    ]:
        yield f"| {label} | " + " | ".join(fmt.format(cols[n][key]) for n in sizes) + " |"


if __name__ == "__main__":
    print("\n".join(table(sys.argv[1:])))
