"""Paired, single-stream follow-ups on identical local documents.

This is a separate experiment from speedbench longctx. It uses the
pinned speedbench generators and timing client, a shared tokenizer
and one document per context and replicate. The document questions
run at T=0 and the mixed first-reply tasks at T=1. Both servers get
the same sequence, with the order of the two arms reversed every
request. There is no primer containing the answer to any question.
"""

import argparse
import copy
import hashlib
import json
import os
import statistics as st
import sys
import time
from pathlib import Path
from urllib.parse import urlparse

from mixed import TASKS
from speedbench import longdoc, run
from speedbench.load import common_args, gmean_ci, make_arm

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "chat"))
from inkling import Codec


def document(codec, n, seed, salt):
    text = longdoc.document(n * 5, seed=seed, salt=salt)
    ids = codec.encode(text)
    if len(ids) < n:
        raise ValueError("generated text too short")
    # Drop at most a few bytes to land on a Unicode boundary.
    count = n
    while count > n - 8:
        doc = codec.tok.decode(ids[:count], skip_special_tokens=False)
        if not doc.endswith("\ufffd") and codec.encode(doc) == ids[:count]:
            return doc
        count -= 1
    raise ValueError("could not round-trip the prefix")


def cases(a):
    codec = Codec(os.environ["INKLING_SNAPSHOT"])
    for n in a.contexts:
        for rep in range(a.reps):
            seed = a.first_seed + rep
            salt = f"{a.salt}-{n}-{rep}"
            doc = document(codec, n, seed, salt)
            questions = []
            if "document" in a.suite:
                questions.extend((f"doc-{j}", q, 0.0) for j, q in enumerate(longdoc.QUESTIONS))
            if "mixed" in a.suite:
                questions.extend((k, q, 1.0) for k, q in TASKS.items())
            for j, (name, q, temp) in enumerate(questions):
                msg = longdoc.messages(doc, q)
                ids = codec.render(dict(messages=msg, reasoning_effort=a.effort))
                yield (
                    msg,
                    dict(
                        context=n,
                        rep=rep,
                        question=name,
                        temperature=temp,
                        first=(j == 0),
                        seed=seed if temp else None,
                        prompt_tokens=len(ids),
                        prompt_sha256=hashlib.sha256(msg[0]["content"].encode()).hexdigest(),
                    ),
                )


def summarize(records):
    table = {}
    for n, t in sorted({(r["context"], r["temperature"]) for r in records}):
        rows = [r for r in records if r["context"] == n and r["temperature"] == t]
        valid = [r for r in rows if r["a"]["valid_decode"] and r["b"]["valid_decode"]]

        def arm(k, rows=rows, valid=valid):
            follow = [r[k]["ttft_s"] for r in rows if not r["first"]]
            return dict(
                gmean=gmean_ci([r[k]["tok_s"] for r in valid]),
                harmonic=st.harmonic_mean(r[k]["tok_s"] for r in valid) if valid else None,
                median_follow_s=st.median(follow) if follow else None,
                cold_s=[r[k]["ttft_s"] for r in rows if r["first"]],
                cached=[r[k].get("cached_tokens") for r in rows],
            )

        table[f"{n}@{t:g}"] = dict(
            n=len(rows),
            paired=len(valid),
            a=arm("a"),
            b=arm("b"),
            ratio=gmean_ci([r["b"]["tok_s"] / r["a"]["tok_s"] for r in valid]),
            wins=sum(r["b"]["tok_s"] > r["a"]["tok_s"] for r in valid),
        )
    return table


def main(a):
    if a.check:
        for _, spec in cases(a):
            print(json.dumps(spec), flush=True)
        return
    # Local arms need no authorization headers. Make the unknown-boundary
    # timing fallback identical on both sides.
    if any(urlparse(url).hostname not in ("127.0.0.1", "localhost", "::1") for url in [a.url, a.against]):
        raise ValueError("use loopback addresses")
    if not a.out:
        raise ValueError("pass --out")
    a.api_key_env = ""
    a.no_continuous_usage = True
    a.t0 = time.time()
    alt = copy.copy(a)
    alt.label, alt.model, alt.url = a.other_label, a.other_model, a.against
    arms = {"a": make_arm(alt, "longctx")[0], "b": make_arm(a, "longctx")[0]}
    output = Path(a.out)
    result = dict(
        arms={k: dict(label=v.label, model=v.model, url=v.url) for k, v in arms.items()},
        settings={
            k: getattr(a, k)
            for k in (
                "contexts",
                "reps",
                "first_seed",
                "salt",
                "effort",
                "tokens",
                "no_continuous_usage",
                "suite",
                "warmup",
                "warmup_prefill",
            )
        },
        requests=[],
    )
    with output.with_suffix(".jsonl").open("x") as stream:
        for arm in arms.values():
            run.prepare(arm, a, (), cpt=3.25)
        for j, (messages, row) in enumerate(cases(a)):
            row["order"] = "ab" if j % 2 == 0 else "ba"
            for k in row["order"]:
                a.temperature = row["temperature"]
                r = run.derive(run.one(arms[k], dict(messages=messages), a, a.tokens, seed=row["seed"]))
                for key in ("text", "t_send", "chunks"):
                    r.pop(key, None)
                if not r["ok"] or r["prompt_tokens"] != row["prompt_tokens"]:
                    raise ValueError(
                        f"wrong prompt length or failure in {k}, expected {row['prompt_tokens']}, got {r}"
                    )
                row[k] = r
            print(json.dumps(row), file=stream, flush=True)
            print(
                row["context"],
                row["rep"],
                row["question"],
                row["prompt_tokens"],
                row["order"],
                [round(row[k]["tok_s"] or 0, 2) for k in "ab"],
                flush=True,
            )
            result["requests"].append(row)
    result["table"] = summarize(result["requests"])
    output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result["table"], indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    common_args(p, "long-pair")
    p.add_argument("--against", default="http://127.0.0.1:8843")
    p.add_argument("--other-label", default="reference")
    p.add_argument("--other-model", default="inkling-2-mini")
    p.add_argument("--contexts", type=int, nargs="+", default=[32768, 131072])
    p.add_argument("--tokens", type=int, default=256)
    p.add_argument("--reps", type=int, default=1)
    p.add_argument("--first-seed", type=int, default=193)
    p.add_argument("--salt", default="fresh")
    p.add_argument("--warmup-prefill", type=int, default=32768)
    p.add_argument("--suite", choices=["document", "mixed"], nargs="+", default=["document", "mixed"])
    p.add_argument("--check", action="store_true", help="local token counts only")
    main(p.parse_args())
