"""Replay a speedbench longctx run that used chat usage for calibration.

The reference endpoint has no /tokenize. Its original prompts can be
reconstructed from the recorded salt, seed, calibration request token
counts and benchmark version. Keep the client and decode timing rules.
This is a paired diagnostic, separate from official longctx runs.
"""

import argparse
import hashlib
import json
import os
import statistics
import sys
import time
from pathlib import Path

from speedbench import longdoc, run
from speedbench.load import common_args, gmean_ci, make_arm


def cases(doc, calibration):
    s = doc["settings"]
    if s["calibration"] != "chat usage" or s["effort"] != "low":
        raise ValueError("expected low effort and chat usage calibration")
    n = len(longdoc.document(24000, seed=99)) - len(longdoc.document(2000, seed=99))
    cpt = n / (calibration[0] - calibration[1])
    if abs(cpt - s["chars_per_token"]) > 0.000051:
        raise ValueError("calibration mismatch")
    for r in doc["requests"]:
        assert r["ok"] and r["tokenized"] is None
        rep = r["rep"]
        q = longdoc.QUESTIONS
        cold = q[rep % len(q)]
        question = cold if r["kind"] == "cold" else q[(rep + 3) % len(q)]
        ctx = r["context"]
        text = longdoc.document(
            max(200, int(ctx * cpt) - len(cold) - 16), seed=rep, salt=f"{s['salt_nonce']}-{ctx}-{rep}"
        )
        yield r, longdoc.messages(text, question)


def main(a):
    source = json.loads(a.reference.read_text())
    if a.check:
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "chat"))
        from inkling import Codec

        c = Codec(os.environ["INKLING_SNAPSHOT"])
        for r, msg in cases(source, a.calibration):
            count = len(c.render(dict(messages=msg, reasoning_effort="low")))
            print(r["context"], r["rep"], r["kind"], r["prompt_tokens"], count)
            if count != r["prompt_tokens"]:
                raise ValueError("prompt count mismatch")
        return
    a.t0 = time.time()
    arm, _ = make_arm(a, "longctx")
    a.warmup_prefill = source["settings"]["warmup_prefill"]
    run.prepare(arm, a, (), cpt=source["settings"]["chars_per_token"])
    out = []
    for r, msg in cases(source, a.calibration):
        actual = run.derive(run.one(arm, dict(messages=msg), a, r["max_tokens"]))
        for k in ("text", "t_send", "chunks"):
            actual.pop(k, None)
        if not actual["ok"] or actual["prompt_tokens"] != r["prompt_tokens"]:
            raise ValueError(f"expected {r['prompt_tokens']} tokens, got {actual}")
        actual.update(
            context=r["context"],
            kind=r["kind"],
            rep=r["rep"],
            prompt_sha256=hashlib.sha256(msg[0]["content"].encode()).hexdigest(),
            reference_tok_s=r["tok_s"],
        )
        out.append(actual)
        print(
            r["context"],
            r["rep"],
            r["kind"],
            actual["prompt_tokens"],
            round(actual["ttft_s"], 3),
            actual.get("tok_s"),
            flush=True,
        )
    table = {}
    for n in source["settings"]["contexts"]:
        rows = [r for r in out if r["context"] == n]
        speed = [r for r in rows if r.get("valid_decode")]
        table[n] = dict(
            decode=gmean_ci([r["tok_s"] for r in speed]),
            reference=gmean_ci([r["reference_tok_s"] for r in speed]),
            ratio=gmean_ci([r["tok_s"] / r["reference_tok_s"] for r in speed]),
            ttft={
                k: statistics.median(r["ttft_s"] for r in rows if r["kind"] == k)
                for k in ("cold", "cached")
            },
        )
    print(json.dumps(table, indent=2))
    Path(a.out).write_text(
        json.dumps(
            dict(
                reference=a.reference.name,
                settings=source["settings"],
                calibration=a.calibration,
                table=table,
                requests=out,
            ),
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    common_args(p, "paired-long")
    p.add_argument("--reference", type=Path, required=True)
    p.add_argument("--calibration", nargs=2, type=int, required=True, metavar=("LARGE", "SMALL"))
    p.add_argument("--check", action="store_true")
    main(p.parse_args())
