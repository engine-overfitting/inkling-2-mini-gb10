"""How sensitive is the start of a fresh conversation to arithmetic?

Use the comparison binary from scripts/compare-layers. Workers run one at
a time, on the same token IDs. Store per-position metrics, not the logits.
"""

import argparse
import csv
import hashlib
import json
import os
import statistics as st
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from compare import distribution
from layers import ANSWER_ROWS

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "chat"))
from inkling import EOS, ROLES, Codec

START = [
    200002,
    200004,
    34182,
    279,
    154554,
    150628,
    25,
    220,
    15,
    13,
    17,
    200010,
    200000,
    200004,
    32269,
    0,
    200010,
]
V = 200058


def transcript(codec):
    turns = [
        ("user", "Hello!"),
        ("assistant", "Hi! How can I help you today?"),
        (
            "user",
            "I need a short, friendly note for my neighbors about some noisy work in my apartment. The contractor will replace two windows on Wednesday. They'll be here from nine to noon. Please ask people to keep the landing clear.",
        ),
        (
            "assistant",
            "Hi neighbors,\n\nOn Wednesday between 9 a.m. and noon, a contractor will be replacing two of my windows. There may be a little drilling and hammering. Would you mind keeping the landing clear for the crew? Thanks for your patience.\n\nAll the best,\nYour upstairs neighbor",
        ),
        ("user", "Can you give me a Chinese version as well?"),
        (
            "assistant",
            "邻居们好！\n\n这周三上午九点到中午十二点，师傅要来我家换两扇窗户。施工时可能会有些敲打和电钻的声音。也请大家把楼梯平台上的物品暂时挪开，方便师傅搬运。谢谢大家的理解与配合！\n\n楼上的邻居",
        ),
        (
            "user",
            "Now list the two details the contractor needs to confirm, and give me one sentence to send if the date changes.",
        ),
        (
            "assistant",
            "Ask the contractor to confirm the date and the expected work hours. If the date changes, you could say: 'Our window replacement has moved to Friday morning, and the landing can stay as usual on Wednesday.'",
        ),
    ]
    ids = codec.render(dict(messages=[dict(role=r, content=c) for r, c in turns], reasoning_effort="low"))
    if ids[:17] != START or len(ids) < 273:
        raise ValueError("unexpected prompt framing")
    # Classify a prediction by the role of the following ID. Shift back
    # one for the start of each reply, through the row predicting EOS.
    reply_rows = set()
    active = False
    for j, token in enumerate(ids[:273]):
        if token == ROLES["assistant"]:
            active = True
        if active and j > 17:
            reply_rows.add(j - 1)
        if token == EOS:
            active = False
    if reply_rows != ANSWER_ROWS:
        raise ValueError("assistant prediction rows have changed")
    return ids[:273]


def chunks(ids, step):
    if step == 1:
        sizes = [1] * len(ids)
    else:
        sizes = [8, 9] + [8] * 32
    start = 0
    for n in sizes:
        take = min(8, n)
        yield start + n - take, take, ids[start : start + n]
        start += n
    if start != len(ids):
        raise ValueError("incomplete input plan")


def plan(ids, step):
    return "".join(f"@{i:04} {rows} " + " ".join(map(str, t)) + "\n" for i, rows, t in chunks(ids, step))


def matrix(path, offset, count, step):
    if step == 1:
        return np.concatenate(
            [np.fromfile(path / f"@{i:04}.f32", "<f4") for i in range(offset, offset + count)]
        ).reshape(count, V)
    return np.fromfile(path / f"@{offset:04}.f32", "<f4").reshape(count, V)


def cases():
    for step in (1, 8):
        yield f"port{step}", step, "port"
        yield f"wide{step}", step, "wide"
        yield f"noise{step}", step, "noise"
    yield "overfitting8", 8, "overfitting"


def capture(worker, control, path, out, ids):
    script = Path(__file__).resolve().parents[1] / "scripts" / "profile.sh"
    for name, step, mode in cases():
        env = {k: v for k, v in os.environ.items() if not k.startswith(("GB10_", "INKLING_"))}
        env.update(
            INKLING_SNAPSHOT=os.environ["INKLING_SNAPSHOT"],
            INKLING_SCANM="0",
            INKLING_WEIGHT_READ="buffered,4,32",
            GB10_CAP="65536",
            GB10_GREEDY_SCREEN="0",
            GB10_GUARD="0",
        )
        cmd = [control]
        if mode != "port":
            cmd = [worker, "--probe"]
            if mode == "overfitting":
                env["GB10_PROFILE"] = "overfitting"
                cmd = ["bash", "-ec", 'source "$1"; exec "$2" --probe', "bash", script, worker]
            else:
                env.update(
                    GB10_BF16_KV="1",
                    GB10_DENSE="16",
                    GB10_MX="8",
                    GB10_HEAD="16",
                    GB10_PERTURB=str(int(mode == "noise")),
                )
        arm = path / name
        arm.mkdir()
        print(name, flush=True)
        with (out / f"{name}.log").open("x") as log:
            subprocess.run(
                cmd,
                cwd=arm,
                env=env,
                input=plan(ids, step),
                text=True,
                stdout=log,
                stderr=subprocess.STDOUT,
                check=True,
            )


def comparisons(path, ids):
    # 8 is left out in the original probe. The second block consumes
    # nine IDs but only requests the last eight logits.
    pairs = [
        ("port1", "wide1"),
        ("wide1", "noise1"),
        ("port8", "wide8"),
        ("wide8", "noise8"),
        ("port1", "port8"),
        ("wide1", "wide8"),
        ("wide8", "overfitting8"),
    ]
    for offset, n, _ in chunks(ids, 8):
        matrices = {name: matrix(path / name, offset, n, step) for name, step, _ in cases()}
        for a, b in pairs:
            for j in range(n):
                dist = distribution(matrices[a][j], matrices[b][j])
                yield dict(
                    reference=a,
                    candidate=b,
                    position=offset + j,
                    kl=dist["kl"],
                    tv=dist["tv"],
                    top1=int(dist["top1"]),
                )


def report(rows):
    table = {}
    for r in rows:
        i = r["position"]
        part = "first" if i < 8 else "second" if i < 17 else "continuation"
        table.setdefault((r["reference"], r["candidate"], part), []).append(r)
    for (a, b, part), group in table.items():
        yield dict(
            reference=a,
            candidate=b,
            block=part,
            positions=len(group),
            same_top1=sum(r["top1"] for r in group),
            kl=st.mean(r["kl"] for r in group),
            tv=st.mean(r["tv"] for r in group),
            max_kl=max(r["kl"] for r in group),
        )


def save(output, rows):
    with output.open("x", newline="") as f:
        w = csv.DictWriter(f, fieldnames=tuple(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("reference", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument(
        "--worker",
        type=Path,
        default=Path(os.environ.get("INKLING_BIN", "runtime/target/release/inkling-gb10")),
    )
    p.add_argument("--plan", action="store_true")
    a = p.parse_args()
    ids = transcript(Codec(os.environ["INKLING_SNAPSHOT"]))
    config = dict(
        tokens=len(ids), plans={n: hashlib.sha256(plan(ids, n).encode()).hexdigest() for n in (1, 8)}
    )
    if a.plan:
        print(json.dumps(config, indent=2))
        return
    a.out.mkdir(mode=0o700)
    for k, f in (("worker", a.worker), ("control", a.reference)):
        config[k] = hashlib.sha256(f.read_bytes()).hexdigest()
    (a.out / "settings.json").write_text(json.dumps(config, indent=2) + "\n")
    with tempfile.TemporaryDirectory(dir=a.out) as d:
        path = Path(d)
        capture(a.worker.resolve(), a.reference.resolve(), path, a.out, ids)
        rows = list(comparisons(path, ids))
        save(a.out / "positions.csv", rows)
        save(a.out / "summary.csv", list(report(rows)))


if __name__ == "__main__":
    main()
