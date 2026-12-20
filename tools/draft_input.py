"""Prepare matched greedy reply trajectories for the draft_probe example."""

import argparse
import json
import os
from pathlib import Path

from mixed import TASKS
from replies import read_prefix
from tokenizers import Tokenizer


def main(args):
    tok = Tokenizer.from_file(str(Path(os.environ["INKLING_SNAPSHOT"]) / "tokenizer.json"))
    tok.encode_special_tokens = True
    for i, report in enumerate(args.reports):
        data = list(map(json.loads, report.read_text().splitlines()))
        ids = read_prefix(args.image, data)
        if i == 0:
            print(*ids)
        if not any(r["event"] == "config" and r["temp"] == 0 for r in data):
            raise ValueError("use a greedy run")
        for r in data:
            if r["event"] != "reply" or r["base"] != len(ids):
                continue
            q = tok.encode("\n\n---\n\n" + TASKS[r["task"]], add_special_tokens=False).ids + [200010]
            if len(q) + len(ids) != r["ctx"]:
                raise ValueError("inconsistent prompt length")
            key = f"{i}-{r['seed']}-{r['task']}"
            print(key, len(q), *q, *r["ids"][: args.tokens])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("image", type=Path)
    p.add_argument("reports", type=Path, nargs="+")
    p.add_argument("--tokens", type=int, default=256)
    main(p.parse_args())
