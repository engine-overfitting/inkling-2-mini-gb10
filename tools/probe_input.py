"""Generate --probe inputs for a fixed continuation after an existing saved prefix.

The image stores all but the final token in KV. Replay that last ID as the
first anchor. Supply natural, previously generated IDs in JSON Lines, one
object with an "ids" array per continuation. Never compare sampled continuations
from two numerically different engines as if they were teacher-forced.
"""

import argparse
import json
import struct
from pathlib import Path


def command_lines(image, rows, count, pattern, replay=False):
    with image.open("rb") as f:
        magic, size, digest = struct.unpack("<8sQQ", f.read(24))
        if magic != b"GB10I001" or not 1 <= size <= 1048576:
            raise ValueError("bad prefix image")
        if replay:
            prefix = struct.unpack(f"<{size - 1}i", f.read(4 * (size - 1)))
            expected = 0xCBF29CE484222325
            for token in prefix:
                expected = (expected ^ token) * 0x100000001B3 & 0xFFFFFFFFFFFFFFFF
        else:
            f.seek((size - 1) * 4, 1)
        (last,) = struct.unpack("<i", f.read(4))
        if replay and ((expected ^ last) * 0x100000001B3 & 0xFFFFFFFFFFFFFFFF) != digest:
            raise ValueError("bad token digest")
    path = image.resolve()
    if not replay and any(c.isspace() for c in str(path)):
        raise ValueError("probe input requires an image path without whitespace")
    if count <= 0 or size - 1 + count > 1048576:
        raise ValueError("continuation outside supported context")
    if min(pattern) < 1 or max(pattern) > 16:
        raise ValueError("each call must check 1 to 16 rows")
    data = [last]
    for line in rows:
        record = json.loads(line)
        if "ids" in record:
            data.extend(record["ids"])
        if len(data) >= count:
            break
    if len(data) < count:
        raise ValueError("insufficient calibration tokens")
    if replay:
        for i in range(0, len(prefix), 4096):
            yield "- 0 " + " ".join(map(str, prefix[i : i + 4096]))
    else:
        yield f"mount {path}"
    start = i = 0
    while start < count:
        n = min(count - start, pattern[i % len(pattern)])
        ids = data[start : start + n]
        yield f"@r{start:06d} {n} " + " ".join(map(str, ids))
        start += n
        i += 1


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("image", type=Path)
    p.add_argument("rows", type=Path)
    p.add_argument("--replay", action="store_true", help="ignore saved KV and prefill the source token log")
    p.add_argument("--count", type=int, default=512)
    p.add_argument("--width", nargs="+", type=int, default=[4, 8, 2, 3, 1, 5, 6, 3])
    args = p.parse_args()
    with args.rows.open() as rows:
        for line in command_lines(args.image, rows, args.count, args.width, args.replay):
            print(line)
