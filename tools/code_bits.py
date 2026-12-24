"""How many bits do the NVFP4 expert codes need?

Reads the packed E2M1 codes of layers 0 to 19 from the checkpoint and reports, per
layer and pooled: the entropy of the 16 codes and of their magnitudes, the entropy
given the block's scale, the position in the 16-weight block or the left neighbor,
the mean length of a Huffman code, and the size a layout of short codes plus
escapes would reach on the tiles the products read (16 outputs by 64 inputs, 512
bytes of codes and 48 bytes of packed scales).

Layouts, in bits per weight including all side information:
  seven   3-bit codes for seven symbols, the eighth marks an escape, 4-bit values
  tiled   the same with the seven symbols chosen per tile (32-bit table)
  eight   3-bit codes for eight symbols, escapes as a 10-bit position and 3 bits
  sign    a sign bit, 2-bit codes for three magnitudes and a marker, 3-bit values
Escape lists have variable length, so each tile carries a 32-bit offset and its
list is padded to a word. `slot` gives every tile of a layer the same capacity and
rereads the original 512 bytes when a tile overflows, as planes.cuh does for BF16.
"""

import argparse
import heapq
import json
import mmap
import struct

import numpy as np

TILE = 1024
RAW = 512 * 8
SCALES = 48 * 8


def entropy(count, axis=-1):
    total = count.sum(axis=axis, keepdims=True)
    p = count / np.maximum(total, 1)
    return -(p * np.log2(np.where(p > 0, p, 1))).sum(axis=axis)


def conditional(joint):
    """Entropy of the last axis given the first, from joint counts."""
    return float((entropy(joint) * joint.sum(1)).sum() / joint.sum())


def huffman(count):
    heap = [(int(c), i, (i,)) for i, c in enumerate(count) if c]
    size = np.zeros(len(count))
    heapq.heapify(heap)
    while len(heap) > 1:
        a, b = heapq.heappop(heap), heapq.heappop(heap)
        for s in a[2] + b[2]:
            size[s] += 1
        heapq.heappush(heap, (a[0] + b[0], a[1], a[2] + b[2]))
    return float((size * count).sum() / count.sum())


def words(bits):
    return np.ceil(bits / 32) * 32


def streamed(base, escapes, width, header):
    """Mean bits per weight with an offset per tile and a word-padded list."""
    return float((base + header + 32 + words(escapes * width)).mean() / TILE)


def slotted(base, escapes, width, header):
    """Best equal-size slot; an overflowing tile also reads its original."""
    best = 1e9
    for cap in np.unique(np.quantile(escapes, np.linspace(0.5, 1, 26))):
        size = base + header + words(cap * width)
        best = min(best, (size + RAW * (escapes > cap).mean()) / TILE)
    return float(best)


def layouts(tiles):
    """tiles: counts of the 16 codes in each tile."""
    total = tiles.sum(0)
    order = np.argsort(-total)
    seven = TILE - tiles[:, order[:7]].sum(1)
    eight = TILE - tiles[:, order[:8]].sum(1)
    own = TILE - np.sort(tiles, 1)[:, -7:].sum(1)
    mags = tiles[:, :8] + tiles[:, 8:]
    three = TILE - mags[:, np.argsort(-mags.sum(0))[:3]].sum(1)
    out = {}
    for name, esc, width, header in [
        ("seven", seven, 4, 0),
        ("tiled", own, 4, 32),
        ("eight", eight, 13, 0),
        ("sign", three, 3, 0),
    ]:
        out[name] = streamed(3 * TILE, esc, width, header)
        out[name + "-slot"] = slotted(3 * TILE, esc, width, header)
        out[name + "-escaped"] = float(esc.mean() / TILE)
    return out


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("checkpoint")
    parser.add_argument("--experts", type=int, default=8)
    args = parser.parse_args()
    with open(args.checkpoint, "rb") as f:
        data = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
    size = struct.unpack("<Q", data[:8])[0]
    header = json.loads(data[8 : 8 + size])

    def tensor(name):
        info = header[name]
        start, stop = info["data_offsets"]
        return np.frombuffer(data, np.uint8, stop - start, 8 + size + start).reshape(info["shape"])

    picked = [(2 * i + 1) * 128 // (2 * args.experts) for i in range(args.experts)]
    names = ["seven", "tiled", "eight", "sign"]
    print(f"experts {picked}, bits per weight")
    print(
        "layer H(code) H(mag) H(sign) H|scale H|place H|left huffman "
        + " ".join(f"{n} {n}-slot" for n in names)
        + " H(scale)"
    )
    every, pooled = [], np.zeros(16)
    joint_all = np.zeros((256, 16))
    for layer in range(20):
        count = np.zeros(16)
        by_scale, by_place, by_left = np.zeros((256, 16)), np.zeros((16, 16)), np.zeros((16, 16))
        levels, tiles = np.zeros(256), []
        for part in ["w13_weight", "w2_weight"]:
            base = f"model.llm.layers.{layer}.mlp.experts.{part}"
            weight, scale = tensor(base), tensor(base + "_scale")
            for e in picked:
                w = weight[e]
                code = np.empty((w.shape[0], w.shape[1] * 2), np.uint8)
                code[:, 0::2], code[:, 1::2] = w & 15, w >> 4
                s = scale[e]
                rows, cols = code.shape
                index = np.arange(rows)[:, None] // 16 * (cols // 64) + np.arange(cols)[None] // 64
                n = rows // 16 * (cols // 64)
                tiles.append(np.bincount((index * 16 + code).ravel(), minlength=n * 16).reshape(n, 16))
                count += tiles[-1].sum(0)
                key = np.repeat(s, 16, axis=1).astype(np.int64) * 16 + code
                by_scale += np.bincount(key.ravel(), minlength=4096).reshape(256, 16)
                key = (np.arange(cols) % 16)[None] * 16 + code
                by_place += np.bincount(key.ravel(), minlength=256).reshape(16, 16)
                key = code[:, :-1].astype(np.int64) * 16 + code[:, 1:]
                by_left += np.bincount(key.ravel(), minlength=256).reshape(16, 16)
                levels += np.bincount(s.ravel(), minlength=256)
        tiles = np.concatenate(tiles)
        got = layouts(tiles)
        row = [
            float(entropy(count)),
            float(entropy(count[:8] + count[8:])),
            float(entropy(np.array([count[:8].sum(), count[8:].sum()]))),
            conditional(by_scale),
            conditional(by_place),
            conditional(by_left),
            huffman(count),
        ]
        row += [got[n + s] for n in names for s in ["", "-slot"]] + [float(entropy(levels))]
        every.append(row + [got[n + "-escaped"] for n in names])
        pooled += count
        joint_all += by_scale
        print(f"{layer:5d} " + " ".join(f"{v:.3f}" for v in row), flush=True)
    mean = np.mean(every, 0)
    print(" mean " + " ".join(f"{v:.3f}" for v in mean[:-4]))
    print("codes 0-15, percent: " + " ".join(f"{100 * v / pooled.sum():.2f}" for v in pooled))
    print("escaped share: " + " ".join(f"{n} {v:.3f}" for n, v in zip(names, mean[-4:], strict=True)))
    now = RAW + SCALES
    for name, bits in [("entropy", mean[0]), ("huffman", mean[6])] + [
        (n + s, mean[7 + 2 * i + j]) for i, n in enumerate(names) for j, s in enumerate(["", "-slot"])
    ]:
        saved = 1 - (bits * TILE + SCALES) / now
        print(
            f"{name:11s} {bits:.3f} bits, codes {100 * (1 - bits / 4):+.1f}%, codes and scales {100 * saved:+.1f}%"
        )


if __name__ == "__main__":
    main()
