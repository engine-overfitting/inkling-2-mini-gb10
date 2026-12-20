#pragma once
#include "base.cuh"

// One 16-token, 16-channel tile. A lane reads its four pairs in a single
// transaction. K feeds Q K^T directly. V needs only four 8 x 8 transposes.
DEV int tile_index(int pos, int f) {
    return (f / 16) * 256 + (pos % 8) * 32 + (f % 8 / 2) * 8 + (f % 16 / 8) * 4 + (pos % 16 / 8) * 2;
}

DEV int tile_base(int h, int pos, int capacity) {
    return (h * capacity + ((pos % capacity) & ~15)) * 128;
}

DEV void put_pair(void* base, int index, bool wide, B x, B y) {
    if (wide) {
        reinterpret_cast<U*>(base)[index / 2] = bpair(float(x), float(y));
    } else {
        reinterpret_cast<unsigned short*>(base)[index / 2] =
            __nv_cvt_float2_to_fp8x2({float(x), float(y)}, __NV_SATFINITE, __NV_E4M3);
    }
}
