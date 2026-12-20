#pragma once

// Local attention needs only one moving stripe of the 1,024 distances.
// Move it through registers instead of writing the full [n,24,1024] tensor.
// Each row of the 16x16 score tile advances by zero or one input position,
// because consecutive rows belong to the three queries for the same KV head.
// Twenty-four distances therefore suffice for the entire tile.
__global__ void relative_layout(const B* src, B* dst) {
    int i = blockDim.x * blockIdx.x + threadIdx.x;
    int d = i / 16, f = i % 16;
    dst[i] = src[f * 1024 + d];
}

DEV uint4 relative_query(const B* src, int r0, int r1) {
    auto x = reinterpret_cast<const U*>(src) + lane() % 4;
    return {x[r0 * 8], x[r1 * 8], x[r0 * 8 + 4], x[r1 * 8 + 4]};
}

// Return columns [delta + 2*l, delta + 2*l + 1] of an 8-column fragment,
// taking the carry from the next group of eight columns. The offset is
// uniform across a four-lane group and lies in [2,8].
DEV float2 shifted(U a, U b, int delta) {
    int l = lane() % 4;
    int even = delta / 2, odd = (delta + 1) / 2;
    U lo = __shfl_sync(~0u, l < even ? b : a, (l + even) % 4, 4);
    U hi = __shfl_sync(~0u, l < odd ? b : a, (l + odd) % 4, 4);
    return widen(__funnelshift_r(lo, hi, (delta % 2) * 16));
}

DEV void relative_scores(float (&out)[8], const B* table, uint4 a, int origin, int start, int row0,
                         int rows) {
    int g = lane() / 4, l = lane() % 4;
    U sums[3][2];
#pragma unroll
    for (int i = 0; i < 3; i++) {
        int at = (origin + 8 - 8 * i - g) & 1023;
        auto b = reinterpret_cast<const U*>(table) + at * 8 + l;
        float acc[4] = {};
        mma16(acc, a.x, a.y, a.z, a.w, b[0], b[4]);
        sums[i][0] = bpair(acc[0], acc[1]);
        sums[i][1] = bpair(acc[2], acc[3]);
    }
#pragma unroll
    for (int i = 0; i < 2; i++) {
        int gap = 8 + start / 3 - min(rows - 1, row0 + i * 8) / 3;
#pragma unroll
        for (int j = 0; j < 2; j++) {
            auto v = shifted(sums[j][i], sums[j + 1][i], gap);
            out[j * 4 + i * 2] = v.x;
            out[j * 4 + i * 2 + 1] = v.y;
        }
    }
}
