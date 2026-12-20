#pragma once

// Each block independently applies two 64 -> 2304 maps to eight rows.
// Retain just the gated blend through the row norm. The sums follow the
// reduction tree of control(), even though MMA interleaves the channels.
DEV float reduce_eight(float a) {
#pragma unroll
    for (int d = 16; d >= 4; d >>= 1) a += __shfl_xor_sync(~0u, a, d);
    return a;
}

__global__ void __launch_bounds__(256)
    blend_eight(const uint4* __restrict__ wg, const uint4* __restrict__ wf, const B* __restrict__ z,
                const float* __restrict__ a, const float* __restrict__ b, const B* __restrict__ scale,
                B* __restrict__ out, int n) {
    __shared__ float partial[8][8];
    int g = lane() / 4, l = lane() % 4;
    int row = 8 * blockIdx.x;
    auto zr = reinterpret_cast<const U*>(z) + min(n - 1, row + g) * 32 + l;
    uint2 x[4];
#pragma unroll
    for (int k = 0; k < 4; k++) x[k] = {zr[k * 8], zr[k * 8 + 4]};
    float energy[4][2] = {}, value[9][4][2];
#pragma unroll
    for (int i = 0; i < 9; i++) {
#pragma unroll
        for (int side = 0; side < 2; side++) {
            int tile = 16 * i + 2 * warp() + side;
            float gain[4] = {}, forget[4] = {};
#pragma unroll
            for (int k = 0; k < 4; k++) {
                int at = (tile * 4 + k) * 32 + lane();
                auto u = wg[at], v = wf[at];
                mma16(gain, u.x, u.y, u.z, u.w, x[k].x, x[k].y);
                mma16(forget, v.x, v.y, v.z, v.w, x[k].x, x[k].y);
            }
#pragma unroll
            for (int j = 0; j < 4; j++) {
                int y = 2 * side + j / 2;
                int r = min(n - 1, row + 2 * l + j % 2);
                int loc = r * D + tile * 16 + g + (j / 2) * 8;
                float v = (1.f - tanh_fast(forget[j])) * a[loc] + tanh_fast(gain[j]) * b[loc];
                value[i][y][j % 2] = v;
                energy[y][j % 2] += v * v;
            }
        }
    }
#pragma unroll
    for (int j = 0; j < 2; j++) {
        float ss = (energy[0][j] + energy[2][j]) + (energy[1][j] + energy[3][j]);
        ss = reduce_eight(ss);
        if (g == 0) partial[l * 2 + j][warp()] = ss;
    }
    __syncthreads();
    float inv[2];
#pragma unroll
    for (int j = 0; j < 2; j++) inv[j] = schnorm(reduce_eight(partial[l * 2 + j][g]) / D);
#pragma unroll
    for (int i = 0; i < 9; i++) {
#pragma unroll
        for (int y = 0; y < 4; y++) {
            int f = 256 * i + 32 * warp() + g + 8 * y;
            float s = float(scale[f]);
#pragma unroll
            for (int j = 0; j < 2; j++) {
                int t = row + l * 2 + j;
                if (t < n) out[t * D + f] = B(value[i][y][j] * inv[j] * s);
            }
        }
    }
}

inline void blend_prompt(Device& d, const Controller& c, const B* z, const float* a, const float* b,
                         const B* scale, B* out, int n) {
    blend_eight<<<div_up(n, 8), 256, 0, d.s>>>(reinterpret_cast<const uint4*>(c.gain.pack),
                                               reinterpret_cast<const uint4*>(c.forget.pack), z, a, b,
                                               scale, out, n);
}
