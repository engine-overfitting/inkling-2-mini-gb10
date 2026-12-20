#pragma once

// A channel in this checkpoint typically has a large mean across tokens.
// Fit an affine code to 64 values of the same channel, stored in four
// consecutive 16-token tiles. The group ends at a committed page boundary.
// 128 FP16 scales and offsets per 64x128 block add half a bit per channel,
// the same overhead as one FP16 scale per 32 consecutive features.
DEV float column_sum(float x) {
#pragma unroll
    for (int d = 16; d >= 4; d /= 2) x += __shfl_xor_sync(~0u, x, d);
    return x;
}

template <int Bits> DEV float2 fit_column(const float (&v)[8]) {
    constexpr int Z = 1 << (Bits - 1);
    float high = -CUDART_INF_F, low = CUDART_INF_F, sum = 0;
#pragma unroll
    for (int j = 0; j < 8; j++) {
        high = fmaxf(high, v[j]);
        low = fminf(low, v[j]);
        sum += v[j];
    }
#pragma unroll
    for (int d = 16; d >= 4; d >>= 1) {
        high = fmaxf(high, __shfl_xor_sync(~0u, high, d));
        low = fminf(low, __shfl_xor_sync(~0u, low, d));
    }
    const float center = column_sum(sum) / 64.f;
    float scale = fmaxf(1.e-6f, (high - low) * ((Bits == 4 ? .95f : .87f) / (2 * Z - 1)));
    float bias = .5f * (high + low + scale);
#pragma unroll
    for (int step = 0; step < 2; step++) {
        float total = 0, energy = 0, cross = 0;
#pragma unroll
        for (int j = 0; j < 8; j++) {
            float q = narrow_kv<Bits>(v[j] - bias, 1.f / scale);
            total += q;
            energy += q * q;
            cross += q * (v[j] - center);
        }
        float mean = column_sum(total) / 64.f;
        float variance = column_sum(energy) - 64.f * mean * mean;
        cross = column_sum(cross);
        scale = variance > 0 ? fmaxf(1.e-6f, cross / variance) : 1.f;
        bias = center - mean * scale;
    }
    return {float(__half(scale)), float(__half(bias))};
}

template <int Bits> __global__ void encode_columns(const Byte* src, U* output, int start, int capacity) {
    constexpr int Z = 1 << (Bits - 1);
    int tile = blockIdx.x * 4 + start + blockIdx.y * capacity;
    auto block = output + tile * ColdWords<Bits>;
    auto scales = block + 4 * 64 * Bits;
    U codes[2][4] = {};
#pragma unroll
    for (int sub = 0; sub < 2; sub++) {
        int col = 2 * warp() + sub;
        uint4 group[4];
#pragma unroll
        for (int t = 0; t < 4; t++)
            group[t] = fragment<false>(src, (tile + t) * 2048 + col * 256 + lane() * 8);
#pragma unroll
        for (int part = 0; part < 2; part++) {
            float2 params[2];
#pragma unroll
            for (int r = 0; r < 2; r++) {
                float v[8];
#pragma unroll
                for (int k = 0; k < 8; k++) {
                    auto values = reinterpret_cast<const __half*>(&group[k / 2]);
                    v[k] = float(values[4 * part + 2 * (k % 2) + r]);
                }
                auto p = fit_column<Bits>(v);
                params[r] = p;
#pragma unroll
                for (int k = 0; k < 8; k++) {
                    U q = narrow_kv<Bits>(v[k] - p.y, 1.f / p.x) + Z;
                    codes[sub][k / 2] |= q << (16 * r + Bits * (part * 2 + k % 2));
                }
            }
            if (lane() < 4) {
                int idx = col * 8 + part * 4 + lane();
                scales[idx] = hp(params[0].x, params[1].x);
                scales[idx + 64] = hp(params[0].y, params[1].y);
            }
        }
    }
#pragma unroll
    for (int i = 0; i < 4; i++) {
        U* dst = block + i * 64 * Bits;
        store_cold<Bits>(dst, codes[0][i], codes[1][i]);
    }
}
