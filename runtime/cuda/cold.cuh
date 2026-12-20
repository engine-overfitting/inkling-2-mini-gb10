#pragma once

// A derived view of immutable, distant 16-token tiles. The canonical FP8
// storage remains intact for subsequent fills, images and reference work.
// Layout per tile: eight 128-byte planes, then 32 packed FP16 scale pairs.
// Each four-lane group fits a scale over 32 features of a single token.
template <int Bits> constexpr int ColdWords = 64 * Bits + 32;

DEV float subrow(float a, bool peak) {
#pragma unroll
    for (int i = 2; i; i /= 2) {
        float b = __shfl_xor_sync(~0u, a, i);
        a = peak ? fmaxf(a, b) : a + b;
    }
    return a;
}

template <int Bits> DEV int narrow_kv(float x, float inv) {
    constexpr int Z = 1 << (Bits - 1);
    return max(-Z, min(Z - 1, __float2int_rn(x * inv)));
}

template <int Bits> DEV void store_cold(U* out, U even, U odd) {
    int col = 2 * warp();
    if constexpr (Bits == 4) {
        out[col * 32 + lane()] = even;
        out[(col + 1) * 32 + lane()] = odd;
    } else {
        U high = ((odd & 0x0f000f00u) << 4);
        out[warp() * 32 + lane()] = even | high;
        reinterpret_cast<unsigned short*>(out + 128)[warp() * 32 + lane()] =
            (odd & 0xff) | ((odd >> 8) & 0xff00);
    }
}

#include "columns.cuh"

template <int Bits> __global__ void encode_cold(const Byte* src, U* output, int start, int capacity) {
    constexpr int Z = 1 << (Bits - 1);
    int tile = blockIdx.x + start + blockIdx.y * capacity;
    int col = 2 * warp();
    int row = lane() / 4;
    float2 values[2][4];
    float scales[2] = {};
#pragma unroll
    for (int i = 0; i < 2; i++) {
        uint4 w = fragment<false>(src, tile * 2048 + (col + i) * 256 + lane() * 8);
#pragma unroll
        for (int j = 0; j < 4; j++) {
            float2 v = __half22float2(reinterpret_cast<__half2*>(&w)[j]);
            values[i][j] = v;
            float peak = fmaxf(fmaxf(v.x, v.y) * (1.f / (Z - 1)), fmaxf(-v.x, -v.y) * (1.f / Z));
            scales[j % 2] = fmaxf(scales[j % 2], peak);
        }
    }
#pragma unroll
    for (int t = 0; t < 2; t++) {
        float s = subrow(scales[t], true);
        if (s == 0) s = 1;
        s *= Bits == 4 ? .965f : .88f;
#pragma unroll
        for (int it = 0; it < 2; it++) {
            float cross = 0, energy = 0;
#pragma unroll
            for (int i = 0; i < 2; i++) {
#pragma unroll
                for (int j = 0; j < 2; j++) {
                    float2 v = values[i][2 * j + t];
                    float a = narrow_kv<Bits>(v.x, 1.f / s), b = narrow_kv<Bits>(v.y, 1.f / s);
                    cross += a * v.x + b * v.y;
                    energy += a * a + b * b;
                }
            }
            float num = subrow(cross, false), den = subrow(energy, false);
            if (den > 0) s = num / den;
        }
        scales[t] = s;
    }
    U* out = output + tile * ColdWords<Bits>;
    U pair[2];
    if (lane() % 4 == 0) out[64 * Bits + warp() * 8 + row] = hp(scales[0], scales[1]);
#pragma unroll
    for (int i = 0; i < 2; i++) {
        U w = 0;
#pragma unroll
        for (int j = 0; j < 4; j++) {
            float2 v = values[i][j];
            float inv = 1.f / scales[j % 2];
            U a = narrow_kv<Bits>(v.x, inv) + Z, b = narrow_kv<Bits>(v.y, inv) + Z;
            w |= (a | (b << 16)) << (Bits * j);
        }
        pair[i] = w;
    }
    store_cold<Bits>(out, pair[0], pair[1]);
}

// Form two exactly representable half integers in [1024,1039], then
// subtract 1032 before scaling. The reduction order is unchanged.
template <int Bits, bool Affine = false> DEV U unpack_word(U w, int j, U factor, U offset = 0) {
    constexpr U mask = Bits == 4 ? 0x000f000fu : 0x00070007u;
    U h = ((w >> (Bits * j)) & mask) | 0x64006400u;
    U z = Bits == 4 ? 0x64086408u : 0x64046404u;
    auto v = __hsub2(reinterpret_cast<__half2&>(h), reinterpret_cast<__half2&>(z));
    __half2 r;
    if constexpr (Affine)
        r = __hfma2(v, reinterpret_cast<__half2&>(factor), reinterpret_cast<__half2&>(offset));
    else
        r = __hmul2(v, reinterpret_cast<__half2&>(factor));
    return reinterpret_cast<U&>(r);
}

template <int Bits, bool Affine> DEV uint4 cold_fragment(const U* ptr, int tile, int i, int phase) {
    auto p = ptr + tile * ColdWords<Bits> - (Affine ? phase * 32 : 0);
    U w;
    if constexpr (Bits == 4)
        w = p[i * 32 + lane()];
    else {
        w = p[i / 2 * 32 + lane()];
        if (i % 2) {
            U lo = reinterpret_cast<const unsigned short*>(p + 128)[i / 2 * 32 + lane()];
            w = ((w >> 4) & 0x0f000f00u) | (lo & 0xff) | ((lo << 8) & 0xff0000);
        }
    }
    if constexpr (Affine) {
        auto scales = ptr + (tile - phase) * ColdWords<Bits> + 4 * 64 * Bits + i * 8 + lane() % 4;
        U a = scales[0], b = scales[4], c = scales[64], d = scales[68];
        return {unpack_word<Bits, true>(w, 0, a, c), unpack_word<Bits, true>(w, 1, a, c),
                unpack_word<Bits, true>(w, 2, b, d), unpack_word<Bits, true>(w, 3, b, d)};
    }
    U s = p[64 * Bits + i / 2 * 8 + lane() / 4];
    U a = __byte_perm(s, 0, 0x1010);
    U b = __byte_perm(s, 0, 0x3232);
    return {unpack_word<Bits>(w, 0, a), unpack_word<Bits>(w, 1, b), unpack_word<Bits>(w, 2, a),
            unpack_word<Bits>(w, 3, b)};
}
