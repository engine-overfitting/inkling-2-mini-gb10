#pragma once

// 64-column symmetric weight groups. Store BF16 scales and position every
// pair of nibbles at the BF16 mantissa bit positions of its eventual MMA
// operand. The extra plane in the six-bit format holds two subtiles per word.
// The original BF16 weights remain available for prompt GEMMs.
namespace {
template <int Bits> DEV int code(float x, float inv) {
    constexpr int Z = 1 << (Bits - 1);
    return max(-Z, min(Z - 1, __float2int_rn(x * inv)));
}

template <int Bits> __global__ void fit_groups(const B* weights, B* scales, int groups, int rows) {
    int i = blockIdx.x * 8 + warp();
    int tile = i / 16;
    int row = (tile / groups) * 16 + (i % 16) / 2 + (i % 2) * 8;
    int first = tile % groups * 64;
    if (row >= rows) {
        if (!lane()) scales[i] = B(1.f);
        return;
    }
    float2 v = widen(*reinterpret_cast<const U*>(weights + row * groups * 64 + first + lane() * 2));
    constexpr int Z = 1 << (Bits - 1);
    float a = fmaxf(fmaxf(v.x, v.y) / float(Z - 1), fmaxf(-v.x, -v.y) / float(Z));
    float s = warp_reduce<true>(a);
    if (s > 1e-15f) {
        if (Bits == 4) s *= .94f;
        if (Bits == 5) s *= .98f;
#pragma unroll
        for (int j = 0; j < 3; j++) {
            float x = code<Bits>(v.x, 1.f / s), y = code<Bits>(v.y, 1.f / s);
            float cross = warp_reduce(v.x * x + v.y * y);
            float ss = warp_reduce(x * x + y * y);
            s = cross / ss;
        }
    } else
        s = 1.f;
    if (!lane()) scales[i] = B(s);
}

template <int Bits>
__global__ void encode_groups(const B* w, const B* scales, U* packed, int groups, int n) {
    int tile = blockIdx.x;
    int col = tile % groups * 64 + warp() * 32 + lane() % 4 * 2;
    int row = tile / groups * 16 + lane() / 4;
    U hi = 0;
#pragma unroll
    for (int part = 0; part < 2; part++) {
        U lo = 0;
#pragma unroll
        for (int j = 0; j < 4; j++) {
            int r = row + j % 2 * 8;
            int f = col + part * 16 + j / 2 * 8;
            U p = r < n ? *reinterpret_cast<const U*>(w + r * groups * 64 + f) : 0;
            float2 v = widen(p);
            float inv = 1.f / float(scales[tile * 16 + (lane() / 4) * 2 + j % 2]);
            constexpr int Z = 1 << (Bits - 1);
            U a = (code<Bits>(v.x, inv) + Z) | ((code<Bits>(v.y, inv) + Z) << 16);
            lo |= (a & 0x000f000fu) << (4 * j);
            if (Bits == 6) hi |= ((a >> 4) & 0x00030003u) << (2 * j + 8 * part);
            if (Bits == 5) hi |= ((a >> 4) & 0x00010001u) << (j + 4 * part);
        }
        packed[tile * (Bits * 32) + (warp() * 2 + part) * 32 + lane()] = lo;
    }
    if (Bits == 6) packed[tile * 192 + 128 + threadIdx.x] = hi;
    if (Bits == 5) {
        __shared__ U lower[32];
        if (!warp()) lower[lane()] = hi;
        __syncthreads();
        if (warp()) packed[tile * 160 + 128 + lane()] = lower[lane()] | (hi << 8);
    }
}

template <int Bits> void encode_compact(Device& d, Linear& op) {
    if (op.k % 64) throw std::runtime_error("compact group boundary");
    int groups = op.k / 64, tiles = div_up(op.n, 16) * groups;
    auto s = d.pool.get<B>(tiles * 16);
    auto p = d.pool.get<U>(tiles * 32 * Bits);
    fit_groups<Bits><<<tiles * 2, 256, 0, d.s>>>(op.weight, s, groups, op.n);
    encode_groups<Bits><<<tiles, 64, 0, d.s>>>(op.weight, s, p, groups, op.n);
    op.pack = reinterpret_cast<const Byte*>(p);
    op.group_scale = s;
}

// BF16 represents all consecutive integers from 128 to 255 exactly.
// Lift the unsigned code, subtract the code for zero and rescale in pairs.
template <int Bits> DEV U expand(U lo, U hi, int j, U multiplier) {
    U data = 0x43004300u | ((lo >> (j * 4)) & 0x000f000fu);
    if (Bits == 6) data |= ((hi >> (j * 2)) & 0x00030003u) << 4;
    if (Bits == 5) data |= ((hi >> j) & 0x00010001u) << 4;
    constexpr U b = 0x43004300u + (0x00010001u << (Bits - 1));
    __nv_bfloat162 val =
        __hsub2(reinterpret_cast<__nv_bfloat162&>(data), reinterpret_cast<const __nv_bfloat162&>(b));
    auto scaled = __hmul2(val, reinterpret_cast<__nv_bfloat162&>(multiplier));
    return reinterpret_cast<U&>(scaled);
}

// One block's packed tile and its group scales, for warm() before ready().
template <int Bits> DEV void warm_tile(const Linear& op, int tile, unsigned limit) {
    if (threadIdx.x || blockIdx.y || !limit) return;
    int groups = op.k / 64;
    warm(op.pack + size_t(tile) * groups * Bits * 128, groups * Bits * 128, limit);
    warm(reinterpret_cast<const Byte*>(op.group_scale) + size_t(tile) * groups * 32, groups * 32,
         limit / (Bits * 4));
}

template <int Bits, int Splits>
DEV void compact_dot(const Linear& op, int tile, const B* x, int m, int stride, float* c) {
    int g = lane() / 4, l = lane() % 4;
    int groups = op.k / 64;
    int row = blockIdx.y * 8 + g;
    const U* b = reinterpret_cast<const U*>(x + (row < m ? row : 0) * stride) + l;
#pragma unroll 2
    for (int i = warp(); i < groups; i += Splits) {
        int idx = tile * groups + i;
        auto a = reinterpret_cast<const U*>(op.pack) + idx * Bits * 32 + lane();
        U s = reinterpret_cast<const U*>(op.group_scale)[idx * 8 + g];
        U slo = __byte_perm(s, 0, 0x1010);
        U shi = __byte_perm(s, 0, 0x3232);
#pragma unroll
        for (int u = 0; u < 4; u++) {
            U lo = a[u * 32];
            U hi = Bits == 6 ? a[128 + 32 * (u / 2)] >> (8 * (u % 2)) : 0;
            if (Bits == 5) hi = a[128] >> (4 * u);
            mma16(c, expand<Bits>(lo, hi, 0, slo), expand<Bits>(lo, hi, 1, shi),
                  expand<Bits>(lo, hi, 2, slo), expand<Bits>(lo, hi, 3, shi), b[i * 32 + 8 * u],
                  b[i * 32 + 8 * u + 4]);
        }
    }
}
} // namespace
