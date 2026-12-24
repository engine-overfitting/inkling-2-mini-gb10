#pragma once

// Lossless BF16 transport. A warp works on one 16 by 16 MMA tile.
// Store a 15-bit magnitude origin and 11-bit offsets plus signs. If a
// tile spans more than 2048 adjacent magnitudes, read the original tile.
// This applies to decode only. Both the GEMM and its sum order stay fixed.
namespace {
constexpr U Escape = 0xffffffffu;

__global__ void pack_plane(const uint4* src, U* dst) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    auto data = src[idx];
    U high = 0, low = 0x7fffu;
#pragma unroll
    for (int j = 0; j < 4; j++) {
        U v = reinterpret_cast<U*>(&data)[j] & 0x7fff7fffu;
        high = max(high, max(v >> 16, v & 0xffffu));
        low = min(low, min(v >> 16, v & 0xffffu));
    }
    low = __reduce_min_sync(~0u, low);
    high = __reduce_max_sync(~0u, high);
    bool escaped = high - low > 2047u;
    U origin = low | (low << 16);
    U* p = dst + (idx / 32) * 96;
    if (!lane()) dst[gridDim.x * (blockDim.x / 32) * 96 + idx / 32] = escaped ? Escape : origin;
    if (escaped) return;
    U d = data.w - origin;
    U x = (data.x - origin) | ((d & 0x000f000fu) << 11);
    U y = (data.y - origin) | ((d & 0x00f000f0u) << 7);
    U z = (data.z - origin) | ((d & 0x07000700u) << 3) | ((d & 0x80008000u) >> 1);
    reinterpret_cast<uint2*>(p)[lane()] = {x, y};
    p[64 + lane()] = z;
}

// The words of one lane. A loop loads them for several tiles before the test
// for an escape can stall it.
struct Thin {
    uint2 a;
    U b, bias;
};

DEV Thin thin_load(const U* src, int tile, int tiles) {
    auto p = src + tile * 96;
    return {reinterpret_cast<const uint2*>(p)[lane()], p[64 + lane()], src[tiles * 96 + tile]};
}

DEV uint4 thin_value(const Thin& t, const uint4* canonical, int tile) {
    if (t.bias == Escape) return canonical[tile * 32 + lane()];
    constexpr U m = 0x87ff87ffu;
    U d = ((t.a.x >> 11) & 0x000f000fu) | ((t.a.y >> 7) & 0x00f000f0u) | ((t.b >> 3) & 0x07000700u) |
          ((t.b << 1) & 0x80008000u);
    return {(t.a.x & m) + t.bias, (t.a.y & m) + t.bias, (t.b & m) + t.bias, d + t.bias};
}

DEV uint4 plane(const U* src, const Byte* canonical, int tile, int tiles) {
    U bias = src[tiles * 96 + tile];
    if (bias == Escape) return reinterpret_cast<const uint4*>(canonical)[tile * 32 + lane()];
    auto p = src + tile * 96;
    auto a = reinterpret_cast<const uint2*>(p)[lane()];
    U b = p[64 + lane()];
    constexpr U m = 0x87ff87ffu;
    U d = ((a.x >> 11) & 0x000f000fu) | ((a.y >> 7) & 0x00f000f0u) | ((b >> 3) & 0x07000700u) |
          ((b << 1) & 0x80008000u);
    return {(a.x & m) + bias, (a.y & m) + bias, (b & m) + bias, d + bias};
}
} // namespace
