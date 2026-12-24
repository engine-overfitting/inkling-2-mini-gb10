#pragma once

// Long, eager fills only. Make a throw-away rearrangement of the canonical
// FP8 cache. The extra copy lets all later chunks read one uint4 per lane,
// including V in the transposed order required by a 16x8x32 operation.
__global__ void stage_pages(KV kv, int start) {
    int h = blockIdx.y, page = start + blockIdx.x, g = lane() / 4, l = lane() % 4;
    int stride = kv.capacity / 32;
    int idx = (h * stride + page) * 256 + threadIdx.x;
    int base = tile_base(h, page * 32, kv.capacity);
    auto p = static_cast<const Byte*>(kv.keys) + base;
    int off = warp() % 2 * 2048 + warp() / 2 * 512 + lane() * 8;
    auto a = *reinterpret_cast<const uint2*>(p + off);
    auto b = *reinterpret_cast<const uint2*>(p + off + 256);
    kv.fill[idx] = {__byte_perm(a.x, a.y, 0x5410), __byte_perm(b.x, b.y, 0x5410),
                    __byte_perm(a.x, a.y, 0x7632), __byte_perm(b.x, b.y, 0x7632)};
    auto v = static_cast<const Byte*>(kv.values) + base;
    uint4 result;
#pragma unroll
    for (int j = 0; j < 4; j++) {
        int f = warp() * 16 + g + 8 * (j / 2);
        U value = 0;
#pragma unroll
        for (int k = 0; k < 4; k++) {
            int t = 2 * l + k % 2 + 8 * (k / 2);
            int offset = (j % 2) * 2048 + tile_index(t, f) + f % 2;
            value |= U(v[offset]) << (8 * k);
        }
        reinterpret_cast<U*>(&result)[j] = value;
    }
    kv.fill[8 * stride * 256 + idx] = result;
}

DEV U pack8(float a, float b, float c, float d) {
    U x = __nv_cvt_float2_to_fp8x2({a, b}, __NV_SATFINITE, __NV_E4M3);
    U y = __nv_cvt_float2_to_fp8x2({c, d}, __NV_SATFINITE, __NV_E4M3);
    return x | (y << 16);
}

DEV U query8(const B* x) {
    return pack8(8.f * float(x[0]), 8.f * float(x[1]), 8.f * float(x[8]), 8.f * float(x[9]));
}

DEV void dot8(float* s, uint4 a, U b, U c) {
    asm("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
        : "+f"(s[0]), "+f"(s[1]), "+f"(s[2]), "+f"(s[3])
        : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b), "r"(c));
}

} // namespace
// attention.cu includes this file inside its anonymous namespace. The
// switch has external linkage so the attention test can compare both
// kernels in one process. GB10_FILL_SKIP=0 restores the unconditional PV
// product below. Read once.
int& fill_skip() {
    static int on = setting("GB10_FILL_SKIP", 1);
    return on;
}

// GB10_FILL_RING=1 runs staged_pages in place of distant_pages, and
// GB10_FILL_WINDOW=1 staged_window (window.cuh) in place of scan for the
// causal part of a prompt chunk. Same bits, tested in the same way.
int& fill_ring() {
    static int on = setting("GB10_FILL_RING", 0);
    return on;
}

int& fill_window() {
    static int on = setting("GB10_FILL_WINDOW", 0);
    return on;
}
namespace {

// Process complete pages which are out of the relative-bias window for
// every query. A single FP8 product for QK, another for PV. The running
// normalization and maxima stay in float. The ordinary FP16 scan takes
// over at the first possibly local page and includes the sink exactly once.
// E4M3 has no value below 2^-9, so a probability about 12.5 nats under the
// running maximum packs to zero. With Skip a page whose packed products are
// zero for the whole warp loads no V and adds nothing to the accumulators.
// That happens on a few percent of pages at most. Most of the gain is the
// register count: this variant fits 128 registers, so four 128-thread
// blocks fit on an SM instead of three. The launch bound keeps it there.
template <bool Skip>
__global__ void __launch_bounds__(128, Skip ? 4 : 0)
    distant_pages(const B* __restrict__ q, KV kv, int pages, int n, float* __restrict__ state) {
    int h = blockIdx.y, start = 16 * (blockIdx.x * (blockDim.x / 32) + warp()), g = lane() / 4,
        l = lane() % 4;
    constexpr float Scale = 0.011048543456039806f;
    if (start >= 3 * n) return;
    int row0 = start + g, row1 = row0 + 8;
    int r0 = flat(h, row0), r1 = flat(h, row1);
    uint4 query[4];
#pragma unroll
    for (int i = 0; i < 4; i++) {
        auto a = q + (row0 < 3 * n ? r0 : 0) * 128 + 32 * i + 2 * l;
        auto b = q + (row1 < 3 * n ? r1 : 0) * 128 + 32 * i + 2 * l;
        query[i] = {query8(a), query8(b), query8(a + 16), query8(b + 16)};
    }
    float m[2] = {-1e30f, -1e30f}, z[2] = {};
    float acc[16][4] = {};
    int stride = kv.capacity / 32;
    auto keys = kv.fill + h * stride * 256 + lane();
    auto values = keys + 8 * stride * 256;
    for (int page = 0; page < pages; page++) {
        float s[4][4] = {};
#pragma unroll
        for (int i = 0; i < 4; i++) {
#pragma unroll
            for (int j = 0; j < 2; j++) {
                auto k = keys[page * 256 + (2 * i + j) * 32];
                dot8(s[2 * j], query[i], k.x, k.y);
                dot8(s[2 * j + 1], query[i], k.z, k.w);
            }
        }
        float adjust[2];
        bool change = false;
#pragma unroll
        for (int y = 0; y < 2; y++) {
            float peak = -1e30f;
#pragma unroll
            for (int j = 0; j < 4; j++) {
                auto p = s[j] + 2 * y;
                p[0] *= Scale;
                p[1] *= Scale;
                peak = fmaxf(peak, fmaxf(p[0], p[1]));
            }
            peak = fmaxf(m[y], four<true>(peak));
            change |= peak > m[y];
            adjust[y] = exp2f((m[y] - peak) * LM);
            m[y] = peak;
            float sum = 0;
#pragma unroll
            for (int j = 0; j < 4; j++) {
                auto p = s[j] + 2 * y;
                for (int k = 0; k < 2; k++) {
                    // Store 256 times the unnormalized probabilities
                    // to use the positive exponent range of E4M3.
                    float val = exp2f((p[k] - peak) * LM);
                    sum += val;
                    p[k] = val * 256.f;
                }
            }
            z[y] = z[y] * adjust[y] + sum;
        }
        if (__any_sync(~0u, change)) {
#pragma unroll
            for (int i = 0; i < 16; i++) {
#pragma unroll
                for (int j = 0; j < 4; j++) acc[i][j] *= adjust[j / 2];
            }
        }
        uint4 p;
#pragma unroll
        for (int i = 0; i < 4; i++) {
            int u = 2 * (i / 2), j = 2 * (i % 2);
            reinterpret_cast<U*>(&p)[i] = pack8(s[u][j], s[u][j + 1], s[u + 1][j], s[u + 1][j + 1]);
        }
        // Probabilities are never negative, so a zero word holds four +0.
        if (Skip && !__any_sync(~0u, p.x | p.y | p.z | p.w)) continue;
#pragma unroll
        for (int i = 0; i < 8; i++) {
            auto v = values[page * 256 + i * 32];
            dot8(acc[2 * i], p, v.x, v.y);
            dot8(acc[2 * i + 1], p, v.z, v.w);
        }
    }
#pragma unroll
    for (int y = 0; y < 2; y++) {
        float sum = four<false>(z[y]);
        if (row0 + y * 8 >= 3 * n) continue;
        float* dst = state + (y ? r1 : r0) * Stride;
        if (!l) {
            dst[128] = m[y];
            dst[129] = sum;
        }
#pragma unroll
        for (int i = 0; i < 16; i++)
            reinterpret_cast<float2*>(dst)[4 * i + l] = {acc[i][2 * y] * (1.f / 256),
                                                         acc[i][2 * y + 1] * (1.f / 256)};
    }
}

// far.cuh, further down in attention.cu, defines these.
DEV U far_shared(const void* p);
DEV void far_expect(U gate, U bytes);
DEV void far_copy(U to, const void* from, U bytes, U gate);
DEV void far_wait(U gate, U parity);

DEV void page_init(U gate, U count) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(gate), "r"(count) : "memory");
}

DEV void page_done(U gate) {
    asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(gate) : "memory");
}

// The scan of distant_pages<true>, operation by operation, with the pages
// staged in shared memory. In distant_pages every warp waits twice per page
// for memory, first for K and then for V, and an SM has only sixteen warps
// to hide that. Here thread 0 copies whole pages `Pages - 1` ahead into a
// ring that all warps of the block read. Each slot has two mbarriers: one
// completes when its bytes have landed, the other when every thread has
// finished with them. A warp cannot reach a slot again before both have
// passed, so it is never two phases behind and the parity is unambiguous.
template <int Warps, int Pages>
__global__ void __launch_bounds__(32 * Warps, 16 / Warps)
    staged_pages(const B* __restrict__ q, KV kv, int pages, int n, float* __restrict__ state) {
    __shared__ __align__(16) uint4 ring[Pages][512];
    __shared__ unsigned long long gates[2 * Pages];
    constexpr U PageBytes = 256 * sizeof(uint4);
    constexpr float Scale = 0.011048543456039806f;
    int h = blockIdx.y, start = 16 * (blockIdx.x * Warps + warp()), g = lane() / 4, l = lane() % 4;
    const bool idle = start >= 3 * n;
    size_t stride = kv.capacity / 32;
    auto keys = kv.fill + h * stride * 256;
    auto values = keys + 8 * stride * 256;
    U full = far_shared(gates), spent = full + 8 * Pages, slots = far_shared(ring);
    auto request = [&](int page) {
        if (page >= pages) return;
        U j = page % Pages, to = slots + j * 2 * PageBytes;
        far_expect(full + 8 * j, 2 * PageBytes);
        far_copy(to, keys + size_t(page) * 256, PageBytes, full + 8 * j);
        far_copy(to + PageBytes, values + size_t(page) * 256, PageBytes, full + 8 * j);
    };
    if (!threadIdx.x) {
        for (int j = 0; j < Pages; j++) {
            page_init(full + 8 * j, 1);
            page_init(spent + 8 * j, 32 * Warps);
        }
        for (int j = 0; j < Pages; j++) request(j);
    }
    int row0 = start + g, row1 = row0 + 8;
    int r0 = row0 < 3 * n ? flat(h, row0) : 0, r1 = row1 < 3 * n ? flat(h, row1) : 0;
    uint4 query[4];
#pragma unroll
    for (int i = 0; i < 4; i++) {
        auto a = q + r0 * 128 + 32 * i + 2 * l;
        auto b = q + r1 * 128 + 32 * i + 2 * l;
        query[i] = {query8(a), query8(b), query8(a + 16), query8(b + 16)};
    }
    float m[2] = {-1e30f, -1e30f}, z[2] = {};
    float acc[16][4] = {};
    __syncthreads();
    for (int page = 0; page < pages; page++) {
        const int slot = page % Pages;
        const U phase = page / Pages & 1;
        far_wait(full + 8 * slot, phase);
        if (!idle) {
            const uint4* k = ring[slot] + lane();
            float s[4][4] = {};
#pragma unroll
            for (int i = 0; i < 4; i++) {
#pragma unroll
                for (int j = 0; j < 2; j++) {
                    uint4 w = k[(2 * i + j) * 32];
                    dot8(s[2 * j], query[i], w.x, w.y);
                    dot8(s[2 * j + 1], query[i], w.z, w.w);
                }
            }
            float adjust[2];
            bool change = false;
#pragma unroll
            for (int y = 0; y < 2; y++) {
                float peak = -1e30f;
#pragma unroll
                for (int j = 0; j < 4; j++) {
                    auto p = s[j] + 2 * y;
                    p[0] *= Scale;
                    p[1] *= Scale;
                    peak = fmaxf(peak, fmaxf(p[0], p[1]));
                }
                peak = fmaxf(m[y], four<true>(peak));
                change |= peak > m[y];
                adjust[y] = exp2f((m[y] - peak) * LM);
                m[y] = peak;
                float sum = 0;
#pragma unroll
                for (int j = 0; j < 4; j++) {
                    auto p = s[j] + 2 * y;
                    for (int c = 0; c < 2; c++) {
                        float val = exp2f((p[c] - peak) * LM);
                        sum += val;
                        p[c] = val * 256.f;
                    }
                }
                z[y] = z[y] * adjust[y] + sum;
            }
            if (__any_sync(~0u, change)) {
#pragma unroll
                for (int i = 0; i < 16; i++) {
#pragma unroll
                    for (int j = 0; j < 4; j++) acc[i][j] *= adjust[j / 2];
                }
            }
            uint4 p;
#pragma unroll
            for (int i = 0; i < 4; i++) {
                int u = 2 * (i / 2), j = 2 * (i % 2);
                reinterpret_cast<U*>(&p)[i] = pack8(s[u][j], s[u][j + 1], s[u + 1][j], s[u + 1][j + 1]);
            }
            if (__any_sync(~0u, p.x | p.y | p.z | p.w)) {
#pragma unroll
                for (int i = 0; i < 8; i++) {
                    uint4 v = k[256 + i * 32];
                    dot8(acc[2 * i], p, v.x, v.y);
                    dot8(acc[2 * i + 1], p, v.z, v.w);
                }
            }
        }
        page_done(spent + 8 * slot);
        if (!threadIdx.x && page + Pages < pages) {
            far_wait(spent + 8 * slot, phase);
            request(page + Pages);
        }
    }
    if (idle) return;
#pragma unroll
    for (int y = 0; y < 2; y++) {
        float sum = four<false>(z[y]);
        if (row0 + y * 8 >= 3 * n) continue;
        float* dst = state + (y ? r1 : r0) * Stride;
        if (!l) {
            dst[128] = m[y];
            dst[129] = sum;
        }
#pragma unroll
        for (int i = 0; i < 16; i++)
            reinterpret_cast<float2*>(dst)[4 * i + l] = {acc[i][2 * y] * (1.f / 256),
                                                         acc[i][2 * y + 1] * (1.f / 256)};
    }
}
