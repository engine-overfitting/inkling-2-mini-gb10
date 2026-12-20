#include "base.cuh"

namespace {
// Vocabulary search for the proposer (or optional greedy readout).
// Two bits per channel; each byte stores four two-bit values in the
// four A registers of a m16n8k32 MMA. Center across tokens before
// quantization. A shared offset cannot change the vocabulary ranking.
constexpr int Steps = D / 32;
constexpr int Bins = 256;
constexpr int Block = 256;

__global__ void common_direction(const B* w, float* center) {
    int f = blockIdx.x;
    float s = 0;
    for (int j = threadIdx.x; j < V; j += blockDim.x) s += float(w[j * D + f]);
    s = reduce(s);
    if (!threadIdx.x) center[f] = s / V;
}

__global__ void calibrate(const B* w, const float* mean, float* scale) {
    int r = blockIdx.x;
    float ss = 0;
#pragma unroll
    for (int i = 0; i < 9; i++) {
        int f = i * 256 + threadIdx.x;
        ss += sq(float(w[r * D + f]) - mean[f]);
    }
    float step = sqrtf(reduce(ss) / D);
    if (!threadIdx.x) scale[r] = fmaxf(step, 1e-12f);
}

__global__ void compress(const B* w, const float* mean, const float* scale, U* dest) {
    int tile = blockIdx.x * 8 + warp();
    int base = tile / Steps * 16 + lane() / 4;
    int off = tile % Steps * 32 + (lane() % 4) * 4;
    U word = 0;
#pragma unroll
    for (int j = 0; j < 4; j++) {
        int r = base + 8 * (j % 2);
#pragma unroll
        for (int u = 0; u < 4; u++) {
            int f = off + 16 * (j / 2) + u;
            float a = float(w[r * D + f]) - mean[f];
            U code = (a >= 0) + (a >= scale[r]) + (a >= -scale[r]);
            word |= code << (2 * j + 8 * u);
        }
    }
    dest[tile * 32 + lane()] = word;
}

__global__ void pack_query(const B* x, int8_t* q, float* aux) {
    ready();
    int row = blockIdx.x;
    float v[9], maxv = 0;
#pragma unroll
    for (int i = 0; i < 9; i++) {
        v[i] = float(x[row * D + 256 * i + threadIdx.x]);
        maxv = fmaxf(maxv, fabsf(v[i]));
    }
    maxv = reduce<true>(maxv);
    float inv = 127.f / fmaxf(maxv, 1e-12f);
    float sum = 0;
#pragma unroll
    for (int i = 0; i < 9; i++) {
        int a = __float2int_rn(v[i] * inv);
        sum += a;
        q[row * D + 256 * i + threadIdx.x] = int8_t(a);
    }
    sum = reduce(sum);
    if (!threadIdx.x) aux[row] = 1.5f * sum;
}

__global__ void project(const U* __restrict__ w, const float* scale, const int8_t* x, const float* adjust,
                        float* __restrict__ logits, int n) {
    ready();
    int tile = blockIdx.x * 4 + warp(), g = lane() / 4, l = lane() % 4;
    int t = blockIdx.y * 8 + g;
    int c[4] = {};
    auto b = reinterpret_cast<const U*>(x + (t < n ? t : 0) * D) + l;
#pragma unroll 6
    for (int i = 0; i < Steps; i++) {
        U word = w[(tile * Steps + i) * 32 + lane()];
        constexpr U m = 0x03030303u;
        asm("mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 "
            "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
            : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
            : "r"(word & m), "r"((word >> 2) & m), "r"((word >> 4) & m), "r"((word >> 6) & m),
              "r"(b[i * 8]), "r"(b[i * 8 + 4]));
    }
#pragma unroll
    for (int j = 0; j < 4; j++) {
        int r = tile * 16 + g + 8 * (j / 2);
        int u = blockIdx.y * 8 + 2 * l + j % 2;
        if (u < n) logits[u * Padded + r] = (float(c[j]) - adjust[u]) * scale[r];
    }
}

// Partition into bins of interleaved 32-token stripes. Keeping several
// candidates in each bin makes it inexpensive to gather a long shortlist.
template <int Keep> __global__ void filter(const float* logits, int* ids) {
    ready();
    int t = blockIdx.y, bin = blockIdx.x;
    constexpr int N = div_up(V, Block * Bins);
    float v[N];
    int idx[N];
#pragma unroll
    for (int j = 0; j < N; j++) {
        int r = 32 * (bin + (warp() + 8 * j) * Bins) + lane();
        idx[j] = r;
        v[j] = r < V ? logits[t * Padded + r] : -CUDART_INF_F;
    }
    __shared__ int rows[8];
#pragma unroll 2
    for (int j = 0; j < Keep; j++) {
        float best = -CUDART_INF_F;
#pragma unroll
        for (int k = 0; k < N; k++) best = fmaxf(best, v[k]);
        best = reduce<true>(best);
        int chosen = V;
#pragma unroll
        for (int k = 0; k < N; k++)
            if (v[k] == best) chosen = min(chosen, idx[k]);
        chosen = __reduce_min_sync(~0u, chosen);
        if (!lane()) rows[warp()] = chosen;
        __syncthreads();
        chosen = __reduce_min_sync(~0u, lane() < 8 ? rows[lane()] : V);
        if (!threadIdx.x) ids[(t * Bins + bin) * Keep + j] = chosen;
#pragma unroll
        for (int k = 0; k < N; k++)
            if (idx[k] == chosen) v[k] = -CUDART_INF_F;
    }
}

__global__ void refine(const B* x, const B* w, const int* ids, float* logits, int size) {
    ready();
    int t = blockIdx.y, r = ids[t * size + blockIdx.x * 4 + warp()];
    if (r >= V) return;
    float s = 0;
#pragma unroll
    for (int j = 0; j < 9; j++) {
        int d = (j * 32 + lane());
        uint4 a = reinterpret_cast<const uint4*>(w + r * D)[d];
        uint4 b = reinterpret_cast<const uint4*>(x + t * D)[d];
#pragma unroll
        for (int i = 0; i < 4; i++) {
            auto u = widen(reinterpret_cast<U*>(&a)[i]);
            auto v = widen(reinterpret_cast<U*>(&b)[i]);
            s = fmaf(u.x, v.x, s);
            s = fmaf(u.y, v.y, s);
        }
    }
    s = warp_reduce(s);
    if (!lane()) logits[t * Padded + r] = s;
}

__global__ void reset_logits(float* logits) {
    ready();
    int i = blockIdx.x * 256 + threadIdx.x;
    if (i < Padded) logits[blockIdx.y * Padded + i] = -CUDART_INF_F;
}
} // namespace

void Screen::init(Device& d, const B* weight) {
    w = weight;
    auto& p = d.pool;
    pack = p.get<U>(size_t(Padded) * D / 16);
    scale = p.get<float>(Padded);
    auto mean = p.get<float>(D);
    common_direction<<<D, 256, 0, d.s>>>(w, mean);
    calibrate<<<Padded, 256, 0, d.s>>>(w, mean, scale);
    compress<<<Padded / 16 * Steps / 8, 256, 0, d.s>>>(w, mean, scale, pack);
    quant = p.get<int8_t>(MaxCheck * D);
    offset = p.get<float>(MaxCheck);
    ids = p.get<int>(MaxCheck * Bins * 16);
}

void Screen::rank(Device& d, const B* x, int n, float* logits, int keep) {
    pack_query<<<n, 256, 0, d.s>>>(x, quant, offset);
    project<<<dim3(Padded / 64, div_up(n, 8)), 128, 0, d.s>>>(pack, scale, quant, offset, logits, n);
    shortlist(d, n, logits, keep);
}

void Screen::shortlist(Device& d, int n, const float* logits, int keep) {
    dim3 grid(Bins, n);
    switch (keep) {
        case 2:
            filter<2><<<grid, Block, 0, d.s>>>(logits, ids);
            break;
        case 4:
            filter<4><<<grid, Block, 0, d.s>>>(logits, ids);
            break;
        case 8:
            filter<8><<<grid, Block, 0, d.s>>>(logits, ids);
            break;
        case 16:
            filter<16><<<grid, Block, 0, d.s>>>(logits, ids);
            break;
        default:
            throw std::runtime_error("bad shortlist size");
    }
}

// A sequential readout can reuse the candidate bins of the parallel
// base queries. Only the entries indexed by this row are defined.
void Screen::rescore(Device& d, const B* x, float* logits, int keep, int row) {
    refine<<<dim3(keep * Bins / 4, 1), 128, 0, d.s>>>(x, w, ids + row * keep * Bins, logits, keep * Bins);
}

// Start with a finite projection over every token. Recompute the most
// competitive entries from BF16 rows, leaving all other scores in the
// softmax. This is still a quantized head, including at positive T.
void Screen::polish(Device& d, const B* x, int n, float* logits, int keep) {
    shortlist(d, n, logits, keep);
    refine<<<dim3(keep * Bins / 4, n), 128, 0, d.s>>>(x, w, ids, logits, keep * Bins);
}

void Screen::search(Device& d, const B* x, int n, float* logits, int keep) {
    rank(d, x, n, logits, keep);
    reset_logits<<<dim3(div_up(Padded, 256), n), 256, 0, d.s>>>(logits);
    refine<<<dim3(keep * Bins / 4, n), 128, 0, d.s>>>(x, w, ids, logits, keep * Bins);
}
