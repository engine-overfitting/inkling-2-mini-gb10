#pragma once
#include "compact.cuh"

// The DFlash2 query block in fused kernels (GB10_DRAFT_FUSE). No launch
// parameter depends on the position or the anchor: both are read from `at`
// on the device, so the whole block is captured once as a CUDA graph. The
// attention sums in its own order. Everything else rounds as the separate
// kernels in draft.cu do. The kernels may start early (see early.cuh): `at`
// and the weights are the only data touched before ready().
namespace {
constexpr int Reach = 2047, Slice = 256, Slices = div_up(Reach + 8, Slice);

struct Extent {
    int first, count;
};

DEV Extent extent(int pos) {
    int context = min(pos, Reach);
    return {(pos - context) % W, context + 8};
}

template <int Bits> DEV void warm_weights(const Linear& op, int tile, unsigned limit) {
    int groups = op.k / 64;
    warm(op.pack + size_t(tile) * groups * Bits * 128, groups * Bits * 128, limit);
    warm(reinterpret_cast<const Byte*>(op.group_scale) + size_t(tile) * groups * 32, groups * 32,
         limit / (Bits * 4));
}

// compact_dot() for eight rows with an explicit split of the columns.
template <int Bits>
DEV void split_dot(const Linear& op, int tile, const B* x, int start, int step, float* c, int rows = 8) {
    int g = lane() / 4, l = lane() % 4, groups = op.k / 64;
    const U* b = reinterpret_cast<const U*>(x + (g < rows ? g : 0) * op.k) + l;
#pragma unroll 2
    for (int i = start; i < groups; i += step) {
        int idx = tile * groups + i;
        auto a = reinterpret_cast<const U*>(op.pack) + idx * Bits * 32 + lane();
        U s = reinterpret_cast<const U*>(op.group_scale)[idx * 8 + g];
        U slo = __byte_perm(s, 0, 0x1010), shi = __byte_perm(s, 0, 0x3232);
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

// split_dot() for sixteen rows: x serves the first eight, y the rest, of
// which the first `rows` exist.
template <int Bits>
DEV void paired_dot(const Linear& op, int tile, const B* x, const B* y, int rows, int start, int step,
                    float* c, float* e) {
    int g = lane() / 4, l = lane() % 4, groups = op.k / 64;
    const U* b = reinterpret_cast<const U*>(x + g * op.k) + l;
    const U* f = reinterpret_cast<const U*>(y + (g < rows ? g : 0) * op.k) + l;
#pragma unroll 2
    for (int i = start; i < groups; i += step) {
        int idx = tile * groups + i;
        auto a = reinterpret_cast<const U*>(op.pack) + idx * Bits * 32 + lane();
        U s = reinterpret_cast<const U*>(op.group_scale)[idx * 8 + g];
        U slo = __byte_perm(s, 0, 0x1010), shi = __byte_perm(s, 0, 0x3232);
#pragma unroll
        for (int u = 0; u < 4; u++) {
            U lo = a[u * 32];
            U hi = Bits == 6 ? a[128 + 32 * (u / 2)] >> (8 * (u % 2)) : 0;
            if (Bits == 5) hi = a[128] >> (4 * u);
            U a0 = expand<Bits>(lo, hi, 0, slo), a1 = expand<Bits>(lo, hi, 1, shi);
            U a2 = expand<Bits>(lo, hi, 2, slo), a3 = expand<Bits>(lo, hi, 3, shi);
            mma16(c, a0, a1, a2, a3, b[i * 32 + 8 * u], b[i * 32 + 8 * u + 4]);
            mma16(e, a0, a1, a2, a3, f[i * 32 + 8 * u], f[i * 32 + 8 * u + 4]);
        }
    }
}

// Anchor embedding and seven mask rows, with the first sublayer's input.
// Blocks past the eighth normalize the projected context rows in place.
__global__ void open_block(const B* table, const B* embed_norm, const int* at, const B* norm, B* residual,
                           B* hid, B* context = nullptr, const B* context_norm = nullptr) {
    ready();
    int t = blockIdx.x;
    if (t >= 8) {
        context += (t - 8) * D;
        float v[9], ss = 0;
#pragma unroll
        for (int j = 0; j < 9; j++) {
            v[j] = float(context[j * 256 + threadIdx.x]);
            ss += sq(v[j]);
        }
        float inv = schnorm(reduce(ss) / D);
#pragma unroll
        for (int j = 0; j < 9; j++) {
            int i = j * 256 + threadIdx.x;
            context[i] = B(v[j] * inv * float(context_norm[i]));
        }
        return;
    }
    auto row = table + size_t(D) * (t ? 200056 : at[1]);
    float v[9], ss = 0;
#pragma unroll
    for (int j = 0; j < 9; j++) {
        v[j] = float(row[j * 256 + threadIdx.x]);
        ss += sq(v[j]);
    }
    float inv = schnorm(reduce(ss) / D);
    ss = 0;
#pragma unroll
    for (int j = 0; j < 9; j++) {
        int i = j * 256 + threadIdx.x;
        B r = B(v[j] * inv * float(embed_norm[i]));
        residual[t * D + i] = r;
        v[j] = float(r);
        ss += sq(v[j]);
    }
    inv = schnorm(reduce(ss) / D);
#pragma unroll
    for (int j = 0; j < 9; j++) {
        int i = j * 256 + threadIdx.x;
        hid[t * D + i] = B(v[j] * inv * float(norm[i]));
    }
}

// Convolution weights of one sublayer. A block holds both taps of 256
// channels. The input side is applied here, the output side is stored for
// close_block().
template <int Bits>
__global__ void side_conv(const Linear op, const B* x, const B* base, B* out, B* proj, unsigned warmth) {
    int j = blockIdx.x, side = blockIdx.y, tap = warp() / 8;
    int tile = (side * 2 + tap) * 9 + j;
    if (threadIdx.x % 256 == 0) warm_weights<Bits>(op, tile, warmth);
    ready();
    float c[4] = {};
    split_dot<Bits>(op, tile, x, warp() % 8, 8, c);
    __shared__ float4 partial[16][32];
    __shared__ float gain[2][8][16];
    partial[warp()][lane()] = {c[0], c[1], c[2], c[3]};
    __syncthreads();
    if (warp() < 2) {
#pragma unroll
        for (int s = 0; s < 8; s++) {
            float4 p = partial[warp() * 8 + s][lane()];
            c[0] = s ? c[0] + p.x : p.x;
            c[1] = s ? c[1] + p.y : p.y;
            c[2] = s ? c[2] + p.z : p.z;
            c[3] = s ? c[3] + p.w : p.w;
        }
#pragma unroll
        for (int k = 0; k < 4; k++) {
            int r = lane() / 4 + k / 2 * 8, t = lane() % 4 * 2 + k % 2;
            B v = B(c[k]);
            if (side)
                proj[(t * 4 + 2 + warp()) * Groups + j * 16 + r] = v;
            else
                gain[warp()][t][r] = float(v);
        }
    }
    if (side) return;
    __syncthreads();
    int f = threadIdx.x % 256, i = j * 256 + f;
#pragma unroll
    for (int t = threadIdx.x / 256; t < 8; t += 2) {
        float val = float(x[t * D + i]) * (gain[0][t][f / 16] + float(base[i]));
        if (t) val += float(x[(t - 1) * D + i]) * (gain[1][t][f / 16] + float(base[i + D]));
        out[t * D + i] = B(val);
    }
}

// Output convolution, residual sum and the next sublayer's normalization.
// The last one drops the anchor's row, which predicts nothing.
template <bool Last>
__global__ void close_block(const B* delta, const B* proj, const B* base, B* residual, const B* norm,
                            B* hid) {
    ready();
    int t = blockIdx.x;
    float v[9], ss = 0;
#pragma unroll
    for (int j = 0; j < 9; j++) {
        int i = j * 256 + threadIdx.x;
        int idx = (t * 4 + 2) * Groups + i / 16, k = 2 * D + i;
        float val = float(delta[t * D + i]) * (float(proj[idx]) + float(base[k]));
        if (t) val += float(delta[(t - 1) * D + i]) * (float(proj[idx + Groups]) + float(base[k + D]));
        B r = B(float(residual[t * D + i]) + float(B(val)));
        residual[t * D + i] = r;
        v[j] = float(r);
        ss += sq(v[j]);
    }
    if (Last && !t) return;
    float inv = schnorm(reduce(ss) / D);
#pragma unroll
    for (int j = 0; j < 9; j++) {
        int i = j * 256 + threadIdx.x;
        hid[(t - Last) * D + i] = B(v[j] * inv * float(norm[i]));
    }
}

// GB10_DRAFT_KV8 keeps the draft cache as eight-bit integers with one scale
// per head and position, in the memory of the BF16 rows: codes first, then
// the scales. Key bytes are ordered as split MMA operands.
constexpr size_t Codes = size_t(8) * 2 * W * 128;

DEV int operand_byte(int f) {
    return (f & ~15) + f % 8 / 2 * 4 + f % 2 + f / 8 % 2 * 2;
}

// Channels i and i + 64 of one row, written twice for the mirrored ring.
template <bool Narrow, bool Key> DEV void put_row(B* cache, int h, int t, int i, B lo, B hi) {
    int row = h * 2 * W + t % W;
    if constexpr (Narrow) {
        auto codes = reinterpret_cast<int8_t*>(cache);
        auto scale = reinterpret_cast<float*>(codes + Codes);
        float s = fmaxf(reduce<true>(fmaxf(fabsf(float(lo)), fabsf(float(hi)))) / 127.f, 1e-20f);
        int8_t a = int8_t(__float2int_rn(float(lo) / s)), b = int8_t(__float2int_rn(float(hi) / s));
        int f = Key ? operand_byte(i) : i;
#pragma unroll
        for (int j = 0; j < 2; j++) {
            codes[size_t(row + j * W) * 128 + f] = a;
            codes[size_t(row + j * W) * 128 + f + 64] = b;
            if (!i) scale[row + j * W] = s;
        }
    } else
#pragma unroll
        for (int j = 0; j < 2; j++) {
            cache[(row + j * W) * 128 + i] = lo;
            cache[(row + j * W) * 128 + i + 64] = hi;
        }
}

DEV U code_pair(U x, U y) {
    return bpair(int8_t(x), int8_t(y));
}

// Query, key and value projections of the block, with the keys and values of
// the committed rows from the same read of the weights. Committed rows go
// behind the block's eight rows. Tiles past the first 384 hold committed
// rows nine to sixteen.
constexpr int HeadTiles = (W + 2 * K) / 16;

template <int Bits>
__global__ void head_rows(const Linear q, const Linear k, const Linear v, const B* x, const B* context,
                          B* qo, B* ko, B* vo, int n, unsigned warmth) {
    int tile = blockIdx.x, first = 0;
    if (tile >= HeadTiles) tile -= 2 * K / 16, first = 8;
    const bool query = tile < W / 16, value = tile >= (W + K) / 16;
    const Linear& op = query ? q : value ? v : k;
    B* out = query ? qo : value ? vo : ko;
    tile -= query ? 0 : value ? (W + K) / 16 : W / 16;
    if (!threadIdx.x) warm_weights<Bits>(op, tile, warmth);
    ready();
    float c[8] = {};
    if (query)
        split_dot<Bits>(op, tile, x, warp(), 4, c);
    else if (first)
        split_dot<Bits>(op, tile, context + 8 * D, warp(), 4, c + 4, n - 8);
    else
        paired_dot<Bits>(op, tile, x, context, n, warp(), 4, c, c + 4);
    __shared__ float4 partial[2][4][32];
#pragma unroll
    for (int j = 0; j < 2; j++)
        partial[j][warp()][lane()] = {c[j * 4], c[j * 4 + 1], c[j * 4 + 2], c[j * 4 + 3]};
    __syncthreads();
    if (warp() > 1) return;
    int late = warp();
    if (late ? query : first > 0) return;
    float4 sum = partial[late][0][lane()];
#pragma unroll
    for (int j = 1; j < 4; j++) {
        float4 p = partial[late][j][lane()];
        sum.x += p.x, sum.y += p.y, sum.z += p.z, sum.w += p.w;
    }
    float r[4] = {sum.x, sum.y, sum.z, sum.w};
#pragma unroll
    for (int j = 0; j < 4; j++) {
        int t = lane() % 4 * 2 + j % 2;
        if (late) t += first;
        if (late && t >= n) continue;
        out[(t + late * 8) * op.n + tile * 16 + lane() / 4 + j / 2 * 8] = B(r[j]);
    }
}

// rotate() for the queries (32 heads) and the block's own keys and values
// (8 heads) in one launch. Later blocks place the committed rows.
template <bool Narrow>
__global__ void rotate_block(const B* q, const B* k, const B* v, const int* at, const B* qn, const B* kn,
                             B* query, B* keys, B* values) {
    int row = blockIdx.x / 40, h = blockIdx.x % 40, i = threadIdx.x;
    int t = at[0] + row;
    if (blockIdx.x >= 320) {
        row = (blockIdx.x - 320) / 8;
        h = 32 + blockIdx.x % 8;
        t = at[2] + row;
        row += 8;
    }
    bool own = h >= 32;
    float s, c;
    sincosf(float(t) * (1.f / powf(10000.f, i / 64.f)), &s, &c);
    ready();
    if (own) h -= 32;
    const B* x = (own ? k : q) + (row * (own ? 8 : 32) + h) * 128 + i;
    const B* norm = own ? kn : qn;
    float a = float(x[0]), b = float(x[64]);
    float inv = schnorm(reduce(a * a + b * b) / 128.f);
    a = float(B(a * inv * float(norm[i])));
    b = float(B(b * inv * float(norm[i + 64])));
    B lo = B(c * a - s * b), hi = B(c * b + s * a);
    if (!own) {
        B* out = query + ((h / 4) * 32 + row * 4 + h % 4) * 128 + i;
        out[0] = lo;
        out[64] = hi;
        return;
    }
    const B* w = v + (row * 8 + h) * 128 + i;
    put_row<Narrow, true>(keys, h, t, i, lo, hi);
    put_row<Narrow, false>(values, h, t, i, w[0], w[64]);
}

// One KV head and up to 256 keys against its 32 query vectors. Every warp
// scores 16 keys. Weights relative to the block's own maximum go through
// shared memory. Then each warp sums 16 value channels over half the keys.
// Values past the last key have weight zero and must be finite.
template <bool Narrow>
__global__ void draft_scan(const int* at, const B* query, const B* keys, const B* values, float4* part,
                           float2* stat, unsigned warmth) {
    auto e = extent(at[0]);
    int h = blockIdx.y, n = min(e.count - int(blockIdx.x) * Slice, Slice);
    size_t from = size_t(h) * 2 * W + e.first + blockIdx.x * Slice;
    constexpr int Row = Narrow ? 128 : 256;
    auto kb = reinterpret_cast<const Byte*>(keys) + from * Row;
    auto vb = reinterpret_cast<const Byte*>(values) + from * Row;
    auto ks = reinterpret_cast<const float*>(reinterpret_cast<const Byte*>(keys) + Codes) + from;
    auto vs = reinterpret_cast<const float*>(reinterpret_cast<const Byte*>(values) + Codes) + from;
    int g = lane() / 4, l = lane() % 4, w = warp();
    if (!lane() && w * 16 < n) {
        warm(kb + w * 16 * Row, 16 * Row, warmth);
        warm(vb + w * 16 * Row, 16 * Row, warmth);
    }
    ready();
    if (n <= 0) return;
    __shared__ __align__(16) B prob[16][32][16];
    __shared__ float side[16][32], peak[32];
    float c[4][4] = {};
    auto a = reinterpret_cast<const U*>(kb + (w * 16 + g) * Row) + l;
    auto b = reinterpret_cast<const U*>(query + (h * 32 + g) * 128) + l;
#pragma unroll
    for (int u = 0; u < 8; u++) {
        U a0, a1, a2, a3;
        if constexpr (Narrow) {
            U x = a[u * 4], y = a[u * 4 + 256];
            a0 = code_pair(x, x >> 8), a2 = code_pair(x >> 16, x >> 24);
            a1 = code_pair(y, y >> 8), a3 = code_pair(y >> 16, y >> 24);
        } else
            a0 = a[u * 8], a1 = a[u * 8 + 512], a2 = a[u * 8 + 4], a3 = a[u * 8 + 516];
#pragma unroll
        for (int s = 0; s < 4; s++) mma16(c[s], a0, a1, a2, a3, b[s * 512 + u * 8], b[s * 512 + u * 8 + 4]);
    }
    float unit[2] = {0.08838834765f, 0.08838834765f}, weight[2] = {1, 1};
    if constexpr (Narrow)
#pragma unroll
        for (int j = 0; j < 2; j++) {
            unit[j] *= ks[w * 16 + g + j * 8];
            weight[j] = vs[w * 16 + g + j * 8];
        }
    bool live[2] = {w * 16 + g < n, w * 16 + g + 8 < n};
#pragma unroll
    for (int s = 0; s < 4; s++) {
#pragma unroll
        for (int j = 0; j < 4; j++) c[s][j] = live[j / 2] ? c[s][j] * unit[j / 2] : -CUDART_INF_F;
#pragma unroll
        for (int j = 0; j < 2; j++) {
            float hi = fmaxf(c[s][j], c[s][j + 2]);
#pragma unroll
            for (int d = 4; d < 32; d *= 2) hi = fmaxf(hi, __shfl_xor_sync(~0u, hi, d));
            if (!g) side[w][s * 8 + 2 * l + j] = hi;
        }
    }
    __syncthreads();
    if (!w) {
        float hi = side[0][lane()];
#pragma unroll
        for (int j = 1; j < 16; j++) hi = fmaxf(hi, side[j][lane()]);
        peak[lane()] = hi;
    }
    __syncthreads();
#pragma unroll
    for (int s = 0; s < 4; s++)
#pragma unroll
        for (int j = 0; j < 2; j++) {
            int q = s * 8 + 2 * l + j;
            float x = __expf(c[s][j] - peak[q]), y = __expf(c[s][j + 2] - peak[q]);
            prob[w][q][g] = B(x * weight[0]);
            prob[w][q][g + 8] = B(y * weight[1]);
            x += y;
#pragma unroll
            for (int d = 4; d < 32; d *= 2) x += __shfl_xor_sync(~0u, x, d);
            if (!g) side[w][q] = x;
        }
    __syncthreads();
    int slot = blockIdx.x * 8 + h;
    if (!w) {
        float mass = 0;
#pragma unroll
        for (int j = 0; j < 16; j++) mass += side[j][lane()];
        stat[slot * 32 + lane()] = {peak[lane()], mass};
    }
    int half = w / 8, f = w % 8;
    float acc[2][2][4] = {};
#pragma unroll 4
    for (int i = 0; i < 8; i++) {
        int tile = half * 8 + i;
        U even[2], odd[2];
#pragma unroll
        for (int j = 0; j < 2; j++) {
            auto v = vb + (tile * 16 + 2 * l + j * 8) * Row + f * (Row / 8);
            if constexpr (Narrow) {
                U x = reinterpret_cast<const unsigned short*>(v)[g];
                U y = reinterpret_cast<const unsigned short*>(v)[g + 64];
                even[j] = code_pair(x, y);
                odd[j] = code_pair(x >> 8, y >> 8);
            } else {
                U x = reinterpret_cast<const U*>(v)[g], y = reinterpret_cast<const U*>(v)[g + 64];
                even[j] = __byte_perm(x, y, 0x5410);
                odd[j] = __byte_perm(x, y, 0x7632);
            }
        }
#pragma unroll
        for (int s = 0; s < 2; s++) {
            auto p = reinterpret_cast<const U*>(prob[tile][s * 16 + g]) + l;
            U a0 = p[0], a1 = p[64], a2 = p[4], a3 = p[68];
            mma16(acc[s][0], a0, a1, a2, a3, even[0], even[1]);
            mma16(acc[s][1], a0, a1, a2, a3, odd[0], odd[1]);
        }
    }
    __syncthreads();
    // The weights are no longer needed. Their 16 KiB carry one half over.
    auto carry = reinterpret_cast<float4*>(&prob[0][0][0]) + (f * 32 + lane()) * 4;
#pragma unroll
    for (int s = 0; s < 2; s++)
#pragma unroll
        for (int j = 0; j < 2; j++)
            if (half)
                carry[s * 2 + j] = {acc[s][0][j * 2], acc[s][1][j * 2], acc[s][0][j * 2 + 1],
                                    acc[s][1][j * 2 + 1]};
    __syncthreads();
    if (half) return;
#pragma unroll
    for (int s = 0; s < 2; s++)
#pragma unroll
        for (int j = 0; j < 2; j++) {
            float4 o = carry[s * 2 + j];
            int q = s * 16 + g + j * 8;
            part[(slot * 32 + q) * 32 + f * 4 + l] = {o.x + acc[s][0][j * 2], o.y + acc[s][1][j * 2],
                                                      o.z + acc[s][0][j * 2 + 1],
                                                      o.w + acc[s][1][j * 2 + 1]};
        }
}

// Join the slices and return to row-major heads for the output projection.
__global__ void draft_merge(const int* at, const float* part, const float2* stat, B* out) {
    ready();
    int parts = div_up(extent(at[0]).count, Slice);
    int h = blockIdx.x, t = blockIdx.y, i = threadIdx.x;
    int q = t * 4 + h % 4;
    float hi = -CUDART_INF_F, mass = 0, sum = 0;
    for (int j = 0; j < parts; j++) hi = fmaxf(hi, stat[(j * 8 + h / 4) * 32 + q].x);
    for (int j = 0; j < parts; j++) {
        int slot = (j * 8 + h / 4) * 32 + q;
        float2 s = stat[slot];
        float e = __expf(s.x - hi);
        mass += e * s.y;
        sum += e * part[slot * 128 + i];
    }
    out[(t * 32 + h) * 128 + i] = B(sum / mass);
}

// Gate and up projections of 16 features with their product.
template <int Bits>
__global__ void gate_up(const Linear gate, const Linear up, const B* x, B* out, unsigned warmth) {
    int tile = blockIdx.x, side = warp() / 4;
    if (threadIdx.x % 128 == 0) warm_weights<Bits>(side ? up : gate, tile, warmth);
    ready();
    float c[4] = {};
    split_dot<Bits>(side ? up : gate, tile, x, warp() % 4, 4, c);
    __shared__ float4 partial[8][32];
    partial[warp()][lane()] = {c[0], c[1], c[2], c[3]};
    __syncthreads();
    if (warp()) return;
    float r[2][4];
#pragma unroll
    for (int j = 0; j < 2; j++) {
#pragma unroll
        for (int s = 0; s < 4; s++) {
            float4 p = partial[j * 4 + s][lane()];
            r[j][0] = s ? r[j][0] + p.x : p.x;
            r[j][1] = s ? r[j][1] + p.y : p.y;
            r[j][2] = s ? r[j][2] + p.z : p.z;
            r[j][3] = s ? r[j][3] + p.w : p.w;
        }
    }
#pragma unroll
    for (int j = 0; j < 4; j++) {
        float s = float(B(r[0][j]));
        out[(lane() % 4 * 2 + j % 2) * F + tile * 16 + lane() / 4 + j / 2 * 8] =
            B(s * sig(s) * float(B(r[1][j])));
    }
}

// Exact scores of the screened candidates, one per list entry.
__global__ void rescore_list(const B* x, const B* w, const int* ids, float* score, int size) {
    ready();
    int t = blockIdx.y, slot = t * size + blockIdx.x * 4 + warp(), r = ids[slot];
    float s = 0;
    if (r < V) {
#pragma unroll
        for (int j = 0; j < 9; j++) {
            int d = j * 32 + lane();
            uint4 a = reinterpret_cast<const uint4*>(w + size_t(r) * D)[d];
            uint4 b = reinterpret_cast<const uint4*>(x + t * D)[d];
#pragma unroll
            for (int i = 0; i < 4; i++) {
                auto u = widen(reinterpret_cast<U*>(&a)[i]), v = widen(reinterpret_cast<U*>(&b)[i]);
                s = fmaf(u.x, v.x, s);
                s = fmaf(u.y, v.y, s);
            }
        }
        s = warp_reduce(s);
    } else
        s = -CUDART_INF_F;
    if (!lane()) score[slot] = s;
}

// The sixteen best of each list, ties to the smaller ID as in shortlist().
template <int Keep>
__global__ void best16(const int* list, const float* score, DraftScores* out, float* top) {
    ready();
    int step = blockIdx.x, ids[Keep];
    float v[Keep];
#pragma unroll
    for (int j = 0; j < Keep; j++) {
        int i = (step * Keep + j) * 256 + threadIdx.x;
        ids[j] = list[i];
        v[j] = score[i];
    }
    __shared__ int wins[8];
#pragma unroll 1
    for (int j = 0; j < 16; j++) {
        float best = v[0];
#pragma unroll
        for (int i = 1; i < Keep; i++) best = fmaxf(best, v[i]);
        best = reduce<true>(best);
        int winner = V;
#pragma unroll
        for (int i = 0; i < Keep; i++)
            if (v[i] == best) winner = min(winner, ids[i]);
        winner = __reduce_min_sync(~0u, winner);
        if (!lane()) wins[warp()] = winner;
        __syncthreads();
        winner = __reduce_min_sync(~0u, lane() < 8 ? wins[lane()] : V);
        if (!threadIdx.x) {
            out->id[step][j] = winner;
            top[step * 16 + j] = best;
        }
#pragma unroll
        for (int i = 0; i < Keep; i++)
            if (ids[i] == winner) v[i] = -CUDART_INF_F;
    }
}

// transitions() with the anchor and the sixteen scores from the device.
__global__ void link_scores(DraftScores* out, const float* top, const int* at, const B* pred, const B* succ,
                            const B* feat) {
    ready();
    int i = blockIdx.x, p = blockIdx.y, j = warp();
    int a = i ? out->id[i - 1][p] : at[1], b = out->id[i][j];
    float v = 0;
#pragma unroll
    for (int k = 0; k < 8; k++) {
        int f = k * 32 + lane();
        v += float(pred[a * 256 + f]) * float(succ[b * 256 + f]) * float(feat[i * 256 + f]);
    }
    v = warp_reduce(v);
    if (!lane()) out->score[i][p][j] = 30.f * tanh_fast((top[i * 16 + j] + v) / 30.f);
}

// rotate<false>() for the committed rows of all five layers.
struct Placement {
    const B *k[5], *v[5], *norm[5];
    B *keys[5], *values[5];
};

template <bool Narrow> __global__ void place_context(const __grid_constant__ Placement p, const int* at) {
    int row = blockIdx.y, h = blockIdx.x, z = blockIdx.z, i = threadIdx.x;
    int t = at[2] + row, read = (row * 8 + h) * 128 + i;
    float s, c;
    sincosf(float(t) * (1.f / powf(10000.f, i / 64.f)), &s, &c);
    ready();
    float a = float(p.k[z][read]), b = float(p.k[z][read + 64]);
    float inv = schnorm(reduce(a * a + b * b) / 128.f);
    a = float(B(a * inv * float(p.norm[z][i])));
    b = float(B(b * inv * float(p.norm[z][i + 64])));
    B lo = B(c * a - s * b), hi = B(c * b + s * a);
    put_row<Narrow, true>(p.keys[z], h, t, i, lo, hi);
    put_row<Narrow, false>(p.values[z], h, t, i, p.v[z][read], p.v[z][read + 64]);
}

#define DRAFT_BITS(BITS, CALL)                                                                             \
    switch (BITS) {                                                                                        \
        case 4: {                                                                                          \
            constexpr int Bits = 4;                                                                        \
            CALL;                                                                                          \
            break;                                                                                         \
        }                                                                                                  \
        case 5: {                                                                                          \
            constexpr int Bits = 5;                                                                        \
            CALL;                                                                                          \
            break;                                                                                         \
        }                                                                                                  \
        default: {                                                                                         \
            constexpr int Bits = 6;                                                                        \
            CALL;                                                                                          \
        }                                                                                                  \
    }
} // namespace

// The fused path needs the grouped 4- to 6-bit weights and the vocabulary
// screen. Other formats keep the separate kernels.
void Draft::prepare_fused(Model& m) {
    auto compact = [](const Linear& l) { return l.group_scale && l.bits >= 4 && l.bits <= 6; };
    fused = setting("GB10_DRAFT_FUSE", 0) && m.draft_keep;
    for (auto& l : layers)
        fused = fused && compact(l.conv[0]) && compact(l.conv[1]) && compact(l.gate) && compact(l.up) &&
                l.gate.bits == l.up.bits;
    if (!fused) return;
    narrow = setting("GB10_DRAFT_KV8", 0) != 0;
    share = setting("GB10_DRAFT_SHARE", 0) != 0;
    for (auto& l : layers) share = share && l.q.bits == l.k.bits && l.q.bits == l.v.bits && compact(l.q);
    auto& pool = m.d.pool;
    at = pool.get<int>(3);
    part = pool.get<float>(Slices * 256 * 128);
    stat = pool.get<float2>(Slices * 256);
    listed = pool.get<float>(7 * 256 * m.draft_keep);
    best = pool.get<float>(7 * 16);
    rows = pool.get<B>(10 * MaxCheck * K);
    for (auto& l : layers) {
        GPU(cudaMemsetAsync(l.keys, 0, K * 2 * W * sizeof(B), m.d.s));
        GPU(cudaMemsetAsync(l.values, 0, K * 2 * W * sizeof(B), m.d.s));
    }
}

void Draft::block(Model& m, int n) {
    auto& d = m.d;
    auto s = d.s;
    static const unsigned warmth = setting("GB10_WARM", 0);
    const bool shared = n && share;
    if (n && !shared) condition_fused(m, n);
    const int late = shared ? n : 0;
    open_block<<<8 + late, 256, 0, s>>>(m.embed, m.embed_norm, at, layers[0].norm[0], residual, hid,
                                        context, projected_norm);
    for (int j = 0; j < 5; j++) {
        auto& l = layers[j];
        for (int side = 0; side < 2; side++) {
            auto& conv = l.conv[side];
            DRAFT_BITS(conv.bits, (side_conv<Bits><<<dim3(9, 2), 512, 0, s>>>(conv, hid, l.kernel[side], cv,
                                                                              proj, warmth)));
            if (!side) {
                if (shared) {
                    int tiles = HeadTiles + (n > 8 ? 2 * K / 16 : 0);
                    DRAFT_BITS(l.q.bits, (head_rows<Bits><<<tiles, 128, 0, s>>>(l.q, l.k, l.v, cv, context,
                                                                                q, k, v, n, warmth)));
                } else
                    parallel(d, 8, {{l.q, cv, q}, {l.k, cv, k}, {l.v, cv, v}});
                if (narrow)
                    rotate_block<true>
                        <<<320 + 8 * late, 64, 0, s>>>(q, k, v, at, l.qn, l.kn, query, l.keys, l.values);
                else
                    rotate_block<false>
                        <<<320 + 8 * late, 64, 0, s>>>(q, k, v, at, l.qn, l.kn, query, l.keys, l.values);
                if (narrow)
                    draft_scan<true><<<dim3(Slices, 8), 512, 0, s>>>(
                        at, query, l.keys, l.values, reinterpret_cast<float4*>(part), stat, warmth);
                else
                    draft_scan<false><<<dim3(Slices, 8), 512, 0, s>>>(
                        at, query, l.keys, l.values, reinterpret_cast<float4*>(part), stat, warmth);
                draft_merge<<<dim3(32, 8), 128, 0, s>>>(at, part, stat, q);
                l.o.run(d, q, 8, delta);
            } else {
                DRAFT_BITS(l.gate.bits,
                           (gate_up<Bits><<<F / 16, 256, 0, s>>>(l.gate, l.up, cv, ga, warmth)));
                l.down.run(d, ga, 8, delta);
            }
            if (j == 4 && side)
                close_block<true><<<8, 256, 0, s>>>(delta, proj, l.kernel[side], residual, last_norm, hid);
            else
                close_block<false><<<8, 256, 0, s>>>(delta, proj, l.kernel[side], residual,
                                                     side ? layers[j + 1].norm[0] : l.norm[1], hid);
        }
    }
    hp.run(d, hid, 7, low);
    int keep = m.draft_keep;
    m.index.rank(d, hid, 7, logits, keep);
    rescore_list<<<dim3(keep * 64, 7), 128, 0, s>>>(hid, m.index.w, m.index.ids, listed, keep * 256);
    switch (keep) {
        case 2:
            best16<2><<<7, 256, 0, s>>>(m.index.ids, listed, scores, best);
            break;
        case 4:
            best16<4><<<7, 256, 0, s>>>(m.index.ids, listed, scores, best);
            break;
        case 8:
            best16<8><<<7, 256, 0, s>>>(m.index.ids, listed, scores, best);
            break;
        default:
            best16<16><<<7, 256, 0, s>>>(m.index.ids, listed, scores, best);
    }
    link_scores<<<dim3(7, 16), 512, 0, s>>>(scores, best, at, pred, succ, low);
}

void Draft::launch(Model& m, int pos, int anchor) {
    auto& d = m.d;
    // condition() leaves up to MaxCheck committed rows to this launch.
    int now[3] = {pos, anchor, pos - pending}, n = pending;
    pending = 0;
    GPU(cudaMemcpyAsync(at, now, sizeof(now), cudaMemcpyHostToDevice, d.s));
    static bool captured = setting("GB10_GRAPH", 1) != 0;
    if (!captured) return block(m, n);
    auto& graph = graphs[n];
    if (!graph) {
        cudaGraph_t g = nullptr;
        GPU(cudaStreamBeginCapture(d.s, cudaStreamCaptureModeThreadLocal));
        try {
            block(m, n);
        } catch (...) {
            cudaStreamEndCapture(d.s, &g);
            if (g) cudaGraphDestroy(g);
            throw;
        }
        GPU(cudaStreamEndCapture(d.s, &g));
        static int overlap = setting("GB10_EARLY", 0);
        if (overlap) {
            int links = early::link(g);
            if (overlap > 1) fprintf(stderr, "EARLY draft rows=%d links=%d\n", n, links);
        }
        auto e = cudaGraphInstantiate(&graph, g, 0);
        GPU(cudaGraphDestroy(g));
        GPU(e);
    }
    GPU(cudaGraphLaunch(graph, d.s));
}

// The five context projections share one input. Few rows need no buffer
// larger than a verification, so all layers go through two launches.
void Draft::condition_fused(Model& m, int n) {
    auto& d = m.d;
    norm_rows<<<n, 256, 0, d.s>>>(context, projected_norm, context);
    Placement p{};
    for (int j = 0; j < 5; j++) {
        auto& l = layers[j];
        p.k[j] = rows + 2 * j * MaxCheck * K;
        p.v[j] = p.k[j] + MaxCheck * K;
        p.norm[j] = l.kn;
        p.keys[j] = l.keys;
        p.values[j] = l.values;
    }
    auto product = [&](int j, bool value) {
        return Product{value ? layers[j].v : layers[j].k, context, const_cast<B*>(value ? p.v[j] : p.k[j])};
    };
    parallel(d, n,
             {product(0, false), product(0, true), product(1, false), product(1, true), product(2, false),
              product(2, true)});
    parallel(d, n, {product(3, false), product(3, true), product(4, false), product(4, true)});
    if (narrow)
        place_context<true><<<dim3(8, n, 5), 64, 0, d.s>>>(p, at);
    else
        place_context<false><<<dim3(8, n, 5), 64, 0, d.s>>>(p, at);
}

// One layer's rows of a longer history. Only the eight-bit cache needs it.
void Draft::place_long(Model& m, const DraftLayer& l, int n) {
    Placement p{{k}, {v}, {l.kn}, {l.keys}, {l.values}};
    place_context<true><<<dim3(8, n, 1), 64, 0, m.d.s>>>(p, at);
}
