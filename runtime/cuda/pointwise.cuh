#pragma once
#include "layers.cuh"
#include "planes.cuh"

namespace {
// Token-persistent state lives in the rings. No speculative position can
// overwrite an input that a shorter accepted prefix would still need.
__global__ void remember(Inputs in, int n, Position pos) {
    ready();
    int stream = blockIdx.z, t = n - 1 - blockIdx.y;
    Stream a = in.a[stream];
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < a.width) a.hist[((pos + t) % History) * a.width + i] = a.x[t * a.width + i];
}

__global__ void tap(const B* x, B* taps, Position pos, int plane) {
    ready();
    int t = blockIdx.y;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    taps[((pos + t) % Ring * 4 + plane) * D + i] = x[t * D + i];
}

__global__ void embedding(const B* table, const B* norm, const int* ids, B* out, bool perturb) {
    ready();
    int t = blockIdx.x;
    const B* row = table + ids[t] * D;
    float v[9], s = 0;
#pragma unroll
    for (int j = 0; j < 9; j++) {
        int f = j * 256 + threadIdx.x;
        B x = row[f];
        if (perturb) {
            auto b = __bfloat16_as_ushort(x);
            x = __ushort_as_bfloat16(b ^ 1u);
        }
        v[j] = float(x);
        s += sq(v[j]);
    }
    float a = schnorm(reduce(s) / D);
#pragma unroll
    for (int j = 0; j < 9; j++) {
        int f = j * 256 + threadIdx.x;
        out[t * D + f] = B(v[j] * a * float(norm[f]));
    }
}

__global__ void static_conv(Stream src, B* out, Position pos, bool store) {
    ready();
    int f = blockIdx.x * blockDim.x + threadIdx.x, t = blockIdx.y;
    out[t * D + f] = src.conv(t, f, pos);
    if (store) src.hist[((pos + t) % History) * D + f] = src.x[t * D + f];
}

__global__ void update(Stream src, const B* prev, const B* add, B* next, Position pos, bool store) {
    ready();
    int t = blockIdx.y, f = blockIdx.x * blockDim.x + threadIdx.x;
    int at = t * D + f;
    float x = float(add[at]) + (prev ? float(prev[at]) : 0.f);
    next[at] = B(x + float(src.conv(t, f, pos)));
    if (store) src.hist[((pos + t) % History) * D + f] = src.x[at];
}

// Each row attends to the RMS-normalized completed blocks and the open
// block. A pending attention addend enters the latter before rounding.
template <int N, bool Together = false, bool Cross = false>
__global__ void mix(Stack stack, const B* add, const float* query, const B* norm, B* out, float* raw,
                    const float* other = nullptr) {
    ready();
    if (Cross) {
        int j = blockIdx.y;
        query = ((j == 1 || j == 2) ? other : query) + (j >= 2) * D;
        raw += j * gridDim.x * D;
    }
    __shared__ float2 stat[N][8];
    int t = blockIdx.x;
    float data[N][9], scores[N], inv[N], high = -CUDART_INF_F;
#pragma unroll
    for (int i = 0; i < N; i++) {
        float sum = 0, dot = 0;
#pragma unroll
        for (int j = 0; j < 9; j++) {
            int f = j * 256 + threadIdx.x, at = t * D + f;
            float v = float(stack.x[i][at]);
            if (i == N - 1 && add) v += float(add[at]);
            data[i][j] = v;
            sum += v * v;
            if (N > 1) dot += v * (query[f] * (1.f / 48.f));
        }
        if (Together) {
            float2 p = {warp_reduce(sum), warp_reduce(dot)};
            if (!lane()) stat[i][warp()] = p;
        } else {
            inv[i] = schnorm(reduce(sum) / D);
            scores[i] = reduce(dot) * inv[i];
            high = fmaxf(high, scores[i]);
        }
    }
    if (Together) {
        __syncthreads();
#pragma unroll
        for (int i = 0; i < N; i++) {
            float2 p = lane() < 8 ? stat[i][lane()] : float2{0, 0};
            inv[i] = schnorm(warp_reduce(p.x) / D);
            scores[i] = warp_reduce(p.y) * inv[i];
            high = fmaxf(high, scores[i]);
        }
    }
    float mass = 0;
#pragma unroll
    for (int i = 0; i < N; i++) {
        scores[i] = __expf(scores[i] - high);
        mass += scores[i];
    }
    float u[9] = {};
#pragma unroll
    for (int i = 0; i < N; i++) {
        float coeff = (scores[i] / mass) * inv[i];
#pragma unroll
        for (int j = 0; j < 9; j++) u[j] += coeff * data[i][j];
    }
    if (raw) {
#pragma unroll
        for (int j = 0; j < 9; j++) raw[t * D + j * 256 + threadIdx.x] = u[j];
    } else {
        float ss = 0;
#pragma unroll
        for (int j = 0; j < 9; j++) {
            if (N == 1) u[j] = data[0][j];
            ss += sq(u[j]);
        }
        float a = schnorm(reduce(ss) / D);
#pragma unroll
        for (int j = 0; j < 9; j++) {
            int f = j * 256 + threadIdx.x;
            out[t * D + f] = B(u[j] * a * float(norm[f]));
        }
    }
}

void attend_blocks(Device& d, int count, int n, Stack stack, const B* add, const float* query,
                   const B* norm, B* out, float* raw = nullptr) {
#define MIX(i)                                                                                             \
    case i:                                                                                                \
        if ((tighten() & 4) && n <= MaxCheck)                                                              \
            mix<i, true><<<n, 256, 0, d.s>>>(stack, add, query, norm, out, raw);                           \
        else                                                                                               \
            mix<i><<<n, 256, 0, d.s>>>(stack, add, query, norm, out, raw);                                 \
        break
    switch (count) {
        MIX(1);
        MIX(2);
        MIX(3);
        MIX(4);
        MIX(5);
        default:
            throw std::runtime_error("bad block count");
    }
#undef MIX
}

DEV void normalize_row(const float* a, const float* b, B* out) {
    int t = blockIdx.x;
    auto row = (blockIdx.y ? b : a) + t * D;
    float val[9], s = 0;
#pragma unroll
    for (int j = 0; j < 9; j++) {
        val[j] = row[j * 256 + threadIdx.x];
        s += sq(val[j]);
    }
    float inv = schnorm(reduce(s) / D);
#pragma unroll
    for (int j = 0; j < 9; j++) out[(t * 2 + blockIdx.y) * D + j * 256 + threadIdx.x] = B(inv * val[j]);
}

__global__ void normalize_pair(const float* a, const float* b, B* out) {
    ready();
    normalize_row(a, b, out);
}

DEV void control_row(const float* a, const float* b, const float* gain, const float* forget, const B* scale,
                     B* out) {
    int t = blockIdx.x;
    float val[9], s = 0;
#pragma unroll
    for (int j = 0; j < 9; j++) {
        int i = t * D + j * 256 + threadIdx.x;
        val[j] = (1.f - tanh_fast(forget[i])) * a[i] + tanh_fast(gain[i]) * b[i];
        s += sq(val[j]);
    }
    float inv = schnorm(reduce(s) / D);
#pragma unroll
    for (int j = 0; j < 9; j++) {
        int f = j * 256 + threadIdx.x;
        out[t * D + f] = B(val[j] * inv * float(scale[f]));
    }
}

__global__ void control(const float* a, const float* b, const float* gain, const float* forget,
                        const B* scale, B* out) {
    ready();
    control_row(a, b, gain, forget, scale, out);
}

// The three attention-side controller blends of one visit have disjoint
// inputs and outputs. Stream j of a batched launch runs exactly the
// arithmetic of a single launch for that blend.
struct Blends {
    const float *a[3], *b[3], *gain[3], *forget[3];
    const B* scale[3];
    B *pair[3], *out[3];
};

__global__ void normalize_pairs(const __grid_constant__ Blends s) {
    ready();
    int j = blockIdx.z;
    normalize_row(s.a[j], s.b[j], s.pair[j]);
}

__global__ void controls(const __grid_constant__ Blends s) {
    ready();
    int j = blockIdx.z;
    control_row(s.a[j], s.b[j], s.gain[j], s.forget[j], s.scale[j], s.out[j]);
}

// Controller gain and forget products z[n x 64] W[2304 x 64]^T with BF16
// operands and FP32 results, for up to three controllers (blockIdx.z).
// Four k16 tensor-core products accumulate into one register set in k
// order, starting from zero. For 2 to 16 rows this matched the cuBLAS
// GEMM that Linear::run issues here bit for bit (cuBLAS 13.0, sm_121,
// random and scaled operands). One row stays on cuBLAS, which takes a
// GEMV with another order there.
struct Gates {
    const B* z[3];
    const B *gain_w[3], *forget_w[3];
    float *gain[3], *forget[3];
    // Blend: inputs of control_row(), and the weights in MMA order.
    const float *a[3], *b[3];
    const uint4 *gain_pack[3], *forget_pack[3];
    const U *gain_plane[3], *forget_plane[3];
};

// With Blend the two products stay in registers. The gated sum of a and b
// is written in their place, to gain, for settle() to normalize.
template <bool Blend, bool Packed, bool Planes = false>
__global__ void gates(const __grid_constant__ Gates p, int n, unsigned warmth) {
    int j = blockIdx.z, f0 = (blockIdx.x * 4 + warp()) * 16;
    if (!lane()) {
        warm(p.gain_w[j] + f0 * 64, 16 * 64 * 2, warmth);
        warm(p.forget_w[j] + f0 * 64, 16 * 64 * 2, warmth);
    }
    ready();
    int g = lane() / 4, l = lane() % 4, t = blockIdx.y * 8 + g;
    auto wg = reinterpret_cast<const U*>(p.gain_w[j] + f0 * 64);
    auto wf = reinterpret_cast<const U*>(p.forget_w[j] + f0 * 64);
    auto z = reinterpret_cast<const U*>(p.z[j] + t * 64);
    float a[4], b[4];
    if constexpr (Blend)
#pragma unroll
        for (int i = 0; i < 4; i++) {
            int at = min(n - 1, blockIdx.y * 8 + 2 * l + i % 2) * D + f0 + g + (i / 2) * 8;
            a[i] = p.a[j][at];
            b[i] = p.b[j][at];
        }
    float cg[4] = {}, cf[4] = {};
    Thin tg[4], tf[4];
    if constexpr (Planes) {
#pragma unroll
        for (int k = 0; k < 4; k++) {
            tg[k] = thin_load(p.gain_plane[j], f0 / 4 + k, D / 4);
            tf[k] = thin_load(p.forget_plane[j], f0 / 4 + k, D / 4);
        }
    }
#pragma unroll
    for (int k = 0; k < 32; k += 8) {
        U b0 = t < n ? z[k + l] : 0u, b1 = t < n ? z[k + 4 + l] : 0u;
        if constexpr (Packed) {
            int tile = f0 / 4 + k / 8;
            uint4 u, v;
            if constexpr (Planes) {
                u = thin_value(tg[k / 8], p.gain_pack[j], tile);
                v = thin_value(tf[k / 8], p.forget_pack[j], tile);
            } else {
                u = p.gain_pack[j][tile * 32 + lane()];
                v = p.forget_pack[j][tile * 32 + lane()];
            }
            mma16(cg, u.x, u.y, u.z, u.w, b0, b1);
            mma16(cf, v.x, v.y, v.z, v.w, b0, b1);
            continue;
        }
        mma16(cg, wg[g * 32 + k + l], wg[(g + 8) * 32 + k + l], wg[g * 32 + k + 4 + l],
              wg[(g + 8) * 32 + k + 4 + l], b0, b1);
        mma16(cf, wf[g * 32 + k + l], wf[(g + 8) * 32 + k + l], wf[g * 32 + k + 4 + l],
              wf[(g + 8) * 32 + k + 4 + l], b0, b1);
    }
#pragma unroll
    for (int i = 0; i < 4; i++) {
        int f = f0 + g + (i / 2) * 8, row = blockIdx.y * 8 + 2 * l + i % 2;
        if (row >= n) continue;
        if constexpr (Blend) {
            p.gain[j][row * D + f] = (1.f - tanh_fast(cf[i])) * a[i] + tanh_fast(cg[i]) * b[i];
        } else {
            p.gain[j][row * D + f] = cg[i];
            p.forget[j][row * D + f] = cf[i];
        }
    }
}

DEV float clip(float ss, float threshold) {
    return fminf(1.f, threshold / (sqrtf(ss) + 1e-6f));
}

__global__ void prepare_q(B* q, B* r, const B* qscale, const B* rscale, Position pos, bool global) {
    ready();
    int t = blockIdx.y, h = blockIdx.x;
    int f = threadIdx.x;
    int qi = (t * 24 + h) * 128 + f, ri = (t * 24 + h) * 16 + f;
    float a = float(q[qi]) * float(qscale[h * 128 + f]);
    float b = f < 16 ? float(r[ri]) * float(rscale[h * 16 + f]) : 0.f;
    a = float(B(a * clip(reduce(a * a), 22.62741699797f)));
    b = float(B(b * clip(reduce(b * b), 8.f)));
    float gain = global ? 1.f + 0.1f * logf(fmaxf(1.f, (pos + t + 1) / 8192.f)) : 1.f;
    q[qi] = B(a * gain);
    if (f < 16) r[ri] = B(b * gain);
}

// Late: the inputs were complete before the preceding launch passed ready().
template <bool Late>
__global__ void prepare_kv(Inputs in, KV store, const B* dyn, int n, Position pos, B* k_out, B* v_out,
                           bool save) {
    if (!Late) ready();
    int h = blockIdx.x, t = blockIdx.y, v = blockIdx.z;
    int c = 2 * threadIdx.x;
    Stream s = in.a[v];
    const auto coef = store.global ? dyn + v * n * 32 : nullptr;
    float x, y;
    if (Late) {
        float2 u = s.conv2(t, h * 128 + c, pos, coef);
        x = u.x;
        y = u.y;
    } else {
        x = float(s.conv(t, h * 128 + c, pos, coef));
        y = float(s.conv(t, h * 128 + c + 1, pos, coef));
    }
    float ss = reduce(x * x + y * y);
    float a = v ? schnorm(ss / 128.f) : clip(ss, 22.62741699797f);
    B k = B(a * x), l = B(a * y);
    if (k_out) {
        B* row = (v ? v_out : k_out) + t * K + h * 128 + c;
        row[0] = k;
        row[1] = l;
    }
    if (save) {
        int f = h * 128 + c;
        auto dst = s.hist + ((pos + t) % History) * K + f;
        *reinterpret_cast<U*>(dst) = *reinterpret_cast<const U*>(s.x + t * K + f);
    }
    int at = tile_base(h, pos + t, store.capacity) + tile_index(pos + t, c);
    put_pair(v ? store.values : store.keys, at, store.wide, k, l);
    if (Late) settled();
}

__global__ void softcap(float* logits) {
    ready();
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < V) {
        auto& v = logits[blockIdx.y * Padded + i];
        v = 30.f * tanh_fast(v * (1.f / 30.f));
    }
}
} // namespace
