#pragma once

// Greedy only. Bound the difference between a four-bit projection and
// the actual output row. A warp can skip its entire sixteen-row tile
// only when all its upper bounds fall below a known candidate in every
// query. Otherwise execute exactly the usual BF16 head kernel for it.
//
// For ideal dots the interval follows from Cauchy-Schwarz. Norm sums
// round upwards. In addition we allow 0.2% of the product of the norms
// per GEMM plus a guard around ties. This is a device-specific margin,
// not an assertion about unspecified tensor-core reduction orders.
DEV float sum_upper(float v) {
    __shared__ float sums[8];
#pragma unroll
    for (int i = 16; i; i >>= 1) v = __fadd_ru(v, __shfl_xor_sync(~0u, v, i));
    __syncthreads();
    if (!lane()) sums[warp()] = v;
    __syncthreads();
    v = lane() < 8 ? sums[lane()] : 0.f;
#pragma unroll
    for (int i = 4; i; i >>= 1) v = __fadd_ru(v, __shfl_xor_sync(~0u, v, i));
    return v;
}

// Reconstruct the exact BF16 operands of the proxy. Include the scale
// conversion and the final rounding of each dequantized weight.
__global__ void bounds_for_head(Linear proxy, float* radius) {
    int row = blockIdx.x;
    float err = 0, raw = 0, approx = 0;
#pragma unroll
    for (int j = 0; j < 9; j++) {
        int col = threadIdx.x + j * 256;
        int group = row / 16 * (D / 64) + col / 64;
        int at = group * 128 + (col % 64 / 16) * 32 + (row % 8) * 4 + (col % 8 / 2);
        U word = reinterpret_cast<const U*>(proxy.pack)[at];
        int part = (col % 16 / 8) * 2 + (row % 16 / 8);
        U pair = reinterpret_cast<const U*>(proxy.group_scale)[group * 8 + row % 8];
        U scale = row % 16 < 8 ? __byte_perm(pair, 0, 0x1010) : __byte_perm(pair, 0, 0x3232);
        float2 restored = widen(expand<4>(word, 0, part, scale));
        float w = float(proxy.weight[row * D + col]);
        float q = col % 2 ? restored.y : restored.x;
        float delta = __fsub_ru(fmaxf(w, q), fminf(w, q));
        err = __fmaf_ru(delta, delta, err);
        raw = __fmaf_ru(w, w, raw);
        approx = __fmaf_ru(q, q, approx);
    }
    float difference = __fsqrt_ru(sum_upper(err));
    float exact_norm = __fsqrt_ru(sum_upper(raw));
    float rough_norm = __fsqrt_ru(sum_upper(approx));
    if (!threadIdx.x) radius[row] = __fmaf_ru(.002f, __fadd_ru(exact_norm, rough_norm), difference);
}

DEV int guard_best(float score, int id) {
    __shared__ int indices[8];
    float peak = reduce<true>(score);
    int best = __reduce_min_sync(~0u, score == peak ? id : V);
    if (!lane()) indices[warp()] = best;
    __syncthreads();
    return __reduce_min_sync(~0u, lane() < 8 ? indices[lane()] : V);
}

__global__ void choose_centers(const float* x, int* choices) {
    int t = blockIdx.y, bin = blockIdx.x;
    float peak = -CUDART_INF_F;
    int id = V;
#pragma unroll
    for (int k = 0; k < 4; k++) {
        int i = threadIdx.x + bin * 256 + 65536 * k;
        if (i < V) {
            float v = x[t * Padded + i];
            if (v > peak) {
                peak = v;
                id = i;
            }
        }
    }
    int best = guard_best(peak, id);
    if (!threadIdx.x) choices[t * 256 + bin] = best;
}

__global__ void lower_bound(const B* w, const B* x, const int* choices, const float* logits, float2* cut) {
    int query = blockIdx.x, i = threadIdx.x;
    int id = choices[query * 256 + i];
    float peak = id < V ? logits[query * Padded + id] : -CUDART_INF_F;
    int best = guard_best(peak, id);
    if (best >= V) {
        if (!i) cut[query] = {CUDART_INF_F, -CUDART_INF_F};
        return;
    }
    float ss = 0, ww = 0, score = 0;
#pragma unroll
    for (int j = 0; j < 9; j++) {
        float a = float(x[query * D + i + 256 * j]);
        float b = float(w[best * D + i + 256 * j]);
        ss = __fmaf_ru(a, a, ss);
        ww = __fmaf_ru(b, b, ww);
        score = fmaf(a, b, score);
    }
    float nx = __fsqrt_ru(sum_upper(ss));
    float nw = __fsqrt_ru(sum_upper(ww));
    float dot = reduce(score);
    // Do not prune near the saturating part of the final tanh. The
    // extra half-logit margin retains close and soft-capped ties.
    float lower = __fmaf_rd(-.004f, __fmul_ru(nx, nw), dot);
    if (!i) cut[query] = {nx, fminf(96.f, lower) - .5f};
}

DEV bool keep_tile(const float* logits, const float* radius, const float2* cut, int tile, int m) {
    int id = tile * 16 + lane() % 16;
    float margin = radius[id];
    bool keep = false;
#pragma unroll
    for (int j = 0; j < 4; j++) {
        int row = blockIdx.y * 8 + lane() / 16 + 2 * j;
        if (row < m && id < V) {
            auto bound = cut[row];
            float upper = __fmaf_ru(margin, bound.x, logits[row * Padded + id]);
            keep |= !(upper < bound.y);
        }
    }
    return __any_sync(~0u, keep);
}
