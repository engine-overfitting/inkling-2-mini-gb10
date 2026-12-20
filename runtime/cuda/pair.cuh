#pragma once

// The two repeated passes use the same mixed vector twice. The
// bottleneck projection consumes a normalized BF16 copy and the gate
// consumes the original FP32 values. Emit both from registers. The
// projections read [a,b] interleaved by token, one array per controller.
template <int N, int Streams>
__global__ void prepare_controls(Stack stack, const B* add, const float* common, const float* kv,
                                 float* raw, B* pair, bool repeat) {
    int t = blockIdx.x, n = gridDim.x;
    float data[N][9], inv[N];
#pragma unroll
    for (int i = 0; i < N; i++) {
        float sum = 0;
#pragma unroll
        for (int j = 0; j < 9; j++) {
            int f = t * D + j * 256 + threadIdx.x;
            float v = float(stack.x[i][f]);
            if (i == N - 1 && add) v += float(add[f]);
            data[i][j] = v;
            sum += v * v;
        }
        inv[i] = schnorm(reduce(sum) / D);
    }
    // The previous pass contributes four keys (Q, K, V, MLP).
    // Compute all four from the same two cached input rows.
#pragma unroll 1
    for (int h = 0; h < Streams; h++) {
        const float* query;
        if constexpr (Streams == 4)
            query = (h == 1 || h == 2 ? kv : common) + (h >= 2) * D;
        else
            query = common + h * D;
        float high = -CUDART_INF_F, scores[N];
#pragma unroll
        for (int i = 0; i < N; i++) {
            float dot = 0;
#pragma unroll
            for (int j = 0; j < 9; j++) dot += data[i][j] * (query[j * 256 + threadIdx.x] * (1.f / 48.f));
            scores[i] = reduce(dot) * inv[i];
            high = fmaxf(high, scores[i]);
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
        float ss = 0;
#pragma unroll
        for (int j = 0; j < 9; j++) {
            raw[(h * n + t) * D + j * 256 + threadIdx.x] = u[j];
            ss += u[j] * u[j];
        }
        float norm = schnorm(reduce(ss) / D);
#pragma unroll
        for (int j = 0; j < 9; j++) {
            int at = 2 * (h * n + t) * D + j * 256 + threadIdx.x;
            B a = B(u[j] * norm);
            pair[at] = a;
            if constexpr (Streams == 1) {
                // A local attention layer shares one mixed input across
                // the three controllers. Their messages are different.
                if (repeat) {
                    pair[at + 2 * n * D] = a;
                    pair[at + 4 * n * D] = a;
                }
            }
        }
    }
}

template <int Streams>
void prepare_inputs(Device& d, int count, int n, Stack stack, const B* add, const float* common, float* raw,
                    B* pair, bool repeat = false) {
    switch (count) {
        case 2:
            prepare_controls<2, Streams>
                <<<n, 256, 0, d.s>>>(stack, add, common, nullptr, raw, pair, repeat);
            break;
        case 3:
            prepare_controls<3, Streams>
                <<<n, 256, 0, d.s>>>(stack, add, common, nullptr, raw, pair, repeat);
            break;
        case 4:
            prepare_controls<4, Streams>
                <<<n, 256, 0, d.s>>>(stack, add, common, nullptr, raw, pair, repeat);
            break;
        default:
            throw std::runtime_error("unexpected controller input count");
    }
}
