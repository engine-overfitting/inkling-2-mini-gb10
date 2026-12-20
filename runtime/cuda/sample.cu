#include "sample.cuh"

namespace {
constexpr int Groups = 256, Threads = 256;
constexpr int Items = div_up(V, Groups* Threads);
constexpr int Span = Items * Threads;

DEV int winner(float x, int id) {
    __shared__ int idx[8];
    float high = reduce<true>(x);
    int best = __reduce_min_sync(~0u, x == high ? id : V);
    if (!lane()) idx[warp()] = best;
    __syncthreads();
    return __reduce_min_sync(~0u, lane() < 8 ? idx[lane()] : V);
}

template <bool Finish> __global__ void best_of(const float* x, float* tmp, int* out) {
    int row = blockIdx.y, part = blockIdx.x;
    int i = part * Span + threadIdx.x;
    tmp += 2 * Groups * row;
    float peak = -CUDART_INF_F;
    int id = V;
    if (Finish) {
        peak = tmp[i];
        id = int(tmp[Groups + i]);
    } else {
#pragma unroll
        for (int j = 0; j < Items; j++) {
            int k = i + j * Threads;
            float v = k < V ? x[row * Padded + k] : -CUDART_INF_F;
            if (v > peak) {
                peak = v;
                id = k;
            }
        }
    }
    int pick = winner(peak, id);
    if (!threadIdx.x) {
        if (Finish)
            out[row] = pick;
        else {
            tmp[part] = pick < V ? x[row * Padded + pick] : -CUDART_INF_F;
            tmp[Groups + part] = float(pick);
        }
    }
}

// Accumulate softmax using a local exponent origin to avoid underflow.
__global__ void stats(const float* x, float* tmp, float inv) {
    int row = blockIdx.y, part = blockIdx.x;
    x += row * Padded;
    float v[Items], hi = -CUDART_INF_F;
#pragma unroll
    for (int j = 0; j < Items; j++) {
        int k = part * Span + j * Threads + threadIdx.x;
        v[j] = k < V ? x[k] * inv : -CUDART_INF_F;
        hi = fmaxf(hi, v[j]);
    }
    hi = reduce<true>(hi);
    float mass = 0;
    if (hi != -CUDART_INF_F) {
#pragma unroll
        for (int j = 0; j < Items; j++) mass += __expf(v[j] - hi);
    }
    mass = reduce(mass);
    if (!threadIdx.x) {
        tmp[row * Groups * 2 + part] = hi;
        tmp[row * Groups * 2 + Groups + part] = mass;
    }
}

__global__ void decide(const float* x, float* tmp, float inv, const Offer* q, int* out, float* norm) {
    int r = blockIdx.x, i = threadIdx.x;
    tmp += r * Groups * 2;
    float local = tmp[i];
    float peak = reduce<true>(local);
    float total = reduce(tmp[i + Groups] * __expf(local - peak));
    if (!i) {
        norm[r * 2] = peak;
        norm[r * 2 + 1] = 1.f / total;
        bool accept = false;
        if (q[r].count) {
            int token = q[r].token;
            float p = __expf(x[r * Padded + token] * inv - peak) / total;
            for (int j = 0; j < q[r].count; j++)
                if (token == q[r].ids[j]) accept = q[r].accept * q[r].q[j] < p;
        }
        out[r] = accept ? -1 : V;
    }
}

// Optional calibration. Gather p only on the support of the draft.
// The normalization still includes the entire target vocabulary.
__global__ void capture_overlap(const float* x, float inv, const Offer* q, const float* norm, float* data) {
    int r = blockIdx.x, j = threadIdx.x;
    if (j < q[r].count) {
        int token = q[r].ids[j];
        data[16 * r + j] = __expf(x[r * Padded + token] * inv - norm[2 * r]) * norm[2 * r + 1];
    }
}

// A rejection needs just one row. Later rows can never be committed.
// Each CTA scans 1024 tokens. Subtract q only at its (at most 16) atoms.
__global__ void residual(const float* x, float* tmp, float inv, const Offer* q, int* out, const float* norm,
                         int n) {
    int r = 0;
    while (r < n && out[r] == -1) ++r;
    if (r == n) return;
    int base = blockIdx.x * Span;
    __shared__ float local[Span];
#pragma unroll
    for (int j = 0; j < Items; j++) {
        int u = threadIdx.x + j * Threads;
        local[u] =
            base + u < V ? __expf(x[r * Padded + base + u] * inv - norm[2 * r]) * norm[2 * r + 1] : 0;
    }
    __syncthreads();
    if (threadIdx.x < q[r].count) {
        int i = q[r].ids[threadIdx.x] - base;
        if (unsigned(i) < Span) local[i] = fmaxf(local[i] - q[r].q[threadIdx.x], 0.f);
    }
    __syncthreads();
    float mass = 0;
#pragma unroll
    for (int j = 0; j < Items; j++) mass += local[threadIdx.x + j * Threads];
    mass = reduce(mass);
    if (!threadIdx.x) tmp[blockIdx.x] = mass;
}

__global__ void sample_bucket(const float* x, float* tmp, float inv, const Offer* q, int* out,
                              const float* norm, int n) {
    int r = 0;
    while (r < n && out[r] == -1) ++r;
    if (r == n) return;
    __shared__ float local[Span];
    __shared__ int base;
    __shared__ double needed;
    if (!threadIdx.x) {
        double mass = 0;
        for (int i = 0; i < Groups; i++) mass += tmp[i];
        double u = q[r].draw * mass;
        int pick = 0;
        for (int i = 0; i < Groups; i++) {
            if (tmp[i] > 0) pick = i;
            if (u < tmp[i]) break;
            u -= tmp[i];
        }
        base = pick * Span;
        needed = u;
    }
    __syncthreads();
#pragma unroll
    for (int j = 0; j < Items; j++) {
        int u = threadIdx.x + j * Threads;
        local[u] =
            base + u < V ? __expf(x[r * Padded + base + u] * inv - norm[2 * r]) * norm[2 * r + 1] : 0;
    }
    __syncthreads();
    if (threadIdx.x < q[r].count) {
        int i = q[r].ids[threadIdx.x] - base;
        if (unsigned(i) < Span) local[i] = fmaxf(local[i] - q[r].q[threadIdx.x], 0.f);
    }
    __syncthreads();
    if (!threadIdx.x) {
        double u = needed;
        int pick = V;
        for (int j = 0; j < Span; j++) {
            if (local[j] > 0) pick = base + j;
            if (u < local[j]) break;
            u -= local[j];
        }
        out[r] = pick;
    }
}
} // namespace

Sampler::Sampler(Pool& p) {
    proposals = p.get<Offer>(MaxCheck);
    tmp = p.get<float>(2 * Groups * MaxCheck);
    probs = p.get<float>(2 * MaxCheck);
    out = p.get<int>(MaxCheck);
    overlap = flag("GB10_OVERLAP") ? p.get<float>(MaxCheck * 16) : nullptr;
}

void Sampler::pick(Device& d, float* x, int n, float temp, const Offer* q, int* tokens) {
    dim3 grid(Groups, n);
    if (temp == 0) {
        best_of<false><<<grid, Threads, 0, d.s>>>(x, tmp, out);
        best_of<true><<<dim3(1, n), Threads, 0, d.s>>>(x, tmp, out);
    } else {
        GPU(cudaMemcpyAsync(proposals, q, n * sizeof(Offer), cudaMemcpyHostToDevice, d.s));
        float inv = 1.f / temp;
        stats<<<grid, Threads, 0, d.s>>>(x, tmp, inv);
        decide<<<n, Threads, 0, d.s>>>(x, tmp, inv, proposals, out, probs);
        if (overlap) capture_overlap<<<n, 16, 0, d.s>>>(x, inv, proposals, probs, overlap);
        residual<<<Groups, Threads, 0, d.s>>>(x, tmp, inv, proposals, out, probs, n);
        sample_bucket<<<1, Threads, 0, d.s>>>(x, tmp, inv, proposals, out, probs, n);
    }
    GPU(cudaMemcpyAsync(tokens, out, n * sizeof(int), cudaMemcpyDeviceToHost, d.s));
    float on_support[MaxCheck * 16];
    bool record = overlap && temp > 0 && q[0].count == 16;
    if (record)
        GPU(cudaMemcpyAsync(on_support, overlap, 16 * n * sizeof(float), cudaMemcpyDeviceToHost, d.s));
    d.sync();
    if (record) {
        for (int i = 0; i < n; i++) {
            if (q[i].count != 16) break;
            int rank = 0;
            for (int j = 1; j < 16; j++)
                if (q[i].token == q[i].ids[j]) rank = j;
            fprintf(stderr, "OVERLAP %d %d", i, rank);
            for (float u : q[i].q) fprintf(stderr, " %.8g", u);
            for (int j = 0; j < 16; j++) fprintf(stderr, " %.8g", on_support[16 * i + j]);
            fputc('\n', stderr);
        }
    }
}
