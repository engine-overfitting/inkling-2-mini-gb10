#include "draft.cuh"
#include "early.cuh"

namespace {
constexpr int W = 4096, F = 6912, Groups = 144;

__global__ void norm_rows(const B* x, const B* norm, B* out) {
    ready();
    int t = blockIdx.x;
    float data[9], ss = 0;
#pragma unroll
    for (int j = 0; j < 9; j++) {
        data[j] = float(x[t * D + j * 256 + threadIdx.x]);
        ss += sq(data[j]);
    }
    float inv = schnorm(reduce(ss) / D);
#pragma unroll
    for (int j = 0; j < 9; j++) {
        int i = j * 256 + threadIdx.x;
        out[t * D + i] = B(data[j] * inv * float(norm[i]));
    }
}

__global__ void start_block(const B* table, const B* norm, int token, B* out, const B* mask = nullptr) {
    if (mask && blockIdx.x) {
        for (int i = threadIdx.x; i < D; i += 256) out[blockIdx.x * D + i] = mask[i];
        return;
    }
    auto row = table + D * (blockIdx.x ? 200056 : token);
    float val[9], ss = 0;
#pragma unroll
    for (int j = 0; j < 9; j++) {
        val[j] = float(row[j * 256 + threadIdx.x]);
        ss += sq(val[j]);
    }
    float inv = schnorm(reduce(ss) / D);
#pragma unroll
    for (int j = 0; j < 9; j++) {
        int i = 256 * j + threadIdx.x;
        out[blockIdx.x * D + i] = B(val[j] * inv * float(norm[i]));
    }
}

__global__ void convolve(const B* x, const B* proj, const B* base, int side, B* out) {
    int t = blockIdx.y, i = blockIdx.x * 256 + threadIdx.x;
    int idx = (t * 4 + side * 2) * Groups + i / 16;
    int k = side * 2 * D + i;
    float val = float(x[t * D + i]) * (float(proj[idx]) + float(base[k]));
    if (t) val += float(x[(t - 1) * D + i]) * (float(proj[idx + Groups]) + float(base[k + D]));
    if (side) val = float(out[t * D + i]) + float(B(val));
    out[t * D + i] = B(val);
}

__global__ void silu(B* x, const B* y) {
    int i = blockIdx.x * 256 + threadIdx.x;
    float s = float(x[i]);
    x[i] = B(s * sig(s) * float(y[i]));
}

// Mirrored ring. Projected target features replace the temporary draft
// suffix at the next round. Query rows are grouped by KV head.
template <bool Query, int Heads = 32, bool Tiled = false>
__global__ void rotate(const B* x, const B* v, int pos, const B* norm, B* out, B* values, KV kv = {}) {
    int row = blockIdx.y, h = blockIdx.x, i = threadIdx.x;
    int t = pos + row;
    constexpr int per = Heads / 8;
    int read = (row * (Query ? Heads : 8) + h) * 128 + i;
    float a = float(x[read]), b = float(x[read + 64]);
    float inv = schnorm(reduce(a * a + b * b) / 128.f);
    a = float(B(a * inv * float(norm[i])));
    b = float(B(b * inv * float(norm[i + 64])));
    float s, c;
    sincosf(float(t) * (1.f / powf(Heads == 32 ? 10000.f : 1000000.f, i / 64.f)), &s, &c);
    if (Tiled && !Query) {
        // The key's first and second half still pair across the
        // rotary dimension. Transpose to consecutive feature pairs.
        float x0 = c * a - s * b, x1 = c * b + s * a;
        float y0 = __shfl_xor_sync(~0u, x0, 1), y1 = __shfl_xor_sync(~0u, x1, 1);
        if (!(i & 1)) {
            int base = tile_base(h, t, kv.capacity) + tile_index(t, i);
            put_pair(kv.keys, base, false, B(x0), B(y0));
            put_pair(kv.keys, base + 1024, false, B(x1), B(y1));
            put_pair(kv.values, base, false, v[read], v[read + 1]);
            put_pair(kv.values, base + 1024, false, v[read + 64], v[read + 65]);
        }
        return;
    }
    int write = (Query ? ((h / per) * Heads + row * per + h % per) : (h * 2 * W + t % W)) * 128 + i;
    if (Tiled && Query) write = read;
    out[write] = B(c * a - s * b);
    out[write + 64] = B(c * b + s * a);
    if (!Query) {
        values[write] = v[read];
        values[write + 64] = v[read + 64];
        out[write + W * 128] = out[write];
        out[write + 64 + W * 128] = out[write + 64];
        values[write + W * 128] = v[read];
        values[write + 64 + W * 128] = v[read + 64];
    }
}

__global__ void normalize(float* scores, B* prob, int count, int stride) {
    int offset = blockIdx.x * stride;
    float hi = -CUDART_INF_F, t[9];
#pragma unroll
    for (int i = 0; i < 9; i++) {
        int j = i * 256 + threadIdx.x;
        t[i] = j < count ? scores[offset + j] * 0.08838834765f : -CUDART_INF_F;
        hi = fmaxf(hi, t[i]);
    }
    hi = reduce<true>(hi);
    float mass = 0;
#pragma unroll
    for (int i = 0; i < 9; i++) {
        t[i] = __expf(t[i] - hi);
        mass += t[i];
    }
    float inv = 1.f / reduce(mass);
#pragma unroll
    for (int i = 0; i < 9; i++) {
        int j = i * 256 + threadIdx.x;
        if (j < count) prob[offset + j] = B(t[i] * inv);
    }
}

template <int Heads> __global__ void restore_heads(const B* x, B* out) {
    int h = blockIdx.x, t = blockIdx.y;
    constexpr int per = Heads / 8;
    out[(t * Heads + h) * 128 + threadIdx.x] =
        x[((h / per) * Heads + per * t + h % per) * 128 + threadIdx.x];
}

template <int Heads, class Storage, class Layer>
void attend(Device& d, Storage& a, Layer& l, int pos, int window) {
    int context = std::min(pos, window), count = context + 8, first = (pos - context) % W;
    constexpr int ld = 2064;
    float one = 1, zero = 0;
    GPU(cublasGemmStridedBatchedEx(d.blas, CUBLAS_OP_T, CUBLAS_OP_N, count, Heads, 128, &one,
                                   l.keys + first * 128, CUDA_R_16BF, 128, 2 * W * 128, a.query,
                                   CUDA_R_16BF, 128, Heads * 128, &zero, a.stage, CUDA_R_32F, ld,
                                   Heads * ld, 8, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
    normalize<<<8 * Heads, 256, 0, d.s>>>(a.stage, a.prob, count, ld);
    GPU(cublasGemmStridedBatchedEx(d.blas, CUBLAS_OP_N, CUBLAS_OP_N, 128, Heads, count, &one,
                                   l.values + first * 128, CUDA_R_16BF, 128, 2 * W * 128, a.prob,
                                   CUDA_R_16BF, ld, Heads * ld, &zero, a.piece, CUDA_R_16BF, 128,
                                   Heads * 128, 8, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
    restore_heads<Heads><<<dim3(Heads, 8), 128, 0, d.s>>>(a.piece, a.q);
}

// One candidate set per position. All transitions from those candidates
// are small enough to read back together. The host samples one chain.
constexpr int Bins = 128;

template <bool Final> __global__ void shortlist(const float* logit, int* stage, DraftScores* out) {
    int step = blockIdx.y;
    logit += step * Padded;
    constexpr int Each = Final ? Bins * 16 : div_up(V, Bins);
    constexpr int N = div_up(Each, 256);
    stage += step * Bins * 16;
    int ids[N];
    float v[N];
#pragma unroll
    for (int j = 0; j < N; j++) {
        int i = threadIdx.x + j * 256;
        int id = Final ? (i < Each ? stage[i] : V) : int(blockIdx.x * Each) + i;
        ids[j] = id;
        v[j] = (i < Each && id < V) ? logit[id] : -CUDART_INF_F;
    }
    __shared__ int wins[8];
    for (int j = 0; j < 16; j++) {
        float best = v[0];
#pragma unroll
        for (int i = 1; i < N; i++) best = fmaxf(best, v[i]);
        best = reduce<true>(best);
        int winner = V;
#pragma unroll
        for (int i = 0; i < N; i++)
            if (v[i] == best) winner = min(winner, ids[i]);
        winner = __reduce_min_sync(~0u, winner);
        if (!lane()) wins[warp()] = winner;
        __syncthreads();
        winner = __reduce_min_sync(~0u, lane() < 8 ? wins[lane()] : V);
        if (threadIdx.x == 0) {
            if (Final)
                out->id[step][j] = winner;
            else
                stage[blockIdx.x * 16 + j] = winner;
        }
#pragma unroll
        for (int i = 0; i < N; i++)
            if (ids[i] == winner) v[i] = -CUDART_INF_F;
    }
}

__global__ void transitions(DraftScores* out, const float* logits, int token, const B* pred, const B* succ,
                            const B* feat) {
    int i = blockIdx.x, p = blockIdx.y, j = warp();
    int a = i ? out->id[i - 1][p] : token, b = out->id[i][j];
    float v = 0;
#pragma unroll
    for (int k = 0; k < 8; k++) {
        int f = k * 32 + lane();
        v += float(pred[a * 256 + f]) * float(succ[b * 256 + f]) * float(feat[i * 256 + f]);
    }
    v = warp_reduce(v);
    if (!lane()) out->score[i][p][j] = 30.f * tanh_fast((logits[i * Padded + b] + v) / 30.f);
}
} // namespace

#include "proposal.cuh"

Draft::Draft(Model& m, const char* path) : w(m.d, path, Archive::DFlash) {
    auto& d = m.d;
    auto& pool = d.pool;
    int bits = setting("GB10_DRAFT_BITS", 8);
    int attn_bits = setting("GB10_DRAFT_ATTN", bits);
    fc = w.linear("fc.weight", D, 4 * D);
    fc.prepare(d, attn_bits);
    projected_norm = w.at("hidden_norm.weight", D);
    last_norm = w.at("norm.weight", D);
    pred = w.at("candidate_selector.predecessor_codebook", Padded * 256);
    succ = w.at("candidate_selector.successor_codebook", Padded * 256);
    hp = w.linear("candidate_selector.hidden_projection.weight", 256);
    head = m.head;
    if (!m.draft_keep && !head.scale) head.prepare(d, 8);
    for (int i = 0; i < 5; i++) {
        auto& l = layers[i];
        auto root = "layers." + std::to_string(i) + ".";
        auto a = root + "self_attn.";
        for (int j = 0; j < 2; j++) {
            auto base = root + (j ? "mlp_conv." : "attention_conv.");
            l.conv[j] = w.linear(base + "kernel_projection.weight", 576);
            l.kernel[j] = w.at(base + "base_kernel", 4 * D);
            l.norm[j] = w.at(root + (j ? "post_attention_layernorm.weight" : "input_layernorm.weight"), D);
        }
        l.q = w.linear(a + "q_proj.weight", W);
        l.k = w.linear(a + "k_proj.weight", K);
        l.v = w.linear(a + "v_proj.weight", K);
        l.o = w.linear(a + "o_proj.weight", D, W);
        l.gate = w.linear(root + "mlp.gate_proj.weight", F);
        l.up = w.linear(root + "mlp.up_proj.weight", F);
        l.down = w.linear(root + "mlp.down_proj.weight", D, F);
        for (auto mat : {&l.q, &l.k, &l.v, &l.o, &l.conv[0], &l.conv[1]}) mat->prepare(d, attn_bits);
        for (auto mat : {&l.gate, &l.up, &l.down}) mat->prepare(d, bits);
        l.qn = w.at(a + "q_norm.weight", 128);
        l.kn = w.at(a + "k_norm.weight", 128);
    }
    reserve(m);
}

// Caches and scratch memory, separate from the weights for the kernel test.
void Draft::reserve(Model& m) {
    auto& d = m.d;
    auto& pool = d.pool;
    for (auto& l : layers) {
        l.keys = pool.get<B>(K * 2 * W);
        l.values = pool.get<B>(K * 2 * W);
    }
    features = pool.get<B>(2048 * 4 * D);
    context = pool.get<B>(2048 * D);
    k = pool.get<B>(2048 * K);
    v = pool.get<B>(2048 * K);
    q = pool.get<B>(8 * W);
    query = pool.get<B>(8 * W);
    piece = pool.get<B>(8 * W);
    stage = pool.get<float>(256 * 2064);
    prob = pool.get<B>(256 * 2064);
    hid = pool.get<B>(8 * D);
    residual = pool.get<B>(8 * D);
    proj = pool.get<B>(8 * 576);
    cv = pool.get<B>(8 * D);
    delta = pool.get<B>(8 * D);
    ga = pool.get<B>(8 * F);
    up = pool.get<B>(8 * F);
    low = pool.get<B>(7 * 256);
    logits = pool.get<float>(7 * Padded);
    top = pool.get<int>(7 * Bins * 16);
    scores = pool.get<DraftScores>(1);
    prepare_fused(m);
    d.sync();
}

Draft::~Draft() {
    for (auto g : graphs)
        if (g) cudaGraphExecDestroy(g);
}

void Draft::condition(Model& m, int start, int end) {
    start = std::max(start, end - 2047);
    int n = end - start;
    pending = 0;
    if (!n) return;
    auto& d = m.d;
    int first = std::min(n, Ring - start % Ring);
    const B* src = m.taps + (start % Ring) * 4 * D;
    if (n > first) {
        GPU(cudaMemcpyAsync(features, src, first * 4 * D * sizeof(B), cudaMemcpyDeviceToDevice, d.s));
        GPU(cudaMemcpyAsync(features + first * 4 * D, m.taps, (n - first) * 4 * D * sizeof(B),
                            cudaMemcpyDeviceToDevice, d.s));
        src = features;
    }
    fc.run(d, src, n, context);
    if (fused && n <= MaxCheck) {
        // The rest is captured with the query block. This launch also
        // covers the time the host needs to submit the graph.
        pending = n;
        return;
    }
    norm_rows<<<n, 256, 0, d.s>>>(context, projected_norm, context);
    if (narrow) GPU(cudaMemcpyAsync(at + 2, &start, sizeof(int), cudaMemcpyHostToDevice, d.s));
    for (auto& l : layers) {
        parallel(d, n, {{l.k, context, k}, {l.v, context, v}});
        if (narrow)
            place_long(m, l, n);
        else
            rotate<false><<<dim3(8, n), 64, 0, d.s>>>(k, v, start, l.kn, l.keys, l.values);
    }
}

void Draft::propose(Model& m, int pos, int anchor, DraftScores* host) {
    auto& d = m.d;
    auto s = d.s;
    if (fused) {
        launch(m, pos, anchor);
        if (mark) GPU(cudaEventRecord(*mark, s));
        GPU(cudaMemcpyAsync(host, scores, sizeof(*host), cudaMemcpyDeviceToHost, s));
        d.sync();
        return;
    }
    start_block<<<8, 256, 0, s>>>(m.embed, m.embed_norm, anchor, residual);
    for (auto& l : layers) {
        for (int side = 0; side < 2; side++) {
            norm_rows<<<8, 256, 0, s>>>(residual, l.norm[side], hid);
            l.conv[side].run(d, hid, 8, proj);
            convolve<<<dim3(9, 8), 256, 0, s>>>(hid, proj, l.kernel[side], 0, cv);
            if (!side) {
                parallel(d, 8, {{l.q, cv, q}, {l.k, cv, k}, {l.v, cv, v}});
                rotate<true><<<dim3(32, 8), 64, 0, s>>>(q, nullptr, pos, l.qn, query, nullptr);
                rotate<false><<<dim3(8, 8), 64, 0, s>>>(k, v, pos, l.kn, l.keys, l.values);
                attend<32>(d, *this, l, pos, 2047);
                l.o.run(d, q, 8, delta);
            } else {
                parallel(d, 8, {{l.gate, cv, ga}, {l.up, cv, up}});
                silu<<<8 * F / 256, 256, 0, s>>>(ga, up);
                l.down.run(d, ga, 8, delta);
            }
            convolve<<<dim3(9, 8), 256, 0, s>>>(delta, proj, l.kernel[side], 1, residual);
        }
    }
    norm_rows<<<7, 256, 0, s>>>(residual + D, last_norm, hid);
    if (m.draft_keep)
        m.index.search(d, hid, 7, logits, m.draft_keep);
    else
        head.run(d, hid, 7, logits, true);
    hp.run(d, hid, 7, low);
    shortlist<false><<<dim3(Bins, 7), 256, 0, s>>>(logits, top, scores);
    shortlist<true><<<dim3(1, 7), 256, 0, s>>>(logits, top, scores);
    transitions<<<dim3(7, 16), 512, 0, s>>>(scores, logits, anchor, pred, succ, low);
    GPU(cudaMemcpyAsync(host, scores, sizeof(*host), cudaMemcpyDeviceToHost, s));
    d.sync();
}

#include "mtp.cuh"
