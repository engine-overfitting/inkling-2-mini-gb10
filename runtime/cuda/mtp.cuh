#pragma once

// Inkling's own three-layer draft. This implements the equations of the
// vLLM Inkling2 DSpark model with a bounded draft window. We correct the
// hidden vector, then gather the output rows, avoiding a second vocabulary
// table or a full serial unembedding for every masked position. The target
// verifier receives the actual 16-point conditional law of every draw.
namespace {
constexpr int Expansion = 9216;
constexpr int Rank = 256, Gates = 3 * Rank, Input = 2 * (D + Rank);

__global__ void mix_weights(const B* x, B* alpha) {
    int t = threadIdx.x * 4;
    float maximum = -CUDART_INF_F;
    for (int i = 0; i < 4; i++) maximum = fmaxf(maximum, float(x[t + i]));
    float sum = 0;
    for (int i = 0; i < 4; i++) sum += expf(float(x[t + i]) - maximum);
    for (int i = 0; i < 4; i++) alpha[t + i] = B(expf(float(x[t + i]) - maximum) / sum);
}

__global__ void features(const B* taps, const B* alpha, const B* norm, B* x, int start, bool repeat) {
    int t = blockIdx.x;
    auto src = taps + ((start + (repeat ? 0 : t)) % Ring) * 4 * D;
    float sum = 0, v[9];
#pragma unroll
    for (int i = 0; i < 9; i++) {
        int f = 256 * i + threadIdx.x;
        float y = 0;
#pragma unroll
        for (int j = 0; j < 4; j++) y += float(alpha[j]) * float(src[j * D + f]);
        v[i] = y;
        sum += y * y;
    }
    float inv = schnorm(reduce(sum) / D);
#pragma unroll
    for (int i = 0; i < 9; i++) {
        int f = 256 * i + threadIdx.x;
        x[t * (repeat ? 2 * D : D) + f] = B(v[i] * inv * float(norm[f]));
    }
}

__global__ void residual_add(B* x, const B* change) {
    int i = 256 * blockIdx.x + threadIdx.x;
    x[i] = B(float(x[i]) + float(change[i]));
}

// Static terms for all steps are already in 'base'. Ping-pong the state
// so that no CTA can overwrite a coordinate still in use by another CTA.
__global__ void recurrent(const B* w, const B* bias, const B* table, const float* base, int t, int anchor,
                          const MarkovRow* chain, B* state, B* latent) {
    int r = blockIdx.x, i = threadIdx.x;
    int token = t ? chain[t - 1].id[chain[t - 1].selected] : anchor;
    const B* prev = table + token * Rank;
    auto from = state + Rank * (t % 2);
    float raw[3] = {};
#pragma unroll
    for (int j = 0; j < 3; j++) {
        int row = j * Rank + r;
        auto weight = w + row * Input;
        float v = float(from[i]) * float(weight[i]) + float(prev[i]) * float(weight[Rank + i]);
        v = reduce(v);
        raw[j] = float(B(v + float(bias[row]) + base[t * Gates + row]));
    }
    if (!i) {
        float keep = sig(raw[0]);
        state[Rank * (1 - t % 2) + r] = B(keep * float(from[r]) + (1.f - keep) * tanh_fast(raw[1]));
        latent[r] = B(tanh_fast(raw[2]));
    }
}

__global__ void correct_hidden(const B* hidden, const B* weight, const B* bias, const B* latent, B* out) {
    int f = blockIdx.x * 4 + warp();
    float sum = 0;
#pragma unroll
    for (int i = 0; i < Rank; i += 32)
        sum += float(weight[f * Rank + i + lane()]) * float(latent[i + lane()]);
    sum = warp_reduce(sum);
    if (!lane()) out[f] = B(float(hidden[f]) + sum + float(bias[f]));
}

// The uncorrected query supplies a pool. Corrected BF16 row products
// decide both the support and its probabilities. The next recurrent
// step sees the selected ID, including for stochastic decoding.
__global__ void conditional(const float* scores, const int* ids, int keep, int t, float temp, float u,
                            MarkovRow* dst) {
    int i = threadIdx.x;
    float value[16];
    int token[16];
#pragma unroll
    for (int j = 0; j < 16; j++) {
        int id = j < keep ? ids[t * keep * 256 + 256 * j + i] : V;
        token[j] = id;
        value[j] = id < V ? scores[id] : -CUDART_INF_F;
    }
    __shared__ int rows[8];
    __shared__ float logits[16];
    for (int rank = 0; rank < 16; rank++) {
        float best = -CUDART_INF_F;
#pragma unroll
        for (int j = 0; j < 16; j++) best = fmaxf(best, value[j]);
        best = reduce<true>(best);
        int choice = V;
#pragma unroll
        for (int j = 0; j < 16; j++)
            if (value[j] == best) choice = min(choice, token[j]);
        choice = __reduce_min_sync(~0u, choice);
        if (!lane()) rows[warp()] = choice;
        __syncthreads();
        choice = __reduce_min_sync(~0u, lane() < 8 ? rows[lane()] : V);
        if (!i) {
            dst[t].id[rank] = choice;
            logits[rank] = 30.f * tanh_fast(best / 30.f);
            dst[t].logit[rank] = logits[rank];
        }
#pragma unroll
        for (int j = 0; j < 16; j++)
            if (token[j] == choice) value[j] = -CUDART_INF_F;
    }
    if (!i) {
        float sum = 0, mass[16];
#pragma unroll
        for (int j = 0; j < 16; j++) {
            mass[j] = temp > 0 ? __expf((logits[j] - logits[0]) / temp) : float(j == 0);
            sum += mass[j];
        }
        int selected = 0;
#pragma unroll
        for (int j = 0; j < 16; j++) {
            float p = mass[j] / sum;
            if (u >= 0 && u < p) selected = j;
            u -= p;
            dst[t].q[j] = p;
        }
        dst[t].selected = selected;
    }
}
} // namespace

Mtp::Mtp(Model& m, const char* path) : w(m.d, path, Archive::DSpark) {
    auto& d = m.d;
    auto& p = d.pool;
    keep = setting("GB10_MTP_KEEP", 8);
    if (keep != 2 && keep != 4 && keep != 8 && keep != 16)
        throw std::runtime_error("invalid MTP shortlist size");
    if (!m.draft_keep && !m.greedy_keep && !m.polish && !m.head_screen && !m.head_floor)
        m.index.init(d, m.head.weight);
    int bits = setting("GB10_DRAFT_BITS", 8);
    alpha = p.get<B>(16);
    mix_weights<<<1, 4, 0, d.s>>>(w.at("fuse_weight", 16), alpha);
    mask = w.at("mask_embed", D);
    last = w.at("norm.weight", D);
    frontier = w.at("markov_head.dflare_norm.weight", D);
    table = w.at("markov_head.markov_w1.weight", Padded * Rank);
    rnn = w.at("markov_head.rnn_proj.weight", Gates * Input);
    bias = w.at("markov_head.rnn_proj.bias", Gates);
    correction = w.at("markov_head.hidden_out.weight", D * Rank);
    offset = w.at("markov_head.hidden_out.bias", D);
    for (int i = 0; i < 3; i++) {
        auto& l = layers[i];
        auto root = "layers." + std::to_string(i) + ".";
        auto a = root + "self_attn.";
        l.pre = w.at(root + "input_layernorm.weight", D);
        l.post = w.at(root + "post_attention_layernorm.weight", D);
        l.feature = w.at(root + "dflare_norm.weight", D);
        l.q = w.linear(a + "q_proj.weight", Q);
        l.k = w.linear(a + "k_proj.weight", K);
        l.v = w.linear(a + "v_proj.weight", K);
        l.o = w.linear(a + "o_proj.weight", D, Q);
        l.context_k = w.linear(a + "k_proj_ctx.weight", K);
        l.context_v = w.linear(a + "v_proj_ctx.weight", K);
        l.gate = w.linear(root + "mlp.gate_proj.weight", Expansion);
        l.up = w.linear(root + "mlp.up_proj.weight", Expansion);
        l.down = w.linear(root + "mlp.down_proj.weight", D, Expansion);
        for (auto a : {&l.q, &l.k, &l.v, &l.o, &l.context_k, &l.context_v, &l.gate, &l.up, &l.down})
            a->prepare(d, bits);
        l.qn = w.at(a + "q_norm.weight", 128);
        l.kn = w.at(a + "k_norm.weight", 128);
        l.context_norm = w.at(a + "k_norm_ctx.weight", 128);
        l.keys = p.get<B>(2 * W * K);
        l.values = p.get<B>(2 * W * K);
    }
    window = setting("GB10_MTP_WINDOW", 0);
    if (window < 0 || window > Context) throw std::runtime_error("invalid MTP window");
    if (window) {
        // The block can extend past the target capacity by seven
        // unverified mask rows. It is never read by the target itself.
        int cap = div_up(m.capacity + 8, 16) * 16;
        size_t bytes = size_t(cap) * K;
        auto cache = p.get<Byte>(2 * bytes);
        GPU(cudaMemsetAsync(cache, 0, 2 * bytes, d.s));
        global = {cache, cache + bytes, cap, true, false};
    }
    k = p.get<B>(MaxRows * K);
    v = p.get<B>(MaxRows * K);
    context = p.get<B>(MaxRows * D);
    hid = p.get<B>(8 * D);
    residual = p.get<B>(8 * D);
    delta = p.get<B>(8 * D);
    query = p.get<B>(8 * Q);
    piece = p.get<B>(8 * Q);
    q = p.get<B>(8 * Q);
    stage = p.get<float>(192 * 2064);
    prob = p.get<B>(192 * 2064);
    gate = p.get<B>(8 * Expansion);
    up = p.get<B>(8 * Expansion);
    input = p.get<B>(7 * 2 * D);
    fixed = p.get<float>(7 * Gates);
    state = p.get<B>(2 * Rank);
    latent = p.get<B>(Rank);
    scores = p.get<MarkovRow>(7);
    logits = p.get<float>(7 * Padded);
    d.sync();
}

// A verification may write uncommitted rows. Only positions below
// the next call's starting position are known to be valid. Project
// them before either the feature ring wraps or a proposal needs them.
void Mtp::advance(Model& m, int pos, bool flush) {
    if (!window) return;
    if (!pos) first = cursor = 0;
    if (first > pos) throw std::runtime_error("missing draft history");
    cursor = std::min(cursor, pos);
    if (!flush && pos - cursor <= Ring - MaxRows) return;
    auto& d = m.d;
    auto& l = layers[1];
    while (cursor < pos) {
        int n = std::min(pos - cursor, MaxRows);
        features<<<n, 256, 0, d.s>>>(m.taps, alpha + 4, l.feature, context, cursor, false);
        parallel(d, n, {{l.context_k, context, k}, {l.context_v, context, v}});
        rotate<false, 24, true>
            <<<dim3(8, n), 64, 0, d.s>>>(k, v, cursor, l.context_norm, nullptr, nullptr, global);
        cursor += n;
    }
}

void Mtp::propose(Model& m, int start, int pos, int anchor, const float* units, float temp,
                  MarkovRow* host) {
    if (pos < 1) throw std::runtime_error("a recurrent draft needs a committed token");
    auto& d = m.d;
    auto s = d.s;
    advance(m, pos, true);
    start_block<<<8, 256, 0, s>>>(m.embed, m.embed_norm, anchor, residual, mask);
    for (int j = 0; j < 3; j++) {
        auto& l = layers[j];
        bool tiled = window && j == 1;
        int local = j == 1 ? 2047 : 1024;
        int begin = std::max(start, pos - local);
        int n = tiled ? 0 : pos - begin;
        if (n) {
            features<<<n, 256, 0, s>>>(m.taps, alpha + j * 4, l.feature, context, begin, false);
            parallel(d, n, {{l.context_k, context, k}, {l.context_v, context, v}});
            rotate<false, 24><<<dim3(8, n), 64, 0, s>>>(k, v, begin, l.context_norm, l.keys, l.values);
        }
        norm_rows<<<8, 256, 0, s>>>(residual, l.pre, hid);
        parallel(d, 8, {{l.q, hid, q}, {l.k, hid, k}, {l.v, hid, v}});
        if (tiled) {
            rotate<true, 24, true><<<dim3(24, 8), 64, 0, s>>>(q, nullptr, pos, l.qn, query, nullptr);
            rotate<false, 24, true><<<dim3(8, 8), 64, 0, s>>>(k, v, pos, l.kn, nullptr, nullptr, global);
            m.att.proposal(d, global, std::max(first, pos - window), pos, query, q);
        } else {
            rotate<true, 24><<<dim3(24, 8), 64, 0, s>>>(q, nullptr, pos, l.qn, query, nullptr);
            rotate<false, 24><<<dim3(8, 8), 64, 0, s>>>(k, v, pos, l.kn, l.keys, l.values);
            attend<24>(d, *this, l, pos, local);
        }
        l.o.run(d, q, 8, delta);
        residual_add<<<8 * D / 256, 256, 0, s>>>(residual, delta);
        norm_rows<<<8, 256, 0, s>>>(residual, l.post, hid);
        parallel(d, 8, {{l.up, hid, up}, {l.gate, hid, gate}});
        silu<<<8 * Expansion / 256, 256, 0, s>>>(gate, up);
        l.down.run(d, gate, 8, delta);
        residual_add<<<8 * D / 256, 256, 0, s>>>(residual, delta);
    }
    norm_rows<<<7, 256, 0, s>>>(residual + D, last, hid);
    m.index.rank(d, hid, 7, logits, keep);
    features<<<7, 256, 0, s>>>(m.taps, alpha + 12, frontier, input + D, pos - 1, true);
    GPU(cudaMemcpy2DAsync(input, 2 * D * sizeof(B), hid, D * sizeof(B), D * sizeof(B), 7,
                          cudaMemcpyDeviceToDevice, s));
    float one = 1, zero = 0;
    GPU(cublasGemmEx(d.blas, CUBLAS_OP_T, CUBLAS_OP_N, Gates, 7, 2 * D, &one, rnn + 2 * Rank, CUDA_R_16BF,
                     Input, input, CUDA_R_16BF, 2 * D, &zero, fixed, CUDA_R_32F, Gates, CUBLAS_COMPUTE_32F,
                     CUBLAS_GEMM_DEFAULT));
    GPU(cudaMemsetAsync(state, 0, Rank * sizeof(B), s));
    for (int step = 0; step < 7; step++) {
        recurrent<<<Rank, Rank, 0, s>>>(rnn, bias, table, fixed, step, anchor, scores, state, latent);
        correct_hidden<<<D / 4, 128, 0, s>>>(hid + step * D, correction, offset, latent, delta);
        m.index.rescore(d, delta, logits, keep, step);
        conditional<<<1, 256, 0, s>>>(logits, m.index.ids, keep, step, temp, units[step], scores);
    }
    GPU(cudaMemcpyAsync(host, scores, 7 * sizeof(*host), cudaMemcpyDeviceToHost, s));
    d.sync();
}
