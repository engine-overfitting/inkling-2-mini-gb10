#pragma once

// Kernels of GB10_FUSE (see Fusion in base.cuh).
// Where the open (last) block of the stack comes from.
enum Open { Stored, Attended, Moe };

struct Compose {
    Stack stack, bank;
    const float *query, *cross[4];
    const B* norm[3];
    B* out;
    float *raw, *msg;
    B* pair;    // normalized controller inputs, [a,b] interleaved per row
    int slot;   // elements between the pairs of two controllers
    int copies; // controllers that share the first mixture
    Stream src;
    const B *prev, *addend;
    B *made, *tap;
    Position pos;
    unsigned warmth; // bytes of each immutable operand part to request before ready()
};

// static_conv() or update() for the nine channels a thread owns in
// row t. All loads are issued before the first use and nothing is stored
// until the row is mixed, so the row waits for memory once, not once per channel.
template <int From> struct OpenBlock {
    float row[4][9], w[4][9], base[9], v[9];
    B made[9];

    DEV void load(const Compose& p, int t, int pos) {
        const int i = threadIdx.x;
#pragma unroll
        for (int k = 0; k < 4; k++) {
            int s = t - 3 + k;
            // Rows before this step come from the ring, zero before position 0.
            bool live = pos + s >= 0;
            const B* x = s >= 0 ? p.src.x + s * D : p.src.hist + (live ? (pos + s) % History : 0) * D;
#pragma unroll
            for (int j = 0; j < 9; j++) {
                float a = float(x[j * 256 + i]);
                row[k][j] = live ? a : 0.f;
            }
        }
#pragma unroll
        for (int j = 0; j < 9; j++) {
            int f = j * 256 + i;
            uint2 c = reinterpret_cast<const uint2*>(p.src.w)[f];
            float2 lo = widen(c.x), hi = widen(c.y);
            w[0][j] = lo.x;
            w[1][j] = lo.y;
            w[2][j] = hi.x;
            w[3][j] = hi.y;
            v[j] = p.prev ? float(p.prev[t * D + f]) : 0.f;
            if (From != Attended) base[j] = float(p.addend[t * D + f]);
        }
    }

    DEV float value(const Compose& p, int j) {
        float c = 0;
#pragma unroll
        for (int k = 0; k < 4; k++) c = fmaf(w[k][j], row[k][j], c);
        B conv = B((c + row[3][j]) * 0.447213595499958f);
        if constexpr (From == Attended) {
            made[j] = conv;
            return p.prev ? v[j] + float(conv) : float(conv);
        }
        made[j] = B((base[j] + v[j]) + float(conv));
        return float(made[j]);
    }

    DEV void store(const Compose& p, int t, int pos) const {
#pragma unroll
        for (int j = 0; j < 9; j++) {
            int f = j * 256 + threadIdx.x;
            p.made[t * D + f] = made[j];
            p.src.hist[((pos + t) % History) * D + f] = B(row[3][j]);
            if (From != Attended && p.tap) p.tap[((pos + t) % Ring * 4) * D + f] = made[j];
        }
    }
};

// Sums of a row over warps, then over the block: the tree of reduce(),
// with one pair of barriers for all of them.
template <int Count> DEV void reduce_all(float (&v)[Count]) {
    __shared__ float buf[Count][8];
#pragma unroll
    for (int i = 0; i < Count; i++) v[i] = warp_reduce(v[i]);
    __syncthreads();
    if (!lane())
#pragma unroll
        for (int i = 0; i < Count; i++) buf[i][warp()] = v[i];
    __syncthreads();
#pragma unroll
    for (int i = 0; i < Count; i++) v[i] = warp_reduce(lane() < 8 ? buf[i][lane()] : 0.f);
}

// mix() for J queries over the same N inputs, in registers.
template <int N, int J>
DEV void mix_row(const float (&data)[N][9], const float* const (&query)[J], float (&u)[J][9]) {
    float stat[N * (J + 1)], q[J][9];
#pragma unroll
    for (int h = 0; h < J; h++)
#pragma unroll
        for (int j = 0; j < 9; j++) q[h][j] = query[h][j * 256 + threadIdx.x] * (1.f / 48.f);
#pragma unroll
    for (int i = 0; i < N; i++) {
        float sum = 0;
#pragma unroll
        for (int j = 0; j < 9; j++) sum += data[i][j] * data[i][j];
        stat[i * (J + 1)] = sum;
#pragma unroll
        for (int h = 0; h < J; h++) {
            float dot = 0;
#pragma unroll
            for (int j = 0; j < 9; j++) dot += data[i][j] * q[h][j];
            stat[i * (J + 1) + 1 + h] = dot;
        }
    }
    reduce_all(stat);
    float inv[N];
#pragma unroll
    for (int i = 0; i < N; i++) inv[i] = schnorm(stat[i * (J + 1)] / D);
#pragma unroll
    for (int h = 0; h < J; h++) {
        float scores[N], high = -CUDART_INF_F, mass = 0;
#pragma unroll
        for (int i = 0; i < N; i++) {
            scores[i] = stat[i * (J + 1) + 1 + h] * inv[i];
            high = fmaxf(high, scores[i]);
        }
#pragma unroll
        for (int i = 0; i < N; i++) {
            scores[i] = __expf(scores[i] - high);
            mass += scores[i];
        }
#pragma unroll
        for (int j = 0; j < 9; j++) u[h][j] = 0;
#pragma unroll
        for (int i = 0; i < N; i++) {
            float coeff = (scores[i] / mass) * inv[i];
#pragma unroll
            for (int j = 0; j < 9; j++) u[h][j] += coeff * data[i][j];
        }
    }
}

template <int J> DEV void row_norms(const float (&u)[J][9], float (&inv)[J]) {
#pragma unroll
    for (int h = 0; h < J; h++) {
        inv[h] = 0;
#pragma unroll
        for (int j = 0; j < 9; j++) inv[h] += sq(u[h][j]);
    }
    reduce_all(inv);
#pragma unroll
    for (int h = 0; h < J; h++) inv[h] = schnorm(inv[h] / D);
}

// One token's message for controller c: the mixture of the previous pass's
// two blocks, raw and normalized.
DEV void message(const Compose& p, int c) {
    const int t = blockIdx.x, n = gridDim.x, i = threadIdx.x;
    float data[2][9], u[1][9], inv[1];
#pragma unroll
    for (int k = 0; k < 2; k++)
#pragma unroll
        for (int j = 0; j < 9; j++) data[k][j] = float(p.bank.x[k][t * D + j * 256 + i]);
    const float* query[1] = {p.cross[c]};
    mix_row<2, 1>(data, query, u);
    row_norms(u, inv);
#pragma unroll
    for (int j = 0; j < 9; j++) {
        int f = j * 256 + i;
        p.msg[(c * n + t) * D + f] = u[0][j];
        p.pair[c * p.slot + (t * 2 + 1) * D + f] = B(inv[0] * u[0][j]);
    }
}

// Block row 0 finishes the open block of token t and mixes the stack for J
// queries. On a repeated pass block rows 1 to 4 form the four controller
// messages from the previous pass. Both write the raw mixture and, with a
// pair buffer, its normalized copy.
// What compose() reads and no unfinished launch writes. Each warp requests an
// eighth of a row, and token 0 the weights that all rows share.
template <int N, int J, int From> DEV void warm_compose(const Compose& p, int t, int y) {
    if (!p.warmth || lane()) return;
    constexpr int Part = D / 8;
    const int f = warp() * Part;
    if (y) {
        warm(p.bank.x[0] + t * D + f, Part * 2, p.warmth);
        warm(p.bank.x[1] + t * D + f, Part * 2, p.warmth);
        if (!t) warm(p.cross[y - 1] + f, Part * 4, p.warmth);
        return;
    }
#pragma unroll
    for (int k = 0; k < N - 1; k++) warm(p.stack.x[k] + t * D + f, Part * 2, p.warmth);
    if (t) return;
#pragma unroll
    for (int h = 0; h < J; h++) {
        warm(p.query + h * D + f, Part * 4, p.warmth);
        if (!p.raw) warm(p.norm[h] + f, Part * 2, p.warmth);
    }
    if (From != Stored) warm(p.src.w + f * 4, Part * 8, p.warmth);
}

template <int N, int J, int From> __global__ void compose(const __grid_constant__ Compose p) {
    const int t = blockIdx.x, n = gridDim.x, i = threadIdx.x;
    warm_compose<N, J, From>(p, t, blockIdx.y);
    ready();
    if (blockIdx.y) return message(p, blockIdx.y - 1);
    const int pos = From == Stored ? 0 : int(p.pos);
    float data[N][9], u[J][9], inv[J];
    OpenBlock<From> last;
    if constexpr (From != Stored) last.load(p, t, pos);
#pragma unroll
    for (int k = 0; k < N - (From != Stored); k++)
#pragma unroll
        for (int j = 0; j < 9; j++) data[k][j] = float(p.stack.x[k][t * D + j * 256 + i]);
    if constexpr (From != Stored)
#pragma unroll
        for (int j = 0; j < 9; j++) data[N - 1][j] = last.value(p, j);
    const float* query[J];
#pragma unroll
    for (int h = 0; h < J; h++) query[h] = p.query + h * D;
    float norm[J][9];
    if (!p.raw)
#pragma unroll
        for (int h = 0; h < J; h++)
#pragma unroll
            for (int j = 0; j < 9; j++) norm[h][j] = float(p.norm[h][j * 256 + i]);
    mix_row<N, J>(data, query, u);
    if constexpr (From != Stored) last.store(p, t, pos);
    if (p.raw) {
#pragma unroll
        for (int h = 0; h < J; h++)
#pragma unroll
            for (int j = 0; j < 9; j++) p.raw[(h * n + t) * D + j * 256 + i] = u[h][j];
        if (!p.pair) return;
    }
    row_norms(u, inv);
#pragma unroll
    for (int h = 0; h < J; h++)
#pragma unroll
        for (int j = 0; j < 9; j++) {
            int f = j * 256 + i;
            if (p.raw) {
                B b = B(inv[h] * u[h][j]);
                for (int c = h; c < h + p.copies; c++) p.pair[c * p.slot + t * 2 * D + f] = b;
            } else
                p.out[(h * n + t) * D + f] = B(u[h][j] * inv[h] * norm[h][j]);
        }
}

void launch_compose(Device& d, Compose p, int inputs, int streams, Open from, dim3 grid) {
    using Kernel = void (*)(Compose);
#define ROW(J, F)                                                                                          \
    {                                                                                                      \
        compose<2, J, F>, compose<3, J, F>, compose<4, J, F>, compose<5, J, F>                             \
    }
    static const Kernel table[2][3][4] = {{ROW(1, Stored), ROW(1, Attended), ROW(1, Moe)},
                                          {ROW(3, Stored), ROW(3, Stored), ROW(3, Moe)}};
#undef ROW
    if (inputs < 2 || inputs > 5 || (streams != 1 && streams != 3) || (streams == 3 && from == Attended))
        throw std::runtime_error("unexpected fused mix");
    p.warmth = fusion() & WarmOperands ? 4096 : 0;
    table[streams == 3][from][inputs - 2]<<<grid, 256, 0, d.s>>>(p);
}

// The normalization of control() alone, on blends formed by gates().
struct Normals {
    const float* a[3];
    const B* scale[3];
    B* out[3];
};

__global__ void settle(const __grid_constant__ Normals p) {
    ready();
    int t = blockIdx.x, k = blockIdx.z;
    float val[9], scale[9], s = 0;
#pragma unroll
    for (int j = 0; j < 9; j++) {
        val[j] = p.a[k][t * D + j * 256 + threadIdx.x];
        scale[j] = float(p.scale[k][j * 256 + threadIdx.x]);
    }
#pragma unroll
    for (int j = 0; j < 9; j++) s += sq(val[j]);
    float inv = schnorm(reduce(s) / D);
#pragma unroll
    for (int j = 0; j < 9; j++) {
        int f = j * 256 + threadIdx.x;
        p.out[k][t * D + f] = B(val[j] * inv * scale[j]);
    }
}

// prepare_q() for eight (token, head) rows, one per warp, then their 1,024
// relative-position logits. All sixteen terms of a logit fit one m16n8k16
// product, so there is no accumulation order to choose.
__global__ void prepare_bias(B* q, const B* r, const B* qscale, const B* rscale, const B* rel, B* bias,
                             Position pos, bool global, unsigned warmth) {
    // 32 KiB of relative-position weights and the clip scales, shared by all rows.
    if (warmth && blockIdx.x < 3 && !lane()) {
        int part = blockIdx.x * 8 + warp();
        if (part < 16) warm(rel + part * 1024, 2048, warmth);
        warm(qscale + part * 128, 256, warmth);
        if (part < 12) warm(rscale + part * 32, 64, warmth);
    }
    ready();
    __shared__ B rows[8][16];
    const int first = blockIdx.x * 8, row = first + warp(), t = row / 24, h = row % 24;
    const int g = lane() / 4, l = lane() % 4;
    // Every load is issued before the first store, which could alias it.
    float a[4], s[4];
    U w[8][4];
#pragma unroll
    for (int j = 0; j < 4; j++) {
        int f = j * 32 + lane();
        a[j] = float(q[row * 128 + f]) * float(qscale[h * 128 + f]);
    }
    float b = lane() < 16 ? float(r[row * 16 + lane()]) * float(rscale[h * 16 + lane()]) : 0.f;
#pragma unroll
    for (int i = 0; i < 8; i++)
#pragma unroll
        for (int j = 0; j < 4; j++) {
            const B* p = rel + (2 * l + (j / 2) * 8) * 1024 + (i * 8 + warp()) * 16 + g + (j % 2) * 8;
            w[i][j] = U(__bfloat16_as_ushort(p[0])) | (U(__bfloat16_as_ushort(p[1024])) << 16);
        }
    float gain = global ? 1.f + 0.1f * logf(fmaxf(1.f, (pos + t + 1) / 8192.f)) : 1.f;
#pragma unroll
    for (int j = 0; j < 4; j++) s[j] = warp_reduce(a[j] * a[j]);
    float total = (s[0] + s[2]) + (s[1] + s[3]);
    float shrink = clip(warp_reduce(b * b), 8.f);
#pragma unroll
    for (int j = 0; j < 4; j++) {
        float v = float(B(a[j] * clip(total, 22.62741699797f)));
        q[row * 128 + j * 32 + lane()] = B(v * gain);
    }
    b = float(B(b * shrink));
    if (lane() < 16) rows[warp()][lane()] = B(b * gain);
    __syncthreads();
    auto x = reinterpret_cast<const U*>(rows[g]);
    U b0 = x[l], b1 = x[4 + l];
#pragma unroll
    for (int i = 0; i < 8; i++) {
        int dist = (i * 8 + warp()) * 16 + g;
        float c[4] = {};
        mma16(c, w[i][0], w[i][1], w[i][2], w[i][3], b0, b1);
#pragma unroll
        for (int j = 0; j < 4; j++) bias[(first + 2 * l + j % 2) * 1024 + dist + (j / 2) * 8] = B(c[j]);
    }
}
