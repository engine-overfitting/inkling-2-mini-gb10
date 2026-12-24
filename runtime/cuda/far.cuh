#pragma once
// From-scratch read of the distant global history for verification rounds
// (GB10_FAR=1). Included by attention.cu inside its anonymous namespace.
//
// Derived layout, built from the canonical FP8 rows at compaction. For each
// global visit, KV head and 1,024-position block the K and V means are
// removed and every row is rotated by R = H D / sqrt(128) (Sylvester
// Hadamard H, fixed signs D). Each position keeps one scale for K and one for
// V and 5-bit codes stored as bit planes in MMA fragment order, so that the
// leading planes alone decode to a coarser uniform code:
//   G0 (544 B per tile): K top two bits, K scales.
//   G1, tier 1 (1,056 B): K third and fourth bits, V top two bits, V scales.
//   G2, tier 2 (1,024 B): K fifth bit, V fourth, fifth and third bits.
// Each group is one array, so that the screen reads one contiguous stream.
// A warp of 16 query rows scores each 16-position tile from G0 (Screen = 2)
// or G0 and the third key bit (Screen = 3) and reads G1 only when some row
// comes within t1 nats of its known maximum, G2 within t2 nats. Flags: bit 0
// refines tier-1 keys with the fourth bit, bit 1 reads only the top two
// value bits for tier-1 tiles (stripe kernels; the all-rows kernel keeps 3).
// A skipped tile adds its mass to the normalizer and, through the block mean,
// to the numerator. Queries are rotated before the scan and the
// distant numerator is rotated back in the merge.
constexpr int Far0 = 136, Far1 = 264, Far2 = 256;
constexpr float Root = 0.08838834764831845f;

DEV float far_sign(int c) {
    unsigned x = (c + 1) * 0x9E3779B1u;
    x ^= x >> 15;
    x *= 0x85EBCA77u;
    x ^= x >> 13;
    return (x & 1) ? -1.f : 1.f;
}

// In-place Walsh-Hadamard transform over 128 threads; thread t owns column t
// of `Rows` independent vectors. `buf` holds Rows * 128 floats.
template <int Rows> DEV void fwht(float (&x)[Rows], float* buf) {
    int t = threadIdx.x;
#pragma unroll
    for (int len = 1; len < 32; len <<= 1)
#pragma unroll
        for (int r = 0; r < Rows; r++) {
            float o = __shfl_xor_sync(~0u, x[r], len);
            x[r] = (t & len) ? o - x[r] : x[r] + o;
        }
#pragma unroll
    for (int len = 32; len < 128; len <<= 1) {
        __syncthreads();
#pragma unroll
        for (int r = 0; r < Rows; r++) buf[r * 128 + t] = x[r];
        __syncthreads();
#pragma unroll
        for (int r = 0; r < Rows; r++) {
            float o = buf[r * 128 + (t ^ len)];
            x[r] = (t & len) ? o - x[r] : x[r] + o;
        }
    }
    __syncthreads();
}

DEV float canonical(const Byte* src, int h, int p, int c, int capacity) {
    Byte b = src[tile_base(h, p, capacity) + tile_index(p, c) + (c & 1)];
    __half_raw r = __nv_cvt_fp8_to_halfraw(b, __NV_E4M3);
    return __half2float(r);
}

// Plane word and bit of the code for (chunk i, register r, half e) of a lane.
// hi2 words 0..3 (two bits), then b2, b1, b0 with two words each.
DEV void far_slot(int code, int i, int r, int e, int L, U* planes) {
    int at = e * 16 + 4 * r;
    atomicOr(planes + (i / 2) * 32 + L, U(code >> 3) << (at + 2 * (i % 2)));
    atomicOr(planes + (4 + i / 4) * 32 + L, U((code >> 2) & 1) << (at + i % 4));
    atomicOr(planes + (6 + i / 4) * 32 + L, U((code >> 1) & 1) << (at + i % 4));
    atomicOr(planes + (8 + i / 4) * 32 + L, U(code & 1) << (at + i % 4));
}

// One CTA per (1,024-position block, KV head).
__global__ void __launch_bounds__(128)
    far_encode(const Byte* __restrict__ keys, const Byte* __restrict__ values, int capacity, int first, U* g0,
               U* g1, U* g2, __half* kmean, float* vmean) {
    int blk = first + blockIdx.x, h = blockIdx.y, t = threadIdx.x;
    __shared__ float buf[16 * 128];
    __shared__ U planes[2][320];
    __shared__ float peak[4][16];
    __shared__ __half scale[2][16];
    float sign = far_sign(t);
    float mean[2];
    for (int kind = 0; kind < 2; kind++) {
        const Byte* src = kind ? values : keys;
        float s = 0;
        for (int p = blk * 1024; p < blk * 1024 + 1024; p++) s += canonical(src, h, p, t, capacity);
        mean[kind] = s * (1.f / 1024);
    }
    {
        float x[2] = {mean[0] * sign, mean[1] * sign};
        fwht<2>(x, buf);
        size_t at = (size_t(h) * (capacity / 1024) + blk) * 128 + t;
        kmean[at] = __float2half(x[0] * Root * Root);
        vmean[at] = x[1] * Root;
    }
    for (int j = t; j < 640; j += 128) (&planes[0][0])[j] = 0;
    for (int tile = blk * 64; tile < blk * 64 + 64; tile++) {
        for (int kind = 0; kind < 2; kind++) {
            const Byte* src = kind ? values : keys;
            float x[16];
#pragma unroll
            for (int p = 0; p < 16; p++) x[p] = (canonical(src, h, tile * 16 + p, t, capacity) - mean[kind]) * sign;
            fwht<16>(x, buf);
            float a[16];
#pragma unroll
            for (int p = 0; p < 16; p++) {
                x[p] *= Root;
                a[p] = warp_reduce<true>(fabsf(x[p]));
            }
            if (!lane())
#pragma unroll
                for (int p = 0; p < 16; p++) peak[warp()][p] = a[p];
            __syncthreads();
#pragma unroll
            for (int p = 0; p < 16; p++) {
                float top = fmaxf(fmaxf(peak[0][p], peak[1][p]), fmaxf(peak[2][p], peak[3][p]));
                float step = top * (1.f / 15.5f);
                int code = step > 0 ? max(0, min(31, int(floorf(x[p] / step)) + 16)) : 16;
                if (kind == 0) {
                    int i = t / 16, cc = t % 16;
                    int L = (p % 8) * 4 + (cc % 8) / 2;
                    far_slot(code, i, 2 * (p / 8) + cc / 8, cc % 2, L, planes[0]);
                } else {
                    int j = t / 8;
                    int L = (t % 8) * 4 + (p % 8) / 2;
                    far_slot(code, j / 2, 2 * (j % 2) + p / 8, p % 2, L, planes[1]);
                }
                if (t == p) scale[kind][p] = __float2half(step * .5f * (kind ? 1.f : Root));
            }
            __syncthreads();
        }
        size_t index = size_t(h) * (capacity / 16) + tile;
        U* a0 = g0 + index * Far0;
        U* a1 = g1 + index * Far1;
        U* a2 = g2 + index * Far2;
        const U* sk = reinterpret_cast<const U*>(scale[0]);
        const U* sv = reinterpret_cast<const U*>(scale[1]);
        // G0: K hi2, K scales. G1: K b2, K b1, V hi2, V scales.
        // G2: K b0, V b1, V b0, V b2.
        a0[t] = planes[0][t];
        if (t < 8) a0[128 + t] = sk[t];
        for (int j = t; j < 128; j += 128) a1[j] = planes[0][128 + j];
        a1[128 + t] = planes[1][t];
        if (t < 8) a1[256 + t] = sv[t];
        if (t < 64) {
            a2[t] = planes[0][256 + t];
            a2[64 + t] = planes[1][192 + t];
            a2[128 + t] = planes[1][256 + t];
            a2[192 + t] = planes[1][128 + t];
        }
        __syncthreads();
        for (int j = t; j < 640; j += 128) (&planes[0][0])[j] = 0;
        __syncthreads();
    }
}

// Move the field at bit `from` (and from + 16) to bit `to`, then mask.
DEV U far_part(U w, int from, int to, U mask) {
    return (from >= to ? w >> (from - to) : w << (to - from)) & mask;
}

// Codes of chunk i, register r at 3 or 5 bits as FP16 pairs of odd integers
// (units of half the 5-bit step).
template <int Bits> DEV U far_decode(const U* hi, const U* b2, const U* b1, const U* b0, int i, int r) {
    int e = 4 * r + i % 4;
    U x = far_part(hi[i / 2], 4 * r + 2 * (i % 2), 4, 0x00300030u);
    if (Bits >= 3) x |= far_part(b2[i / 4], e, 3, 0x00080008u);
    if (Bits >= 4) x |= far_part(b1[i / 4], e, 2, 0x00040004u);
    if (Bits >= 5) x |= far_part(b0[i / 4], e, 1, 0x00020002u);
    x |= Bits == 2 ? 0x64086408u : Bits == 3 ? 0x64046404u : Bits == 4 ? 0x64026402u : 0x64016401u;
    __half2 v = __hsub2(reinterpret_cast<__half2&>(x), __floats2half2_rn(1056.f, 1056.f));
    return reinterpret_cast<U&>(v);
}

// One bit plane as +-4 (one = 0x4400), +-2 (0x4000) or +-1 (0x3c00) per code.
DEV U far_bits(U w, int at, U one) {
    return ((w << (15 - at)) & 0x80008000u) ^ (0x80008000u | one | (one << 16));
}

template <int Screen> struct FarHead {
    U k[Screen == 3 ? 6 : 4], s[2];
};

template <int Screen> DEV FarHead<Screen> far_head(const KV& kv, size_t index) {
    const U* p = kv.far0 + index * Far0;
    FarHead<Screen> f;
#pragma unroll
    for (int j = 0; j < 4; j++) f.k[j] = p[j * 32 + lane()];
    f.s[0] = p[128 + lane() % 4];
    f.s[1] = p[132 + lane() % 4];
    if constexpr (Screen == 3) {
        p = kv.far1 + index * Far1;
        f.k[4] = p[lane()];
        f.k[5] = p[32 + lane()];
    }
    return f;
}

template <int Screen>
DEV void far_scores(const float (&raw)[8], const FarHead<Screen>& f, const float (&kb)[2], float (&s)[8]) {
    float2 a = __half22float2(reinterpret_cast<const __half2&>(f.s[0]));
    float2 b = __half22float2(reinterpret_cast<const __half2&>(f.s[1]));
    s[0] = fmaf(raw[0], a.x, kb[0]);
    s[1] = fmaf(raw[1], a.y, kb[0]);
    s[2] = fmaf(raw[2], a.x, kb[1]);
    s[3] = fmaf(raw[3], a.y, kb[1]);
    s[4] = fmaf(raw[4], b.x, kb[0]);
    s[5] = fmaf(raw[5], b.y, kb[0]);
    s[6] = fmaf(raw[6], b.x, kb[1]);
    s[7] = fmaf(raw[7], b.y, kb[1]);
}

// Distant tiles [64, frontier / 16) of one KV head into partial slots
// HotParts + part, values in the rotated basis. `tally` (census only) gets
// tiles, tier-1 and tier-2 counts.
// Three 128-thread CTAs per SM: at 180 registers (two CTAs) two-stripe
// calls took about 15% longer.
template <int Screen>
__global__ void __launch_bounds__(128, 3)
    far_scan(const __half* __restrict__ qf, KV kv, Position pos, int n, int parts, float* __restrict__ partial,
             const B* __restrict__ sink, int stripe, float t1, float t2, int k1, unsigned long long* tally) {
    int h = blockIdx.y;
    int task = blockIdx.x * 4 + warp();
    int block = task % stripe, part = task / stripe;
    if (part >= parts) return;
    int start = block * 16;
    if (start >= 3 * n) return;
    int g = lane() / 4, l = lane() % 4;
    int row0 = start + g, row1 = row0 + 8;
    int r0 = row0 < 3 * n ? flat(h, row0) : 0, r1 = row1 < 3 * n ? flat(h, row1) : 0;
    int slots = HotParts + parts;
    int lo = 64, hi = max(64, kv.frontier(pos) / 16);
    int a = lo + (hi - lo) * part / parts;
    int b = lo + (hi - lo) * (part + 1) / parts;
    uint4 qr[8];
#pragma unroll
    for (int i = 0; i < 8; i++) {
        auto u = reinterpret_cast<const U*>(qf + r0 * 128 + i * 16 + l * 2);
        auto v = reinterpret_cast<const U*>(qf + r1 * 128 + i * 16 + l * 2);
        qr[i] = {u[0], v[0], u[4], v[4]};
    }
    float m[2], z[2] = {0, 0}, zb[2] = {0, 0}, kb[2] = {0, 0}, near[2], close[2];
    float acc[16][4] = {};
#pragma unroll
    for (int y = 0; y < 2; y++) {
        m[y] = known_max(partial, sink, y ? r1 : r0, slots, HotParts, l);
        bool valid = row0 + 8 * y < 3 * n;
        near[y] = valid ? m[y] - t1 : 3e38f;
        close[y] = valid && t2 > 0 ? m[y] - t2 : 3e38f;
    }
    int blocks = kv.capacity / 1024;
    size_t base = size_t(h) * (kv.capacity / 16);
    int current = -1;
    unsigned count1 = 0, count2 = 0;
    auto flush = [&]() {
        if (current < 0) return;
        const float* vm = kv.far_vmean + (size_t(h) * blocks + current) * 128 + 2 * l;
#pragma unroll
        for (int y = 0; y < 2; y++) {
            float w = four<false>(zb[y]);
            zb[y] = 0;
#pragma unroll
            for (int j = 0; j < 16; j++) {
                float2 mu = *reinterpret_cast<const float2*>(vm + 8 * j);
                acc[j][2 * y] = fmaf(w, mu.x, acc[j][2 * y]);
                acc[j][2 * y + 1] = fmaf(w, mu.y, acc[j][2 * y + 1]);
            }
        }
    };
    FarHead<Screen> next{};
    if (a < b) next = far_head<Screen>(kv, base + a);
    for (int tile = a; tile < b; tile++) {
        if (tile / 64 != current) {
            flush();
            current = tile / 64;
            const __half* km = kv.far_kmean + (size_t(h) * blocks + current) * 128 + 2 * l;
            float c[4] = {};
#pragma unroll
            for (int i = 0; i < 8; i++)
                dot<false>(c, qr[i], *reinterpret_cast<const U*>(km + 16 * i),
                           *reinterpret_cast<const U*>(km + 16 * i + 8));
            kb[0] = c[0];
            kb[1] = c[2];
        }
        size_t index = base + tile;
        FarHead<Screen> f = next;
        if (tile + 1 < b) next = far_head<Screen>(kv, index + 1);
        float raw[8] = {};
#pragma unroll
        for (int i = 0; i < 8; i++) {
            U k[4];
#pragma unroll
            for (int r = 0; r < 4; r++) k[r] = far_decode<Screen>(f.k, f.k + 4, nullptr, nullptr, i, r);
            dot<false>(raw, qr[i], k[0], k[1]);
            dot<false>(raw + 4, qr[i], k[2], k[3]);
        }
        float s[8];
        far_scores(raw, f, kb, s);
        bool hit1 = false, hit2 = false;
#pragma unroll
        for (int y = 0; y < 2; y++) {
            float top = fmaxf(fmaxf(s[2 * y], s[2 * y + 1]), fmaxf(s[2 * y + 4], s[2 * y + 5]));
            hit1 |= top > near[y];
            hit2 |= top > close[y];
        }
        hit1 = __any_sync(~0u, hit1);
        hit2 = __any_sync(~0u, hit2);
        if (!hit1) {
#pragma unroll
            for (int y = 0; y < 2; y++) {
                float e = exp2f((s[2 * y] - m[y]) * LM) + exp2f((s[2 * y + 1] - m[y]) * LM) +
                          exp2f((s[2 * y + 4] - m[y]) * LM) + exp2f((s[2 * y + 5] - m[y]) * LM);
                z[y] += e;
                zb[y] += e;
            }
            continue;
        }
        count1++;
        count2 += hit2;
        const U* p1 = kv.far1 + index * Far1 + lane();
        const U* p2 = kv.far2 + index * Far2 + lane();
        U kb2[2] = {}, kb1[2] = {}, kb0[2] = {}, vh[4], vb2[2], vb1[2] = {}, vb0[2] = {}, vs[2];
        bool refine = (k1 & 1) || hit2, narrow = (k1 & 2) && !hit2;
        if (Screen == 2) {
            kb2[0] = p1[0];
            kb2[1] = p1[32];
        }
        if (refine) {
            kb1[0] = p1[64];
            kb1[1] = p1[96];
        }
#pragma unroll
        for (int j = 0; j < 4; j++) vh[j] = p1[128 + 32 * j];
        if (!narrow) {
            vb2[0] = p2[192];
            vb2[1] = p2[224];
        }
        vs[0] = kv.far1[index * Far1 + 256 + l];
        vs[1] = kv.far1[index * Far1 + 260 + l];
        if (hit2) {
            kb0[0] = p2[0];
            kb0[1] = p2[32];
            vb1[0] = p2[64];
            vb1[1] = p2[96];
            vb0[0] = p2[128];
            vb0[1] = p2[160];
        }
        if (Screen == 2) {
#pragma unroll
            for (int i = 0; i < 8; i++) {
                U k[4];
#pragma unroll
                for (int r = 0; r < 4; r++) k[r] = far_bits(kb2[i / 4], 4 * r + i % 4, 0x4400u);
                dot<false>(raw, qr[i], k[0], k[1]);
                dot<false>(raw + 4, qr[i], k[2], k[3]);
            }
        }
        if (refine) {
#pragma unroll
            for (int i = 0; i < 8; i++) {
                U k[4];
#pragma unroll
                for (int r = 0; r < 4; r++) k[r] = far_bits(kb1[i / 4], 4 * r + i % 4, 0x4000u);
                dot<false>(raw, qr[i], k[0], k[1]);
                dot<false>(raw + 4, qr[i], k[2], k[3]);
            }
        }
        if (hit2) {
#pragma unroll
            for (int i = 0; i < 8; i++) {
                U k[4];
#pragma unroll
                for (int r = 0; r < 4; r++) k[r] = far_bits(kb0[i / 4], 4 * r + i % 4, 0x3c00u);
                dot<false>(raw, qr[i], k[0], k[1]);
                dot<false>(raw + 4, qr[i], k[2], k[3]);
            }
        }
        if (refine || Screen == 2) far_scores(raw, f, kb, s);
        float rescale[2];
        bool grow = false;
#pragma unroll
        for (int y = 0; y < 2; y++) {
            float* u = s + 2 * y;
            float mm = fmaxf(m[y], four<true>(fmaxf(fmaxf(u[0], u[1]), fmaxf(u[4], u[5]))));
            grow |= mm > m[y];
            rescale[y] = exp2f((m[y] - mm) * LM);
            m[y] = mm;
        }
        if (__any_sync(~0u, grow)) {
#pragma unroll
            for (int y = 0; y < 2; y++) {
                z[y] *= rescale[y];
                zb[y] *= rescale[y];
#pragma unroll
                for (int j = 0; j < 16; j++) {
                    acc[j][2 * y] *= rescale[y];
                    acc[j][2 * y + 1] *= rescale[y];
                }
            }
        }
        float2 va = __half22float2(reinterpret_cast<const __half2&>(vs[0]));
        float2 vb = __half22float2(reinterpret_cast<const __half2&>(vs[1]));
        float w[8];
#pragma unroll
        for (int y = 0; y < 2; y++) {
            float* u = s + 2 * y;
            float e0 = exp2f((u[0] - m[y]) * LM), e1 = exp2f((u[1] - m[y]) * LM);
            float e4 = exp2f((u[4] - m[y]) * LM), e5 = exp2f((u[5] - m[y]) * LM);
            float e = e0 + e1 + e4 + e5;
            z[y] += e;
            zb[y] += e;
            w[2 * y] = e0 * va.x;
            w[2 * y + 1] = e1 * va.y;
            w[2 * y + 4] = e4 * vb.x;
            w[2 * y + 5] = e5 * vb.y;
        }
        uint4 prob = {hp(w[0], w[1]), hp(w[2], w[3]), hp(w[4], w[5]), hp(w[6], w[7])};
        if (hit2) {
#pragma unroll
            for (int i = 0; i < 8; i++)
#pragma unroll
                for (int jj = 0; jj < 2; jj++)
                    dot<false>(acc[2 * i + jj], prob, far_decode<5>(vh, vb2, vb1, vb0, i, 2 * jj),
                               far_decode<5>(vh, vb2, vb1, vb0, i, 2 * jj + 1));
        } else if (narrow) {
#pragma unroll
            for (int i = 0; i < 8; i++)
#pragma unroll
                for (int jj = 0; jj < 2; jj++)
                    dot<false>(acc[2 * i + jj], prob, far_decode<2>(vh, nullptr, nullptr, nullptr, i, 2 * jj),
                               far_decode<2>(vh, nullptr, nullptr, nullptr, i, 2 * jj + 1));
        } else {
#pragma unroll
            for (int i = 0; i < 8; i++)
#pragma unroll
                for (int jj = 0; jj < 2; jj++)
                    dot<false>(acc[2 * i + jj], prob, far_decode<3>(vh, vb2, nullptr, nullptr, i, 2 * jj),
                               far_decode<3>(vh, vb2, nullptr, nullptr, i, 2 * jj + 1));
        }
    }
    flush();
    if (tally && !lane()) {
        atomicAdd(tally, (unsigned long long)max(0, b - a));
        atomicAdd(tally + 1, (unsigned long long)count1);
        atomicAdd(tally + 2, (unsigned long long)count2);
    }
#pragma unroll
    for (int y = 0; y < 2; y++) {
        int r = y ? r1 : r0;
        float sum = four<false>(z[y]);
        if (row0 + 8 * y >= 3 * n) continue;
        float* dst = partial + (r * slots + HotParts + part) * Stride;
        if (!l) {
            dst[128] = m[y];
            dst[129] = sum;
        }
#pragma unroll
        for (int i = 0; i < 16; i++)
            reinterpret_cast<float2*>(dst)[4 * i + l] = {acc[i][2 * y], acc[i][2 * y + 1]};
    }
}

// Screened state of one tile whose tier reads are in flight.
struct FarTile {
    float s[8];
    U ks[2], kb2[2], kb1[2], kb0[2], vh[4], vb2[2], vb1[2], vb0[2], vs[2];
    bool hit1, hit2;
};

// Same arithmetic as far_scan, software-pipelined: the scores and tier of
// tile t + 1 are found, and its tier reads issued, before tile t is
// accumulated; the leading planes are requested two tiles ahead.
template <int Screen>
__global__ void __launch_bounds__(128)
    far_pipe(const __half* __restrict__ qf, KV kv, Position pos, int n, int parts, float* __restrict__ partial,
             const B* __restrict__ sink, int stripe, float t1, float t2, int k1, unsigned long long* tally) {
    int h = blockIdx.y;
    int task = blockIdx.x * 4 + warp();
    int block = task % stripe, part = task / stripe;
    if (part >= parts) return;
    int start = block * 16;
    if (start >= 3 * n) return;
    int g = lane() / 4, l = lane() % 4;
    int row0 = start + g, row1 = row0 + 8;
    int r0 = row0 < 3 * n ? flat(h, row0) : 0, r1 = row1 < 3 * n ? flat(h, row1) : 0;
    int slots = HotParts + parts;
    int lo = 64, hi = max(64, kv.frontier(pos) / 16);
    int a = lo + (hi - lo) * part / parts;
    int b = lo + (hi - lo) * (part + 1) / parts;
    uint4 qr[8];
#pragma unroll
    for (int i = 0; i < 8; i++) {
        auto u = reinterpret_cast<const U*>(qf + r0 * 128 + i * 16 + l * 2);
        auto v = reinterpret_cast<const U*>(qf + r1 * 128 + i * 16 + l * 2);
        qr[i] = {u[0], v[0], u[4], v[4]};
    }
    float m[2], z[2] = {0, 0}, zb[2] = {0, 0}, kb[2] = {0, 0}, near[2], close[2];
    float acc[16][4] = {};
#pragma unroll
    for (int y = 0; y < 2; y++) {
        m[y] = known_max(partial, sink, y ? r1 : r0, slots, HotParts, l);
        bool valid = row0 + 8 * y < 3 * n;
        near[y] = valid ? m[y] - t1 : 3e38f;
        close[y] = valid && t2 > 0 ? m[y] - t2 : 3e38f;
    }
    int blocks = kv.capacity / 1024;
    size_t base = size_t(h) * (kv.capacity / 16);
    int current = -1, scored = -1;
    unsigned count1 = 0, count2 = 0;
    bool refine = k1 & 1, narrow = k1 & 2;
    auto screen = [&](int tile, const FarHead<Screen>& f, FarTile& t) {
        if (tile / 64 != scored) {
            scored = tile / 64;
            const __half* km = kv.far_kmean + (size_t(h) * blocks + scored) * 128 + 2 * l;
            float c[4] = {};
#pragma unroll
            for (int i = 0; i < 8; i++)
                dot<false>(c, qr[i], *reinterpret_cast<const U*>(km + 16 * i),
                           *reinterpret_cast<const U*>(km + 16 * i + 8));
            kb[0] = c[0];
            kb[1] = c[2];
        }
        float raw[8] = {};
#pragma unroll
        for (int i = 0; i < 8; i++) {
            U k[4];
#pragma unroll
            for (int r = 0; r < 4; r++) k[r] = far_decode<Screen>(f.k, f.k + 4, nullptr, nullptr, i, r);
            dot<false>(raw, qr[i], k[0], k[1]);
            dot<false>(raw + 4, qr[i], k[2], k[3]);
        }
        far_scores(raw, f, kb, t.s);
        t.ks[0] = f.s[0];
        t.ks[1] = f.s[1];
        bool hit1 = false, hit2 = false;
#pragma unroll
        for (int y = 0; y < 2; y++) {
            float top = fmaxf(fmaxf(t.s[2 * y], t.s[2 * y + 1]), fmaxf(t.s[2 * y + 4], t.s[2 * y + 5]));
            hit1 |= top > near[y];
            hit2 |= top > close[y];
        }
        t.hit1 = __any_sync(~0u, hit1);
        t.hit2 = __any_sync(~0u, hit2);
        if (!t.hit1) return;
        size_t index = base + tile;
        const U* p1 = kv.far1 + index * Far1 + lane();
        const U* p2 = kv.far2 + index * Far2 + lane();
        if (Screen == 2) {
            t.kb2[0] = p1[0];
            t.kb2[1] = p1[32];
        }
        if (refine || t.hit2) {
            t.kb1[0] = p1[64];
            t.kb1[1] = p1[96];
        }
#pragma unroll
        for (int j = 0; j < 4; j++) t.vh[j] = p1[128 + 32 * j];
        if (!narrow || t.hit2) {
            t.vb2[0] = p2[192];
            t.vb2[1] = p2[224];
        }
        t.vs[0] = kv.far1[index * Far1 + 256 + l];
        t.vs[1] = kv.far1[index * Far1 + 260 + l];
        if (t.hit2) {
            t.kb0[0] = p2[0];
            t.kb0[1] = p2[32];
            t.vb1[0] = p2[64];
            t.vb1[1] = p2[96];
            t.vb0[0] = p2[128];
            t.vb0[1] = p2[160];
        }
    };
    auto flush = [&]() {
        if (current < 0) return;
        const float* vm = kv.far_vmean + (size_t(h) * blocks + current) * 128 + 2 * l;
#pragma unroll
        for (int y = 0; y < 2; y++) {
            float w = four<false>(zb[y]);
            zb[y] = 0;
#pragma unroll
            for (int j = 0; j < 16; j++) {
                float2 mu = *reinterpret_cast<const float2*>(vm + 8 * j);
                acc[j][2 * y] = fmaf(w, mu.x, acc[j][2 * y]);
                acc[j][2 * y + 1] = fmaf(w, mu.y, acc[j][2 * y + 1]);
            }
        }
    };
    auto process = [&](int tile, FarTile& t) {
        if (tile / 64 != current) {
            flush();
            current = tile / 64;
        }
        float* s = t.s;
        if (!t.hit1) {
#pragma unroll
            for (int y = 0; y < 2; y++) {
                float e = exp2f((s[2 * y] - m[y]) * LM) + exp2f((s[2 * y + 1] - m[y]) * LM) +
                          exp2f((s[2 * y + 4] - m[y]) * LM) + exp2f((s[2 * y + 5] - m[y]) * LM);
                z[y] += e;
                zb[y] += e;
            }
            return;
        }
        count1++;
        count2 += t.hit2;
        if (Screen == 2 || refine || t.hit2) {
            float raw[8] = {};
            if (Screen == 2) {
#pragma unroll
                for (int i = 0; i < 8; i++) {
                    U k[4];
#pragma unroll
                    for (int r = 0; r < 4; r++) k[r] = far_bits(t.kb2[i / 4], 4 * r + i % 4, 0x4400u);
                    dot<false>(raw, qr[i], k[0], k[1]);
                    dot<false>(raw + 4, qr[i], k[2], k[3]);
                }
            }
            if (refine || t.hit2) {
#pragma unroll
                for (int i = 0; i < 8; i++) {
                    U k[4];
#pragma unroll
                    for (int r = 0; r < 4; r++) k[r] = far_bits(t.kb1[i / 4], 4 * r + i % 4, 0x4000u);
                    dot<false>(raw, qr[i], k[0], k[1]);
                    dot<false>(raw + 4, qr[i], k[2], k[3]);
                }
            }
            if (t.hit2) {
#pragma unroll
                for (int i = 0; i < 8; i++) {
                    U k[4];
#pragma unroll
                    for (int r = 0; r < 4; r++) k[r] = far_bits(t.kb0[i / 4], 4 * r + i % 4, 0x3c00u);
                    dot<false>(raw, qr[i], k[0], k[1]);
                    dot<false>(raw + 4, qr[i], k[2], k[3]);
                }
            }
            float2 ka = __half22float2(reinterpret_cast<const __half2&>(t.ks[0]));
            float2 kc = __half22float2(reinterpret_cast<const __half2&>(t.ks[1]));
            s[0] = fmaf(raw[0], ka.x, s[0]);
            s[1] = fmaf(raw[1], ka.y, s[1]);
            s[2] = fmaf(raw[2], ka.x, s[2]);
            s[3] = fmaf(raw[3], ka.y, s[3]);
            s[4] = fmaf(raw[4], kc.x, s[4]);
            s[5] = fmaf(raw[5], kc.y, s[5]);
            s[6] = fmaf(raw[6], kc.x, s[6]);
            s[7] = fmaf(raw[7], kc.y, s[7]);
        }
        float rescale[2];
        bool grow = false;
#pragma unroll
        for (int y = 0; y < 2; y++) {
            float* u = s + 2 * y;
            float mm = fmaxf(m[y], four<true>(fmaxf(fmaxf(u[0], u[1]), fmaxf(u[4], u[5]))));
            grow |= mm > m[y];
            rescale[y] = exp2f((m[y] - mm) * LM);
            m[y] = mm;
        }
        if (__any_sync(~0u, grow)) {
#pragma unroll
            for (int y = 0; y < 2; y++) {
                z[y] *= rescale[y];
                zb[y] *= rescale[y];
#pragma unroll
                for (int j = 0; j < 16; j++) {
                    acc[j][2 * y] *= rescale[y];
                    acc[j][2 * y + 1] *= rescale[y];
                }
            }
        }
        float2 va = __half22float2(reinterpret_cast<const __half2&>(t.vs[0]));
        float2 vb = __half22float2(reinterpret_cast<const __half2&>(t.vs[1]));
        float w[8];
#pragma unroll
        for (int y = 0; y < 2; y++) {
            float* u = s + 2 * y;
            float e0 = exp2f((u[0] - m[y]) * LM), e1 = exp2f((u[1] - m[y]) * LM);
            float e4 = exp2f((u[4] - m[y]) * LM), e5 = exp2f((u[5] - m[y]) * LM);
            float e = e0 + e1 + e4 + e5;
            z[y] += e;
            zb[y] += e;
            w[2 * y] = e0 * va.x;
            w[2 * y + 1] = e1 * va.y;
            w[2 * y + 4] = e4 * vb.x;
            w[2 * y + 5] = e5 * vb.y;
        }
        uint4 prob = {hp(w[0], w[1]), hp(w[2], w[3]), hp(w[4], w[5]), hp(w[6], w[7])};
        if (t.hit2) {
#pragma unroll
            for (int i = 0; i < 8; i++)
#pragma unroll
                for (int jj = 0; jj < 2; jj++)
                    dot<false>(acc[2 * i + jj], prob, far_decode<5>(t.vh, t.vb2, t.vb1, t.vb0, i, 2 * jj),
                               far_decode<5>(t.vh, t.vb2, t.vb1, t.vb0, i, 2 * jj + 1));
        } else if (narrow) {
#pragma unroll
            for (int i = 0; i < 8; i++)
#pragma unroll
                for (int jj = 0; jj < 2; jj++)
                    dot<false>(acc[2 * i + jj], prob, far_decode<2>(t.vh, nullptr, nullptr, nullptr, i, 2 * jj),
                               far_decode<2>(t.vh, nullptr, nullptr, nullptr, i, 2 * jj + 1));
        } else {
#pragma unroll
            for (int i = 0; i < 8; i++)
#pragma unroll
                for (int jj = 0; jj < 2; jj++)
                    dot<false>(acc[2 * i + jj], prob, far_decode<3>(t.vh, t.vb2, nullptr, nullptr, i, 2 * jj),
                               far_decode<3>(t.vh, t.vb2, nullptr, nullptr, i, 2 * jj + 1));
        }
    };
    if (a < b) {
        FarHead<Screen> h0 = far_head<Screen>(kv, base + a), h1{};
        if (a + 1 < b) h1 = far_head<Screen>(kv, base + a + 1);
        FarTile cur, nxt;
        screen(a, h0, cur);
        h0 = h1;
        if (a + 2 < b) h1 = far_head<Screen>(kv, base + a + 2);
        for (int tile = a; tile < b; tile++) {
            if (tile + 1 < b) screen(tile + 1, h0, nxt);
            h0 = h1;
            if (tile + 3 < b) h1 = far_head<Screen>(kv, base + tile + 3);
            process(tile, cur);
            cur = nxt;
        }
    }
    flush();
    if (tally && !lane()) {
        atomicAdd(tally, (unsigned long long)max(0, b - a));
        atomicAdd(tally + 1, (unsigned long long)count1);
        atomicAdd(tally + 2, (unsigned long long)count2);
    }
#pragma unroll
    for (int y = 0; y < 2; y++) {
        int r = y ? r1 : r0;
        float sum = four<false>(z[y]);
        if (row0 + 8 * y >= 3 * n) continue;
        float* dst = partial + (r * slots + HotParts + part) * Stride;
        if (!l) {
            dst[128] = m[y];
            dst[129] = sum;
        }
#pragma unroll
        for (int i = 0; i < 16; i++)
            reinterpret_cast<float2*>(dst)[4 * i + l] = {acc[i][2 * y], acc[i][2 * y + 1]};
    }
}

// Copies from global to shared memory that complete on an mbarrier in shared
// memory, so that reads in flight hold no registers.
DEV U far_shared(const void* p) {
    U a;
    asm volatile("{ .reg .u64 s; cvta.to.shared.u64 s, %1; cvt.u32.u64 %0, s; }" : "=r"(a) : "l"(p) : "memory");
    return a;
}

DEV void far_expect(U gate, U bytes) {
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(gate), "r"(bytes) : "memory");
}

DEV void far_copy(U to, const void* from, U bytes, U gate) {
    asm volatile("cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" ::"r"(to),
                 "l"(from), "r"(bytes), "r"(gate)
                 : "memory");
}

DEV void far_wait(U gate, U parity) {
    asm volatile("{ .reg .pred p; again: mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1; @!p bra again; }" ::"r"(
                     gate),
                 "r"(parity)
                 : "memory");
}

DEV int far_job(const FarOrder* order, int parts) {
    int id = blockIdx.y * parts + blockIdx.x;
    return order && order->parts == parts ? order->job[id] : id;
}

// Rank the costs of the call that has just finished, by its merge.
DEV void far_rank(FarOrder* order, int parts) {
    int id = blockIdx.x * 128 + threadIdx.x, jobs = 8 * parts;
    if (!order || id >= jobs) return;
    int mine = order->cost[id], rank = 0;
    for (int j = 0; j < jobs; j += 8) {
        uint4 v = *reinterpret_cast<const uint4*>(order->cost + j);
        U w[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
        for (int k = 0; k < 8; k++) {
            int other = (w[k / 2] >> (k % 2 * 16)) & 0xffff;
            rank += other > mine || (other == mine && j + k < id);
        }
    }
    order->job[rank] = id;
    if (!id) order->parts = parts;
}

// All stripes of one (KV head, part) in one CTA, one warp each. The tiles
// pass through shared memory: thread 0 requests the screen bytes in runs of
// `Run` tiles, `Runs` runs ahead, and once every stripe has voted the union
// of the tiers they need, one tile before it is accumulated. Each stripe
// keeps its own vote, bounds and operation order: with Delta = false the
// arithmetic is that of far_scan, with true that of far_pipe. `Slim` parks
// 2 KiB less per block of two stripes. In a trace of start and end times five
// blocks of 16,240 bytes ran at once on an SM, not the six that its 100 KiB
// and the registers suggest; the smaller block is meant to make room for the
// sixth. Calls of six to eight rows took about 1% less time.
template <int S, bool Delta, int Runs, int Run, bool Slim = false>
__global__ void __launch_bounds__(32 * S, 12 / S)
    far_share(const __half* __restrict__ qf, KV kv, Position pos, int n, int parts,
              float* __restrict__ partial, const B* __restrict__ sink, int, float t1, float t2, int k1,
              unsigned long long* tally, FarOrder* order) {
    constexpr int Wide = Far1 + Far2;
    __shared__ __align__(16) U heads[Runs * Run][Far0];
    __shared__ __align__(16) U tiers[2][Wide];
    __shared__ __align__(16) float vmean[2][128];
    __shared__ __align__(16) __half kmean[2][128];
    __shared__ unsigned long long gates[Runs + 2];
    __shared__ int want[4];
    // Screens set aside while a tier read is in flight: products, bias and
    // scales of a tile to widen, or the scores of one that only adds mass.
    // Slim keeps the bias in registers and reads the scales again.
    __shared__ float held[S][2][Slim ? 8 : 12][32];
    const int job = far_job(order, parts), h = job / parts, part = job % parts, start = warp() * 16;
    int g = lane() / 4, l = lane() % 4;
    int row0 = start + g, row1 = row0 + 8;
    int r0 = row0 < 3 * n ? flat(h, row0) : 0, r1 = row1 < 3 * n ? flat(h, row1) : 0;
    int slots = HotParts + parts;
    int lo = 64, hi = max(64, kv.frontier(pos) / 16);
    int a = lo + (hi - lo) * part / parts;
    int count = lo + (hi - lo) * (part + 1) / parts - a;
    int blocks = kv.capacity / 1024;
    size_t base = size_t(h) * (kv.capacity / 16) + a;
    bool refine = k1 & 1, narrow = k1 & 2;
    U gate = far_shared(gates);
    auto request = [&](int run) {
        int i = run * Run, tiles = min(Run, count - i);
        if (tiles <= 0) return;
        U done = gate + 8 * (run % Runs);
        int blk = (a + i) / 64, last = (a + i + tiles - 1) / 64;
        if (i && (a + i) % 64) blk++;
        far_expect(done, tiles * 4 * Far0 + (last - blk + 1) * 768);
        far_copy(far_shared(heads[run % Runs * Run]), kv.far0 + (base + i) * Far0, tiles * 4 * Far0, done);
        for (; blk <= last; blk++) {
            size_t row = (size_t(h) * blocks + blk) * 128;
            far_copy(far_shared(kmean[blk % 2]), kv.far_kmean + row, 256, done);
            far_copy(far_shared(vmean[blk % 2]), kv.far_vmean + row, 512, done);
        }
    };
    auto widen = [&](int i, int hit, U use) {
        U done = gate + 8 * (Runs + use % 2), to = far_shared(tiers[use % 2]);
        int from = hit & 2 ? 0 : narrow ? Far2 : 192;
        far_expect(done, 4 * (Far1 + Far2 - from));
        far_copy(to, kv.far1 + (base + i) * Far1, 4 * Far1, done);
        if (from < Far2)
            far_copy(to + 4 * (Far1 + from), kv.far2 + (base + i) * Far2 + from, 4 * (Far2 - from), done);
    };
    if (!threadIdx.x) {
        for (int j = 0; j < Runs + 2; j++)
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" ::"r"(gate + 8 * j) : "memory");
        for (int j = 0; j < 4; j++) want[j] = 0;
        for (int i = 0; i < Runs; i++) request(i);
    }
    uint4 qr[8];
#pragma unroll
    for (int i = 0; i < 8; i++) {
        auto u = reinterpret_cast<const U*>(qf + r0 * 128 + i * 16 + l * 2);
        auto v = reinterpret_cast<const U*>(qf + r1 * 128 + i * 16 + l * 2);
        qr[i] = {u[0], v[0], u[4], v[4]};
    }
    float m[2], z[2] = {0, 0}, zb[2] = {0, 0}, near[2], close[2];
    float acc[16][4] = {};
#pragma unroll
    for (int y = 0; y < 2; y++) {
        m[y] = known_max(partial, sink, y ? r1 : r0, slots, HotParts, l);
        bool valid = row0 + 8 * y < 3 * n;
        near[y] = valid ? m[y] - t1 : 3e38f;
        close[y] = valid && t2 > 0 ? m[y] - t2 : 3e38f;
    }
    int current = -1, scored = -1;
    unsigned counts = 0; // tier-1 tiles, tier-2 tiles << 16
    float kb[2] = {0, 0}, bias[2] = {0, 0}; // of the last scored tile, of the one before
    __syncthreads();
    // Scores of tile i with the leading key planes; returns this stripe's
    // tier: 0, 1 or 3.
    auto screen = [&](int i, float (&s)[8]) {
        int blk = (a + i) / 64;
        if (i % Run == 0) far_wait(gate + 8 * (i / Run % Runs), i / Run / Runs & 1);
        if (blk != scored) {
            scored = blk;
            const __half* km = kmean[blk % 2] + 2 * l;
            float c[4] = {};
#pragma unroll
            for (int j = 0; j < 8; j++)
                dot<false>(c, qr[j], *reinterpret_cast<const U*>(km + 16 * j),
                           *reinterpret_cast<const U*>(km + 16 * j + 8));
            kb[0] = c[0];
            kb[1] = c[2];
        }
        U hi[4];
#pragma unroll
        for (int j = 0; j < 4; j++) hi[j] = heads[i % (Runs * Run)][j * 32 + lane()];
        float raw[8] = {};
#pragma unroll
        for (int j = 0; j < 8; j++) {
            U k[4];
#pragma unroll
            for (int r = 0; r < 4; r++) k[r] = far_decode<2>(hi, nullptr, nullptr, nullptr, j, r);
            dot<false>(raw, qr[j], k[0], k[1]);
            dot<false>(raw + 4, qr[j], k[2], k[3]);
        }
        FarHead<2> f;
        f.s[0] = heads[i % (Runs * Run)][128 + l];
        f.s[1] = heads[i % (Runs * Run)][132 + l];
        far_scores(raw, f, kb, s);
        bool hit1 = false, hit2 = false;
#pragma unroll
        for (int y = 0; y < 2; y++) {
            float top = fmaxf(fmaxf(s[2 * y], s[2 * y + 1]), fmaxf(s[2 * y + 4], s[2 * y + 5]));
            hit1 |= top > near[y];
            hit2 |= top > close[y];
        }
        int hit = !__any_sync(~0u, hit1) ? 0 : __any_sync(~0u, hit2) ? 3 : 1;
        if (hit) {
            if (!lane()) atomicOr(want + i % 4, hit);
            float* keep = held[warp()][i % 2][0] + lane();
#pragma unroll
            for (int j = 0; j < 8; j++) keep[32 * j] = raw[j];
            if constexpr (!Slim) {
                keep[32 * 8] = kb[0];
                keep[32 * 9] = kb[1];
                reinterpret_cast<U&>(keep[32 * 10]) = f.s[0];
                reinterpret_cast<U&>(keep[32 * 11]) = f.s[1];
            }
        }
        return hit;
    };
    auto flush = [&]() {
        if (current < 0) return;
        const float* vm = vmean[current % 2] + 2 * l;
#pragma unroll
        for (int y = 0; y < 2; y++) {
            float w = four<false>(zb[y]);
            zb[y] = 0;
#pragma unroll
            for (int j = 0; j < 16; j++) {
                float2 mu = *reinterpret_cast<const float2*>(vm + 8 * j);
                acc[j][2 * y] = fmaf(w, mu.x, acc[j][2 * y]);
                acc[j][2 * y + 1] = fmaf(w, mu.y, acc[j][2 * y + 1]);
            }
        }
    };
    // A tile below tier 1 adds only its mass.
    auto add_mass = [&](int i, const float (&s)[8]) {
        if ((a + i) / 64 != current) {
            flush();
            current = (a + i) / 64;
        }
#pragma unroll
        for (int y = 0; y < 2; y++) {
            float e = exp2f((s[2 * y] - m[y]) * LM) + exp2f((s[2 * y + 1] - m[y]) * LM) +
                      exp2f((s[2 * y + 4] - m[y]) * LM) + exp2f((s[2 * y + 5] - m[y]) * LM);
            z[y] += e;
            zb[y] += e;
        }
    };
    auto widened = [&](int i, int hit, U use) {
        if ((a + i) / 64 != current) {
            flush();
            current = (a + i) / 64;
        }
        const float* keep = held[warp()][i % 2][0] + lane();
        float raw[8], s[8], shift[2] = {bias[0], bias[1]};
#pragma unroll
        for (int j = 0; j < 8; j++) raw[j] = keep[32 * j];
        FarHead<2> f;
        if constexpr (Slim) {
            f.s[0] = heads[i % (Runs * Run)][128 + l];
            f.s[1] = heads[i % (Runs * Run)][132 + l];
        } else {
            shift[0] = keep[32 * 8];
            shift[1] = keep[32 * 9];
            f.s[0] = reinterpret_cast<const U&>(keep[32 * 10]);
            f.s[1] = reinterpret_cast<const U&>(keep[32 * 11]);
        }
        if (Delta) far_scores(raw, f, shift, s);
        bool deep = hit & 2;
        counts += deep ? 0x10001 : 1;
        far_wait(gate + 8 * (Runs + use % 2), use / 2 & 1);
        const U* p = tiers[use % 2] + lane();
        if (Delta)
#pragma unroll
            for (int j = 0; j < 8; j++) raw[j] = 0;
        auto add = [&](const U* w, U one) {
            U b[2] = {w[0], w[32]};
#pragma unroll
            for (int j = 0; j < 8; j++) {
                U k[4];
#pragma unroll
                for (int r = 0; r < 4; r++) k[r] = far_bits(b[j / 4], 4 * r + j % 4, one);
                dot<false>(raw, qr[j], k[0], k[1]);
                dot<false>(raw + 4, qr[j], k[2], k[3]);
            }
        };
        add(p, 0x4400u);
        if (refine || deep) add(p + 64, 0x4000u);
        if (deep) add(p + Far1, 0x3c00u);
        if (Delta) {
            float2 ka = __half22float2(reinterpret_cast<const __half2&>(f.s[0]));
            float2 kc = __half22float2(reinterpret_cast<const __half2&>(f.s[1]));
#pragma unroll
            for (int j = 0; j < 8; j++)
                s[j] = fmaf(raw[j], j < 4 ? j % 2 ? ka.y : ka.x : j % 2 ? kc.y : kc.x, s[j]);
        } else {
            far_scores(raw, f, shift, s);
        }
        float rescale[2];
        bool grow = false;
#pragma unroll
        for (int y = 0; y < 2; y++) {
            float* u = s + 2 * y;
            float mm = fmaxf(m[y], four<true>(fmaxf(fmaxf(u[0], u[1]), fmaxf(u[4], u[5]))));
            grow |= mm > m[y];
            rescale[y] = exp2f((m[y] - mm) * LM);
            m[y] = mm;
        }
        if (__any_sync(~0u, grow)) {
#pragma unroll
            for (int y = 0; y < 2; y++) {
                z[y] *= rescale[y];
                zb[y] *= rescale[y];
#pragma unroll
                for (int j = 0; j < 16; j++) {
                    acc[j][2 * y] *= rescale[y];
                    acc[j][2 * y + 1] *= rescale[y];
                }
            }
        }
        U vs[2] = {tiers[use % 2][256 + l], tiers[use % 2][260 + l]};
        float2 va = __half22float2(reinterpret_cast<const __half2&>(vs[0]));
        float2 vb = __half22float2(reinterpret_cast<const __half2&>(vs[1]));
        float w[8];
#pragma unroll
        for (int y = 0; y < 2; y++) {
            float* u = s + 2 * y;
            float e0 = exp2f((u[0] - m[y]) * LM), e1 = exp2f((u[1] - m[y]) * LM);
            float e4 = exp2f((u[4] - m[y]) * LM), e5 = exp2f((u[5] - m[y]) * LM);
            float e = e0 + e1 + e4 + e5;
            z[y] += e;
            zb[y] += e;
            w[2 * y] = e0 * va.x;
            w[2 * y + 1] = e1 * va.y;
            w[2 * y + 4] = e4 * vb.x;
            w[2 * y + 5] = e5 * vb.y;
        }
        uint4 prob = {hp(w[0], w[1]), hp(w[2], w[3]), hp(w[4], w[5]), hp(w[6], w[7])};
        auto value = [&](auto bits) {
            constexpr int Bits = decltype(bits)::value;
            U vh[4], b2[2] = {}, b1[2] = {}, b0[2] = {};
#pragma unroll
            for (int j = 0; j < 4; j++) vh[j] = p[128 + 32 * j];
#pragma unroll
            for (int j = 0; j < 2; j++) {
                if (Bits >= 3) b2[j] = p[Far1 + 192 + 32 * j];
                if (Bits >= 5) {
                    b1[j] = p[Far1 + 64 + 32 * j];
                    b0[j] = p[Far1 + 128 + 32 * j];
                }
            }
#pragma unroll
            for (int j = 0; j < 8; j++)
#pragma unroll
                for (int jj = 0; jj < 2; jj++)
                    dot<false>(acc[2 * j + jj], prob, far_decode<Bits>(vh, b2, b1, b0, j, 2 * jj),
                               far_decode<Bits>(vh, b2, b1, b0, j, 2 * jj + 1));
        };
        if (deep)
            value(std::integral_constant<int, 5>{});
        else if (narrow)
            value(std::integral_constant<int, 2>{});
        else
            value(std::integral_constant<int, 3>{});
    };
    // Past the barrier every stripe has scored tile i and accumulated tile
    // i - 2: the tiers of i - 2 and, at the second tile of a run, the screen
    // bytes of the run before may be replaced. `uses` counts the tiles whose
    // tiers were requested, `last` is this stripe's tier of tile i - 1.
    U uses = 0, use = 0, load = 0;
    int last = 0;
    for (int i = 0; i <= count; i++) {
        int hit = 0, any = 0;
        if (i < count) {
            {
                float s[8];
                hit = screen(i, s);
                if (!hit && !last) add_mass(i, s);
                if (!hit && last)
#pragma unroll
                    for (int j = 0; j < 8; j++) held[warp()][i % 2][j][lane()] = s[j];
            }
            __syncthreads();
            any = want[i % 4];
            if (!threadIdx.x) {
                load += any & 2 ? 17 + 33 + 32 : any ? 17 + 33 : 17;
                want[(i + 2) % 4] = 0;
                if (any) widen(i, any, uses);
                if (i % Run == 1 && i > Run) request(i / Run - 1 + Runs);
            }
        }
        if (last) {
            widened(i - 1, last, use);
            if (!hit && i < count) {
                float s[8];
#pragma unroll
                for (int j = 0; j < 8; j++) s[j] = held[warp()][i % 2][j][lane()];
                add_mass(i, s);
            }
        }
        last = hit;
        bias[0] = kb[0];
        bias[1] = kb[1];
        use = uses;
        uses += any != 0;
    }
    flush();
    if (order && !threadIdx.x) order->cost[job] = min(load, 65535u);
    if (tally && !lane()) {
        atomicAdd(tally, (unsigned long long)max(0, count));
        atomicAdd(tally + 1, (unsigned long long)(counts & 0xffff));
        atomicAdd(tally + 2, (unsigned long long)(counts >> 16));
    }
#pragma unroll
    for (int y = 0; y < 2; y++) {
        int r = y ? r1 : r0;
        float sum = four<false>(z[y]);
        if (row0 + 8 * y >= 3 * n) continue;
        float* dst = partial + (r * slots + HotParts + part) * Stride;
        if (!l) {
            dst[128] = m[y];
            dst[129] = sum;
        }
#pragma unroll
        for (int i = 0; i < 16; i++)
            reinterpret_cast<float2*>(dst)[4 * i + l] = {acc[i][2 * y], acc[i][2 * y + 1]};
    }
}

// far_share for one stripe with less shared memory per block, so that twelve
// blocks reside on an SM instead of nine. A warp alone needs no union of the
// votes and no block barrier, and the scores of the tile whose tiers are in
// flight stay in registers. The arithmetic and its order are those of
// far_pipe. `Runs` runs of `Run` tiles of screen bytes are in flight.
template <int Runs, int Run>
__global__ void __launch_bounds__(32, 12)
    far_solo(const __half* __restrict__ qf, KV kv, Position pos, int n, int parts,
             float* __restrict__ partial, const B* __restrict__ sink, int, float t1, float t2, int k1,
             unsigned long long* tally, FarOrder* order) {
    constexpr int Wide = Far1 + Far2, Ring = Runs * Run;
    __shared__ __align__(16) U heads[Ring][Far0];
    __shared__ __align__(16) U tiers[2][Wide];
    __shared__ __align__(16) float vmean[2][128];
    __shared__ __align__(16) __half kmean[2][128];
    __shared__ unsigned long long gates[Runs + 2];
    const int job = far_job(order, parts), h = job / parts, part = job % parts;
    int g = lane() / 4, l = lane() % 4;
    int row0 = g, row1 = row0 + 8;
    int r0 = row0 < 3 * n ? flat(h, row0) : 0, r1 = row1 < 3 * n ? flat(h, row1) : 0;
    int slots = HotParts + parts;
    int lo = 64, hi = max(64, kv.frontier(pos) / 16);
    int a = lo + (hi - lo) * part / parts;
    int count = lo + (hi - lo) * (part + 1) / parts - a;
    int blocks = kv.capacity / 1024;
    size_t base = size_t(h) * (kv.capacity / 16) + a;
    bool refine = k1 & 1, narrow = k1 & 2;
    U gate = far_shared(gates);
    auto request = [&](int run) {
        int i = run * Run, tiles = min(Run, count - i);
        if (tiles <= 0) return;
        U done = gate + 8 * (run % Runs);
        int blk = (a + i) / 64, end = (a + i + tiles - 1) / 64;
        if (i && (a + i) % 64) blk++;
        far_expect(done, tiles * 4 * Far0 + (end - blk + 1) * 768);
        far_copy(far_shared(heads[run % Runs * Run]), kv.far0 + (base + i) * Far0, tiles * 4 * Far0, done);
        for (; blk <= end; blk++) {
            size_t row = (size_t(h) * blocks + blk) * 128;
            far_copy(far_shared(kmean[blk % 2]), kv.far_kmean + row, 256, done);
            far_copy(far_shared(vmean[blk % 2]), kv.far_vmean + row, 512, done);
        }
    };
    if (!lane()) {
        for (int j = 0; j < Runs + 2; j++)
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" ::"r"(gate + 8 * j) : "memory");
        for (int i = 0; i < Runs; i++) request(i);
    }
    uint4 qr[8];
#pragma unroll
    for (int i = 0; i < 8; i++) {
        auto u = reinterpret_cast<const U*>(qf + r0 * 128 + i * 16 + l * 2);
        auto v = reinterpret_cast<const U*>(qf + r1 * 128 + i * 16 + l * 2);
        qr[i] = {u[0], v[0], u[4], v[4]};
    }
    float m[2], z[2] = {0, 0}, zb[2] = {0, 0}, kb[2] = {0, 0}, near[2], close[2];
    float acc[16][4] = {};
#pragma unroll
    for (int y = 0; y < 2; y++) {
        m[y] = known_max(partial, sink, y ? r1 : r0, slots, HotParts, l);
        bool valid = row0 + 8 * y < 3 * n;
        near[y] = valid ? m[y] - t1 : 3e38f;
        close[y] = valid && t2 > 0 ? m[y] - t2 : 3e38f;
    }
    int current = -1, scored = -1;
    unsigned counts = 0; // tier-1 tiles, tier-2 tiles << 16
    __syncwarp();
    // Scores of tile i with the leading key planes; returns its tier.
    auto screen = [&](int i, float (&s)[8]) {
        int blk = (a + i) / 64;
        if (i % Run == 0) far_wait(gate + 8 * (i / Run % Runs), i / Run / Runs & 1);
        if (blk != scored) {
            scored = blk;
            const __half* km = kmean[blk % 2] + 2 * l;
            float c[4] = {};
#pragma unroll
            for (int j = 0; j < 8; j++)
                dot<false>(c, qr[j], *reinterpret_cast<const U*>(km + 16 * j),
                           *reinterpret_cast<const U*>(km + 16 * j + 8));
            kb[0] = c[0];
            kb[1] = c[2];
        }
        const U* p = heads[i % Ring];
        U hi[4];
#pragma unroll
        for (int j = 0; j < 4; j++) hi[j] = p[j * 32 + lane()];
        float raw[8] = {};
#pragma unroll
        for (int j = 0; j < 8; j++) {
            U k[4];
#pragma unroll
            for (int r = 0; r < 4; r++) k[r] = far_decode<2>(hi, nullptr, nullptr, nullptr, j, r);
            dot<false>(raw, qr[j], k[0], k[1]);
            dot<false>(raw + 4, qr[j], k[2], k[3]);
        }
        FarHead<2> f;
        f.s[0] = p[128 + l];
        f.s[1] = p[132 + l];
        far_scores(raw, f, kb, s);
        bool hit1 = false, hit2 = false;
#pragma unroll
        for (int y = 0; y < 2; y++) {
            float top = fmaxf(fmaxf(s[2 * y], s[2 * y + 1]), fmaxf(s[2 * y + 4], s[2 * y + 5]));
            hit1 |= top > near[y];
            hit2 |= top > close[y];
        }
        return !__any_sync(~0u, hit1) ? 0 : __any_sync(~0u, hit2) ? 3 : 1;
    };
    auto enter = [&](int blk) {
        if (blk == current) return;
        if (current >= 0) {
            const float* vm = vmean[current % 2] + 2 * l;
#pragma unroll
            for (int y = 0; y < 2; y++) {
                float w = four<false>(zb[y]);
                zb[y] = 0;
#pragma unroll
                for (int j = 0; j < 16; j++) {
                    float2 mu = *reinterpret_cast<const float2*>(vm + 8 * j);
                    acc[j][2 * y] = fmaf(w, mu.x, acc[j][2 * y]);
                    acc[j][2 * y + 1] = fmaf(w, mu.y, acc[j][2 * y + 1]);
                }
            }
        }
        current = blk;
    };
    // A tile below tier 1 adds only its mass.
    auto add_mass = [&](int i, const float (&s)[8]) {
        enter((a + i) / 64);
#pragma unroll
        for (int y = 0; y < 2; y++) {
            float e = exp2f((s[2 * y] - m[y]) * LM) + exp2f((s[2 * y + 1] - m[y]) * LM) +
                      exp2f((s[2 * y + 4] - m[y]) * LM) + exp2f((s[2 * y + 5] - m[y]) * LM);
            z[y] += e;
            zb[y] += e;
        }
    };
    auto widened = [&](int i, int hit, U use, float (&s)[8]) {
        enter((a + i) / 64);
        bool deep = hit & 2;
        counts += deep ? 0x10001 : 1;
        far_wait(gate + 8 * (Runs + use % 2), use / 2 & 1);
        const U* p = tiers[use % 2] + lane();
        float raw[8] = {};
        auto add = [&](const U* w, U one) {
            U b[2] = {w[0], w[32]};
#pragma unroll
            for (int j = 0; j < 8; j++) {
                U k[4];
#pragma unroll
                for (int r = 0; r < 4; r++) k[r] = far_bits(b[j / 4], 4 * r + j % 4, one);
                dot<false>(raw, qr[j], k[0], k[1]);
                dot<false>(raw + 4, qr[j], k[2], k[3]);
            }
        };
        add(p, 0x4400u);
        if (refine || deep) add(p + 64, 0x4000u);
        if (deep) add(p + Far1, 0x3c00u);
        const U* scales = heads[i % Ring] + 128 + l;
        float2 ka = __half22float2(reinterpret_cast<const __half2&>(scales[0]));
        float2 kc = __half22float2(reinterpret_cast<const __half2&>(scales[4]));
#pragma unroll
        for (int j = 0; j < 8; j++)
            s[j] = fmaf(raw[j], j < 4 ? j % 2 ? ka.y : ka.x : j % 2 ? kc.y : kc.x, s[j]);
        float rescale[2];
        bool grow = false;
#pragma unroll
        for (int y = 0; y < 2; y++) {
            float* u = s + 2 * y;
            float mm = fmaxf(m[y], four<true>(fmaxf(fmaxf(u[0], u[1]), fmaxf(u[4], u[5]))));
            grow |= mm > m[y];
            rescale[y] = exp2f((m[y] - mm) * LM);
            m[y] = mm;
        }
        if (__any_sync(~0u, grow)) {
#pragma unroll
            for (int y = 0; y < 2; y++) {
                z[y] *= rescale[y];
                zb[y] *= rescale[y];
#pragma unroll
                for (int j = 0; j < 16; j++) {
                    acc[j][2 * y] *= rescale[y];
                    acc[j][2 * y + 1] *= rescale[y];
                }
            }
        }
        const U* vs = tiers[use % 2] + 256 + l;
        float2 va = __half22float2(reinterpret_cast<const __half2&>(vs[0]));
        float2 vb = __half22float2(reinterpret_cast<const __half2&>(vs[4]));
        float w[8];
#pragma unroll
        for (int y = 0; y < 2; y++) {
            float* u = s + 2 * y;
            float e0 = exp2f((u[0] - m[y]) * LM), e1 = exp2f((u[1] - m[y]) * LM);
            float e4 = exp2f((u[4] - m[y]) * LM), e5 = exp2f((u[5] - m[y]) * LM);
            float e = e0 + e1 + e4 + e5;
            z[y] += e;
            zb[y] += e;
            w[2 * y] = e0 * va.x;
            w[2 * y + 1] = e1 * va.y;
            w[2 * y + 4] = e4 * vb.x;
            w[2 * y + 5] = e5 * vb.y;
        }
        uint4 prob = {hp(w[0], w[1]), hp(w[2], w[3]), hp(w[4], w[5]), hp(w[6], w[7])};
        auto value = [&](auto bits) {
            constexpr int Bits = decltype(bits)::value;
            U vh[4], b2[2] = {}, b1[2] = {}, b0[2] = {};
#pragma unroll
            for (int j = 0; j < 4; j++) vh[j] = p[128 + 32 * j];
#pragma unroll
            for (int j = 0; j < 2; j++) {
                if (Bits >= 3) b2[j] = p[Far1 + 192 + 32 * j];
                if (Bits >= 5) {
                    b1[j] = p[Far1 + 64 + 32 * j];
                    b0[j] = p[Far1 + 128 + 32 * j];
                }
            }
#pragma unroll
            for (int j = 0; j < 8; j++)
#pragma unroll
                for (int jj = 0; jj < 2; jj++)
                    dot<false>(acc[2 * j + jj], prob, far_decode<Bits>(vh, b2, b1, b0, j, 2 * jj),
                               far_decode<Bits>(vh, b2, b1, b0, j, 2 * jj + 1));
        };
        if (deep)
            value(std::integral_constant<int, 5>{});
        else if (narrow)
            value(std::integral_constant<int, 2>{});
        else
            value(std::integral_constant<int, 3>{});
    };
    // At the warp barrier tile i is scored and tile i - 2 accumulated: its
    // tiers and every screen up to it may be replaced.
    U uses = 0, load = 0;
    int last = 0;
    float held[8] = {};
    for (int i = 0; i <= count; i++) {
        int hit = 0;
        float s[8] = {};
        if (i < count) {
            hit = screen(i, s);
            __syncwarp();
            if (!lane()) {
                load += hit & 2 ? 17 + 33 + 32 : hit ? 17 + 33 : 17;
                if (hit) {
                    U done = gate + 8 * (Runs + uses % 2), to = far_shared(tiers[uses % 2]);
                    int from = hit & 2 ? 0 : narrow ? Far2 : 192;
                    far_expect(done, 4 * (Far1 + Far2 - from));
                    far_copy(to, kv.far1 + (base + i) * Far1, 4 * Far1, done);
                    if (from < Far2)
                        far_copy(to + 4 * (Far1 + from), kv.far2 + (base + i) * Far2 + from,
                                 4 * (Far2 - from), done);
                }
                if (i > Run && (i - 1) % Run == 0) request((i - 1) / Run - 1 + Runs);
            }
        }
        if (last) widened(i - 1, last, uses - 1, held);
        if (!hit && i < count) add_mass(i, s);
        uses += hit != 0;
        last = hit;
#pragma unroll
        for (int j = 0; j < 8; j++) held[j] = s[j];
    }
    enter(-1);
    if (order && !lane()) order->cost[job] = min(load, 65535u);
    if (tally && !lane()) {
        atomicAdd(tally, (unsigned long long)max(0, count));
        atomicAdd(tally + 1, (unsigned long long)(counts & 0xffff));
        atomicAdd(tally + 2, (unsigned long long)(counts >> 16));
    }
#pragma unroll
    for (int y = 0; y < 2; y++) {
        int r = y ? r1 : r0;
        float sum = four<false>(z[y]);
        if (row0 + 8 * y >= 3 * n) continue;
        float* dst = partial + (r * slots + HotParts + part) * Stride;
        if (!l) {
            dst[128] = m[y];
            dst[129] = sum;
        }
#pragma unroll
        for (int i = 0; i < 16; i++)
            reinterpret_cast<float2*>(dst)[4 * i + l] = {acc[i][2 * y], acc[i][2 * y + 1]};
    }
}

// All rows of a KV head in one warp (up to 24, NT tiles of 8 rows): the
// scores are S^T = K Q^T with the key tile as the A operand, the values
// O^T = V^T P^T. Each lane holds positions g and g + 8 and rows 2l, 2l + 1
// of every row tile. The same planes serve as A fragments in register
// order {r0, r2, r1, r3}.
template <int NT> struct FarRows {
    float s[NT][4];
    U ks, kb2[2], kb1[2], kb0[2], vh[4], vb2[2], vb1[2], vb0[2], vs;
    bool hit1, hit2;
};

// Scales of positions g and g + 8 from words (2w, 2w + 1).
DEV U far_pair(U lo, U hi) {
    return __byte_perm(lo, hi, (lane() / 4) % 2 ? 0x7632 : 0x5410);
}

DEV float far_rows_reduce(float x, bool peak) {
#pragma unroll
    for (int d = 4; d < 32; d *= 2) {
        float o = __shfl_xor_sync(~0u, x, d);
        x = peak ? fmaxf(x, o) : x + o;
    }
    return x;
}

template <int Screen, int NT, bool Pipe>
__global__ void __launch_bounds__(128)
    far_rows(const __half* __restrict__ qf, KV kv, Position pos, int n, int parts, float* __restrict__ partial,
             const B* __restrict__ sink, int stripe, float t1, float t2, int k1, unsigned long long* tally) {
    int h = blockIdx.y;
    int task = blockIdx.x * 4 + warp();
    int group = task % stripe, part = task / stripe;
    if (part >= parts) return;
    int start = group * 24;
    if (start >= 3 * n) return;
    int g = lane() / 4, l = lane() % 4;
    int slots = HotParts + parts;
    int lo = 64, hi = max(64, kv.frontier(pos) / 16);
    int a = lo + (hi - lo) * part / parts;
    int b = lo + (hi - lo) * (part + 1) / parts;
    uint2 qb[NT][8];
    float m[NT][2], z[NT][2], zb[NT][2], kb[NT][2], near[NT][2], close[NT][2];
    float acc[NT][8][4];
#pragma unroll
    for (int nt = 0; nt < NT; nt++) {
        int row = start + 8 * nt + g;
        int r = row < 3 * n ? flat(h, row) : 0;
#pragma unroll
        for (int i = 0; i < 8; i++) {
            auto u = reinterpret_cast<const U*>(qf + r * 128 + i * 16 + l * 2);
            qb[nt][i] = {u[0], u[4]};
        }
#pragma unroll
        for (int y = 0; y < 2; y++) {
            int mine = start + 8 * nt + 2 * l + y;
            bool valid = mine < 3 * n;
            int rr = valid ? flat(h, mine) : 0;
            float best = -3e38f;
#pragma unroll
            for (int j = 0; j < HotParts; j += 8) best = fmaxf(best, partial[(rr * slots + j + g) * Stride + 128]);
            best = fmaxf(far_rows_reduce(best, true), float(sink[rr]));
            m[nt][y] = best;
            z[nt][y] = zb[nt][y] = kb[nt][y] = 0;
            near[nt][y] = valid ? best - t1 : 3e38f;
            close[nt][y] = valid && t2 > 0 ? best - t2 : 3e38f;
        }
#pragma unroll
        for (int mt = 0; mt < 8; mt++)
#pragma unroll
            for (int j = 0; j < 4; j++) acc[nt][mt][j] = 0;
    }
    int blocks = kv.capacity / 1024;
    size_t base = size_t(h) * (kv.capacity / 16);
    int current = -1, scored = -1;
    unsigned count1 = 0, count2 = 0;
    bool refine = k1 & 1, narrow = k1 & 2;
    auto head = [&](int tile) {
        const U* p = kv.far0 + (base + tile) * Far0;
        FarHead<Screen> f;
#pragma unroll
        for (int j = 0; j < 4; j++) f.k[j] = p[j * 32 + lane()];
        f.s[0] = p[128 + g / 2];
        f.s[1] = p[132 + g / 2];
        if constexpr (Screen == 3) {
            p = kv.far1 + (base + tile) * Far1;
            f.k[4] = p[lane()];
            f.k[5] = p[32 + lane()];
        }
        return f;
    };
    auto screen = [&](int tile, const FarHead<Screen>& f, FarRows<NT>& t) {
        if (tile / 64 != scored) {
            scored = tile / 64;
            const __half* km = kv.far_kmean + (size_t(h) * blocks + scored) * 128 + 2 * l;
#pragma unroll
            for (int nt = 0; nt < NT; nt++) {
                float c[4] = {};
#pragma unroll
                for (int i = 0; i < 8; i++) {
                    U u = *reinterpret_cast<const U*>(km + 16 * i), v = *reinterpret_cast<const U*>(km + 16 * i + 8);
                    dot<false>(c, uint4{u, u, v, v}, qb[nt][i].x, qb[nt][i].y);
                }
                kb[nt][0] = c[0];
                kb[nt][1] = c[1];
            }
        }
        float raw[NT][4] = {};
#pragma unroll
        for (int i = 0; i < 8; i++) {
            U k[4];
#pragma unroll
            for (int r = 0; r < 4; r++) k[r] = far_decode<Screen>(f.k, f.k + 4, nullptr, nullptr, i, r);
            uint4 A = {k[0], k[2], k[1], k[3]};
#pragma unroll
            for (int nt = 0; nt < NT; nt++) dot<false>(raw[nt], A, qb[nt][i].x, qb[nt][i].y);
        }
        t.ks = far_pair(f.s[0], f.s[1]);
        float2 ks = __half22float2(reinterpret_cast<const __half2&>(t.ks));
        bool hit1 = false, hit2 = false;
#pragma unroll
        for (int nt = 0; nt < NT; nt++) {
#pragma unroll
            for (int j = 0; j < 4; j++) t.s[nt][j] = fmaf(raw[nt][j], j < 2 ? ks.x : ks.y, kb[nt][j % 2]);
#pragma unroll
            for (int y = 0; y < 2; y++) {
                float top = fmaxf(t.s[nt][y], t.s[nt][y + 2]);
                hit1 |= top > near[nt][y];
                hit2 |= top > close[nt][y];
            }
        }
        t.hit1 = __any_sync(~0u, hit1);
        t.hit2 = __any_sync(~0u, hit2);
        if (!t.hit1) return;
        size_t index = base + tile;
        const U* p1 = kv.far1 + index * Far1 + lane();
        const U* p2 = kv.far2 + index * Far2 + lane();
        if (Screen == 2) {
            t.kb2[0] = p1[0];
            t.kb2[1] = p1[32];
        }
        if (refine || t.hit2) {
            t.kb1[0] = p1[64];
            t.kb1[1] = p1[96];
        }
#pragma unroll
        for (int j = 0; j < 4; j++) t.vh[j] = p1[128 + 32 * j];
        t.vb2[0] = p2[192];
        t.vb2[1] = p2[224];
        t.vs = far_pair(kv.far1[index * Far1 + 256 + g / 2], kv.far1[index * Far1 + 260 + g / 2]);
        if (t.hit2) {
            t.kb0[0] = p2[0];
            t.kb0[1] = p2[32];
            t.vb1[0] = p2[64];
            t.vb1[1] = p2[96];
            t.vb0[0] = p2[128];
            t.vb0[1] = p2[160];
        }
    };
    auto flush = [&]() {
        if (current < 0) return;
        const float* vm = kv.far_vmean + (size_t(h) * blocks + current) * 128 + g;
#pragma unroll
        for (int nt = 0; nt < NT; nt++)
#pragma unroll
            for (int y = 0; y < 2; y++) {
                float w = far_rows_reduce(zb[nt][y], false);
                zb[nt][y] = 0;
#pragma unroll
                for (int mt = 0; mt < 8; mt++) {
                    acc[nt][mt][y] = fmaf(w, vm[16 * mt], acc[nt][mt][y]);
                    acc[nt][mt][y + 2] = fmaf(w, vm[16 * mt + 8], acc[nt][mt][y + 2]);
                }
            }
    };
    auto process = [&](int tile, FarRows<NT>& t) {
        if (tile / 64 != current) {
            flush();
            current = tile / 64;
        }
        if (!t.hit1) {
#pragma unroll
            for (int nt = 0; nt < NT; nt++)
#pragma unroll
                for (int y = 0; y < 2; y++) {
                    float e = exp2f((t.s[nt][y] - m[nt][y]) * LM) + exp2f((t.s[nt][y + 2] - m[nt][y]) * LM);
                    z[nt][y] += e;
                    zb[nt][y] += e;
                }
            return;
        }
        count1++;
        count2 += t.hit2;
        if (Screen == 2 || refine || t.hit2) {
            float raw[NT][4] = {};
#pragma unroll
            for (int i = 0; i < 8; i++) {
                U k[4];
                if (Screen == 2) {
#pragma unroll
                    for (int r = 0; r < 4; r++) k[r] = far_bits(t.kb2[i / 4], 4 * r + i % 4, 0x4400u);
                    uint4 A = {k[0], k[2], k[1], k[3]};
#pragma unroll
                    for (int nt = 0; nt < NT; nt++) dot<false>(raw[nt], A, qb[nt][i].x, qb[nt][i].y);
                }
                if (refine || t.hit2) {
#pragma unroll
                    for (int r = 0; r < 4; r++) k[r] = far_bits(t.kb1[i / 4], 4 * r + i % 4, 0x4000u);
                    uint4 A = {k[0], k[2], k[1], k[3]};
#pragma unroll
                    for (int nt = 0; nt < NT; nt++) dot<false>(raw[nt], A, qb[nt][i].x, qb[nt][i].y);
                }
                if (t.hit2) {
#pragma unroll
                    for (int r = 0; r < 4; r++) k[r] = far_bits(t.kb0[i / 4], 4 * r + i % 4, 0x3c00u);
                    uint4 A = {k[0], k[2], k[1], k[3]};
#pragma unroll
                    for (int nt = 0; nt < NT; nt++) dot<false>(raw[nt], A, qb[nt][i].x, qb[nt][i].y);
                }
            }
            float2 ks = __half22float2(reinterpret_cast<const __half2&>(t.ks));
#pragma unroll
            for (int nt = 0; nt < NT; nt++)
#pragma unroll
                for (int j = 0; j < 4; j++) t.s[nt][j] = fmaf(raw[nt][j], j < 2 ? ks.x : ks.y, t.s[nt][j]);
        }
        bool grow = false;
        float rescale[NT][2];
#pragma unroll
        for (int nt = 0; nt < NT; nt++)
#pragma unroll
            for (int y = 0; y < 2; y++) {
                float mm = fmaxf(m[nt][y], far_rows_reduce(fmaxf(t.s[nt][y], t.s[nt][y + 2]), true));
                grow |= mm > m[nt][y];
                rescale[nt][y] = exp2f((m[nt][y] - mm) * LM);
                m[nt][y] = mm;
            }
        if (__any_sync(~0u, grow)) {
#pragma unroll
            for (int nt = 0; nt < NT; nt++)
#pragma unroll
                for (int y = 0; y < 2; y++) {
                    z[nt][y] *= rescale[nt][y];
                    zb[nt][y] *= rescale[nt][y];
#pragma unroll
                    for (int mt = 0; mt < 8; mt++) {
                        acc[nt][mt][y] *= rescale[nt][y];
                        acc[nt][mt][y + 2] *= rescale[nt][y];
                    }
                }
        }
        float2 vs = __half22float2(reinterpret_cast<const __half2&>(t.vs));
        U lo[NT], hi[NT];
#pragma unroll
        for (int nt = 0; nt < NT; nt++) {
            float e[4];
#pragma unroll
            for (int j = 0; j < 4; j++) e[j] = exp2f((t.s[nt][j] - m[nt][j % 2]) * LM);
#pragma unroll
            for (int y = 0; y < 2; y++) {
                z[nt][y] += e[y] + e[y + 2];
                zb[nt][y] += e[y] + e[y + 2];
            }
            lo[nt] = transpose(hp(e[0] * vs.x, e[1] * vs.x));
            hi[nt] = transpose(hp(e[2] * vs.y, e[3] * vs.y));
        }
#pragma unroll
        for (int mt = 0; mt < 8; mt++) {
            U v[4];
            if (t.hit2) {
#pragma unroll
                for (int r = 0; r < 4; r++) v[r] = far_decode<5>(t.vh, t.vb2, t.vb1, t.vb0, mt, r);
            } else {
#pragma unroll
                for (int r = 0; r < 4; r++) v[r] = far_decode<3>(t.vh, t.vb2, nullptr, nullptr, mt, r);
            }
            uint4 A = {v[0], v[2], v[1], v[3]};
#pragma unroll
            for (int nt = 0; nt < NT; nt++) dot<false>(acc[nt][mt], A, lo[nt], hi[nt]);
        }
    };
    if (a < b) {
        if constexpr (Pipe) {
            FarHead<Screen> h0 = head(a), h1{};
            if (a + 1 < b) h1 = head(a + 1);
            FarRows<NT> cur, nxt;
            screen(a, h0, cur);
            h0 = h1;
            if (a + 2 < b) h1 = head(a + 2);
            for (int tile = a; tile < b; tile++) {
                if (tile + 1 < b) screen(tile + 1, h0, nxt);
                h0 = h1;
                if (tile + 3 < b) h1 = head(tile + 3);
                process(tile, cur);
                cur = nxt;
            }
        } else {
            FarHead<Screen> next = head(a);
            FarRows<NT> cur;
            for (int tile = a; tile < b; tile++) {
                FarHead<Screen> f = next;
                if (tile + 1 < b) next = head(tile + 1);
                screen(tile, f, cur);
                process(tile, cur);
            }
        }
    }
    flush();
    if (tally && !lane()) {
        atomicAdd(tally, (unsigned long long)max(0, b - a));
        atomicAdd(tally + 1, (unsigned long long)count1);
        atomicAdd(tally + 2, (unsigned long long)count2);
    }
#pragma unroll
    for (int nt = 0; nt < NT; nt++)
#pragma unroll
        for (int y = 0; y < 2; y++) {
            float sum = far_rows_reduce(z[nt][y], false);
            int row = start + 8 * nt + 2 * l + y;
            if (row >= 3 * n) continue;
            float* dst = partial + (flat(h, row) * slots + HotParts + part) * Stride;
            if (!g) {
                dst[128] = m[nt][y];
                dst[129] = sum;
            }
#pragma unroll
            for (int mt = 0; mt < 8; mt++) {
                dst[16 * mt + g] = acc[nt][mt][y];
                dst[16 * mt + g + 8] = acc[nt][mt][y + 2];
            }
        }
}

// Rotated FP16 queries for the distant scan.
__global__ void far_query(const B* __restrict__ q, __half* __restrict__ out) {
    __shared__ float buf[128];
    int r = blockIdx.x, t = threadIdx.x;
    float x[1] = {float(q[r * 128 + t]) * far_sign(t)};
    fwht<1>(x, buf);
    out[r * 128 + t] = __float2half(x[0] * Root);
}

// Hot slots [0, HotParts) are in the canonical basis, the distant ones in the
// rotated basis: o = D H v / sqrt(128). Slot weights are found once in
// shared memory so that the numerator loads are independent.
__global__ void far_merge(const float* __restrict__ x, int slots, const B* __restrict__ gate,
                          const B* __restrict__ sink, B* __restrict__ out, FarOrder* order) {
    __shared__ float buf[128];
    __shared__ float weight[MaxParts];
    int r = blockIdx.x, i = threadIdx.x;
    x += r * slots * Stride;
    float m = float(sink[r]);
    for (int j = i; j < slots; j += 128) m = fmaxf(m, x[j * Stride + 128]);
    m = reduce<true>(m);
    float z = 0;
    for (int j = i; j < slots; j += 128) {
        float a = exp2f((x[j * Stride + 128] - m) * LM);
        weight[j] = a;
        z += x[j * Stride + 129] * a;
    }
    z = reduce(z);
    float near = 0, far[1] = {0};
#pragma unroll 8
    for (int j = 0; j < HotParts; j++) near += x[j * Stride + i] * weight[j];
#pragma unroll 8
    for (int j = HotParts; j < slots; j++) far[0] += x[j * Stride + i] * weight[j];
    fwht<1>(far, buf);
    z += exp2f((float(sink[r]) - m) * LM);
    float v = (near + far[0] * far_sign(i) * Root) * sig(float(gate[r * 128 + i]));
    out[r * 128 + i] = B(v / z);
    far_rank(order, slots - HotParts);
}
