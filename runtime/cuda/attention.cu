#include "cache.cuh"
#include <type_traits>

namespace {
constexpr float LM = 1.4426950408889634f;
constexpr int Stride = 132;
constexpr int MaxParts = 1024;

DEV unsigned hp(float a, float b) {
    __half2 p = __floats2half2_rn(a, b);
    return reinterpret_cast<unsigned&>(p);
}

DEV U from8(U x) {
    __half2_raw v = __nv_cvt_fp8x2_to_halfraw2(x, __NV_E4M3);
    return reinterpret_cast<U&>(v);
}

template <bool Wide> DEV uint4 fragment(const void* ptr, int at) {
    if (Wide) return static_cast<const uint4*>(ptr)[at / 8];
    uint2 p = static_cast<const uint2*>(ptr)[at / 8];
    return {from8(p.x), from8(p.x >> 16), from8(p.y), from8(p.y >> 16)};
}

#include "cold.cuh"

template <bool Wide> DEV U pair16(float a, float b) {
    if (Wide) return bpair(a, b);
    return hp(a, b);
}

template <bool Wide> DEV U query(const B* ptr) {
    if (Wide) return *reinterpret_cast<const U*>(ptr);
    return hp(float(ptr[0]), float(ptr[1]));
}

template <bool Wide> DEV void dot(float* acc, uint4 a, U b0, U b1) {
    if (Wide)
        mma16(acc, a.x, a.y, a.z, a.w, b0, b1);
    else
        asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
            "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
            : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3])
            : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b0), "r"(b1));
}

DEV U transpose(U x) {
    U t;
    asm("movmatrix.sync.aligned.m8n8.trans.b16 %0,%1;" : "=r"(t) : "r"(x));
    return t;
}

template <bool Max> DEV float four(float x) {
    x = combine<Max>(x, __shfl_xor_sync(~0u, x, 2));
    return combine<Max>(x, __shfl_xor_sync(~0u, x, 1));
}

DEV int flat(int group, int i) {
    return (i / 3) * 24 + group * 3 + i % 3;
}

#include "fill.cuh"

#include "relative.cuh"

// All lanes in a distant page share the format decision. Test it once,
// outside the sixteen K and V loads, so their memory requests can overlap.
template <int Bits, bool Affine>
DEV void cold_page(const KV& kv, int page, int phase, const uint4 (&qr)[8], float (&m)[2], float (&z)[2],
                   float (&acc)[16][4]) {
    constexpr int Key = Bits < 10 ? Bits : Bits / 10;
    constexpr int Value = Bits % 10;
    float score[8] = {};
#pragma unroll
    for (int i = 0; i < 8; i++) {
        auto k = cold_fragment<Key, Affine>(kv.cold, page, i, phase);
        dot<false>(score, qr[i], k.x, k.z);
        dot<false>(score + 4, qr[i], k.y, k.w);
    }
#pragma unroll
    for (int j = 0; j < 8; j++) score[j] *= 0.08838834764831845f;
    float rescale[2];
#pragma unroll
    for (int y = 0; y < 2; y++) {
        float* u = score + 2 * y;
        float mm = fmaxf(m[y], four<true>(fmaxf(fmaxf(u[0], u[1]), fmaxf(u[4], u[5]))));
        rescale[y] = exp2f((m[y] - mm) * LM);
        m[y] = mm;
        float sum = 0;
#pragma unroll
        for (int j = 0; j < 4; j++) {
            float& t = u[(j / 2) * 4 + (j % 2)];
            t = exp2f((t - mm) * LM);
            sum += t;
        }
        z[y] = z[y] * rescale[y] + sum;
    }
    uint4 prob = {hp(score[0], score[1]), hp(score[2], score[3]), hp(score[4], score[5]),
                  hp(score[6], score[7])};
#pragma unroll
    for (int i = 0; i < 8; i++) {
        auto values = kv.cold + (kv.capacity / 2) * ColdWords<Key>;
        auto v = cold_fragment<Value, Affine>(values, page, i, phase);
#pragma unroll
        for (int j = 0; j < 4; j++) {
            acc[2 * i][j] *= rescale[j / 2];
            acc[2 * i + 1][j] *= rescale[j / 2];
        }
        dot<false>(acc[2 * i], prob, transpose(v.x), transpose(v.y));
        dot<false>(acc[2 * i + 1], prob, transpose(v.z), transpose(v.w));
    }
}

// Keep query rows, running maxima, normalizers and all 128 result columns
// live in registers. Distant tiles have no positional bias or causal mask.
// Hot scans only the first 1,024 positions and the canonical tiles from
// the cold frontier onward, writing `slots` partials per row.
template <bool Wide, bool Global, bool Split, int Cold = 0, bool Tail = false, bool Proposal = false,
          bool Inline = false, bool Affine = false, bool Hot = false>
__global__ void __launch_bounds__(128)
    scan(const B* __restrict__ q, const B* __restrict__ bias, KV kv, Position pos, int n, int parts,
         float* __restrict__ partial, const B* __restrict__ gate, const B* __restrict__ sink,
         B* __restrict__ out, int stripe, bool trim = false, int floor = 0, const B* relative = nullptr,
         int slots = 0) {
    // If the entire history fits in one 16-token tile per part, empty
    // parts contribute exactly zero. Skip them without a new graph key.
    if (Split && trim) parts = min(parts, (pos + n + 15) / 16);
    int h = blockIdx.y;
    int task = blockIdx.x * 4 + warp();
    int block = task / parts, part = task % parts;
    // Working on adjacent query groups from the same CTA lets all of
    // them reuse the current K and V line before it falls out of L1.
    if (Split && stripe) {
        block = task % stripe;
        part = task / stripe;
        if (part >= parts) return;
    }
    int start = block * 16;
    if (start >= 3 * n) return;
    int g = lane() / 4, l = lane() % 4;
    int row0 = start + g;
    int row1 = row0 + 8;
    int r0 = flat(h, row0), r1 = flat(h, row1);
    int first = pos + start / 3;
    int last = pos + min(n - 1, (start + 15) / 3);
    int lo = Global ? 0 : max(0, first - 1023) / 16;
    if (Tail) lo = kv.distant(pos) / 16;
    if (Proposal) {
        lo = floor / 16;
        last = pos + n - 1;
    }
    int hi = last / 16 + 1;
    int head = hi, from = hi;
    if (Hot) {
        head = min(64, hi);
        from = max(64, kv.frontier(pos) / 16);
        hi = head + max(0, hi - from);
    }
    int a = lo + (hi - lo) * part / parts;
    int b = lo + (hi - lo) * (part + 1) / parts;
    uint4 relreg{};
    if constexpr (Inline) relreg = relative_query(relative, row0 < n * 3 ? r0 : 0, row1 < n * 3 ? r1 : 0);
    uint4 qr[8];
#pragma unroll
    for (int i = 0; i < 8; i++) {
        auto u = q + (row0 < n * 3 ? r0 : 0) * 128 + i * 16 + l * 2;
        auto v = q + (row1 < n * 3 ? r1 : 0) * 128 + i * 16 + l * 2;
        qr[i] = {query<Wide>(u), query<Wide>(v), query<Wide>(u + 8), query<Wide>(v + 8)};
    }
    float m[2] = {-1e30f, -1e30f};
    float z[2] = {0, 0};
    float acc[16][4] = {};
    if (Tail) {
#pragma unroll
        for (int y = 0; y < 2; y++) {
            int r = row0 + 8 * y < 3 * n ? (y ? r1 : r0) : 0;
            auto src = partial + r * Stride;
            m[y] = src[128];
            z[y] = .25f * src[129];
#pragma unroll
            for (int i = 0; i < 16; i++) {
                auto v = reinterpret_cast<const float2*>(src)[i * 4 + l];
                acc[i][2 * y] = v.x;
                acc[i][2 * y + 1] = v.y;
            }
        }
    }
    for (int v = a; v < b; v++) {
        int tile = Hot && v >= head ? v - head + from : v;
        int p = tile * 16;
        if constexpr (Cold)
            if (p >= 1024 && p < kv.frontier(pos)) {
                cold_page<Cold, Affine>(kv, h * (kv.capacity / 16) + tile, tile % 4, qr, m, z, acc);
                continue;
            }
        int at = tile_base(h, p, kv.capacity) + lane() * 8;
        float score[8] = {};
#pragma unroll
        for (int i = 0; i < 8; i++) {
            auto k = fragment<Wide>(kv.keys, at + i * 256);
            dot<Wide>(score, qr[i], k.x, k.z);
            dot<Wide>(score + 4, qr[i], k.y, k.w);
        }
#pragma unroll
        for (int j = 0; j < 8; j++) score[j] *= 0.08838834764831845f;
        if (Proposal) {
            if (p < floor || p + 15 > last) {
#pragma unroll
                for (int j = 0; j < 8; j++) {
                    int key = p + 2 * l + (j / 4) * 8 + j % 2;
                    if (key < floor || key > last) score[j] = -1e30f;
                }
            }
        } else if (!Global || first - p < 1040) {
            float reltile[8];
            if constexpr (Inline) relative_scores(reltile, bias, relreg, first - p, start, row0, 3 * n);
#pragma unroll
            for (int j = 0; j < 8; j++) {
                int iy = (j / 2) % 2;
                int key = p + 2 * l + (j / 4) * 8 + j % 2;
                int row = min(3 * n - 1, row0 + iy * 8);
                int dist = pos + row / 3 - key;
                if (unsigned(dist) < 1024)
                    score[j] += Inline ? reltile[j] : float(bias[flat(h, row) * 1024 + dist]);
                else if (!Global || dist < 0)
                    score[j] = -1e30f;
            }
        }
        float rescale[2];
#pragma unroll
        for (int y = 0; y < 2; y++) {
            float* u = score + 2 * y;
            float mm = fmaxf(m[y], four<true>(fmaxf(fmaxf(u[0], u[1]), fmaxf(u[4], u[5]))));
            rescale[y] = exp2f((m[y] - mm) * LM);
            m[y] = mm;
            float sum = 0;
#pragma unroll
            for (int j = 0; j < 4; j++) {
                float& t = u[(j / 2) * 4 + (j % 2)];
                t = (t <= -1e29f) ? 0.f : exp2f((t - mm) * LM);
                sum += t;
            }
            z[y] = z[y] * rescale[y] + sum;
        }
        uint4 prob = {pair16<Wide>(score[0], score[1]), pair16<Wide>(score[2], score[3]),
                      pair16<Wide>(score[4], score[5]), pair16<Wide>(score[6], score[7])};
#pragma unroll
        for (int i = 0; i < 8; i++) {
            auto v = fragment<Wide>(kv.values, at + i * 256);
#pragma unroll
            for (int j = 0; j < 4; j++) {
                acc[2 * i][j] *= rescale[j / 2];
                acc[2 * i + 1][j] *= rescale[j / 2];
            }
            dot<Wide>(acc[2 * i], prob, transpose(v.x), transpose(v.y));
            dot<Wide>(acc[2 * i + 1], prob, transpose(v.z), transpose(v.w));
        }
    }
#pragma unroll
    for (int y = 0; y < 2; y++) {
        int r = y ? r1 : r0;
        float sum = four<false>(z[y]);
        if (row0 + 8 * y >= 3 * n) continue;
        if (Split) {
            float* dst = partial + (r * (slots ? slots : parts) + part) * Stride;
            if (!l) {
                dst[128] = m[y];
                dst[129] = sum;
            }
#pragma unroll
            for (int i = 0; i < 16; i++)
                reinterpret_cast<float2*>(dst)[4 * i + l] = {acc[i][2 * y], acc[i][2 * y + 1]};
        } else {
            float norm = 1.f / (sum + exp2f((float(sink[r]) - m[y]) * LM));
#pragma unroll
            for (int i = 0; i < 16; i++) {
                int f = r * 128 + i * 8 + 2 * l;
                out[f] = B(acc[i][2 * y] * norm * sig(float(gate[f])));
                out[f + 1] = B(acc[i][2 * y + 1] * norm * sig(float(gate[f + 1])));
            }
        }
    }
}

#include "window.cuh"

// Screened distant tiles. A first pass over the sink, the first 1,024
// positions and the recent window gives each row a lower bound on its final
// maximum logit. A distant tile whose packed-key scores stay `margin` nats
// below that bound for all rows of the warp adds its packed-score mass to
// the normalizer only. Every other tile is recomputed from canonical FP8.
constexpr int HotParts = 32;

DEV void load_query(const B* q, int r0, int r1, int l, uint4 (&qr)[8]) {
#pragma unroll
    for (int i = 0; i < 8; i++) {
        auto u = q + r0 * 128 + i * 16 + l * 2;
        auto v = q + r1 * 128 + i * 16 + l * 2;
        qr[i] = {query<false>(u), query<false>(v), query<false>(u + 8), query<false>(v + 8)};
    }
}

template <int Key> DEV void packed_scores(const KV& kv, int page, const uint4 (&qr)[8], float (&score)[8]) {
#pragma unroll
    for (int j = 0; j < 8; j++) score[j] = 0;
#pragma unroll
    for (int i = 0; i < 8; i++) {
        auto k = cold_fragment<Key, false>(kv.cold, page, i, 0);
        dot<false>(score, qr[i], k.x, k.z);
        dot<false>(score + 4, qr[i], k.y, k.w);
    }
#pragma unroll
    for (int j = 0; j < 8; j++) score[j] *= 0.08838834764831845f;
}

// Largest of the sink and the first `count` partial maxima of row r.
DEV float known_max(const float* partial, const B* sink, int r, int slots, int count, int l) {
    float best = float(sink[r]);
    for (int j = l; j < count; j += 4) best = fmaxf(best, partial[(r * slots + j) * Stride + 128]);
    return four<true>(best);
}

// Three tiers per (warp, distant tile), decided from the packed-key scores
// against each row's known maximum `ref`: within `refine` nats of it for
// some row, rescore from canonical FP8 K and V; otherwise within `skip` nats
// for some row, use the packed values as today; otherwise add only the
// packed-score mass to the normalizer. refine = 0 never rescans canonical
// storage, skip = 0 never drops a tile.
// Packed key words of one tile, loaded one iteration ahead of their use.
template <int Bits> struct Raw {
    U w[Bits == 4 ? 8 : 4], lo[Bits == 4 ? 1 : 4], s[4];
};

template <int Bits> DEV Raw<Bits> raw_keys(const U* ptr, int page) {
    auto p = ptr + page * ColdWords<Bits>;
    Raw<Bits> r;
    if constexpr (Bits == 4) {
#pragma unroll
        for (int i = 0; i < 8; i++) r.w[i] = p[i * 32 + lane()];
    } else {
#pragma unroll
        for (int j = 0; j < 4; j++) {
            r.w[j] = p[j * 32 + lane()];
            r.lo[j] = reinterpret_cast<const unsigned short*>(p + 128)[j * 32 + lane()];
        }
    }
#pragma unroll
    for (int j = 0; j < 4; j++) r.s[j] = p[64 * Bits + j * 8 + lane() / 4];
    return r;
}

// Same arithmetic as cold_fragment<Bits, false>.
template <int Bits> DEV uint4 unpack_keys(const Raw<Bits>& r, int i) {
    U w;
    if constexpr (Bits == 4)
        w = r.w[i];
    else {
        w = r.w[i / 2];
        if (i % 2) {
            U lo = r.lo[i / 2];
            w = ((w >> 4) & 0x0f000f00u) | (lo & 0xff) | ((lo << 8) & 0xff0000);
        }
    }
    U a = __byte_perm(r.s[i / 2], 0, 0x1010);
    U b = __byte_perm(r.s[i / 2], 0, 0x3232);
    return {unpack_word<Bits>(w, 0, a), unpack_word<Bits>(w, 1, b), unpack_word<Bits>(w, 2, a),
            unpack_word<Bits>(w, 3, b)};
}

// Three tiers per (warp, distant tile), decided from the packed-key scores
// against each row's known maximum `ref`: within `refine` nats of it for
// some row, rescore from canonical FP8 K and V; otherwise within `skip` nats
// for some row, use the packed values as today; otherwise add only the
// packed-score mass to the normalizer. refine = 0 never rescans canonical
// storage, skip = 0 never drops a tile. The packed keys of the next tile
// are requested before the value loads of the current one.
template <int Bits>
__global__ void __launch_bounds__(128)
    screened(const B* __restrict__ q, KV kv, Position pos, int n, int parts, float* __restrict__ partial,
             const B* __restrict__ sink, int stripe, float refine, float skip) {
    constexpr int Key = Bits < 10 ? Bits : Bits / 10;
    constexpr int Value = Bits % 10;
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
    load_query(q, r0, r1, l, qr);
    float m[2], z[2] = {0, 0}, exact[2], kept[2];
    float acc[16][4] = {};
#pragma unroll
    for (int y = 0; y < 2; y++) {
        m[y] = known_max(partial, sink, y ? r1 : r0, slots, HotParts, l);
        bool valid = row0 + 8 * y < 3 * n;
        exact[y] = valid && refine > 0 ? m[y] - refine : 3e38f;
        kept[y] = !valid ? 3e38f : skip > 0 ? m[y] - skip : -3e38f;
    }
    int base = h * (kv.capacity / 16);
    auto values = kv.cold + (kv.capacity / 2) * ColdWords<Key>;
    Raw<Key> next{};
    if (a < b) next = raw_keys<Key>(kv.cold, base + a);
    for (int tile = a; tile < b; tile++) {
        int page = base + tile;
        Raw<Key> keys = next;
        if (tile + 1 < b) next = raw_keys<Key>(kv.cold, page + 1);
        float score[8] = {};
#pragma unroll
        for (int i = 0; i < 8; i++) {
            auto k = unpack_keys<Key>(keys, i);
            dot<false>(score, qr[i], k.x, k.z);
            dot<false>(score + 4, qr[i], k.y, k.w);
        }
#pragma unroll
        for (int j = 0; j < 8; j++) score[j] *= 0.08838834764831845f;
        bool hit = false, keep = false;
#pragma unroll
        for (int y = 0; y < 2; y++) {
            float* u = score + 2 * y;
            float top = fmaxf(fmaxf(u[0], u[1]), fmaxf(u[4], u[5]));
            hit |= top > exact[y];
            keep |= top > kept[y];
        }
        bool wide = __any_sync(~0u, hit);
        if (!wide && !__any_sync(~0u, keep)) {
            // Every score is below m - skip: m is unchanged.
#pragma unroll
            for (int y = 0; y < 2; y++) {
                float* u = score + 2 * y;
                z[y] += exp2f((u[0] - m[y]) * LM) + exp2f((u[1] - m[y]) * LM) + exp2f((u[4] - m[y]) * LM) +
                        exp2f((u[5] - m[y]) * LM);
            }
            continue;
        }
        int at = tile_base(h, tile * 16, kv.capacity) + lane() * 8;
        uint4 v[8];
        if (wide) {
            uint2 kw[8];
#pragma unroll
            for (int i = 0; i < 8; i++) kw[i] = static_cast<const uint2*>(kv.keys)[(at + i * 256) / 8];
#pragma unroll
            for (int i = 0; i < 8; i++) {
                auto w = static_cast<const uint2*>(kv.values)[(at + i * 256) / 8];
                v[i] = {from8(w.x), from8(w.x >> 16), from8(w.y), from8(w.y >> 16)};
            }
#pragma unroll
            for (int j = 0; j < 8; j++) score[j] = 0;
#pragma unroll
            for (int i = 0; i < 8; i++) {
                uint4 k = {from8(kw[i].x), from8(kw[i].x >> 16), from8(kw[i].y), from8(kw[i].y >> 16)};
                dot<false>(score, qr[i], k.x, k.z);
                dot<false>(score + 4, qr[i], k.y, k.w);
            }
#pragma unroll
            for (int j = 0; j < 8; j++) score[j] *= 0.08838834764831845f;
        } else {
#pragma unroll
            for (int i = 0; i < 8; i++) v[i] = cold_fragment<Value, false>(values, page, i, 0);
        }
        float rescale[2];
#pragma unroll
        for (int y = 0; y < 2; y++) {
            float* u = score + 2 * y;
            float mm = fmaxf(m[y], four<true>(fmaxf(fmaxf(u[0], u[1]), fmaxf(u[4], u[5]))));
            rescale[y] = exp2f((m[y] - mm) * LM);
            m[y] = mm;
            float sum = 0;
#pragma unroll
            for (int j = 0; j < 4; j++) {
                float& t = u[(j / 2) * 4 + (j % 2)];
                t = exp2f((t - mm) * LM);
                sum += t;
            }
            z[y] = z[y] * rescale[y] + sum;
        }
        uint4 prob = {hp(score[0], score[1]), hp(score[2], score[3]), hp(score[4], score[5]),
                      hp(score[6], score[7])};
#pragma unroll
        for (int i = 0; i < 8; i++) {
#pragma unroll
            for (int j = 0; j < 4; j++) {
                acc[2 * i][j] *= rescale[j / 2];
                acc[2 * i + 1][j] *= rescale[j / 2];
            }
            dot<false>(acc[2 * i], prob, transpose(v[i].x), transpose(v[i].y));
            dot<false>(acc[2 * i + 1], prob, transpose(v[i].z), transpose(v[i].w));
        }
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

// Diagnostic only (GB10_SCREEN_CENSUS). After the merge, count the (warp,
// distant tile) pairs whose packed-key scores come within T = 4, 6, 8,
// 10 and 12 nats of (a) the sink and hot maxima and (b) the maximum over
// every partial of the row. Also per row: the same count for single rows,
// the share of the normalizer in distant tiles, and the share that a skip
// at each T with reference (a) would leave to packed scores.
// Counters per global visit and KV head: warp pairs, 5 + 5 selections, row
// pairs, 5 row selections. Per visit (double): rows, distant share, 5 skipped.
constexpr int Tallies = 17;

DEV float row_mass(const float* partial, int r, int slots, int from, int to, float top, int l) {
    float sum = 0;
    for (int j = from + l; j < to; j += 4) {
        const float* p = partial + (r * slots + j) * Stride;
        sum += p[129] * exp2f((p[128] - top) * LM);
    }
    return four<false>(sum);
}

template <int Key>
__global__ void __launch_bounds__(128)
    tally(const B* __restrict__ q, KV kv, Position pos, int n, int parts, const float* __restrict__ partial,
          const B* __restrict__ sink, int stripe, unsigned long long* counts, double* mass) {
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
    load_query(q, r0, r1, l, qr);
    float known[2], final[2], total[2], distant[2];
    bool valid[2];
#pragma unroll
    for (int y = 0; y < 2; y++) {
        int r = y ? r1 : r0;
        valid[y] = row0 + 8 * y < 3 * n;
        float hot = known_max(partial, sink, r, slots, HotParts, l);
        float all = known_max(partial, sink, r, slots, slots, l);
        known[y] = valid[y] ? hot : 3e38f;
        final[y] = valid[y] ? all : 3e38f;
        distant[y] = row_mass(partial, r, slots, HotParts, slots, all, l);
        total[y] = row_mass(partial, r, slots, 0, slots, all, l) + exp2f((float(sink[r]) - all) * LM);
    }
    unsigned count[10] = {}, single[5] = {};
    float skipped[2][5] = {};
    for (int tile = a; tile < b; tile++) {
        float score[8];
        packed_scores<Key>(kv, h * (kv.capacity / 16) + tile, qr, score);
        float top[2];
#pragma unroll
        for (int y = 0; y < 2; y++) {
            float* u = score + 2 * y;
            top[y] = fmaxf(fmaxf(u[0], u[1]), fmaxf(u[4], u[5]));
        }
#pragma unroll
        for (int t = 0; t < 5; t++) {
            float margin = 4 + 2 * t;
            count[t] += __any_sync(~0u, top[0] > known[0] - margin || top[1] > known[1] - margin);
            count[5 + t] += __any_sync(~0u, top[0] > final[0] - margin || top[1] > final[1] - margin);
        }
        float row[2] = {four<true>(top[0]), four<true>(top[1])};
#pragma unroll
        for (int t = 0; t < 5; t++) {
            float margin = 4 + 2 * t;
            bool keep = __any_sync(~0u, top[0] > known[0] - margin || top[1] > known[1] - margin);
#pragma unroll
            for (int y = 0; y < 2; y++) {
                single[t] += !l && valid[y] && row[y] > known[y] - margin;
                if (!keep) {
                    float* u = score + 2 * y;
                    skipped[y][t] += exp2f((u[0] - final[y]) * LM) + exp2f((u[1] - final[y]) * LM) +
                                     exp2f((u[4] - final[y]) * LM) + exp2f((u[5] - final[y]) * LM);
                }
            }
        }
    }
    // Shares per valid row, summed over the rows of the warp.
    float rows = 0, share = 0, lost[5] = {};
#pragma unroll
    for (int y = 0; y < 2; y++) {
        bool mine = !l && valid[y];
        rows += mine && part == 0;
        share += mine && part == 0 ? distant[y] / total[y] : 0.f;
#pragma unroll
        for (int t = 0; t < 5; t++) {
            float x = four<false>(skipped[y][t]);
            lost[t] += mine ? x / total[y] : 0.f;
        }
    }
    unsigned pairs = 0;
#pragma unroll
    for (int y = 0; y < 2; y++) pairs += !l && valid[y] ? max(0, b - a) : 0;
    pairs = __reduce_add_sync(~0u, pairs);
#pragma unroll
    for (int t = 0; t < 5; t++) {
        single[t] = __reduce_add_sync(~0u, single[t]);
        lost[t] = warp_reduce(lost[t]);
    }
    rows = warp_reduce(rows);
    share = warp_reduce(share);
    if (lane()) return;
    auto out = counts + h * Tallies;
    atomicAdd(out, (unsigned long long)max(0, b - a));
#pragma unroll
    for (int t = 0; t < 10; t++) atomicAdd(out + 1 + t, (unsigned long long)count[t]);
    atomicAdd(out + 11, (unsigned long long)pairs);
#pragma unroll
    for (int t = 0; t < 5; t++) atomicAdd(out + 12 + t, (unsigned long long)single[t]);
    atomicAdd(mass, double(rows));
    atomicAdd(mass + 1, double(share));
#pragma unroll
    for (int t = 0; t < 5; t++) atomicAdd(mass + 2 + t, double(lost[t]));
}

// Diagnostic: squared error of each trial output against trial 0, and the
// squared norm of trial 0, summed over all rows of one call.
__global__ void deviation(const B* __restrict__ trial, int trials, int n, double* sums) {
    int r = blockIdx.x, i = threadIdx.x;
    float ref = float(trial[r * 128 + i]);
    float norm = reduce(ref * ref);
    if (!i) atomicAdd(sums, double(norm));
    for (int a = 1; a < trials; a++) {
        float x = float(trial[size_t(a) * MaxCheck * Q + r * 128 + i]) - ref;
        float e = reduce(x * x);
        if (!i) atomicAdd(sums + a, double(e));
    }
}

template <bool Proposal = false>
__global__ void merge(const float* __restrict__ x, int parts, Position pos, int n,
                      const B* __restrict__ gate, const B* __restrict__ sink, B* __restrict__ out) {
    if (n) parts = min(parts, (pos + n + 15) / 16);
    int r = blockIdx.x, i = threadIdx.x;
    x += r * parts * Stride;
    float m = Proposal ? -1e30f : float(sink[r]);
    for (int j = i; j < parts; j += 128) m = fmaxf(m, x[j * Stride + 128]);
    m = reduce<true>(m);
    float z = 0, v = 0;
    for (int j = 0; j < parts; j++) {
        const float* p = x + j * Stride;
        float a = exp2f((p[128] - m) * LM);
        v += p[i] * a;
        z += p[129] * a;
    }
    if (!Proposal) {
        z += exp2f((float(sink[r]) - m) * LM);
        v *= sig(float(gate[r * 128 + i]));
    }
    out[r * 128 + i] = B(v / z);
}

#include "far.cuh"

// Diagnostic: extents of the keys of each 1,024-position block around their
// mean. 128 per channel, 8 for groups of 16 channels, 1 for the whole key.
constexpr int Extents = 128 + 8 + 1;

__global__ void far_extents(const Byte* __restrict__ keys, int capacity, float* out) {
    __shared__ float square[8][1024];
    int blk = blockIdx.x + 1, h = blockIdx.y, t = threadIdx.x;
    float mean = 0, wide = 0, group = 0, whole = 0;
    for (int p = 0; p < 1024; p++) mean += canonical(keys, h, blk * 1024 + p, t, capacity) * (1.f / 1024);
    for (int p = 0; p < 1024; p++) {
        float d = canonical(keys, h, blk * 1024 + p, t, capacity) - mean;
        wide = fmaxf(wide, fabsf(d));
        float s = d * d;
#pragma unroll
        for (int len = 1; len < 16; len <<= 1) s += __shfl_xor_sync(~0u, s, len);
        if (t % 16 == 0) square[t / 16][p] = s;
        group = fmaxf(group, s);
    }
    __syncthreads();
    for (int p = t; p < 1024; p += 128) {
        float s = 0;
#pragma unroll
        for (int i = 0; i < 8; i++) s += square[i][p];
        whole = fmaxf(whole, s);
    }
    whole = reduce<true>(whole);
    float* dst = out + (size_t(h) * (capacity / 1024) + blk) * Extents;
    dst[t] = wide;
    if (t % 16 == 0) dst[128 + t / 16] = sqrtf(group);
    if (!t) dst[136] = sqrtf(whole);
}

// Diagnostic: how often no tile of a whole block reaches tier 1, i.e. how many
// screens an exact block test would save, and how often a bound on the block's
// scores proves it: q * mean + |q| * radius, and the smallest of that, the same
// over eight groups of channels and over single channels. One warp per stripe
// and block scores the 2-bit keys as the far kernels do, after their hot pass.
__global__ void __launch_bounds__(128)
    far_blocks(const B* __restrict__ q, const __half* __restrict__ qf, KV kv, Position pos, int n,
               int slots, const float* __restrict__ partial, const B* __restrict__ sink, int stripe,
               float t1, const float* __restrict__ extents, unsigned long long* counts) {
    int h = blockIdx.y, task = blockIdx.x * 4 + warp();
    int start = task % stripe * 16, block = task / stripe;
    if (block < 1 || block >= kv.frontier(pos) / 1024 || start >= 3 * n) return;
    int g = lane() / 4, l = lane() % 4;
    int row0 = start + g, row1 = row0 + 8;
    int r0 = row0 < 3 * n ? flat(h, row0) : 0, r1 = row1 < 3 * n ? flat(h, row1) : 0;
    uint4 qr[8];
#pragma unroll
    for (int i = 0; i < 8; i++) {
        auto u = reinterpret_cast<const U*>(qf + r0 * 128 + i * 16 + l * 2);
        auto v = reinterpret_cast<const U*>(qf + r1 * 128 + i * 16 + l * 2);
        qr[i] = {u[0], v[0], u[4], v[4]};
    }
    size_t at = size_t(h) * (kv.capacity / 1024) + block;
    float near[2], c[4] = {};
    const __half* km = kv.far_kmean + at * 128 + 2 * l;
#pragma unroll
    for (int i = 0; i < 8; i++)
        dot<false>(c, qr[i], *reinterpret_cast<const U*>(km + 16 * i),
                   *reinterpret_cast<const U*>(km + 16 * i + 8));
    float kb[2] = {c[0], c[2]};
    const float* size = extents + at * Extents;
    // Largest excess over a row's tier-1 threshold: by the radius bound, by the
    // best bound, and by the block's own scores.
    float radius = -3e38f, bound = -3e38f, top = -3e38f;
#pragma unroll
    for (int y = 0; y < 2; y++) {
        float m = known_max(partial, sink, y ? r1 : r0, slots, HotParts, l);
        near[y] = row0 + 8 * y < 3 * n ? m - t1 : 3e38f;
        float whole = 0, grouped = 0, single = 0;
        for (int i = 0; i < 8; i++) {
            float a = 0, b = 0;
#pragma unroll
            for (int j = 0; j < 4; j++) {
                int k = i * 16 + 4 * l + j;
                float v = float(q[(y ? r1 : r0) * 128 + k]);
                a += v * v;
                b += fabsf(v) * size[k];
            }
            a = four<false>(a);
            whole += a;
            grouped += sqrtf(a) * size[128 + i];
            single += four<false>(b);
        }
        whole = sqrtf(whole) * size[136];
        radius = fmaxf(radius, kb[y] + Root * whole - near[y]);
        bound = fmaxf(bound, kb[y] + Root * fminf(whole, fminf(grouped, single)) - near[y]);
    }
    radius = warp_reduce<true>(radius);
    bound = warp_reduce<true>(bound);
    int hits = 0;
    for (int tile = block * 64; tile < block * 64 + 64; tile++) {
        auto f = far_head<2>(kv, size_t(h) * (kv.capacity / 16) + tile);
        float raw[8] = {}, s[8];
#pragma unroll
        for (int i = 0; i < 8; i++) {
            U k[4];
#pragma unroll
            for (int r = 0; r < 4; r++) k[r] = far_decode<2>(f.k, nullptr, nullptr, nullptr, i, r);
            dot<false>(raw, qr[i], k[0], k[1]);
            dot<false>(raw + 4, qr[i], k[2], k[3]);
        }
        far_scores(raw, f, kb, s);
        bool hit = false;
#pragma unroll
        for (int y = 0; y < 2; y++) {
            float best = fmaxf(fmaxf(s[2 * y], s[2 * y + 1]), fmaxf(s[2 * y + 4], s[2 * y + 5]));
            hit |= best > near[y];
            top = fmaxf(top, best - near[y]);
        }
        hits += __any_sync(~0u, hit);
    }
    top = warp_reduce<true>(top);
    if (lane()) return;
    atomicAdd(counts, 1ull);
    if (!hits) atomicAdd(counts + 1, 1ull);
    atomicAdd(counts + 2, (unsigned long long)hits);
    if (radius <= 0) atomicAdd(counts + 3, 1ull);
    if (bound <= 0) atomicAdd(counts + 4, 1ull);
    auto sums = reinterpret_cast<double*>(counts + 5);
    atomicAdd(sums, double(top));
    atomicAdd(sums + 1, double(bound));
    atomicAdd(sums + 2, double(radius));
}
} // namespace

void KV::reserve(Pool& pool) {
    if (!global) return;
    if (flag("GB10_FAST_FILL")) {
        if (wide) throw std::runtime_error("FP8 fill needs FP8 KV");
        fill_from = setting("GB10_FILL_FROM", 8192);
        if (fill_from < 1024 || fill_from > Context) throw std::runtime_error("invalid fill threshold");
        if (capacity > fill_from) fill = pool.get<uint4>(size_t(capacity / 32) * 16 * 256);
    }
    if (!flag("GB10_KV4")) return;
    if (wide) throw std::runtime_error("KV4 needs canonical FP8 KV");
    hot = setting("GB10_HOT", 16384);
    if (hot < 1024 || hot > Context) throw std::runtime_error("invalid GB10_HOT");
    columns = flag("GB10_COLUMNS");
    cold_bits = setting("GB10_COLD_BITS", 4);
    if (cold_bits != 4 && cold_bits != 3 && cold_bits != 43 && cold_bits != 34)
        throw std::runtime_error("expected 3, 4, 43 or 34 for the distant K and V codes");
    if (capacity > hot + 1024) {
        int key = cold_bits < 10 ? cold_bits : cold_bits / 10;
        int value = cold_bits % 10;
        // With GB10_FAR verification rounds read the far view and longer
        // inputs the canonical rows (GB10_BRIDGE < 2), so the packed view
        // is reserved only for the census, which compares both.
        bool far_view = flag("GB10_FAR");
        if (!far_view || flag("GB10_SCREEN_CENSUS") || bridge() >= 2)
            cold = pool.get<U>(size_t(capacity / 2) * (64 * (key + value) + 64));
        if (far_view) {
            size_t tiles = size_t(capacity / 16) * 8, blocks = size_t(capacity / 1024) * 8;
            far0 = pool.get<U>(tiles * Far0);
            far1 = pool.get<U>(tiles * Far1);
            far2 = pool.get<U>(tiles * Far2);
            far_kmean = pool.get<__half>(blocks * 128);
            far_vmean = pool.get<float>(blocks * 128);
        }
    }
}

void KV::stage(Device& d, int begin, int end) const {
    if (begin >= end) return;
    stage_pages<<<dim3((end - begin) / 32, 8), 256, 0, d.s>>>(*this, begin / 32);
}

void KV::compact(Device& d, int begin, int end) const {
    begin = std::max(begin, 1024);
    if (begin >= end) return;
    if (far0) {
        if ((begin | end) & 1023) throw std::runtime_error("unaligned far segment");
        far_encode<<<dim3((end - begin) / 1024, 8), 128, 0, d.s>>>(static_cast<const Byte*>(keys),
                                                                    static_cast<const Byte*>(values), capacity,
                                                                    begin / 1024, far0, far1, far2, far_kmean,
                                                                    far_vmean);
        // The packed view exists beside it only for the census (reserve).
        if (!cold) return;
    }
    auto encode = [&](const void* input, U* dst, int bits, int heads) {
        dim3 grid((end - begin) / 16, heads);
        auto src = static_cast<const Byte*>(input);
        if (columns) {
            if ((begin | end) & 63) throw std::runtime_error("unaligned cold segment");
            grid.x /= 4;
            if (bits == 4)
                encode_columns<4><<<grid, 128, 0, d.s>>>(src, dst, begin / 16, capacity / 16);
            else
                encode_columns<3><<<grid, 128, 0, d.s>>>(src, dst, begin / 16, capacity / 16);
        } else if (bits == 4)
            encode_cold<4><<<grid, 128, 0, d.s>>>(src, dst, begin / 16, capacity / 16);
        else
            encode_cold<3><<<grid, 128, 0, d.s>>>(src, dst, begin / 16, capacity / 16);
    };
    // Equal widths let us encode the two adjacent arrays together.
    if (cold_bits < 10) return encode(keys, cold, cold_bits, 16);
    encode(keys, cold, cold_bits / 10, 8);
    int words = cold_bits / 10 == 4 ? ColdWords<4> : ColdWords<3>;
    encode(values, cold + (capacity / 2) * words, cold_bits % 10, 8);
}

namespace {
float nats(const char* name) {
    const char* p = std::getenv(name);
    float x = p ? std::stof(p) : 0.f;
    if (!(x >= 0)) throw std::runtime_error(std::string(name) + " must be a margin in nats or 0");
    return x;
}

// Diagnostic arms after canonical FP8 and today's packed path: (refine, skip).
constexpr float Arms[][2] = {{0, 12}, {0, 10}, {4, 12}, {6, 12}, {6, 10}, {8, 12}, {8, 0}, {10, 0}};
constexpr int Trials = 2 + sizeof(Arms) / sizeof(Arms[0]);
// GB10_FAR arms after those: t1, t2, flags, screen bits (far.cuh) and the hot
// window, 0 for the cache's own. GB10_CENSUS_ARMS="t1,t2,flags,bits,hot;..."
// replaces the list. A window below GB10_HOT has no distant view to read.
struct FarArm {
    float t1, t2;
    int flags, bits, hot;
};

const std::vector<FarArm>& far_arms() {
    static const std::vector<FarArm> arms = [] {
        std::vector<FarArm> list = {{9, 5, 1, 2, 0},   {9.5, 5, 1, 2, 0}, {9.5, 5, 3, 2, 0},
                                    {9.5, 5, 2, 2, 0}, {10, 5, 3, 2, 0},  {10, 5, 2, 2, 0},
                                    {9, 5, 3, 2, 0},   {10, 6, 2, 2, 0}};
        if (const char* p = std::getenv("GB10_CENSUS_ARMS")) {
            list.clear();
            for (int used; *p; p += used + (p[used] == ';')) {
                FarArm a;
                if (sscanf(p, "%f,%f,%d,%d,%d%n", &a.t1, &a.t2, &a.flags, &a.bits, &a.hot, &used) != 5 ||
                    (p[used] && p[used] != ';') || (a.bits != 2 && a.bits != 3))
                    throw std::runtime_error("invalid GB10_CENSUS_ARMS");
                list.push_back(a);
            }
        }
        return list;
    }();
    return arms;
}

int all_trials() {
    return Trials + int(far_arms().size());
}

// Tallies, shares, errors, tiers per far arm, then blocks per visit.
int diagnostics() {
    return 8 * 8 * Tallies + 8 * 7 + 8 * all_trials() + 8 * int(far_arms().size()) * 3 + 8 * 8;
}
} // namespace

AttnScratch::AttnScratch(Pool& pool) {
    refine = nats("GB10_SCREEN_REFINE");
    skip = nats("GB10_SCREEN_SKIP");
    far = flag("GB10_FAR");
    if (far) {
        if (std::getenv("GB10_FAR_T1")) far_t1 = nats("GB10_FAR_T1");
        if (std::getenv("GB10_FAR_T2")) far_t2 = nats("GB10_FAR_T2");
        far_k1 = setting("GB10_FAR_K1", 1) | (setting("GB10_FAR_VBITS", 2) == 2 ? 2 : 0);
        far_screen = setting("GB10_FAR_SCREEN", 2);
        if (far_screen != 2 && far_screen != 3) throw std::runtime_error("GB10_FAR_SCREEN must be 2 or 3");
        far_ahead = setting("GB10_FAR_PIPE", 1);
        far_once = setting("GB10_FAR_SHARE", 0);
        qf = pool.get<__half>(MaxCheck * Q);
        if (setting("GB10_FAR_ORDER", 0)) {
            order = pool.get<FarOrder>(8 * 2);
            GPU(cudaMemset(order, 0, 8 * 2 * sizeof(FarOrder)));
        }
    }
    if ((refine || skip) && flag("GB10_SCREEN_CENSUS")) {
        census = pool.get<unsigned long long>(diagnostics());
        GPU(cudaMemset(census, 0, diagnostics() * sizeof(unsigned long long)));
        trial = pool.get<B>(all_trials() * MaxCheck * Q);
        if (far) extents = pool.get<float>(size_t(Context / 1024) * 8 * 8 * Extents);
    }
    q = pool.get<B>(MaxRows * Q);
    r = pool.get<B>(MaxRows * 384);
    gate = pool.get<B>(MaxRows * Q);
    sink = pool.get<B>(MaxRows * 24);
    bias = pool.get<B>(MaxRows * 24 * 1024);
    attended = pool.get<B>(MaxRows * Q);
    part = pool.get<float>(MaxCheck * 24 * MaxParts * Stride);
}

// The MTP block sees its entire eight-row suffix, including future masks.
// A loaded session can supply a later lower bound than a fresh prefill.
void AttnScratch::proposal(Device& d, KV kv, int first, int pos, const B* x, B* output) {
    int parts = std::min(split_count(true, pos - first + 8, 8), (pos + 7) / 16 + 1 - first / 16);
    Position at{pos, nullptr};
    dim3 grid(div_up(2 * parts, 4), 8);
    scan<false, true, true, false, false, true><<<grid, 128, 0, d.s>>>(
        x, nullptr, kv, at, 8, parts, part, nullptr, nullptr, nullptr, 2, false, first);
    merge<true><<<8 * 24, 128, 0, d.s>>>(part, parts, at, 0, nullptr, nullptr, output);
}

// The exact hot pass of the screened route, then the distant tiles through
// far.cuh and a merge that rotates the distant numerator back.
void AttnScratch::far_run(Device& d, KV kv, Position pos, int n, int parts, int tiles, float t1, float t2,
                          int k1, int screen, B* out, unsigned long long* tally) {
    // 16-row stripes, or with GB10_FAR_ROWS=1 one warp per KV head and part
    // for up to 24 rows (slower on identical rows: 6 to 15% per call).
    // GB10_FAR_PIPE 0 never pipelines, 1 pipelines one stripe or up to 16
    // rows (it lost with more), 2 always.
    static const int rows = setting("GB10_FAR_ROWS", 0);
    const int pipe = far_ahead;
    // GB10_FAR_SHARE: 1 copies the tiles of two or three stripes once to
    // shared memory (far_share, bitwise equal to far_scan), 2 also those of
    // one stripe (bitwise equal to far_pipe), 0 neither. 3 is 2 with less
    // shared memory per block, so that more blocks fit on an SM.
    const int share = far_once;
    // Only the kernels that read a part once per block note its cost.
    FarOrder* sorted = nullptr;
    auto hot = [&](int p) {
        scan<false, true, true, 0, false, false, false, false, true><<<dim3(div_up(tiles * HotParts, 4), 8), 128, 0,
                                                                         d.s>>>(
            q, bias, kv, pos, n, HotParts, part, gate, sink, out, tiles, false, 0, nullptr, HotParts + p);
    };
    auto far = [&](bool by_rows, int mode, int p, unsigned long long* count, int tiles) {
        if (by_rows) {
            int groups = div_up(3 * n, 24), nt = div_up(std::min(3 * n, 24), 8);
            bool piped = mode == 2 || (mode == 1 && nt <= 2);
            using Kernel = void (*)(const __half*, KV, Position, int, int, float*, const B*, int, float, float, int,
                                    unsigned long long*);
            static const Kernel table[2][2][3] = {
                {{far_rows<2, 1, false>, far_rows<2, 2, false>, far_rows<2, 3, false>},
                 {far_rows<2, 1, true>, far_rows<2, 2, true>, far_rows<2, 3, true>}},
                {{far_rows<3, 1, false>, far_rows<3, 2, false>, far_rows<3, 3, false>},
                 {far_rows<3, 1, true>, far_rows<3, 2, true>, far_rows<3, 3, true>}}};
            table[screen == 3][piped][nt - 1]<<<dim3(div_up(groups * p, 4), 8), 128, 0, d.s>>>(
                qf, kv, pos, n, p, part, sink, groups, t1, t2, k1, count);
        } else if (mode == 3) {
            auto kernel = tiles == 1   ? far_share<1, true, 2, 2>
                          : tiles == 2 ? far_share<2, false, 2, 4>
                                       : far_share<3, false, 2, 4>;
            kernel<<<dim3(p, 8), 32 * tiles, 0, d.s>>>(qf, kv, pos, n, p, part, sink, tiles, t1, t2, k1,
                                                       count, sorted);
        } else if (mode == 4 && tiles > 1) {
            auto kernel = tiles == 2 ? far_share<2, false, 2, 4, true> : far_share<3, false, 2, 4, true>;
            kernel<<<dim3(p, 8), 32 * tiles, 0, d.s>>>(qf, kv, pos, n, p, part, sink, tiles, t1, t2, k1,
                                                       count, sorted);
        } else if (mode == 4) {
            far_solo<2, 2>
                <<<dim3(p, 8), 32, 0, d.s>>>(qf, kv, pos, n, p, part, sink, 1, t1, t2, k1, count, sorted);
        } else {
            bool piped = mode == 2 || (mode == 1 && tiles == 1);
            auto kernel =
                piped ? (screen == 2 ? far_pipe<2> : far_pipe<3>) : (screen == 2 ? far_scan<2> : far_scan<3>);
            kernel<<<dim3(div_up(tiles * p, 4), 8), 128, 0, d.s>>>(qf, kv, pos, n, p, part, sink, tiles, t1, t2, k1,
                                                                   count);
        }
    };
    far_query<<<n * 24, 128, 0, d.s>>>(q, qf);
    // Diagnostic (GB10_FAR_BENCH=1 with GB10_GRAPH=0): time the distant
    // kernel and merge of several variants on the same rows with events,
    // then run the configured path.
    static const bool bench = flag("GB10_FAR_BENCH");
    cudaStreamCaptureStatus status;
    GPU(cudaStreamIsCapturing(d.s, &status));
    if (bench && status == cudaStreamCaptureStatusNone) {
        // Mode 3 is far_share whatever GB10_FAR_SHARE says, 4 the smaller
        // blocks of its value 3. `sorted` starts the parts in
        // the order of GB10_FAR_ORDER, `oracle` by the costs of these very
        // rows. The byte floor is that of the mean stripe: a block reads
        // the union of what its stripes need.
        struct Variant {
            bool rows;
            int pipe, parts;
            bool sorted;
            const char* name;
        };
        static const int wide = setting("GB10_FAR_PARTS2", 192);
        static const Variant variants[] = {
            {false, 1, wide, false, "stripes"}, {false, 3, wide, false, "share"},
            {false, 4, wide, false, "solo"},    {false, 4, wide, true, "sorted"},
            {false, 4, wide, true, "oracle"},   {false, 4, wide, false, "solo2"},
            {false, 3, wide, false, "share2"},  {false, 1, wide, false, "stripes2"}};
        constexpr int V = sizeof(variants) / sizeof(variants[0]);
        static double total[V][MaxCheck + 1] = {}, calls[MaxCheck + 1] = {};
        static double merges[MaxCheck + 1] = {};
        static unsigned long long* tiers = nullptr;
        static cudaEvent_t e0 = nullptr, e1 = nullptr, e2 = nullptr;
        static int counter = 0;
        if (!e0) {
            GPU(cudaEventCreate(&e0));
            GPU(cudaEventCreate(&e1));
            GPU(cudaEventCreate(&e2));
            GPU(cudaMalloc(&tiers, (MaxCheck + 1) * 24));
            GPU(cudaMemset(tiers, 0, (MaxCheck + 1) * 24));
        }
        for (int v = 0; v < V; v++) {
            int p = tiles > 1 ? variants[v].parts : parts;
            sorted = variants[v].sorted && order ? order + d.visit / 6 % 8 * 2 + (tiles > 1) : nullptr;
            hot(p);
            GPU(cudaEventRecord(e0, d.s));
            far(variants[v].rows, variants[v].pipe, p, nullptr, tiles);
            GPU(cudaEventRecord(e2, d.s));
            far_merge<<<n * 24, 128, 0, d.s>>>(part, HotParts + p, gate, sink, out, sorted);
            GPU(cudaEventRecord(e1, d.s));
            GPU(cudaEventSynchronize(e1));
            float ms;
            GPU(cudaEventElapsedTime(&ms, e0, e1));
            total[v][n] += ms;
            GPU(cudaEventElapsedTime(&ms, e2, e1));
            merges[n] += ms / V;
        }
        sorted = nullptr;
        hot(tiles > 1 ? wide : parts);
        far(false, 3, tiles > 1 ? wide : parts, tiers + 3 * n, tiles);
        calls[n]++;
        if (++counter % 64 == 0) {
            unsigned long long seen[3 * (MaxCheck + 1)];
            GPU(cudaMemcpyAsync(seen, tiers, sizeof(seen), cudaMemcpyDeviceToHost, d.s));
            d.sync();
            for (int r = 1; r <= MaxCheck; r++) {
                if (!calls[r]) continue;
                fprintf(stderr, "farbench n=%d calls=%.0f", r, calls[r]);
                for (int v = 0; v < V; v++) fprintf(stderr, " %s=%.1f", variants[v].name, 1e3 * total[v][r] / calls[r]);
                double visits = std::max(1ull, seen[3 * r]) / calls[r],
                       t1 = seen[3 * r + 1] / calls[r] / visits;
                double t2 = seen[3 * r + 2] / calls[r] / visits;
                double bytes = visits / div_up(3 * r, 16) * (4 * (Far0 + t1 * Far1 + t2 * Far2) + 12);
                fprintf(stderr, " merge=%.1f us tier1=%.4f tier2=%.4f floor=%.1f us\n",
                        1e3 * merges[r] / calls[r], t1, t2, bytes / 231e3);
            }
        }
    }
    // Two stripes ran 2 to 3% faster per call with 192 parts than with 128.
    static const int wide = setting("GB10_FAR_PARTS2", 192);
    if (tiles > 1 && !rows) parts = wide;
    if (HotParts + parts > MaxParts) throw std::runtime_error("GB10_FAR_PARTS2 too large");
    hot(parts);
    bool shared = screen == 2 && tiles <= 3 && (tiles > 1 ? share > 0 : share > 1);
    int mode = shared && !rows ? share > 2 ? 4 : 3 : pipe;
    if (order && mode >= 3 && shared && parts <= FarOrder::Parts && parts <= 24 * n * 16)
        sorted = order + d.visit / 6 % 8 * 2 + (tiles > 1);
    far(rows, mode, parts, tally, tiles);
    far_merge<<<n * 24, 128, 0, d.s>>>(part, HotParts + parts, gate, sink, out, sorted);
}

// Hot partials occupy the first HotParts slots of each row, distant ones
// the next `parts`. Both grids are independent of the device position.
void AttnScratch::screened_run(Device& d, KV kv, Position pos, int n, int parts, int tiles) {
    if (far && kv.far0 && !census)
        return far_run(d, kv, pos, n, parts, tiles, far_t1, far_t2, far_k1, far_screen, attended, nullptr);
    int slots = HotParts + parts;
    dim3 hot(div_up(tiles * HotParts, 4), 8), cold(div_up(tiles * parts, 4), 8);
    int key = kv.cold_bits < 10 ? kv.cold_bits : kv.cold_bits / 10;
    auto screened_pass = [&](float refine, float skip, B* out) {
        scan<false, true, true, 0, false, false, false, false, true><<<hot, 128, 0, d.s>>>(
            q, bias, kv, pos, n, HotParts, part, gate, sink, out, tiles, false, 0, nullptr, slots);
        auto go = [&](auto bits) {
            screened<decltype(bits)::value>
                <<<cold, 128, 0, d.s>>>(q, kv, pos, n, parts, part, sink, tiles, refine, skip);
        };
        switch (kv.cold_bits) {
            case 4:
                go(std::integral_constant<int, 4>{});
                break;
            case 3:
                go(std::integral_constant<int, 3>{});
                break;
            case 43:
                go(std::integral_constant<int, 43>{});
                break;
            case 34:
                go(std::integral_constant<int, 34>{});
                break;
            default:
                throw std::runtime_error("invalid cache format");
        }
        merge<false><<<n * 24, 128, 0, d.s>>>(part, slots, pos, 0, gate, sink, out);
    };
    int visit = d.visit / 6 % 8;
    if (census) {
        // Diagnostic trials on the same query rows: canonical FP8 everywhere,
        // the packed distant path of this format, then each (refine, skip) arm.
        scan<false, true, true><<<cold, 128, 0, d.s>>>(q, bias, kv, pos, n, parts, part, gate, sink, trial,
                                                       tiles, false);
        merge<false><<<n * 24, 128, 0, d.s>>>(part, parts, pos, 0, gate, sink, trial);
        B* packed = trial + MaxCheck * Q;
        auto old = [&](auto bits) {
            scan<false, true, true, decltype(bits)::value>
                <<<cold, 128, 0, d.s>>>(q, bias, kv, pos, n, parts, part, gate, sink, packed, tiles, false);
        };
        if (kv.cold_bits == 43)
            old(std::integral_constant<int, 43>{});
        else if (kv.cold_bits == 34)
            old(std::integral_constant<int, 34>{});
        else if (kv.cold_bits == 4)
            old(std::integral_constant<int, 4>{});
        else
            old(std::integral_constant<int, 3>{});
        merge<false><<<n * 24, 128, 0, d.s>>>(part, parts, pos, 0, gate, sink, packed);
        for (int t = 2; t < Trials; t++)
            screened_pass(Arms[t - 2][0], Arms[t - 2][1], trial + t * MaxCheck * Q);
        int trials = Trials;
        if (far && kv.far0) {
            auto& arms = far_arms();
            int count = int(arms.size());
            auto counts = census + 8 * 8 * Tallies + 8 * 7 + 8 * all_trials() + visit * count * 3;
            for (int t = 0; t < count; t++) {
                KV view = kv;
                if (arms[t].hot) view.hot = std::max(kv.hot, arms[t].hot);
                far_run(d, view, pos, n, parts, tiles, arms[t].t1, arms[t].t2, arms[t].flags, arms[t].bits,
                        trial + (Trials + t) * MaxCheck * Q, counts + 3 * t);
            }
            // The last arm left its rotated queries and hot maxima. Refill
            // the latter for this cache's window before counting blocks.
            far_run(d, kv, pos, n, parts, tiles, far_t1, far_t2, far_k1, far_screen, attended, nullptr);
            int width = HotParts + (tiles > 1 ? setting("GB10_FAR_PARTS2", 192) : parts);
            // Extents change only when the frontier moves. The host position
            // is current here: the census runs eagerly.
            static int seen[8] = {};
            int limit = kv.frontier(pos.host);
            size_t blocks = size_t(kv.capacity / 1024) * 8;
            if (seen[visit] != limit && limit > 1024)
                far_extents<<<dim3(limit / 1024 - 1, 8), 128, 0, d.s>>>(
                    static_cast<const Byte*>(kv.keys), kv.capacity, extents + visit * blocks * Extents);
            seen[visit] = limit;
            far_blocks<<<dim3(div_up(tiles * kv.capacity / 1024, 4), 8), 128, 0, d.s>>>(
                q, qf, kv, pos, n, width, part, sink, tiles, far_t1, extents + visit * blocks * Extents,
                census + 8 * 8 * Tallies + 8 * 7 + 8 * all_trials() + 8 * count * 3 + visit * 8);
            trials = all_trials();
        }
        auto sums = reinterpret_cast<double*>(census + 8 * 8 * Tallies + 8 * 7) + visit * all_trials();
        deviation<<<n * 24, 128, 0, d.s>>>(trial, trials, n, sums);
    }
    screened_pass(refine, skip, attended);
    if (!census) return;
    auto counts = census + visit * 8 * Tallies;
    auto mass = reinterpret_cast<double*>(census + 8 * 8 * Tallies) + visit * 7;
    if (key == 4)
        tally<4><<<cold, 128, 0, d.s>>>(q, kv, pos, n, parts, part, sink, tiles, counts, mass);
    else
        tally<3><<<cold, 128, 0, d.s>>>(q, kv, pos, n, parts, part, sink, tiles, counts, mass);
    static int calls = 0;
    cudaStreamCaptureStatus status;
    GPU(cudaStreamIsCapturing(d.s, &status));
    if (++calls % 64 || status != cudaStreamCaptureStatusNone) return;
    std::vector<unsigned long long> host(diagnostics());
    GPU(cudaMemcpyAsync(host.data(), census, host.size() * 8, cudaMemcpyDeviceToHost, d.s));
    d.sync();
    auto path = std::getenv("GB10_SCREEN_CENSUS");
    FILE* f = fopen(path, "w");
    if (!f) throw std::runtime_error(path);
    fprintf(f, "# visit head pairs known4..12 final4..12 rowpairs row4..12\n");
    for (int v = 0; v < 8; v++)
        for (int h = 0; h < 8; h++) {
            fprintf(f, "%d %d", v, h);
            for (int k = 0; k < Tallies; k++) fprintf(f, " %llu", host[(v * 8 + h) * Tallies + k]);
            fprintf(f, "\n");
        }
    fprintf(f, "# mass visit rows distant skipped4..12 (sums of per-row shares)\n");
    auto shares = reinterpret_cast<const double*>(host.data() + 8 * 8 * Tallies);
    for (int v = 0; v < 8; v++) {
        fprintf(f, "mass %d", v);
        for (int k = 0; k < 7; k++) fprintf(f, " %.6g", shares[v * 7 + k]);
        fprintf(f, "\n");
    }
    fprintf(f, "# error visit fp8norm packed, then (refine,skip)");
    for (auto& arm : Arms) fprintf(f, " %g,%g", arm[0], arm[1]);
    fprintf(f, ", then far (t1,t2,k1,screen)");
    for (auto& a : far_arms()) {
        fprintf(f, " %g,%g,%d,%d", a.t1, a.t2, a.flags, a.bits);
        if (a.hot) fprintf(f, ",%d", a.hot);
    }
    fprintf(f, " (sums of squares over rows)\n");
    for (int v = 0; v < 8; v++) {
        fprintf(f, "error %d", v);
        for (int k = 0; k < all_trials(); k++) fprintf(f, " %.6g", shares[56 + v * all_trials() + k]);
        fprintf(f, "\n");
    }
    fprintf(f, "# far visit arm tiles tier1 tier2 (warp-tile pairs)\n");
    int count = int(far_arms().size());
    auto tiers = host.data() + 8 * 8 * Tallies + 8 * 7 + 8 * all_trials();
    for (int v = 0; v < 8; v++)
        for (int t = 0; t < count; t++) {
            auto p = tiers + (v * count + t) * 3;
            fprintf(f, "far %d %d %llu %llu %llu\n", v, t, p[0], p[1], p[2]);
        }
    fprintf(f, "# blocks visit pairs (warp, 1,024 positions), pairs without a tier-1 tile, tier-1 tiles, "
               "pairs a radius proves cold, pairs the best of three bounds proves cold, "
               "mean nats above the tier-1 threshold of the scores, the best bound and the radius\n");
    auto blocks = tiers + 8 * count * 3;
    for (int v = 0; v < 8; v++, blocks += 8) {
        auto sums = reinterpret_cast<const double*>(blocks + 5);
        double n = std::max(1., double(blocks[0]));
        fprintf(f, "blocks %d %llu %llu %llu %llu %llu %.2f %.2f %.2f\n", v, blocks[0], blocks[1], blocks[2],
                blocks[3], blocks[4], sums[0] / n, sums[1] / n, sums[2] / n);
    }
    fclose(f);
}

void AttnScratch::run(Device& d, KV kv, const B* rel, Position pos, int n, bool biased) {
    static int fuse = setting("GB10_RELATIVE", 0);
    bool local = fuse && !kv.global && !kv.wide && n > 256;
    if (local)
        relative_layout<<<64, 256, 0, d.s>>>(rel, bias);
    else if (!biased) {
        float alpha = 1.f, beta = 0.f;
        GPU(cublasGemmEx(d.blas, CUBLAS_OP_N, CUBLAS_OP_N, 1024, n * 24, 16, &alpha, rel, CUDA_R_16BF, 1024,
                         r, CUDA_R_16BF, 16, &beta, bias, CUDA_R_16BF, 1024, CUBLAS_COMPUTE_32F,
                         CUBLAS_GEMM_DEFAULT));
    }
    int tiles = div_up(n * 3, 16);
    int parts = split_count(kv.global, pos + n, n);
    dim3 grid(div_up(tiles * parts, 4), 8);
    bool trim = tighten() & 1;
    static int interleave = setting("GB10_STRIPE", 1);
#define CALL(w, g, p)                                                                                      \
    scan<w, g, p><<<grid, 128, 0, d.s>>>(q, bias, kv, pos, n, parts, part, gate, sink, attended,           \
                                         interleave ? tiles : 0, trim)
#define WHICH(w, g)                                                                                        \
    if (parts == 1) {                                                                                      \
        CALL(w, g, false);                                                                                 \
    } else {                                                                                               \
        CALL(w, g, true);                                                                                  \
    }
    if (local && fill_window()) {
        staged_window<false, 4, 4>
            <<<grid, 128, 0, d.s>>>(q, bias, kv, pos, n, part, gate, sink, attended, r);
    } else if (local) {
        scan<false, false, false, 0, false, false, true>
            <<<grid, 128, 0, d.s>>>(q, bias, kv, pos, n, parts, part, gate, sink, attended, 0, false, 0, r);
    } else if (kv.global) {
        if (kv.wide) {
            WHICH(true, true)
        } else if (kv.fill && parts == 1 && kv.distant(pos) > 0) {
            const int far_pages = kv.distant(pos) / 32;
            if (fill_ring())
                staged_pages<8, 6><<<dim3(div_up(tiles, 8), 8), 256, 0, d.s>>>(q, kv, far_pages, n, part);
            else
                (fill_skip() ? distant_pages<true>
                             : distant_pages<false>)<<<grid, 128, 0, d.s>>>(q, kv, far_pages, n, part);
            if (fill_window()) {
                staged_window<true, 4, 4>
                    <<<grid, 128, 0, d.s>>>(q, bias, kv, pos, n, part, gate, sink, attended, r);
                return;
            }
            scan<false, true, false, false, true>
                <<<grid, 128, 0, d.s>>>(q, bias, kv, pos, n, parts, part, gate, sink, attended, 0);
        } else if (parts > 1 && n <= MaxCheck && screens(kv, pos.host)) {
            screened_run(d, kv, pos, n, parts, tiles);
            return;
        } else if ((kv.cold || kv.far0) && parts > 1 && (n <= MaxCheck || bridge() >= 2)) {
            // With the far view and no packed one this is reached only for a
            // frontier at or below 1,024, where the scan reads no packed rows.
            auto compact = [&](auto mode, auto columns) {
                scan<false, true, true, decltype(mode)::value, false, false, false,
                     decltype(columns)::value><<<grid, 128, 0, d.s>>>(
                    q, bias, kv, pos, n, parts, part, gate, sink, attended, interleave ? tiles : 0, trim);
            };
            auto widths = [&](auto columns) {
                switch (kv.cold_bits) {
                    case 4:
                        return compact(std::integral_constant<int, 4>{}, columns);
                    case 3:
                        return compact(std::integral_constant<int, 3>{}, columns);
                    case 43:
                        return compact(std::integral_constant<int, 43>{}, columns);
                    case 34:
                        return compact(std::integral_constant<int, 34>{}, columns);
                    default:
                        throw std::runtime_error("invalid cache format");
                }
            };
            if (kv.columns)
                widths(std::true_type{});
            else
                widths(std::false_type{});
        } else {
            WHICH(false, true)
        }
    } else {
        if (kv.wide) {
            WHICH(true, false)
        } else {
            WHICH(false, false)
        }
    }
    if (parts > 1)
        merge<false><<<n * 24, 128, 0, d.s>>>(part, parts, pos, trim ? n : 0, gate, sink, attended);
}
