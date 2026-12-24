// Scalar reference for the attention masks, sink, relative logits and
// 8-to-24 head mapping. The MTP middle layer has no sink and can see
// every position in its block. Padding is nonzero on purpose.
#include "../runtime/cuda/cache.cuh"
#include <algorithm>
#include <random>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

int& fill_skip();   // defined with the staged FP8 kernel
int& fill_ring();   // the same scan from shared memory
int& fill_window(); // the causal and relative part from shared memory

template <class T> T* upload(Device& d, const std::vector<T>& x) {
    T* p = d.pool.get<T>(x.size());
    GPU(cudaMemcpyAsync(p, x.data(), x.size() * sizeof(T), cudaMemcpyHostToDevice, d.s));
    return p;
}

__global__ void scatter(KV kv, const B* src, int begin, int count) {
    int t = begin + blockIdx.x, h = blockIdx.y, i = threadIdx.x * 2;
    int r = (blockIdx.z * count + blockIdx.x) * K + h * 128 + i;
    int at = tile_base(h, t, kv.capacity) + tile_index(t, i);
    put_pair(blockIdx.z ? kv.values : kv.keys, at, kv.wide, src[r], src[r + 1]);
}

// Host decoder for the packed view of distant tiles (runtime/cuda/cold.cuh).
// Lane L, fragment i, register j and half c of a tile hold token
// L / 4 + 8 * (j % 2) and feature 16 * i + 8 * (j / 2) + 2 * (L % 4) + c,
// the canonical mapping of tile_index read through fragment<false>.
struct Packed {
    float value, step, offset;
    int code, low, high; // signed code and its clamp range
};

float half_at(U word, int upper) {
    __half_raw r;
    r.x = static_cast<unsigned short>(upper ? word >> 16 : word & 0xffff);
    return __half2float(__half(r));
}

Packed unpack(const U* region, int bits, bool affine, int page, int phase, int L, int i, int j, int c) {
    const int words = 64 * bits + 32, z = 1 << (bits - 1);
    const U* p = region + size_t(page) * words - (affine ? phase * 32 : 0);
    U w;
    if (bits == 4)
        w = p[i * 32 + L];
    else {
        // Two planes of 3-bit fields. Odd fragments take their upper
        // bits from the high nibbles of the even word and the rest from
        // a separate 16-bit plane after the first 128 words.
        w = p[i / 2 * 32 + L];
        if (i % 2) {
            U lo = reinterpret_cast<const unsigned short*>(p + 128)[i / 2 * 32 + L];
            w = ((w >> 4) & 0x0f000f00u) | (lo & 0xff) | ((lo << 8) & 0xff0000);
        }
    }
    int code = int((w >> (bits * j + 16 * c)) & ((1u << bits) - 1)) - z;
    Packed out{0, 0, 0, code, -z, z - 1};
    if (affine) {
        // Per-channel FP16 scale and offset shared by the four tiles of a block.
        const U* s = region + size_t(page - phase) * words + 4 * 64 * bits + i * 8 + L % 4;
        out.step = half_at(s[j / 2 * 4], c);
        out.offset = half_at(s[64 + j / 2 * 4], c);
        out.value = __half2float(__double2half(double(code) * out.step + out.offset));
    } else {
        // One FP16 scale for 32 features of a token.
        out.step = half_at(p[64 * bits + i / 2 * 8 + L / 4], j % 2);
        out.value = __half2float(__float2half_rn(float(code) * out.step));
    }
    return out;
}

// Replace the distant rows of 'cache' with the values the kernel reads
// from the packed buffer, after checking each against its source: an
// interior code is the nearest step, a clamped code lies beyond its
// half step. Return the largest interior error in units of a step.
double decode_cold(const KV& kv, const std::vector<U>& cold, std::vector<float>& cache, int begin,
                   int count, int end) {
    const int key = kv.cold_bits < 10 ? kv.cold_bits : kv.cold_bits / 10;
    const int value = kv.cold_bits % 10;
    double worst = 0;
    long clamped = 0, checked = 0;
    for (int which = 0; which < 2; which++) {
        int bits = which ? value : key;
        const U* region = cold.data() + (which ? size_t(kv.capacity / 2) * (64 * key + 32) : 0);
        for (int h = 0; h < 8; h++)
            for (int p = 1024; p < end; p += 16) {
                int tile = p / 16, page = h * (kv.capacity / 16) + tile;
                for (int L = 0; L < 32; L++)
                    for (int i = 0; i < 8; i++)
                        for (int j = 0; j < 4; j++)
                            for (int c = 0; c < 2; c++) {
                                int t = p + L / 4 + 8 * (j % 2);
                                int f = 16 * i + 8 * (j / 2) + 2 * (L % 4) + c;
                                float& x = cache[(size_t(which) * count + t - begin) * K + h * 128 + f];
                                Packed q = unpack(region, bits, kv.columns, page, tile % 4, L, i, j, c);
                                double u = (x - q.offset) / q.step;
                                bool ok = std::isfinite(q.value) && q.step > 0;
                                // FP16 scale rounding and the FP16 result add
                                // a few units in the last place.
                                double slack =
                                    (q.high + 2) * 0x1p-10 + std::fabs(q.value) / q.step * 0x1p-10;
                                if (q.code > q.low && q.code < q.high) {
                                    double e = std::fabs(x - q.value) / q.step;
                                    worst = std::max(worst, e);
                                    ok = ok && e <= .5 + slack;
                                } else {
                                    clamped++;
                                    ok = ok && (q.code == q.high ? u >= q.high - .5 - slack
                                                                 : u <= q.low + .5 + slack);
                                }
                                checked++;
                                if (!ok) {
                                    printf("packed %s h=%d t=%d f=%d source=%g decoded=%g code=%d step=%g "
                                           "offset=%g\n",
                                           which ? "value" : "key", h, t, f, x, q.value, q.code, q.step,
                                           q.offset);
                                    throw std::runtime_error("packed code is not the nearest step");
                                }
                                x = q.value;
                            }
            }
    }
    printf("packed bits=%d columns=%d rows=%d entries=%ld clamped=%ld worst_step=%.4f\n", kv.cold_bits,
           kv.columns, end - 1024, checked, clamped, worst);
    return worst;
}

struct Case {
    int pos, n;
    bool wide, global;
    int first = -1; // >=0 selects an MTP block
    int cold = 0;
    bool stage = false;
    bool columns = false;
    bool peaked = false;        // planted keys that most distant pages cannot reach
    float refine = 0, skip = 0; // GB10_SCREEN_REFINE and GB10_SCREEN_SKIP margins
    bool forged = false;        // planted keys; forged canonical keys in skipped tiles
};

// Positions whose keys align with every query of their KV head (forged cases).
const int Planted[] = {100, 1500, 2600, 3333, 5000};

// An m16n8k32 FP8 product whose A operand is zero, applied to arbitrary
// FP32 accumulators. Skipping a fully underflowed page assumes it is exact.
__global__ void zero_product(const float* in, const U* b, float* out) {
    int t = blockIdx.x * 32 + threadIdx.x;
    float acc[4];
    for (int i = 0; i < 4; i++) acc[i] = in[4 * t + i];
    U zero = 0;
    asm("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
        : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3])
        : "r"(zero), "r"(zero), "r"(zero), "r"(zero), "r"(b[2 * t]), "r"(b[2 * t + 1]));
    for (int i = 0; i < 4; i++) out[4 * t + i] = acc[i];
}

// Products of zero never change a nonzero accumulator. A negative zero
// accumulator may become +0, which the staged kernel cannot hold: only a
// rescale makes -0 and the same page then always runs its PV product.
void check_zero_product(bool negative) {
    Device d;
    constexpr int Warps = 4096, Count = Warps * 128;
    std::mt19937 rng(77);
    std::vector<float> acc(Count), result(Count);
    std::vector<U> b(Warps * 64);
    for (int i = 0; i < Count; i++) {
        uint32_t bits = rng();
        if (i % 4 == 1) bits &= 0x807fffffu; // subnormal or signed zero
        if (i % 64 == 3) bits &= 0x80000000u;
        if ((bits >> 23 & 255) == 255) bits &= 0xbfffffffu; // no Inf or NaN
        std::memcpy(&acc[i], &bits, 4);
    }
    for (auto& x : b) {
        x = rng();
        for (int k = 0; k < 4; k++) // E4M3 NaN is S.1111.111
            if ((x >> (8 * k) & 127) == 127) x ^= 1u << (8 * k);
        if (negative) x |= 0x80808080u;
    }
    auto in = upload(d, acc);
    auto vb = upload(d, b);
    float* out = d.pool.get<float>(Count);
    zero_product<<<Warps, 32, 0, d.s>>>(in, vb, out);
    GPU(cudaMemcpyAsync(result.data(), out, Count * 4, cudaMemcpyDeviceToHost, d.s));
    d.sync();
    int normal = 0, tiny = 0, zero = 0, minus = 0, minus_total = 0;
    for (int i = 0; i < Count; i++) {
        minus_total += acc[i] == 0 && std::signbit(acc[i]);
        if (!std::memcmp(&acc[i], &result[i], 4)) continue;
        if (acc[i] == 0)
            (std::signbit(acc[i]) ? minus : zero)++;
        else if (std::fpclassify(acc[i]) == FP_SUBNORMAL)
            tiny++;
        else
            normal++;
    }
    printf("zero FP8 product, %s B: changed normal=%d subnormal=%d +0=%d -0=%d (of %d -0) of %d\n",
           negative ? "negative" : "random", normal, tiny, zero, minus, minus_total, Count);
    if (normal || tiny || zero) throw std::runtime_error("a zero FP8 product changed an accumulator");
}

void check_case(Case test) {
    // Plain copies: C++17 lambdas cannot capture structured bindings.
    const int pos = test.pos, n = test.n, first = test.first, cold = test.cold;
    const bool wide = test.wide, global = test.global, stage = test.stage, columns = test.columns;
    const bool peaked = test.peaked, forged = test.forged;
    const float refine = test.refine, skip = test.skip;
    const bool screen = refine || skip;
    const bool proposed = first >= 0;
    Device d;
    AttnScratch t(d.pool);
    t.refine = refine;
    t.skip = skip;
    int cap = global ? div_up(pos + n + 16, 16) * 16 : Ring;
    int begin = global ? 0 : std::max(0, pos + n + 16 - cap);
    int count = pos + n + 16 - begin;
    size_t bytes = size_t(cap) * K * (wide ? 2 : 1);
    Byte* space = d.pool.get<Byte>(bytes * 2);
    GPU(cudaMemsetAsync(space, 0, bytes * 2, d.s));
    KV kv{space, space + bytes, cap, global, wide};
    std::mt19937 rng(4242);
    std::normal_distribution<float> normal(0, 1);
    auto data = [&](size_t size, float scale) {
        std::vector<B> x(size);
        for (auto& item : x) item = B(normal(rng) * scale);
        return x;
    };
    auto raw = data(2 * size_t(count) * K, .75f);
    auto queries = data(n * Q, 1.f), gate = data(n * Q, 1.f), sink = data(n * 24, .4f);
    // A forged case: planted scores near 30 nats, others within a few nats of 0.
    std::vector<float> dir(K);
    auto plant = [&](std::vector<B>& x, int at, float length) {
        for (int h = 0; h < 8; h++) {
            float norm = 0;
            for (int i = 0; i < 128; i++) norm += dir[h * 128 + i] * dir[h * 128 + i];
            for (int i = 0; i < 128; i++)
                x[size_t(at - begin) * K + h * 128 + i] = B(length / std::sqrt(norm) * dir[h * 128 + i]);
        }
    };
    if (forged) {
        for (auto& x : dir) x = normal(rng);
        for (int row = 0; row < n * 24; row++)
            for (int i = 0; i < 128; i++)
                queries[128 * row + i] =
                    B(2.f * dir[row % 24 / 3 * 128 + i] + .1f * float(queries[128 * row + i]));
        for (int at : Planted)
            if (at <= pos) plant(raw, at, 15.f);
    }
    if (peaked) {
        // Even KV heads get a common query direction and a few keys along
        // it with scores near 22, 34, 27 and 20. The rest of the distant
        // history lies more than 12.5 nats lower and packs to zero.
        for (int row = 0; row < n * 24; row++)
            if ((row % 24) / 3 % 2 == 0)
                for (int i = 0; i < 128; i++) {
                    auto& x = queries[128 * row + i];
                    x = B(float(x) + (i % 3 ? 2.f : -2.f));
                }
        for (auto [at, size] : {std::pair{3, 1.f}, {1600, 1.5f}, {2900, 1.25f}, {4000, .875f}, {5500, 1.5f}})
            for (int h = 0; h < 8; h += 2)
                for (int i = 0; i < 128; i++)
                    raw[size_t(at - begin) * K + h * 128 + i] = B(i % 3 ? size : -size);
    }
    if (!wide)
        for (auto& b : raw) b = B(float(F8(float(b))));
    auto relative = data(1024 * 16, .45f);
    std::vector<B> r(n * 24 * 16, B(0.f));
    // The dot reduces to one exactly represented entry of 'relative'.
    for (int i = 0; i < n * 24; i++) r[16 * i + i % 16] = B(1.f);
    auto src = upload(d, raw);
    auto table = upload(d, relative);
    auto transfer = [&](B* to, const std::vector<B>& x) {
        GPU(cudaMemcpyAsync(to, x.data(), x.size() * 2, cudaMemcpyHostToDevice, d.s));
    };
    transfer(t.q, queries);
    transfer(t.r, r);
    transfer(t.gate, gate);
    transfer(t.sink, sink);
    scatter<<<dim3(count, 8, 2), 64, 0, d.s>>>(kv, src, begin, count);
    if (cold) {
        kv.cold_bits = cold;
        kv.columns = columns;
        kv.hot = 1024;
        kv.cold = d.pool.get<U>(size_t(cap) * 288);
        kv.compact(d, 0, kv.frontier(pos));
    }
    if (forged && screen) {
        // Canonical keys that would dominate if their tiles were read. The
        // packed view and the reference keep the ordinary keys, so the
        // result only matches if the screen skips exactly these tiles.
        auto forged = raw;
        for (int at = 1024; at < kv.frontier(pos); at++) {
            bool kept = false;
            for (int p : Planted) kept |= p / 16 == at / 16;
            if (!kept) plant(forged, at, 15.f);
        }
        for (auto& b : forged) b = B(float(F8(float(b))));
        auto fake = upload(d, forged);
        scatter<<<dim3(count, 8, 2), 64, 0, d.s>>>(kv, fake, begin, count);
    }
    if (stage) {
        kv.fill_from = 1024;
        kv.fill = d.pool.get<uint4>(size_t(cap / 32) * 16 * 256);
        kv.stage(d, 0, kv.distant(pos));
    }
    // The per-row partial state of every KV head: the n * 24 rows written by
    // the staged kernel, one slot of SlotFloats each (Stride in the runtime's
    // attention.cu). The kernel writes the first StateFloats of a slot, 128
    // values, the maximum and the sum. The last two floats are padding that
    // no kernel writes or reads, so they are neither copied nor compared.
    constexpr int SlotFloats = 132, StateFloats = 130;
    const size_t state_rows = size_t(n) * 24;
    auto launch = [&](std::vector<B>& output, std::vector<float>* state) {
        if (proposed)
            t.proposal(d, kv, test.first, test.pos, t.q, t.attended);
        else
            t.run(d, kv, table, {test.pos, nullptr}, test.n);
        output.resize(test.n * Q);
        GPU(cudaMemcpyAsync(output.data(), t.attended, output.size() * 2, cudaMemcpyDeviceToHost, d.s));
        if (state) {
            state->resize(state_rows * StateFloats);
            GPU(cudaMemcpy2DAsync(state->data(), StateFloats * 4, t.part, SlotFloats * 4, StateFloats * 4,
                                  state_rows, cudaMemcpyDeviceToHost, d.s));
        }
        d.sync();
    };
    std::vector<B> output;
    if (stage) {
        // Skipping underflowed pages must not change a single bit.
        int saved = fill_skip();
        std::vector<B> plain;
        std::vector<float> plain_state, state;
        fill_skip() = 0;
        launch(plain, &plain_state);
        fill_skip() = 1;
        launch(output, &state);
        fill_skip() = saved;
        bool same = !std::memcmp(plain.data(), output.data(), output.size() * 2) &&
                    !std::memcmp(plain_state.data(), state.data(), state.size() * 4);
        printf("staged skip on and off bitwise identical=%d\n", same);
        if (!same) throw std::runtime_error("skipping underflowed pages changed the result");
    } else
        launch(output, nullptr);
    if (n > 256 && !wide) {
        // The shared memory rings must not change a single bit either.
        int saved[2] = {fill_ring(), fill_window()};
        std::vector<B> direct, ringed;
        std::vector<float> direct_state, ringed_state;
        fill_ring() = fill_window() = 0;
        launch(direct, stage ? &direct_state : nullptr);
        fill_ring() = fill_window() = 1;
        launch(ringed, stage ? &ringed_state : nullptr);
        fill_ring() = saved[0];
        fill_window() = saved[1];
        bool same = !std::memcmp(direct.data(), ringed.data(), direct.size() * 2) &&
                    !std::memcmp(direct_state.data(), ringed_state.data(), direct_state.size() * 4);
        printf("shared memory rings bitwise identical=%d\n", same);
        if (!same) throw std::runtime_error("reading pages through shared memory changed the result");
    }
    std::vector<float> cache(raw.size());
    for (size_t i = 0; i < raw.size(); i++) cache[i] = float(raw[i]);
    auto reference = [&](const std::vector<float>& cache) {
        double error = 0, norm = 0;
        for (int row = 0; row < n * 24; row++) {
            int last = proposed ? pos + n - 1 : pos + row / 24;
            int start = proposed ? first : (global ? 0 : std::max(0, last - 1023));
            int h = (row % 24) / 3;
            float q[128], acc[128] = {};
            for (int i = 0; i < 128; i++) q[i] = float(queries[128 * row + i]);
            float z = proposed ? 0.f : expf(float(sink[row]));
            for (int s = start; s <= last; s++) {
                const float* k = cache.data() + (s - begin) * K + h * 128;
                const float* v = k + count * K;
                float dot = 0;
                for (int i = 0; i < 128; i++) dot += q[i] * k[i];
                float score = dot * float(1. / std::sqrt(128.));
                if (!proposed && last - s < 1024) score += float(relative[row % 16 * 1024 + last - s]);
                float weight = expf(score);
                z += weight;
                for (int i = 0; i < 128; i++) acc[i] += weight * v[i];
            }
            for (int i = 0; i < 128; i++) {
                int f = 128 * row + i;
                float x = acc[i] / z;
                if (!proposed) x /= 1.f + expf(-float(gate[f]));
                float delta = float(output[f]) - x;
                error += delta * delta;
                norm += x * x;
            }
        }
        return std::sqrt(error / norm);
    };
    // A packed case is held to the same bound as the canonical path,
    // against the values the kernel reads. The distance from the source
    // values is reported but bounded per entry by decode_cold instead.
    double source = -1;
    if (cold) {
        source = reference(cache);
        std::vector<U> packed(size_t(cap / 2) * (64 * (cold < 10 ? 2 * cold : cold / 10 + cold % 10) + 64));
        // Copy only the pages the compaction writes and decode_cold reads:
        // tiles 64 .. frontier / 16 - 1 of each of the 8 heads, in the key
        // and in the value region. Pages below token 1,024 and at or beyond
        // the frontier are never written or read; on the host they stay zero.
        const int key = cold < 10 ? cold : cold / 10, value = cold % 10;
        const int from = 64, to = kv.frontier(pos) / 16;
        for (int which = 0; which < 2 && from < to; which++) {
            // As in decode_cold: a page of 64 * bits + 32 words, capacity / 16
            // pages per head, and the value region after the key region.
            const int words = 64 * (which ? value : key) + 32;
            const size_t region = which ? size_t(kv.capacity / 2) * (64 * key + 32) : 0;
            const size_t at = region + size_t(from) * words;
            const size_t pitch = size_t(kv.capacity / 16) * words * sizeof(U);
            const size_t width = size_t(to - from) * words * sizeof(U);
            GPU(cudaMemcpy2D(packed.data() + at, pitch, kv.cold + at, pitch, width, 8,
                             cudaMemcpyDeviceToHost));
        }
        decode_cold(kv, packed, cache, begin, count, kv.frontier(pos));
    }
    // Refining every kept tile reads canonical values: compare with the source.
    bool covered = screen && refine && (forged || !skip || skip <= refine);
    double rel = covered ? source : reference(cache);
    printf("attention pos=%d rows=%d first=%d global=%d wide=%d compact=%d staged=%d columns=%d "
           "relative=%.6g",
           pos, n, first, global, wide, cold, stage, columns, rel);
    if (cold) printf(" source=%.6g", source);
    printf("\n");
    double limit = stage ? .07 : wide ? .006 : .004;
    if (!(rel < limit)) throw std::runtime_error("attention differs from scalar reference");
    if (screen) printf("  refine=%g skip=%g forged=%d against %s\n", refine, skip, forged,
                       covered ? "source" : "packed");
}

// The kernels that read the far view of distant tiles (GB10_FAR_SHARE 0 to
// 3, and GB10_FAR_ORDER) on one small view: every partial and output bitwise equal, and the
// output near that of the canonical FP8 history. Every fifth distant tile
// holds a key within a few nats of a row's maximum, so that all tiers occur.
void check_far(int pos, int n) {
    Device d;
    AttnScratch t(d.pool);
    const int cap = div_up(pos + n + 16, 1024) * 1024, count = pos + n;
    size_t bytes = size_t(cap) * K;
    Byte* space = d.pool.get<Byte>(bytes * 2);
    GPU(cudaMemsetAsync(space, 0, bytes * 2, d.s));
    KV kv{space, space + bytes, cap, true, false};
    std::mt19937 rng(99);
    std::normal_distribution<float> normal(0, 1);
    std::vector<float> dir(K), unit(8);
    for (auto& x : dir) x = normal(rng);
    for (int h = 0; h < 8; h++) {
        for (int i = 0; i < 128; i++) unit[h] += dir[h * 128 + i] * dir[h * 128 + i];
        unit[h] = 1.f / std::sqrt(unit[h]);
    }
    std::vector<B> raw(2 * size_t(count) * K), queries(n * Q), gate(n * Q), sink(n * 24),
        r(n * 24 * 16, B(0.f)), relative(1024 * 16, B(0.f));
    for (auto& x : raw) x = B(normal(rng) * .5f);
    for (auto& x : gate) x = B(normal(rng));
    for (auto& x : sink) x = B(normal(rng));
    for (int row = 0; row < n * 24; row++)
        for (int i = 0; i < 128; i++)
            queries[128 * row + i] = B(2.f * dir[row % 24 / 3 * 128 + i] + .2f * normal(rng));
    auto plant = [&](int at, int h, float length) {
        for (int i = 0; i < 128; i++)
            raw[size_t(at) * K + h * 128 + i] = B(length * unit[h] * dir[h * 128 + i]);
    };
    for (int h = 0; h < 8; h++) {
        plant(100 + h, h, 15.f); // near 30 nats in the exact pass
        for (int tile = 64 + h; tile < kv.capacity / 16 - 128; tile += 5)
            plant(tile * 16 + int(rng() % 16), h, 9.f + 6.5f * float(rng() % 1000) / 1000);
    }
    for (auto& b : raw) b = B(float(F8(float(b))));
    auto src = upload(d, raw);
    auto table = upload(d, relative);
    auto transfer = [&](B* to, const std::vector<B>& x) {
        GPU(cudaMemcpyAsync(to, x.data(), x.size() * 2, cudaMemcpyHostToDevice, d.s));
    };
    transfer(t.q, queries);
    transfer(t.r, r);
    transfer(t.gate, gate);
    transfer(t.sink, sink);
    scatter<<<dim3(count, 8, 2), 64, 0, d.s>>>(kv, src, 0, count);
    std::vector<B> exact(n * Q), output(n * Q), first;
    auto launch = [&](std::vector<B>& to) {
        t.run(d, kv, table, {pos, nullptr}, n);
        GPU(cudaMemcpyAsync(to.data(), t.attended, to.size() * 2, cudaMemcpyDeviceToHost, d.s));
        d.sync();
    };
    launch(exact);
    kv.hot = 1024;
    size_t tiles = size_t(cap / 16) * 8, blocks = size_t(cap / 1024) * 8;
    kv.far0 = d.pool.get<U>(tiles * 136);
    kv.far1 = d.pool.get<U>(tiles * 264);
    kv.far2 = d.pool.get<U>(tiles * 256);
    kv.far_kmean = d.pool.get<__half>(blocks * 128);
    kv.far_vmean = d.pool.get<float>(blocks * 128);
    kv.compact(d, 0, kv.frontier(pos));
    t.far = true;
    t.far_k1 = 3;
    t.qf = d.pool.get<__half>(MaxCheck * Q);
    // 132 floats per slot of which 130 are used, 32 slots of the exact pass
    // and then GB10_PARTS or GB10_FAR_PARTS2 distant ones per row.
    const int slots = 32 + (3 * n > 16 ? 32 : 128);
    const size_t states = size_t(n) * 24 * slots;
    std::vector<float> state(states * 130), before;
    unsigned long long host[3] = {};
    // Steps 4 to 7 repeat 2 and 3 with the parts in the order of their cost
    // (GB10_FAR_ORDER): the first call notes the costs, the second uses them.
    auto order = d.pool.get<FarOrder>(8 * 2);
    GPU(cudaMemsetAsync(order, 0, 8 * 2 * sizeof(FarOrder), d.s));
    for (int step = 0; step < 8; step++) {
        const int share = step < 4 ? step : 2 + (step - 4) / 2;
        t.far_once = share;
        t.order = step < 4 ? nullptr : order;
        launch(output);
        GPU(cudaMemcpy2D(state.data(), 130 * 4, t.part, 132 * 4, 130 * 4, states, cudaMemcpyDeviceToHost));
        if (step == 0) {
            first = output;
            before = state;
            auto tally = d.pool.get<unsigned long long>(3);
            GPU(cudaMemsetAsync(tally, 0, sizeof(host), d.s));
            t.far_run(d, kv, {pos, nullptr}, n, slots - 32, (3 * n + 15) / 16, t.far_t1, t.far_t2, t.far_k1,
                      t.far_screen, t.attended, tally);
            GPU(cudaMemcpyAsync(host, tally, sizeof(host), cudaMemcpyDeviceToHost, d.s));
            d.sync();
        }
        size_t bad = 0;
        for (size_t i = 0; i < state.size(); i++) bad += std::memcmp(&state[i], &before[i], 4) != 0;
        for (size_t i = 0; i < output.size(); i++) bad += std::memcmp(&output[i], &first[i], 2) != 0;
        if (bad) {
            printf("far share=%d order=%d differs in %zu values\n", share, step > 3, bad);
            throw std::runtime_error("the far kernels disagree");
        }
    }
    std::vector<FarOrder> seen(1);
    GPU(cudaMemcpy(seen.data(), order + (3 * n > 16), sizeof(FarOrder), cudaMemcpyDeviceToHost));
    const int jobs = 8 * (slots - 32);
    std::vector<int> used(jobs);
    for (int j = 0; j < jobs; j++) used.at(seen[0].job[j])++;
    for (int j = 0; j < jobs; j++)
        if (used[j] != 1 || (j && seen[0].cost[seen[0].job[j]] > seen[0].cost[seen[0].job[j - 1]]))
            throw std::runtime_error("the far parts are not ordered by cost");
    double error = 0, norm = 0;
    for (size_t i = 0; i < output.size(); i++) {
        double x = float(exact[i]), delta = float(output[i]) - x;
        error += delta * delta;
        norm += x * x;
    }
    double rel = std::sqrt(error / norm);
    printf("far pos=%d rows=%d tiles=%llu tier1=%llu tier2=%llu against FP8=%.4g, bitwise equal\n", pos, n,
           host[0], host[1], host[2], rel);
    fflush(stdout);
    if (!host[2] || host[1] == host[0]) throw std::runtime_error("a far tier was not exercised");
    // The view is lossy: 0.13 to 0.16 on this history of independent keys and
    // values, 0.025 on real ones.
    if (!(rel < .2)) throw std::runtime_error("the far view differs from the canonical history");
}

// With the argument "far" only the kernels of the far view.
int main(int argc, char** argv) {
    setenv("GB10_RELATIVE", "1", 1);
    setenv("GB10_FAR_PARTS2", "32", 1);
    for (int n : {1, 5, 6, 8, 11, 16})
        if (argc < 3 || atoi(argv[2]) == n) check_far(20011, n);
    if (argc > 1 && !std::strcmp(argv[1], "far")) return 0;
    check_zero_product(false);
    check_zero_product(true);
    for (Case c : std::vector<Case>{{0, 1, false, true},
                                    {2, 8, true, true},
                                    {1023, 16, false, false},
                                    {8187, 16, true, false},
                                    {8190, 8, false, false},
                                    {8501, 257, false, false},
                                    {3123, 4, true, true},
                                    {3149, 6, false, true},
                                    {4211, 24, false, true},
                                    {0, 8, false, true, 0},
                                    {283, 8, false, true, 0},
                                    {4093, 8, false, true, 2027},
                                    {4112, 8, false, true, 4109},
                                    {6123, 8, false, true, -1, 4},
                                    {7169, 8, false, true, -1, 3},
                                    {6123, 8, false, true, -1, 4, false, true},
                                    {7169, 8, false, true, -1, 3, false, true},
                                    {6123, 8, false, true, -1, 43},
                                    {7169, 8, false, true, -1, 34},
                                    {6123, 8, false, true, -1, 43, false, true},
                                    {7169, 8, false, true, -1, 34, false, true},
                                    {2385, 257, false, true, -1, 0, true},
                                    {6000, 257, false, true, -1, 0, true, false, true},
                                    {6123, 8, false, true, -1, 43, false, false, false, 20, 20},
                                    {7169, 16, false, true, -1, 34, false, false, false, 20, 20},
                                    {6123, 8, false, true, -1, 43, false, false, false, 12, 12, true},
                                    {7169, 3, false, true, -1, 34, false, false, false, 12, 12, true},
                                    {6123, 16, false, true, -1, 4, false, false, false, 12, 12, true},
                                    {6123, 8, false, true, -1, 43, false, false, false, 0, 12},
                                    {7169, 8, false, true, -1, 34, false, false, false, 0, 12},
                                    {6123, 8, false, true, -1, 43, false, false, false, 6, 12, true},
                                    {7169, 16, false, true, -1, 43, false, false, false, 0, 12, true}})
        check_case(c);
}
