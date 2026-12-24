#pragma once

// The parts of a prompt chunk's scan that need relative terms or the causal
// mask: the whole local window of a local visit (Tail = false) and the last
// thousand positions of a global one (Tail = true). The arithmetic is that of
// scan<false, false, false, 0, false, false, true> and
// scan<false, true, false, 0, true>, operation by operation. The canonical
// tiles pass through a shared memory ring that all warps of the block read,
// with the two mbarriers per slot of staged_pages. Neighbouring warps have
// nearly the same window. A warp sits out the tiles outside its own.
template <bool Tail, int Warps, int Slots>
__global__ void __launch_bounds__(32 * Warps, 12 / Warps)
    staged_window(const B* __restrict__ q, const B* __restrict__ bias, KV kv, int pos, int n,
                  const float* __restrict__ partial, const B* __restrict__ gate, const B* __restrict__ sink,
                  B* __restrict__ out, const B* __restrict__ relative) {
    constexpr U Bytes = 2048;
    __shared__ __align__(16) uint2 ring[Slots][512];
    __shared__ unsigned long long gates[2 * Slots];
    int h = blockIdx.y, top = 16 * blockIdx.x * Warps, start = top + 16 * warp();
    if (top >= 3 * n) return;
    const bool idle = start >= 3 * n;
    int g = lane() / 4, l = lane() % 4;
    int row0 = start + g, row1 = row0 + 8;
    int r0 = row0 < 3 * n ? flat(h, row0) : 0, r1 = row1 < 3 * n ? flat(h, row1) : 0;
    auto lowest = [&](int s) { return Tail ? kv.distant(pos) / 16 : max(0, pos + s / 3 - 1023) / 16; };
    auto highest = [&](int s) { return (pos + min(n - 1, (s + 15) / 3)) / 16 + 1; };
    const int first = pos + start / 3;
    const int lo = lowest(start), hi = idle ? 0 : highest(start);
    const int from = lowest(top), to = highest(top + 16 * (Warps - 1));
    U full = far_shared(gates), spent = full + 8 * Slots, slots = far_shared(ring);
    auto request = [&](int i) {
        if (from + i >= to) return;
        U j = i % Slots, at = slots + j * 2 * Bytes;
        int src = tile_base(h, (from + i) * 16, kv.capacity);
        far_expect(full + 8 * j, 2 * Bytes);
        far_copy(at, static_cast<const Byte*>(kv.keys) + src, Bytes, full + 8 * j);
        far_copy(at + Bytes, static_cast<const Byte*>(kv.values) + src, Bytes, full + 8 * j);
    };
    if (!threadIdx.x) {
        for (int j = 0; j < Slots; j++) {
            page_init(full + 8 * j, 1);
            page_init(spent + 8 * j, 32 * Warps);
        }
        for (int j = 0; j < Slots; j++) request(j);
    }
    uint4 relreg{};
    if constexpr (!Tail) relreg = relative_query(relative, r0, r1);
    uint4 qr[8];
#pragma unroll
    for (int i = 0; i < 8; i++) {
        auto u = q + r0 * 128 + i * 16 + l * 2;
        auto v = q + r1 * 128 + i * 16 + l * 2;
        qr[i] = {query<false>(u), query<false>(v), query<false>(u + 8), query<false>(v + 8)};
    }
    float m[2] = {-1e30f, -1e30f};
    float z[2] = {0, 0};
    float acc[16][4] = {};
    if (Tail) {
#pragma unroll
        for (int y = 0; y < 2; y++) {
            auto src = partial + (y ? r1 : r0) * Stride;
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
    auto wide = [](uint2 p) { return uint4{from8(p.x), from8(p.x >> 16), from8(p.y), from8(p.y >> 16)}; };
    __syncthreads();
    for (int i = 0; from + i < to; i++) {
        const int slot = i % Slots, tile = from + i, p = tile * 16;
        const U phase = i / Slots & 1;
        far_wait(full + 8 * slot, phase);
        if (tile >= lo && tile < hi) {
            const uint2* data = ring[slot] + lane();
            float score[8] = {};
#pragma unroll
            for (int j = 0; j < 8; j++) {
                auto k = wide(data[j * 32]);
                dot<false>(score, qr[j], k.x, k.z);
                dot<false>(score + 4, qr[j], k.y, k.w);
            }
#pragma unroll
            for (int j = 0; j < 8; j++) score[j] *= 0.08838834764831845f;
            if (!Tail || first - p < 1040) {
                float reltile[8];
                if constexpr (!Tail) relative_scores(reltile, bias, relreg, first - p, start, row0, 3 * n);
#pragma unroll
                for (int j = 0; j < 8; j++) {
                    int iy = (j / 2) % 2;
                    int key = p + 2 * l + (j / 4) * 8 + j % 2;
                    int row = min(3 * n - 1, row0 + iy * 8);
                    int dist = pos + row / 3 - key;
                    if (unsigned(dist) < 1024)
                        score[j] += Tail ? float(bias[flat(h, row) * 1024 + dist]) : reltile[j];
                    else if (!Tail || dist < 0)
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
            uint4 prob = {hp(score[0], score[1]), hp(score[2], score[3]), hp(score[4], score[5]),
                          hp(score[6], score[7])};
#pragma unroll
            for (int j = 0; j < 8; j++) {
                auto v = wide(data[256 + j * 32]);
#pragma unroll
                for (int c = 0; c < 4; c++) {
                    acc[2 * j][c] *= rescale[c / 2];
                    acc[2 * j + 1][c] *= rescale[c / 2];
                }
                dot<false>(acc[2 * j], prob, transpose(v.x), transpose(v.y));
                dot<false>(acc[2 * j + 1], prob, transpose(v.z), transpose(v.w));
            }
        }
        page_done(spent + 8 * slot);
        if (!threadIdx.x && from + i + Slots < to) {
            far_wait(spent + 8 * slot, phase);
            request(i + Slots);
        }
    }
    if (idle) return;
#pragma unroll
    for (int y = 0; y < 2; y++) {
        int r = y ? r1 : r0;
        float sum = four<false>(z[y]);
        if (row0 + 8 * y >= 3 * n) continue;
        float norm = 1.f / (sum + exp2f((float(sink[r]) - m[y]) * LM));
#pragma unroll
        for (int i = 0; i < 16; i++) {
            int f = r * 128 + i * 8 + 2 * l;
            out[f] = B(acc[i][2 * y] * norm * sig(float(gate[f])));
            out[f + 1] = B(acc[i][2 * y + 1] * norm * sig(float(gate[f + 1])));
        }
    }
}
