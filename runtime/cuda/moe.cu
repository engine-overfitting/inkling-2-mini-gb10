#include "native.cuh"

namespace {
#include "transport.cuh"

// One warp groups the biased, sigmoid router scores by token. Normalize
// only the eight winning un-biased scores. Ties go to the lower expert.
DEV void select_row(const float* logits, const float* bias, int* ids, float* gamma, int t) {
    float v[4], score[4];
#pragma unroll
    for (int j = 0; j < 4; j++) {
        int e = lane() + 32 * j;
        v[j] = sig(logits[t * 128 + e]);
        score[j] = v[j] + bias[e];
    }
    float mass = 0, p = 0;
#pragma unroll
    for (int k = 0; k < 8; k++) {
        float best = warp_reduce<true>(fmaxf(fmaxf(score[0], score[1]), fmaxf(score[2], score[3])));
        int e = 128;
#pragma unroll
        for (int j = 3; j >= 0; j--)
            if (score[j] == best) e = lane() + 32 * j;
        e = __reduce_min_sync(~0u, e);
        float q = 0;
#pragma unroll
        for (int j = 0; j < 4; j++)
            if (e == lane() + 32 * j) {
                q = v[j];
                score[j] = -CUDART_INF_F;
            }
        q = __shfl_sync(~0u, q, e % 32);
        mass += q;
        if (lane() == k) {
            ids[t * 8 + k] = e;
            p = q;
        }
    }
    if (lane() < 8) gamma[t * 8 + lane()] = p * (8.f / mass);
}

__global__ void select8(const float* logits, const float* bias, int* ids, float* gamma) {
    ready();
    select_row(logits, bias, ids, gamma, blockIdx.x);
}

// Route r = 8 * token + rank. Indexing output by r avoids a scatter
// after each matmul and keeps the final sum in the router's rank order.
template <int Width> DEV void group_rows(const int* ids, int* jobs, int* perm, int count, int* traffic) {
    __shared__ int sizes[128], njobs;
    if (threadIdx.x < 128) sizes[threadIdx.x] = 0;
    if (!threadIdx.x) njobs = 0;
    __syncthreads();
    for (int r = threadIdx.x; r < count; r += blockDim.x) {
        int e = ids[r];
        int slot = atomicAdd(sizes + e, 1);
        perm[e * MaxRows + slot] = r;
    }
    __syncthreads();
    if (threadIdx.x < 128) {
        int e = threadIdx.x, n = sizes[e], groups = div_up(n, Width);
        if (groups) {
            int off = atomicAdd(&njobs, groups);
            for (int j = 0; j < groups; j++) {
                int* p = jobs + 1 + 2 * (off + j);
                p[0] = e * MaxRows + j * Width;
                p[1] = min(n - j * Width, Width);
            }
        }
    }
    __syncthreads();
    if (!threadIdx.x) {
        jobs[0] = njobs;
        if (traffic) *traffic = njobs;
    }
}

template <int Width>
__global__ void group_routes(const int* ids, int* jobs, int* perm, int count, int* traffic) {
    ready();
    group_rows<Width>(ids, jobs, perm, count, traffic);
}

DEV float swiglu(B a, B b, float scale) {
    float g = float(a), u = float(b);
    return float(B((4.f * tanh_fast(g * 0.25f) * sig(g)) * (25.f * tanh_fast(u * 0.04f)) * scale));
}

struct Bucket {
    uint2 bits;
    Byte scale;
    float loss;
};

DEV Bucket candidate(const float (&x)[16], float step, float inv_scale, float outer) {
    F8 level(step);
    float coefficient = float(level);
    float recip = fminf(__frcp_rn(coefficient * inv_scale), 3.402823466e38f);
    float err[8];
    uint2 result = {};
#pragma unroll
    for (int j = 0; j < 8; j++) {
        Byte code =
            __nv_cvt_float2_to_fp4x2({x[2 * j] * recip, x[2 * j + 1] * recip}, __NV_E2M1, cudaRoundNearest);
        if (j < 4)
            result.x |= U(code) << (j * 8);
        else
            result.y |= U(code) << ((j - 4) * 8);
        auto pair = __half22float2(__half2(__nv_cvt_fp4x2_to_halfraw2(code, __NV_E2M1)));
        err[j] = fabsf(__fsub_rn((pair.x * coefficient) * outer, x[2 * j])) +
                 fabsf(__fsub_rn((pair.y * coefficient) * outer, x[2 * j + 1]));
    }
#pragma unroll
    for (int n = 4; n; n >>= 1) {
#pragma unroll
        for (int j = 0; j < n; j++) err[j] = err[j * 2] + err[j * 2 + 1];
    }
    return {result, level.__x, err[0]};
}

// Two candidate FP4 scales per 16 channels. The selected quantization
// minimizes L1 residual in the original units of this activation row.
template <bool Down>
DEV void encode_row4(const B* x, const float* gamma, float* maxima, Byte* a, Byte* scales, int r) {
    constexpr int C = Down ? I : D;
    int i = threadIdx.x;
    float data[16] = {}, m = 0;
    if (i < C / 16) {
        const B* p = x + (r * C + i * 16) * (Down ? 2 : 1);
#pragma unroll
        for (int j = 0; j < 16; j++) {
            data[j] = Down ? swiglu(p[2 * j], p[2 * j + 1], gamma[r]) : float(p[j]);
            m = fmaxf(m, fabsf(data[j]));
        }
    }
    float top = reduce<true>(m);
    if (i == 0) maxima[r] = top;
    if (i >= C / 16) return;
    float enc = fminf(1536.f / top, 3.402823466e38f);
    float dec = __frcp_rn(enc);
    float outer = top * (1.f / 1536.f);
    auto six = candidate(data, m * (enc * (1.f / 6.f)), dec, outer);
    auto four = candidate(data, m * (enc * 0.25f), dec, outer);
    auto best = four.loss < six.loss ? four : six;
    scales[r * (C / 16) + i] = best.scale;
    reinterpret_cast<uint2*>(a)[r * (C / 16) + i] = best.bits;
}

template <bool Down>
__global__ void encode4(const B* x, const float* gamma, float* maxima, Byte* a, Byte* scales) {
    ready();
    encode_row4<Down>(x, gamma, maxima, a, scales, blockIdx.x);
}

template <bool Down, bool Ahead = false>
DEV void encode_row8(const B* x, const float* gamma, Byte* a, Byte* scales, int r) {
    constexpr int C = Down ? I : D;
    if constexpr (Ahead) {
        // The loop below for 256 threads, with every load before the first store.
        constexpr int N = div_up(C / 32, 8);
        float y[N];
#pragma unroll
        for (int j = 0; j < N; j++) {
            int block = warp() + 8 * j, idx = r * C + (block < C / 32 ? block : 0) * 32 + lane();
            y[j] = Down ? swiglu(x[idx * 2], x[idx * 2 + 1], gamma[r]) : float(x[idx]);
        }
#pragma unroll
        for (int j = 0; j < N; j++) {
            int block = warp() + 8 * j, idx = r * C + block * 32 + lane();
            if (block >= C / 32) break;
            float m = warp_reduce<true>(fabsf(y[j]));
            int e = min(254, int((__float_as_uint(m * (1.f / 448.f)) + 0x7fffff) >> 23));
            if (!lane()) scales[idx / 32] = e;
            float inv = e ? __frcp_rn(__int_as_float(e << 23)) : 0.f;
            a[idx] = __nv_cvt_float_to_fp8(y[j] * inv, __NV_SATFINITE, __NV_E4M3);
        }
        return;
    }
    for (int block = warp(); block < C / 32; block += blockDim.x / 32) {
        int idx = r * C + block * 32 + lane();
        float y = Down ? swiglu(x[idx * 2], x[idx * 2 + 1], gamma[r]) : float(x[idx]);
        float m = warp_reduce<true>(fabsf(y));
        int e = min(254, int((__float_as_uint(m * (1.f / 448.f)) + 0x7fffff) >> 23));
        if (!lane()) scales[idx / 32] = e;
        float inv = e ? __frcp_rn(__int_as_float(e << 23)) : 0.f;
        a[idx] = __nv_cvt_float_to_fp8(y * inv, __NV_SATFINITE, __NV_E4M3);
    }
}

template <bool Down, bool Ahead = false>
__global__ void encode8(const B* x, const float* gamma, Byte* a, Byte* scales) {
    ready();
    encode_row8<Down, Ahead>(x, gamma, a, scales, blockIdx.x);
}

// Selection, grouping and the input encoding of a short step in one launch.
// The encoding reads nothing from the router, so blocks 1 to n encode
// while block 0 selects (a warp per token) and groups. Block 0 lets the
// expert products start once the job list they prefetch from is written.
template <bool MX, int Width>
__global__ void route(const float* logits, const float* bias, const B* x, const MoeScratch t, int n,
                      int* traffic) {
    asm volatile("griddepcontrol.wait;" ::: "memory");
    if (blockIdx.x) {
        asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
        if constexpr (MX)
            encode_row8<false>(x, t.gamma, t.a, t.sc, blockIdx.x - 1);
        else
            encode_row4<false>(x, t.gamma, t.max, t.a, t.sc, blockIdx.x - 1);
        return;
    }
    for (int row = warp(); row < n; row += blockDim.x / 32) select_row(logits, bias, t.ids, t.gamma, row);
    __threadfence();
    __syncthreads();
    group_rows<Width>(t.ids, t.groups, t.perm, n * 8, traffic);
    __threadfence();
    __syncthreads();
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
}

// Repack each 512-byte MMA tile once, in register order. The scale rail
// follows each tile's 16 rows, interleaving low and high halves.
template <bool MX> __global__ void reorder(Matrix w, Byte* buf, int steps, int tiles) {
    int tile = blockIdx.x * blockDim.x / 32 + warp();
    int row = tile / steps * 16;
    int u = tile % steps;
    int g = lane() / 4, l = lane() % 4;
    auto p = reinterpret_cast<const U*>(w.w) + ((row + g) * steps + u) * 8;
    int a = MX ? 2 * l : l, b = MX ? 2 * l + 1 : l + 4;
    reinterpret_cast<uint4*>(buf)[tile * 32 + lane()] = {p[a], p[a + 64 * steps], p[b], p[b + 64 * steps]};
    if (lane() < 16) {
        using Scale = std::conditional_t<MX, Byte, U>;
        int r = row + lane() / 2 + (lane() % 2) * 8;
        reinterpret_cast<Scale*>(buf + tiles * 512)[tile * 16 + lane()] =
            reinterpret_cast<const Scale*>(w.scale)[r * steps + u];
    }
}

#include "prompt.cuh"

// The same expert rows feed three adjacent 16-channel tiles in the
// prompt kernel. Keep narrow checks in the single-tile kernel.
inline bool prompt_tiles() {
    static int tile = setting("GB10_PREFILL_TILE", 1);
    if (tile != 1 && tile != 3) throw std::runtime_error("expected 1 or 3 prompt tiles");
    return tile == 3;
}

template <bool MX, bool Down, int Width, int Packed = 0>
__global__ void multiply(Matrix w, const int* jobs, const int* perm, const Byte* __restrict__ a,
                         const Byte* __restrict__ scales, const float* __restrict__ maxima,
                         B* __restrict__ out, unsigned warmth = 0, bool swap = false,
                         const Beacon beacon = {}) {
    // swap: blockIdx.x walks the jobs and blockIdx.y the tile groups, so
    // neighbouring blocks stream different experts. Each warp still owns
    // one output tile and the same k order.
    const int job_block = swap ? blockIdx.x : blockIdx.y;
    const int tile_block = swap ? blockIdx.y : blockIdx.x;
    constexpr int C = Down ? I : D;
    constexpr int Steps = C / (MX ? 32 : 64);
    constexpr int Chunks = Width / 8;
    using Scale = std::conditional_t<MX, Byte, U>;
    // The job list is two launches old when this grid can start early:
    // its predecessor's blocks have all passed ready(). The value only
    // picks what to prefetch. The products below read it after ready().
    if (warmth && !lane()) {
        int job = job_block;
        if (job < __ldcg(jobs)) {
            int e = min(max(__ldcg(jobs + 1 + job * 2) / MaxRows, 0), 127);
            int t = tile_block * (blockDim.x / 32) + warp();
            size_t first = size_t(e * (D / 16) + t) * Steps;
            if constexpr (MX && Packed) {
                warm(w.narrow + first * Packed * 16, Steps * Packed * 64, warmth);
                warm(w.scale + first * 16, Steps * 16, warmth / (Packed * 4));
            } else if constexpr (Packed) {
                warm(w.w + first * 512, Steps * 512, warmth);
                warm(w.narrow + size_t(e * (D / 16) + t) * (Steps - Steps / 4) * 16,
                     (Steps - Steps / 4) * 64, warmth / 8);
            } else {
                warm(w.w + first * 512, Steps * 512, warmth);
                warm(w.scale + first * 16 * sizeof(Scale), Steps * 16 * sizeof(Scale),
                     warmth / (512 / (16 * sizeof(Scale))));
            }
        }
    }
    ready();
    int idx = job_block;
    if (idx >= jobs[0]) return;
    int off = jobs[1 + idx * 2], live = jobs[2 + idx * 2], e = off / MaxRows;
    int g = lane() / 4, l = lane() % 4;
    int tile = tile_block * (blockDim.x / 32) + warp();
    int base = (e * (D / 16) + tile) * Steps;
    float acc[Chunks][4] = {};
    int src[Chunks];
#pragma unroll
    for (int j = 0; j < Chunks; j++) {
        int r = g + j * 8;
        src[j] = (r < live ? perm[off + r] : 0) / (Down ? 1 : 8);
    }
    if constexpr (!MX && Packed) {
        static_assert(Chunks == 1);
        const U* sf = w.narrow + (e * (D / 16) + tile) * (Steps - Steps / 4) * 16 + g * 2 + (l % 2);
        auto weight = reinterpret_cast<const uint4*>(w.w) + base * 32 + lane();
        auto data = reinterpret_cast<const U*>(a) + src[0] * Steps * 8 + l;
        auto side = reinterpret_cast<const U*>(scales) + src[0] * Steps;
#pragma unroll 1
        for (int i = 0; i < Steps / 4; i++) {
            U u = sf[i * 48], v = sf[i * 48 + 16], z = sf[i * 48 + 32];
            U levels[4] = {plain(u), plain(v), plain(z), fourth(u, v, z)};
#pragma unroll
            for (int k = 0; k < 4; k++) {
                int j = i * 4 + k;
                product<false>(acc[0], weight[j * 32], data[j * 8], data[j * 8 + 4], levels[k], side[j]);
            }
        }
#pragma unroll
        for (int j = Steps / 4 * 4; j < Steps; j++) {
            U scale = sf[(j - Steps / 4) * 16];
            product<false>(acc[0], weight[j * 32], data[j * 8], data[j * 8 + 4], scale, side[j]);
        }
    } else {
#pragma unroll 3
        for (int i = 0; i < Steps; i++) {
            uint4 weight;
            if constexpr (MX && Packed)
                weight = read_mx<Packed>(w.narrow, base + i);
            else
                weight = reinterpret_cast<const uint4*>(w.w)[(base + i) * 32 + lane()];
            int index = (base + i) * 16 + g * 2 + (l % 2);
            U sf = reinterpret_cast<const Scale*>(w.scale)[index];
#pragma unroll
            for (int j = 0; j < Chunks; j++) {
                int loc = src[j] * Steps + i;
                auto p = reinterpret_cast<const U*>(a) + loc * 8;
                U s = reinterpret_cast<const Scale*>(scales)[loc];
                product<MX>(acc[j], weight, p[MX ? l * 2 : l], p[MX ? l * 2 + 1 : l + 4], sf, s);
            }
        }
    }
#pragma unroll
    for (int j = 0; j < Chunks; j++) {
#pragma unroll
        for (int z = 0; z < 2; z++) {
            int r = j * 8 + 2 * l + z;
            if (r < live) {
                int slot = perm[off + r];
                float factor = MX ? 1.f : (maxima[slot / (Down ? 1 : 8)] * w.amax[e]) * w.factor;
                B* dst = out + slot * D + tile * 16 + g;
                dst[0] = B(acc[j][z] * factor);
                dst[8] = B(acc[j][z + 2] * factor);
            }
        }
    }
    // Counted back from the last block that has a job.
    if constexpr (Down && Width == 8) beacon.light((jobs[0] - idx) * gridDim.x - 1 - blockIdx.x);
}

__global__ void sum8(const B* __restrict__ x, B* __restrict__ y) {
    ready();
    int t = blockIdx.y, f = blockIdx.x * blockDim.x + threadIdx.x;
    float sum = 0;
#pragma unroll
    for (int r = 0; r < 8; r++) sum += float(x[(8 * t + r) * D + f]);
    y[t * D + f] = B(sum);
}

inline bool fuse_routes(const Device& d, int n) {
    return (fusion() & FuseRoutes) && n <= MaxCheck && d.trace.empty();
}

template <bool MX, int Width, int Packed = 0>
void execute(Device& d, const Experts& w, B* x, B* y, int n, MoeScratch& tmp) {
    auto& t = tmp;
    // Bytes of each warp's expert tile stream to request before ready().
    // The up stream is twice as long and gains from a deeper request, but
    // only while few warps are resident (GB10_UP_BLOCKS).
    static const unsigned warmth = setting("GB10_WARM_EXPERTS", 0);
    static const unsigned warmth_up = setting("GB10_WARM_UP", warmth);
    // Warps per block and grid order of the short-row expert products.
    static const int warps = setting("GB10_EXPERT_WARPS", 4);
    static const bool swap = setting("GB10_EXPERT_SWAP", 0) != 0;
    // Blocks per SM of the two products of a verification round.
    static const int limits[2] = {occupancy("GB10_UP_BLOCKS"), occupancy("GB10_DOWN_BLOCKS")};
    static const bool allowed = allow_shared(multiply<MX, false, Width, Packed>, limits[0]) &&
                                allow_shared(multiply<MX, true, Width, Packed>, limits[1]);
    (void)allowed;
    const int room[2] = {n <= MaxCheck ? limits[0] : 0, n <= MaxCheck ? limits[1] : 0};
    if (warps != 2 && warps != 4 && warps != 8) throw std::runtime_error("GB10_EXPERT_WARPS: 2, 4 or 8");
    int* traffic = t.traffic ? t.traffic + d.visit : nullptr;
    const bool fused = fuse_routes(d, n);
    const bool pieces = Width == 32 && prompt_tiles() && prompt_pieces();
    if (pieces)
        group_routes<PieceRows><<<1, 256, 0, d.s>>>(t.ids, t.groups, t.perm, n * 8, traffic);
    else if (fused)
        route<MX, Width><<<n + 1, 256, 0, d.s>>>(t.gate, w.bias, x, t, n, traffic);
    else
        group_routes<Width><<<1, 256, 0, d.s>>>(t.ids, t.groups, t.perm, n * 8, traffic);
    int njobs = std::min(n * 8, 128 + 8 * n / Width);
    dim3 order = swap ? dim3(njobs, D / 16 / warps) : dim3(D / 16 / warps, njobs);
    const bool ahead = (fusion() & EncodeAhead) && n <= MaxCheck;
    if (fused) {
    } else if (MX)
        (ahead ? encode8<false, true> : encode8<false>)<<<n, 256, 0, d.s>>>(x, t.gamma, t.a, t.sc);
    else
        encode4<false><<<n, 160, 0, d.s>>>(x, t.gamma, t.max, t.a, t.sc);
    if (pieces) {
        piece_products<MX>(d, w, t, n);
        sum8<<<dim3(D / 256, n), 256, 0, d.s>>>(t.out, y);
        return;
    }
    bool reuse = Width == 32 && prompt_tiles();
    if (reuse)
        prompt_mul<MX, false, 32, 3, false>(d, w.up, t, t.gu, {}, njobs, MX ? 2 : 4);
    else
        multiply<MX, false, Width, Packed><<<order, 32 * warps, room[0], d.s>>>(
            w.up, t.groups, t.perm, t.a, t.sc, t.max, t.gu, warmth_up, swap);
    if (MX)
        (ahead ? encode8<true, true> : encode8<true>)<<<8 * n, 256, 0, d.s>>>(t.gu, t.gamma, t.a, t.sc);
    else
        encode4<true><<<8 * n, 96, 0, d.s>>>(t.gu, t.gamma, t.max, t.a, t.sc);
    if (reuse)
        prompt_mul<MX, true, 32, 3, false>(d, w.down, t, t.out, {}, njobs, MX ? 2 : 4);
    else
        multiply<MX, true, Width, Packed><<<order, 32 * warps, room[1], d.s>>>(
            w.down, t.groups, t.perm, t.a, t.sc, t.max, t.out, warmth, swap, t.beacon);
    sum8<<<dim3(D / 256, n), 256, 0, d.s>>>(t.out, y);
}
} // namespace

void Experts::prepare(Device& d, Byte* tmp) {
    transport = mx ? setting("GB10_MX", 8) : (flag("GB10_SCALE6") ? 6 : 8);
    if (transport == 8) transport = 0;
    for (int side = 0; side < 2; side++) {
        auto& w = side ? down : up;
        int steps = (side ? I : D) / (mx ? 32 : 64);
        int tiles = 128 * (D / 16) * steps;
        if (mx)
            reorder<true><<<tiles / 8, 256, 0, d.s>>>(w, tmp, steps, tiles);
        else
            reorder<false><<<tiles / 8, 256, 0, d.s>>>(w, tmp, steps, tiles);
        GPU(cudaMemcpyAsync(const_cast<Byte*>(w.w), tmp, tiles * 512, cudaMemcpyDeviceToDevice, d.s));
        GPU(cudaMemcpyAsync(const_cast<Byte*>(w.scale), tmp + tiles * 512, tiles * (mx ? 16 : 64),
                            cudaMemcpyDeviceToDevice, d.s));
        pack_transport(d, w, mx, transport, tiles, steps);
    }
}

MoeScratch::MoeScratch(Pool& p) {
    traffic = flag("GB10_TRAFFIC") ? p.get<int>(48) : nullptr;
    gu = p.get<B>(MaxRows * 8 * D);
    out = p.get<B>(MaxRows * 8 * D);
    gate = p.get<float>(MaxRows * 128);
    gamma = p.get<float>(MaxRows * 8);
    max = p.get<float>(MaxRows * 8);
    ids = p.get<int>(MaxRows * 8);
    groups = p.get<int>(1 + 2 * (MaxRows + 128));
    perm = p.get<int>(MaxRows * 128);
    a = p.get<Byte>(MaxRows * 8 * I);
    sc = p.get<Byte>(MaxRows * 8 * I / 16);
    if (prompt_pieces()) {
        max2 = p.get<float>(MaxRows * 8);
        a2 = p.get<Byte>(MaxRows * 8 * I);
        sc2 = p.get<Byte>(MaxRows * 8 * I / 16);
    }
}

void MoeScratch::run(Device& d, const Experts& w, B* x, B* y, int n) {
    Linear router{w.router, 128, D};
    router.plane = w.router_plane;
    router.run(d, x, n, gate, true);
    d.probe("router_logits", gate, n * 128);
    if (!fuse_routes(d, n)) select8<<<n, 32, 0, d.s>>>(gate, w.bias, ids, gamma);
    d.probe("experts", ids, n * 8);
    d.probe("expert_weights", gamma, n * 8);
    if (w.mx) {
        if (n > 256)
            execute<true, 32>(d, w, x, y, n, *this);
        else if (n <= MaxCheck && w.transport == 6)
            execute<true, 8, 6>(d, w, x, y, n, *this);
        else if (n <= MaxCheck && w.transport == 5)
            execute<true, 8, 5>(d, w, x, y, n, *this);
        else
            execute<true, 8>(d, w, x, y, n, *this);
    } else {
        if (n > 256)
            execute<false, 32>(d, w, x, y, n, *this);
        else if (n <= MaxCheck && w.transport == 6)
            execute<false, 8, 6>(d, w, x, y, n, *this);
        else
            execute<false, 8>(d, w, x, y, n, *this);
    }
}
