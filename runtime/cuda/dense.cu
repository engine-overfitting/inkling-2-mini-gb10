#include "base.cuh"
#include "compact.cuh"
#include "planes.cuh"

namespace {
#include "guard.cuh"

// Pack a 16 x 16 tile for a warp in MMA operand order. Each lane reads
// two row pairs from the same two rows eight apart, at columns +0 and +8.
template <bool Q8> __global__ void pack_tiles(const B* w, Byte* out, const float* scale, int k, int n) {
    const int tile = blockIdx.x * blockDim.x / 32 + warp();
    int row = tile / (k / 16) * 16 + lane() / 4;
    int col = tile % (k / 16) * 16 + 2 * (lane() % 4);
    uint4 v;
#pragma unroll
    for (int i = 0; i < 4; i++) {
        int r = row + (i % 2) * 8, c = col + (i / 2) * 8;
        U p = r < n ? *reinterpret_cast<const U*>(w + r * k + c) : 0;
        if (Q8) {
            auto f = widen(p);
            float inv = r < n ? 1.f / scale[r] : 0.f;
            p = (__float2int_rn(f.x * inv) & 255) | ((__float2int_rn(f.y * inv) & 255) << 8);
        }
        reinterpret_cast<U*>(&v)[i] = p;
    }
    const int dest = tile * 32 + lane();
    if (Q8)
        reinterpret_cast<uint2*>(out)[dest] = {v.x | (v.y << 16), v.z | (v.w << 16)};
    else
        reinterpret_cast<uint4*>(out)[dest] = v;
}

__global__ void row_scale(const B* w, float* scale, int k) {
    float a = 0;
    for (int i = threadIdx.x; i < k; i += blockDim.x) a = fmaxf(a, fabsf(float(w[blockIdx.x * k + i])));
    a = reduce<true>(a);
    if (!threadIdx.x) scale[blockIdx.x] = fmaxf(a / 127.f, 1e-30f);
}

DEV U i8pair(U x) {
    return bpair(int8_t(x), int8_t(x >> 8));
}

template <typename Out, bool Q8, bool Plane = false, bool Guarded = false>
__global__ void narrow(const Byte* __restrict__ pack, const float* __restrict__ scale,
                       const B* __restrict__ x, Out* __restrict__ y, int m, int n, int k, int stride,
                       const U* codes = nullptr, const float* radius = nullptr,
                       const float2* cut = nullptr) {
    ready();
    const int tile = blockIdx.x * blockDim.x / 32 + warp();
    if (tile * 16 >= n) return;
    int g = lane() / 4, l = lane() % 4;
    if constexpr (Guarded) {
        if (!keep_tile(y, radius, cut, tile, m)) {
#pragma unroll
            for (int j = 0; j < 4; j++) {
                int r = tile * 16 + lane() % 16;
                int row = blockIdx.y * 8 + lane() / 16 + j * 2;
                if (row < m) y[row * n + r] = -CUDART_INF_F;
            }
            return;
        }
    }
    int t = blockIdx.y * 8 + g;
    const U* b = reinterpret_cast<const U*>(x + (t < m ? t : 0) * stride) + l;
    float c[4] = {};
#pragma unroll 4
    for (int i = 0; i < k / 16; i++) {
        int index = (tile * (k / 16) + i) * 32 + lane();
        uint4 a;
        if (Q8) {
            uint2 v = reinterpret_cast<const uint2*>(pack)[index];
            a = {i8pair(v.x), i8pair(v.x >> 16), i8pair(v.y), i8pair(v.y >> 16)};
        } else if (Plane)
            a = plane(codes, pack, tile * (k / 16) + i, div_up(n, 16) * (k / 16));
        else
            a = reinterpret_cast<const uint4*>(pack)[index];
        mma16(c, a.x, a.y, a.z, a.w, b[8 * i], b[8 * i + 4]);
    }
#pragma unroll
    for (int j = 0; j < 4; j++) {
        int r = tile * 16 + g + (j / 2) * 8;
        int a = blockIdx.y * 8 + 2 * l + j % 2;
        if (a < m) y[a * n + r] = Out(Q8 ? c[j] * scale[r] : c[j]);
    }
}

template <class Out, bool Q8, int Splits>
DEV void finish(int tile, float* c, const float* scale, Out* y, int m, int n) {
    int g = lane() / 4, l = lane() % 4;
    __shared__ float4 partial[Splits - 1][32];
    if (warp()) partial[warp() - 1][lane()] = {c[0], c[1], c[2], c[3]};
    __syncthreads();
    if (warp()) return;
#pragma unroll
    for (int j = 0; j < Splits - 1; j++) {
        float4 p = partial[j][lane()];
        c[0] += p.x;
        c[1] += p.y;
        c[2] += p.z;
        c[3] += p.w;
    }
#pragma unroll
    for (int j = 0; j < 4; j++) {
        int r = tile * 16 + g + (j / 2) * 8;
        int a = blockIdx.y * 8 + 2 * l + j % 2;
        if (a < m && r < n) y[a * n + r] = Out(Q8 ? c[j] * scale[r] : c[j]);
    }
}

template <class Out, int Bits, int Splits>
__global__ void compact_single(Linear op, const B* x, Out* y, int m, int stride, unsigned warmth,
                               const Beacon beacon) {
    warm_tile<Bits>(op, blockIdx.x, warmth);
    ready();
    float c[4] = {};
    compact_dot<Bits, Splits>(op, blockIdx.x, x, m, stride, c);
    finish<Out, false, Splits>(blockIdx.x, c, nullptr, y, m, op.n);
    if (!blockIdx.y) beacon.light(blockIdx.x);
}

// For a short preset of rows, even 3072 output features give only
// 192 independent MMA tiles. Split K inside a block, keeping all
// reductions in shared memory. The vocabulary matrix has enough work
// on its own and stays on the one-warp path.
template <class Out, bool Q8, int Splits, bool Plane = false>
DEV void fragment_k(const Byte* __restrict__ pack, const float* __restrict__ scale, const B* __restrict__ x,
                    Out* __restrict__ y, int m, int n, int k, int stride, int tile,
                    const U* codes = nullptr) {
    int g = lane() / 4, l = lane() % 4;
    int t = blockIdx.y * 8 + g;
    const U* b = reinterpret_cast<const U*>(x + (t < m ? t : 0) * stride) + l;
    float c[4] = {};
    int steps = k / 16;
#pragma unroll 3
    for (int i = warp(); i < steps; i += Splits) {
        int index = (tile * steps + i) * 32 + lane();
        uint4 a;
        if (Q8) {
            uint2 v = reinterpret_cast<const uint2*>(pack)[index];
            a = {i8pair(v.x), i8pair(v.x >> 16), i8pair(v.y), i8pair(v.y >> 16)};
        } else if (Plane)
            a = plane(codes, pack, tile * steps + i, div_up(n, 16) * steps);
        else
            a = reinterpret_cast<const uint4*>(pack)[index];
        mma16(c, a.x, a.y, a.z, a.w, b[8 * i], b[8 * i + 4]);
    }
    finish<Out, Q8, Splits>(tile, c, scale, y, m, n);
}

template <class Out, bool Q8, int Splits>
__global__ void split_k(const Byte* w, const float* s, const B* x, Out* y, int m, int n, int k,
                        int stride) {
    ready();
    fragment_k<Out, Q8, Splits>(w, s, x, y, m, n, k, stride, blockIdx.x);
}

template <class Out, int Splits>
__global__ void plane_k(const Linear op, const B* x, Out* y, int m, int stride) {
    ready();
    fragment_k<Out, false, Splits, true>(op.pack, nullptr, x, y, m, op.n, op.k, stride, blockIdx.x,
                                         op.plane);
}

struct List {
    Product group[8];
    int offsets[8];
    int count;
    unsigned warmth;
    Beacon beacon;
};

template <int Bits, int Splits> __global__ void many(const __grid_constant__ List list, int m) {
    int tile = blockIdx.x;
    int idx = 0;
#pragma unroll
    for (int j = 1; j < 8; j++)
        if (tile >= list.offsets[j]) idx = j;
    auto& a = list.group[idx];
    tile -= list.offsets[idx];
    if constexpr (Bits >= 4 && Bits <= 6) warm_tile<Bits>(a.op, tile, list.warmth);
    ready();
    if constexpr (Bits >= 4 && Bits <= 6) {
        float c[4] = {};
        compact_dot<Bits, Splits>(a.op, tile, a.x, m, D, c);
        finish<B, false, Splits>(tile, c, nullptr, a.y, m, a.op.n);
    } else
        fragment_k<B, Bits == 8, Splits, Bits == 12>(a.op.pack, a.op.scale, a.x, a.y, m, a.op.n, D, D, tile,
                                                     a.op.plane);
    if (!blockIdx.y) list.beacon.light(blockIdx.x);
}

// Small output layers need finer parallelism than a tensor-core tile.
// Stream a single row across a block, sharing weights across queries.
// With planes, 256 neighbouring weights of a row form one tile of planes.cuh.
template <class T, bool Planes = false>
DEV void row_products(const B* w, const B* x, T* out, int m, int n, int k, int stride,
                      const U* codes = nullptr) {
    int r = blockIdx.x;
    int first = blockIdx.y * 8;
    float acc[8] = {};
    for (int u = threadIdx.x; u < k / 8; u += blockDim.x) {
        uint4 a;
        if constexpr (Planes) {
            int tile = (r * (k / 8) + u) / 32;
            a = thin_value(thin_load(codes, tile, n * (k / 256)), reinterpret_cast<const uint4*>(w), tile);
        } else
            a = reinterpret_cast<const uint4*>(w + r * k)[u];
#pragma unroll
        for (int i = 0; i < 8; i++) {
            if (first + i < m) {
                uint4 b = reinterpret_cast<const uint4*>(x + (first + i) * stride)[u];
#pragma unroll
                for (int j = 0; j < 4; j++) {
                    float2 p = widen(reinterpret_cast<U*>(&a)[j]);
                    float2 q = widen(reinterpret_cast<U*>(&b)[j]);
                    acc[i] += p.x * q.x + p.y * q.y;
                }
            }
        }
    }
    __shared__ float sh[8][8];
#pragma unroll
    for (int i = 0; i < 8; i++) {
        float s = warp_reduce(acc[i]);
        if (!lane()) sh[i][warp()] = s;
    }
    __syncthreads();
    if (threadIdx.x < 64) {
        int row = threadIdx.x / 8;
        float total = sh[row][threadIdx.x % 8];
#pragma unroll
        for (int d = 4; d; d /= 2) total += __shfl_xor_sync(~0u, total, d);
        if (lane() % 8 == 0 && first + row < m) out[(first + row) * n + r] = T(total);
    }
}

template <class T>
__global__ void few_rows(const B* w, const B* x, T* out, int m, int n, int k, int stride, unsigned warmth) {
    if (!threadIdx.x && !blockIdx.y) warm(w + size_t(blockIdx.x) * k, k * 2, warmth);
    ready();
    row_products(w, x, out, m, n, k, stride);
}

DEV void warm_planes(const U* codes, int r, int n, int k, unsigned warmth) {
    int tiles = k / 256;
    warm(codes + r * tiles * 96, tiles * 384, warmth);
    warm(codes + n * tiles * 96 + r * tiles, tiles * 4, warmth);
}

template <class T>
__global__ void few_rows(const B* w, const U* codes, const B* x, T* out, int m, int n, int k, int stride,
                         unsigned warmth) {
    if (!threadIdx.x && !blockIdx.y) warm_planes(codes, blockIdx.x, n, k, warmth);
    ready();
    row_products<T, true>(w, x, out, m, n, k, stride, codes);
}

// Three BF16 products of one shape in one launch. Stream j is the single
// launch for product j, block for block.
struct Rows3 {
    const B *w[3], *x[3];
    B* y[3];
    const U* codes[3];
};

template <bool Planes>
__global__ void few_rows3(const __grid_constant__ Rows3 p, int m, int n, int k, int stride,
                          unsigned warmth) {
    int j = blockIdx.z;
    if (!threadIdx.x && !blockIdx.y) {
        if (Planes)
            warm_planes(p.codes[j], blockIdx.x, n, k, warmth);
        else
            warm(p.w[j] + size_t(blockIdx.x) * k, k * 2, warmth);
    }
    ready();
    row_products<B, Planes>(p.w[j], p.x[j], p.y[j], m, n, k, stride, p.codes[j]);
}

// Bytes of each dense weight tile (or BF16 row) to request before ready().
inline unsigned warmth() {
    static const unsigned bytes = setting("GB10_WARM", 0);
    return bytes;
}

template <class Out>
void small(Device& d, const Linear& l, const B* x, int m, Out* y, int stride, const Beacon& beacon) {
    if (!l.pack && l.plane) {
        few_rows<<<dim3(l.n, div_up(m, 8)), 256, 0, d.s>>>(l.weight, l.plane, x, y, m, l.n, l.k, stride,
                                                           warmth());
        return;
    }
    if (!l.pack) {
        few_rows<<<dim3(l.n, div_up(m, 8)), 256, 0, d.s>>>(l.weight, x, y, m, l.n, l.k, stride, warmth());
        return;
    }
    static const int splits = setting("GB10_SPLITS", 8);
    if (l.plane) {
        dim3 grid(div_up(l.n, 16), div_up(m, 8));
        if (l.n > 8192) {
            grid.x = div_up(l.n, 64);
            narrow<Out, false, true>
                <<<grid, 128, 0, d.s>>>(l.pack, nullptr, x, y, m, l.n, l.k, stride, l.plane);
        } else if (splits == 4)
            plane_k<Out, 4><<<grid, 128, 0, d.s>>>(l, x, y, m, stride);
        else if (splits == 2)
            plane_k<Out, 2><<<grid, 64, 0, d.s>>>(l, x, y, m, stride);
        else if (splits == 1 && l.n % 16 == 0) {
            grid.x = div_up(l.n, 64);
            narrow<Out, false, true>
                <<<grid, 128, 0, d.s>>>(l.pack, nullptr, x, y, m, l.n, l.k, stride, l.plane);
        } else
            plane_k<Out, 8><<<grid, 256, 0, d.s>>>(l, x, y, m, stride);
        return;
    }
    if (l.group_scale) {
        dim3 grid(div_up(l.n, 16), div_up(m, 8));
        int group = l.n > 8192 ? 2 : (splits == 4 ? 4 : 8);
#define COMPACT(P)                                                                                         \
    if (l.bits == 4)                                                                                       \
        compact_single<Out, 4, P><<<grid, 32 * P, 0, d.s>>>(l, x, y, m, stride, warmth(), beacon);         \
    else if (l.bits == 5)                                                                                  \
        compact_single<Out, 5, P><<<grid, 32 * P, 0, d.s>>>(l, x, y, m, stride, warmth(), beacon);         \
    else                                                                                                   \
        compact_single<Out, 6, P><<<grid, 32 * P, 0, d.s>>>(l, x, y, m, stride, warmth(), beacon)
        if (group == 2) {
            COMPACT(2);
        } else if (group == 4) {
            COMPACT(4);
        } else {
            COMPACT(8);
        }
#undef COMPACT
        return;
    }
    if ((splits > 1 && l.n <= 8192) || l.n % 16) {
        dim3 grid(div_up(l.n, 16), div_up(m, 8));
#define CALL(P)                                                                                            \
    if (l.scale) {                                                                                         \
        split_k<Out, true, P><<<grid, 32 * P, 0, d.s>>>(l.pack, l.scale, x, y, m, l.n, l.k, stride);       \
    } else {                                                                                               \
        split_k<Out, false, P><<<grid, 32 * P, 0, d.s>>>(l.pack, nullptr, x, y, m, l.n, l.k, stride);      \
    }
        if (splits == 2) {
            CALL(2)
        } else if (splits == 4) {
            CALL(4)
        } else {
            CALL(8)
        }
#undef CALL
        return;
    }
    dim3 grid(div_up(l.n, 64), div_up(m, 8));
    if (l.scale)
        narrow<Out, true><<<grid, 128, 0, d.s>>>(l.pack, l.scale, x, y, m, l.n, l.k, stride);
    else
        narrow<Out, false><<<grid, 128, 0, d.s>>>(l.pack, nullptr, x, y, m, l.n, l.k, stride);
}
} // namespace

void Guard::init(Device& d, Linear head) {
    exact = head;
    if (!head.pack || (head.bits != 16 && head.bits != 12)) exact.prepare(d, 16);
    proxy = head;
    proxy.prepare(d, 4);
    radius = d.pool.get<float>(Padded);
    choices = d.pool.get<int>(MaxCheck * 256);
    cut = d.pool.get<float2>(MaxCheck);
    bounds_for_head<<<Padded, 256, 0, d.s>>>(proxy, radius);
}

void Guard::search(Device& d, const B* x, int n, float* logits) {
    proxy.run(d, x, n, logits, true);
    choose_centers<<<dim3(256, n), 256, 0, d.s>>>(logits, choices);
    lower_bound<<<n, 256, 0, d.s>>>(exact.weight, x, choices, logits, cut);
    dim3 grid(Padded / 64, div_up(n, 8));
    if (exact.plane)
        narrow<float, false, true, true><<<grid, 128, 0, d.s>>>(exact.pack, nullptr, x, logits, n, Padded,
                                                                D, D, exact.plane, radius, cut);
    else
        narrow<float, false, false, true>
            <<<grid, 128, 0, d.s>>>(exact.pack, nullptr, x, logits, n, Padded, D, D, nullptr, radius, cut);
}

void Linear::prepare(Device& d, int format) {
    bits = format;
    scale = nullptr;
    group_scale = nullptr;
    plane = nullptr;
    pack = nullptr;
    if (bits == 4) return encode_compact<4>(d, *this);
    if (bits == 5) return encode_compact<5>(d, *this);
    if (bits == 6) return encode_compact<6>(d, *this);
    if (bits != 16 && bits != 12 && bits != 8 && bits != 0)
        throw std::runtime_error("invalid dense precision");
    if (!bits || k % 16 || !weight) return;
    int padded = div_up(n, 16) * 16;
    Byte* p = d.pool.get<Byte>(size_t(padded) * k * (bits == 8 ? 1 : 2));
    pack = p;
    int tiles = padded / 16 * (k / 16);
    if (tiles % 4) throw std::runtime_error("invalid dense tile count");
    if (bits == 8) {
        float* s = d.pool.get<float>(n);
        scale = s;
        row_scale<<<n, 256, 0, d.s>>>(weight, s, k);
        pack_tiles<true><<<tiles / 4, 128, 0, d.s>>>(weight, p, s, k, n);
    } else
        pack_tiles<false><<<tiles / 4, 128, 0, d.s>>>(weight, p, nullptr, k, n);
    if (bits == 12) {
        auto dest = d.pool.get<U>(size_t(tiles) * 97);
        pack_plane<<<tiles / 4, 128, 0, d.s>>>(reinterpret_cast<const uint4*>(p), dest);
        plane = dest;
    }
}

void Linear::thin(Device& d) {
    int tiles = n * (k / 16) / 16;
    if (n % 16 || k % 64 || tiles % 4) throw std::runtime_error("no planes for this shape");
    auto dest = d.pool.get<U>(size_t(tiles) * 97);
    auto source = pack ? static_cast<const void*>(pack) : weight;
    pack_plane<<<tiles / 4, 128, 0, d.s>>>(static_cast<const uint4*>(source), dest);
    plane = dest;
}

bool rows3(Device& d, const Linear* const* ops, const B* const* x, B* const* y, int m) {
    const Linear& a = *ops[0];
    for (int j = 0; j < 3; j++) {
        const Linear& b = *ops[j];
        if (b.pack || b.n != a.n || b.k != a.k || !(b.n <= 256 && b.k >= 256)) return false;
    }
    if (m > MaxCheck) return false;
    Rows3 p{{ops[0]->weight, ops[1]->weight, ops[2]->weight},
            {x[0], x[1], x[2]},
            {y[0], y[1], y[2]},
            {ops[0]->plane, ops[1]->plane, ops[2]->plane}};
    (a.plane ? few_rows3<true> : few_rows3<false>)<<<dim3(a.n, div_up(m, 8), 3), 256, 0, d.s>>>(
        p, m, a.n, a.k, a.k, warmth());
    return true;
}

void Linear::run(Device& d, const B* x, int m, void* y, bool fp32, int stride, const Beacon* beacon) const {
    if (!stride) stride = k;
    if ((pack || (n <= 256 && k >= 256)) && m <= MaxCheck) {
        if (fp32)
            small(d, *this, x, m, (float*)y, stride, beacon ? *beacon : Beacon{});
        else
            small(d, *this, x, m, (B*)y, stride, beacon ? *beacon : Beacon{});
        return;
    }
    float one = 1.f, zero = 0.f;
    GPU(cublasGemmEx(d.blas, CUBLAS_OP_T, CUBLAS_OP_N, n, m, k, &one, weight, CUDA_R_16BF, k, x,
                     CUDA_R_16BF, stride, &zero, y, fp32 ? CUDA_R_32F : CUDA_R_16BF, n, CUBLAS_COMPUTE_32F,
                     CUBLAS_GEMM_DEFAULT));
}

void parallel(Device& d, int n, std::initializer_list<Product> products, const Beacon& beacon) {
    static int split = setting("GB10_GROUP", 4);
    int bits = products.begin()->op.bits;
    bool fuse = split && n <= MaxCheck && products.size() <= 8;
    for (auto& p : products)
        if (!p.op.pack || p.op.k != D || p.op.bits != bits) fuse = false;
    if (!fuse) {
        for (auto& p : products) p.op.run(d, p.x, n, p.y);
        return;
    }
    List list{};
    list.warmth = warmth();
    list.beacon = beacon;
    int tiles = 0;
    for (auto& p : products) {
        list.offsets[list.count] = tiles;
        list.group[list.count++] = p;
        tiles += div_up(p.op.n, 16);
    }
    for (int j = list.count; j < 8; j++) list.offsets[j] = tiles;
    dim3 grid(tiles, div_up(n, 8));
#define BUNDLE(BITS)                                                                                       \
    if (split == 4)                                                                                        \
        many<BITS, 4><<<grid, 128, 0, d.s>>>(list, n);                                                     \
    else                                                                                                   \
        many<BITS, 8><<<grid, 256, 0, d.s>>>(list, n)
    switch (bits) {
        case 4:
            BUNDLE(4);
            break;
        case 5:
            BUNDLE(5);
            break;
        case 6:
            BUNDLE(6);
            break;
        case 8:
            BUNDLE(8);
            break;
        case 12:
            BUNDLE(12);
            break;
        case 16:
            BUNDLE(16);
            break;
    }
#undef BUNDLE
}
