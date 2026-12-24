#pragma once
#include <cuda_runtime.h>
#include <math_constants.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_fp4.h>
#include <cublas_v2.h>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <vector>
#include <algorithm>
#include <cstdint>
#include <cstring>

using B = __nv_bfloat16;
using U = unsigned;
using Byte = unsigned char;
using F8 = __nv_fp8_e4m3;
constexpr int D = 2304, Q = 3072, K = 1024, I = 1152, V = 200058, Padded = 201024;
constexpr int Window = 1024, MaxRows = 4096, Ring = 8192, History = 64, Context = 1048576;
constexpr int MaxCheck = 16;
static_assert(Ring >= MaxRows + 2048 && History > MaxCheck + 3);

inline void check(cudaError_t e, const char* what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}

inline void check(cublasStatus_t e, const char* what) {
    if (e != CUBLAS_STATUS_SUCCESS)
        throw std::runtime_error(std::string(what) + ": " + cublasGetStatusString(e));
}

#define GPU(x) check((x), #x)
#define DEV __device__ __forceinline__

// A verification graph may start a listed kernel (see early.cuh) while its
// predecessor drains. Every block waits here for all earlier grids before
// touching any data they produce, then lets its own successor launch.
// Outside such an edge both instructions return immediately.
DEV void ready() {
    asm volatile("griddepcontrol.wait;" ::: "memory");
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
}

// ready() for the end of a block. A grid whose inputs were complete before
// its predecessor passed ready() runs beside that predecessor. It still
// waits for it before it finishes, so later grids see both.
DEV void settled() {
    asm volatile("griddepcontrol.wait;" ::: "memory");
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
}

// Ask L2 for up to `limit` bytes of immutable data from `p` on, rounded out
// to 16-byte bounds. Issued before ready() it overlaps a weight stream with
// a latency-bound predecessor. Nothing reads the result directly.
DEV void warm(const void* p, unsigned bytes, unsigned limit) {
    bytes = min(bytes, limit);
    if (!bytes) return;
    auto a = reinterpret_cast<uintptr_t>(p);
    auto lo = a & ~uintptr_t(15), hi = (a + bytes + 15) & ~uintptr_t(15);
    asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" ::"l"(lo), "r"(unsigned(hi - lo)) : "memory");
}

inline bool flag(const char* name) {
    const char* p = std::getenv(name);
    return p && std::strcmp(p, "0") != 0;
}

inline int setting(const char* name, int fallback) {
    const char* p = std::getenv(name);
    return p ? std::stoi(p) : fallback;
}

// An unused shared memory request that limits how many blocks of a kernel
// one SM holds at a time, and with it how many bytes the resident warps ask
// L2 for at once (warm). 0 leaves the limit to the register file.
inline int occupancy(const char* name, int fallback = 0) {
    int blocks = setting(name, fallback);
    if (blocks < 0 || blocks > 12) throw std::runtime_error(std::string(name) + ": 0 to 12");
    // sm_121 has 100 KiB of shared memory per SM, at most 99 KiB per block.
    return blocks ? std::min((100 * 1024 / blocks) & ~1023, 99 * 1024) : 0;
}

// Requests above 48 KiB need the kernel's consent before its first launch.
template <class F> bool allow_shared(F* kernel, int bytes) {
    if (bytes)
        GPU(cudaFuncSetAttribute(reinterpret_cast<const void*>(kernel),
                                 cudaFuncAttributeMaxDynamicSharedMemorySize, bytes));
    return true;
}

inline int tighten() {
    static const int flags = setting("GB10_TIGHT", 0);
    return flags;
}

// Fused launches of the verification graph (GB10_FUSE, a bit mask; rows
// up to MaxCheck). Each such kernel performs the products, sums, roundings
// and reduction trees of the launches it replaces, in their order. Only the
// number of launches and what may overlap changes.
enum Fusion {
    FuseAttended = 1, // attention-side convolution inside the MoE-side mix
    FuseVisit = 2,    // block update, all mixes, messages and their norms
    FuseBias = 4,     // query preparation with the relative-position product
    FuseLate = 8,     // key and value preparation beside the query kernel
    FuseRoutes = 16,  // select, group and encode in one launch
    FuseGates = 32,   // gate kernel applies the blend, settle() normalizes
    // The remaining bits leave the launches as they are.
    ThinRows = 64,      // controller and router weights through 12-bit lossless planes
    WarmOperands = 128, // mixes and query preparation request immutable operands early
    EncodeAhead = 256,  // eight-bit encoders issue every load before their first store
    EncodeDrained = 512 // the second encoder starts after the up product has drained
};

inline int fusion() {
    static const int bits = setting("GB10_FUSE", 0);
    return bits;
}

template <class T> __host__ __device__ constexpr T div_up(T x, T n) {
    return (x + n - 1) / n;
}

struct Pool {
    std::vector<void*> chunks;
    size_t bytes = 0;
    Pool() = default;
    Pool(const Pool&) = delete;

    template <class T> T* get(size_t n) {
        T* p;
        GPU(cudaMalloc(&p, n * sizeof(T)));
        chunks.push_back(p);
        bytes += n * sizeof(T);
        return p;
    }

    ~Pool() {
        for (auto p : chunks) cudaFree(p);
    }
};

struct Device {
    Pool pool;
    cudaStream_t s{};
    cublasHandle_t blas{};
    std::string trace;
    int visit = 0;

    Device() {
        // How the host waits for the device: cudaDeviceSchedule* flags,
        // 0 auto, 1 spin, 2 yield, 4 block. Set before the first CUDA call.
        int wait = setting("GB10_SYNC", 0);
        if (wait) GPU(cudaSetDeviceFlags(wait));
        cudaDeviceProp p;
        GPU(cudaGetDeviceProperties(&p, 0));
        if (p.major != 12 || p.minor != 1) throw std::runtime_error("expected sm_121");
        GPU(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
        GPU(cublasCreate(&blas));
        GPU(cublasSetStream(blas, s));
        GPU(cublasSetMathMode(blas, CUBLAS_MATH_DISALLOW_REDUCED_PRECISION_REDUCTION));
        auto work = pool.get<char>(32 << 20);
        GPU(cublasSetWorkspace(blas, work, 32 << 20));
    }

    void sync() {
        GPU(cudaGetLastError());
        GPU(cudaStreamSynchronize(s));
    }

    ~Device() {
        if (blas) cublasDestroy(blas);
        if (s) cudaStreamDestroy(s);
    }

    template <typename T> void probe(const std::string& name, T* ptr, int count) {
        if (trace.empty()) return;
        std::vector<char> a(count * sizeof(T));
        GPU(cudaMemcpyAsync(a.data(), ptr, a.size(), cudaMemcpyDeviceToHost, s));
        sync();
        auto path = trace + "/" + std::to_string(visit) + "-" + name + "-" +
                    (sizeof(T) == 2                  ? "Bf16"
                     : (std::is_same<T, int>::value) ? "I32"
                                                     : "F32");
        FILE* f = fopen(path.c_str(), "wb");
        if (!f) throw std::runtime_error(path);
        bool ok = fwrite(a.data(), 1, a.size(), f) == a.size();
        if (fclose(f) || !ok) throw std::runtime_error("probe write failed");
        if (auto root = std::getenv("GB10_FORCE")) {
            std::string leaf = trace.substr(trace.rfind('/') + 1);
            auto ref = std::string(root) + "/" + leaf + path.substr(trace.size());
            auto input = fopen(ref.c_str(), "rb");
            if (!input) throw std::runtime_error("missing teacher tensor " + ref);
            bool read = fread(a.data(), 1, a.size(), input) == a.size() && fgetc(input) == EOF;
            fclose(input);
            if (!read) throw std::runtime_error("teacher shape mismatch " + ref);
            GPU(cudaMemcpyAsync(ptr, a.data(), a.size(), cudaMemcpyHostToDevice, s));
            sync();
        }
    }
};

DEV float sq(float x) {
    return x * x;
}

DEV float sig(float x) {
    return 1.f / (1.f + __expf(-x));
}

DEV float schnorm(float s) {
    return rsqrtf(s + 1e-6f);
}

DEV int lane() {
    return threadIdx.x % 32;
}

DEV int warp() {
    return threadIdx.x / 32;
}

template <bool Max = false> DEV float combine(float x, float y) {
    return Max ? fmaxf(x, y) : x + y;
}

template <bool Max = false> DEV float warp_reduce(float v) {
#pragma unroll
    for (int d = 16; d; d /= 2) v = combine<Max>(v, __shfl_xor_sync(~0u, v, d));
    return v;
}

template <bool Max = false> DEV float reduce(float v) {
    __shared__ float buf[32];
    v = warp_reduce<Max>(v);
    __syncthreads();
    if (!lane()) buf[warp()] = v;
    __syncthreads();
    float a = lane() < blockDim.x / 32 ? buf[lane()] : (Max ? -CUDART_INF_F : 0.f);
    return warp_reduce<Max>(a);
}

DEV float tanh_fast(float x) {
    float y;
    asm("tanh.approx.f32 %0,%1;" : "=f"(y) : "f"(x));
    return y;
}

DEV unsigned bpair(float a, float b) {
    auto pair = __floats2bfloat162_rn(a, b);
    return reinterpret_cast<unsigned&>(pair);
}

DEV float2 widen(unsigned pair) {
    return __bfloat1622float2(reinterpret_cast<__nv_bfloat162&>(pair));
}

DEV void mma16(float* c, U a0, U a1, U a2, U a3, U b0, U b1) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

struct Linear {
    const B* weight = nullptr;
    int n = 0, k = 0;
    const Byte* pack = nullptr;
    const float* scale = nullptr;
    int bits = 0;
    const B* group_scale = nullptr;
    const U* plane = nullptr;
    void prepare(Device& d, int format = 8);
    // Adds lossless planes of the weights, tile by tile in their present order.
    void thin(Device& d);
    void run(Device& d, const B* x, int m, void* y, bool fp32 = false, int stride = 0,
             const struct Beacon* beacon = nullptr) const;
};

// Tells the herald (herald.cuh) how far a verification graph has come.
struct Beacon {
    int* progress = nullptr;
    int stage = 0;
    int at = 0; // the block that reports when it has finished

    DEV void light(int block) const {
        if (progress && block == at && !threadIdx.x) *const_cast<volatile int*>(progress) = stage;
    }
};

// Immutable bytes that the herald requests.
struct Span {
    const Byte* p;
    unsigned bytes;
};

struct Product {
    Linear op;
    const B* x;
    B* y;
};

void parallel(Device&, int, std::initializer_list<Product>, const Beacon& beacon = {});
// Three BF16 products of the same small shape in one launch, if they fit.
bool rows3(Device&, const Linear* const* ops, const B* const* x, B* const* y, int m);

struct Matrix {
    const Byte *w, *scale;
    const float* amax;
    float factor;
    const U* narrow = nullptr;
};

struct Experts {
    void prepare(Device&, Byte*);
    Matrix up, down;
    const B* router;
    const U* router_plane = nullptr;
    const float* bias;
    bool mx;
    int transport = 0;
};

struct MoeScratch {
    B *gu, *out;
    float *gate, *gamma, *max;
    Byte *a, *sc;
    int *ids, *groups, *perm, *traffic;
    // Inputs of the down products, apart from those of the up products when
    // a prompt step encodes them in pieces (GB10_PROMPT_PIECES).
    float* max2 = nullptr;
    Byte *a2 = nullptr, *sc2 = nullptr;
    Beacon beacon{}; // of the next down product
    MoeScratch(Pool&);
    void run(Device&, const Experts&, B*, B*, int);
};

// Graph arguments carry a stable pointer to this round's absolute offset.
// For eager prefill the offset is an ordinary by-value kernel argument.
struct Position {
    int host;
    const int* device;

    __host__ __device__ operator int() const {
#ifdef __CUDA_ARCH__
        if (device) return *device;
#endif
        return host;
    }
};

inline int bridge() {
    static const int mode = setting("GB10_BRIDGE", 0);
    return mode;
}

inline int split_count(bool global, int end, int n) {
    if (n > MaxCheck) {
        // A short question after a long document can leave as few as
        // 32 warps trying to scan every global page. Split it over the
        // cache dimension, staying within the existing reduction buffer.
        if (global && bridge() && end > 1024 && n <= 256) {
            int stripes = div_up(n * 3, 16);
            int tasks = bridge() == 3 ? 128 : 256;
            return std::min(MaxCheck * 1024 / n, div_up(tasks, stripes));
        }
        return 1;
    }
    if (!global) return 64;
    int parts = std::max(32, 128 / div_up(n * 3, 16));
    // Once the device has enough independent stripes, a larger part
    // count only increases the FP32 scratch traffic of the reduction.
    static const int limit = setting("GB10_PARTS", 1024);
    if (limit < 32 || limit > 1024) throw std::runtime_error("GB10_PARTS must be between 32 and 1024");
    while (parts < limit && end > parts * 1024) parts = std::min(limit, parts * 2);
    return std::min(parts, limit);
}

struct KV {
    void *keys, *values;
    int capacity;
    bool global, wide;
    U* cold = nullptr;
    int hot = 0, cold_bits = 4;
    uint4* fill = nullptr;
    int fill_from = 0;
    bool columns = false;
    // GB10_FAR: derived view of the distant history (far.cuh).
    U *far0 = nullptr, *far1 = nullptr, *far2 = nullptr;
    __half* far_kmean = nullptr;
    float* far_vmean = nullptr;
    void reserve(Pool& pool);
    void compact(Device& d, int begin, int end) const;
    void stage(Device& d, int begin, int end) const;

    __host__ __device__ int distant(int pos) const {
        return pos >= fill_from && pos > 1024 ? (pos - 1024) & ~31 : 0;
    }

    __host__ __device__ int frontier(int pos) const { return pos >= hot ? ((pos - hot) & ~1023) : 0; }
};

// The (KV head, part) pairs of one visit, most bytes read in the previous
// round first. Blocks start in launch order and a part near many rows' maxima
// reads up to five times as much as others, so in plain order a few long
// parts that start late leave the bus idle at the end of a call. The order
// decides when a part is read, never what is added to what.
struct alignas(16) FarOrder {
    static constexpr int Parts = 192, Jobs = 8 * Parts;
    unsigned short cost[Jobs], job[Jobs]; // read before in units of 32 bytes; launch order
    int parts;                            // that `job` is a permutation for, 0 for none yet
};

struct AttnScratch {
    B *q, *r, *gate, *sink, *bias, *attended;
    float* part;
    // Distant tiles within GB10_SCREEN_REFINE nats of a row's known maximum
    // are read from canonical FP8, those below GB10_SCREEN_SKIP add only
    // their packed-score mass. Both 0 keep the packed path unchanged.
    float refine = 0, skip = 0;
    unsigned long long* census = nullptr;
    B* trial = nullptr;
    float* extents = nullptr;
    // GB10_FAR: distant tiles through far.cuh, tiers at far_t1 / far_t2 nats.
    bool far = false;
    float far_t1 = 9.5, far_t2 = 5;
    int far_k1 = 1, far_screen = 2;
    int far_ahead = 1, far_once = 0; // GB10_FAR_PIPE, GB10_FAR_SHARE
    __half* qf = nullptr;
    FarOrder* order = nullptr; // GB10_FAR_ORDER: [global visit][one stripe, more]
    AttnScratch(Pool&);
    // biased: the relative-position logits are already in bias.
    void run(Device&, KV, const B*, Position, int, bool biased = false);
    void proposal(Device&, KV, int first, int pos, const B* x, B* output);
    void screened_run(Device&, KV, Position, int n, int parts, int tiles);
    void far_run(Device&, KV, Position, int n, int parts, int tiles, float t1, float t2, int k1, int screen,
                 B* out, unsigned long long* tally);

    // The split route runs only once distant tiles exist. Before that every
    // round takes the unscreened kernels, bit for bit. Decode graphs key on it.
    bool screens(const KV& kv, int pos) const {
        return ((refine || skip) && kv.cold && !kv.columns || far && kv.far0) && kv.frontier(pos) > 1024;
    }
};
enum class Archive { Model, DFlash, DSpark };

struct Weights {
    Byte* data;
    std::string header;
    Weights(Device&, const char* path, Archive kind);
    size_t offset(const std::string&, size_t bytes) const;

    template <typename T = B> T* at(const std::string& key, size_t count) const {
        return reinterpret_cast<T*>(data + offset(key, count * sizeof(T)));
    }

    Linear linear(const std::string& key, int n, int k = D) const { return {at(key, (size_t)n * k), n, k}; }
};
struct Draft;
struct Sampler;

struct Guard {
    Linear proxy{}, exact{};
    float* radius = nullptr;
    int* choices = nullptr;
    float2* cut = nullptr;
    void init(Device&, Linear);
    void search(Device&, const B*, int, float*);
};

struct Screen {
    const B* w;
    U* pack;
    int8_t* quant;
    float *scale, *offset;
    int* ids;
    // Probability-ordered refinement (fit() allocates it).
    static constexpr int MaxRefine = 32768;
    // The tail that stays unrefined holds the largest underestimates of the
    // proxy. Twice the expected offset brings its mass close to the true one.
    static constexpr float TailLift = 2.f;
    // Rows whose two-bit code leaves out the most energy, in descending order.
    static constexpr int MaxPinned = 4096;
    float *mean, *level = nullptr, *spread, *mass;
    float4* query;
    int *counts, *list, *pinned;
    void init(Device&, const B*);
    void fit(Device&);
    void estimate(Device&, const B*, int, float*, float lift = TailLift);
    void refine_above(Device&, const B*, int, float*, float least, int cap, int pins = 0);
    void rank(Device&, const B*, int, float*, int);
    void shortlist(Device&, int, const float*, int);
    void polish(Device&, const B*, int, float*, int);
    void rescore(Device&, const B*, float*, int, int);
    void search(Device&, const B*, int, float*, int);
};
