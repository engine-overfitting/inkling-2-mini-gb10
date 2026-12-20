// Build and run with scripts/probe-device.
#include "../runtime/cuda/native.cuh"
#include <atomic>
#include <thread>
#include <vector>
#include <numeric>
#include <cuda_runtime.h>
#include <initializer_list>
#include <cublas_v2.h>
#include <cstdio>
#include <cstdlib>
#define OK(x)                                                                                              \
    do {                                                                                                   \
        if ((x) != 0) {                                                                                    \
            fprintf(stderr, "error: %s\n", #x);                                                            \
            exit(1);                                                                                       \
        }                                                                                                  \
    } while (0)

__global__ void read_all(const uint4* x, uint4* y, int count) {
    uint4 v = {};
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += gridDim.x * blockDim.x) {
        uint4 a = x[i];
        v.x ^= a.x;
        v.y ^= a.y;
        v.z ^= a.z;
        v.w ^= a.w;
    }
    if (threadIdx.x == 0 || (v.x & 0xFFFF) == 0x42) y[blockIdx.x * blockDim.x + threadIdx.x] = v;
}

__global__ void noop() {}

template <class F> double ms(int rep, F fn) {
    cudaEvent_t a, b;
    OK(cudaEventCreate(&a));
    OK(cudaEventCreate(&b));
    for (int i = 0; i < 5; i++) fn();
    OK(cudaEventRecord(a));
    for (int i = 0; i < rep; i++) fn();
    OK(cudaEventRecord(b));
    OK(cudaEventSynchronize(b));
    float t;
    OK(cudaEventElapsedTime(&t, a, b));
    OK(cudaEventDestroy(a));
    OK(cudaEventDestroy(b));
    return t / rep;
}

// An issue-rate experiment. The eight accumulator chains are independent
// and all matrices stay in registers for the duration of the timed loop.
template <bool MX> __global__ void issue(float* out, int iters, U seed) {
    int id = blockIdx.x * blockDim.x + threadIdx.x;
    uint4 a = {seed, seed ^ 1u, seed, seed ^ 2u};
    U scale = MX ? 127 : 0x38383838u;
    float acc[8][4] = {};
#pragma unroll
    for (int k = 0; k < 8; k++) acc[k][1] = float(id + k);
#pragma unroll 1
    for (int i = 0; i < iters; i++) {
#pragma unroll
        for (int k = 0; k < 8; k++) product<MX>(acc[k], a, seed + k, seed, scale, scale);
    }
    float result = 0;
#pragma unroll
    for (int k = 0; k < 8; k++) {
#pragma unroll
        for (int j = 0; j < 4; j++) result += acc[k][j];
    }
    out[id] = result;
}

template <bool MX> void registers(uint4* y) {
    constexpr int grid = 48 * 24, threads = 128, iterations = 512;
    double ops = double(grid) * threads / 32 * iterations * 8 * 2 * 16 * 8 * (MX ? 32 : 64);
    double elapsed = ms(64, [&] { issue<MX><<<grid, threads>>>((float*)y, iterations, 0x22222222u); });
    printf("%s register MMA FP32 accum %.2f TFLOP/s\n", MX ? "MXFP8" : "NVFP4", ops * 1.e-9 / elapsed);
}

// Use disjoint CPU buffers and a single GPU reader. Report GPU throughput,
// with the thread count as a controlled source of concurrent DRAM demand.
void contend(uint4* x, uint4* y, int readers) {
    std::atomic<int> ready{0};
    std::atomic<bool> stop{false};
    std::vector<std::thread> jobs;
    std::vector<uint64_t> passes(readers);
    for (int i = 0; i < readers; i++) {
        jobs.emplace_back([&, i] {
            std::vector<uint64_t> data(1 << 23, 1 + i);
            const uint64_t* ptr = data.data();
            ready++;
            while (ready.load() < readers) std::this_thread::yield();
            uint64_t sum = 0, cnt = 0;
            while (!stop.load()) {
                // Prevent the CPU compiler from hoisting a repeated read.
                asm volatile("" ::"r"(ptr) : "memory");
                sum += std::accumulate(ptr, ptr + data.size(), uint64_t{});
                cnt++;
            }
            if (sum != uint64_t(i + 1) * data.size() * cnt) std::abort();
            passes[i] = cnt;
        });
    }
    while (ready.load() != readers) std::this_thread::yield();
    double t = ms(32, [&] { read_all<<<768, 256>>>(x, y, 1024 * 65536); });
    stop = true;
    for (auto& job : jobs) job.join();
    printf("concurrent CPU readers %2d CPU scans %lld GPU read %.2f GB/s\n", readers,
           (long long)std::accumulate(passes.begin(), passes.end(), uint64_t{}), 1073.741824 / t);
}

int main() {
    cudaDeviceProp p;
    OK(cudaGetDeviceProperties(&p, 0));
    printf("%s sm_%d%d %d SM L2 %d KiB memory %.2f GiB\n", p.name, p.major, p.minor, p.multiProcessorCount,
           p.l2CacheSize / 1024, p.totalGlobalMem / 1073741824.);
    uint4 *x, *y;
    OK(cudaMalloc(&x, 1ULL << 30));
    OK(cudaMalloc(&y, 1ULL << 30));
    OK(cudaMemset(x, 0x3c, 1ULL << 30));
    for (int pass = 0; pass < 3; pass++) {
        for (int n : {1024, 2, 8, 16, 32, 64, 256}) {
            double t = ms(8192 / n, [&] { read_all<<<768, 256>>>(x, y, n * 65536); });
            printf("pass %d read %4d MiB %.3f us %.2f GB/s\n", pass, n, t * 1000, n * 1.048576 / t);
        }
        double t = ms(24, [&] { OK(cudaMemcpyAsync(y, x, 1ULL << 30, cudaMemcpyDeviceToDevice)); });
        printf("copy 1 GiB read+write %.2f GB/s\n", 2147.483648 / t);
    }
    if (flag("GB10_EXTENDED")) {
        for (int n : {0, 1, 4, 8, 16, 16, 8, 4, 1, 0}) contend(x, y, n);
        registers<false>(y);
        registers<true>(y);
    }
    printf("empty launch %.3f us\n", ms(10000, [] { noop<<<1, 32>>>(); }) * 1000);
    cublasHandle_t h;
    OK(cublasCreate(&h));
    float a = 1, b = 0;
    for (int n : {3072, 6144, 9216}) {
        double t = ms(20, [&] {
            OK(cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N, n, n, n, &a, x, CUDA_R_16BF, n, x + 12000000,
                            CUDA_R_16BF, n, &b, y, CUDA_R_16BF, n, CUBLAS_COMPUTE_32F,
                            CUBLAS_GEMM_DEFAULT));
        });
        printf("BF16 GEMM (%d) FP32 accum %.2f TFLOP/s\n", n, 2.0 * n * n * n / t * 1e-9);
    }
    OK(cublasDestroy(h));
    OK(cudaFree(x));
    OK(cudaFree(y));
}
