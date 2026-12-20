// Synthetic grouped expert GEMM. Build with runtime/cuda/dense.cu.
// Rotate weight regions to avoid measuring a small subset resident in L2.
#include "../runtime/cuda/moe.cu"
#include <cmath>
#include <vector>
#include <numeric>
#include <algorithm>
#include <random>

template <bool MX, bool Down, int Width>
void measure(Device& d, Matrix w, MoeScratch& tmp, int n, int experts, int warps, int iter) {
    auto s = d.s;
    dim3 grid((D / 16) / warps, std::min(n * 8, 128 + 8 * n / Width));
    int batches;
    group_routes<Width><<<1, 256, 0, s>>>(tmp.ids, tmp.groups, tmp.perm, n * 8, nullptr);
    GPU(cudaMemcpyAsync(&batches, tmp.groups, 4, cudaMemcpyDeviceToHost, s));
    d.sync();
    constexpr int per = D * (Down ? I : D), wb = per / (MX ? 1 : 2), sb = per / (MX ? 32 : 16);
    const int regions = 128 / experts;
    auto run = [&](int i) {
        int base = (i % regions) * experts;
        auto u = w;
        u.w += base * wb;
        u.scale += base * sb;
        multiply<MX, Down, Width>
            <<<grid, 32 * warps, 0, s>>>(u, tmp.groups, tmp.perm, tmp.a, tmp.sc, tmp.max, tmp.gu);
    };
    cudaEvent_t start, end;
    GPU(cudaEventCreate(&start));
    GPU(cudaEventCreate(&end));
    for (int i = 0; i < 3; i++) run(i);
    GPU(cudaEventRecord(start, s));
    for (int i = 0; i < iter; i++) run(3 + i);
    GPU(cudaEventRecord(end, s));
    d.sync();
    float ms;
    GPU(cudaEventElapsedTime(&ms, start, end));
    GPU(cudaEventDestroy(start));
    GPU(cudaEventDestroy(end));
    ms /= iter;
    double gb = double(wb + sb) * batches / 1e9;
    std::vector<B> dst(n * 8 * D);
    GPU(cudaMemcpyAsync(dst.data(), tmp.gu, dst.size() * 2, cudaMemcpyDeviceToHost, s));
    d.sync();
    uint64_t hash = 1;
    for (auto v : dst) hash = (hash ^ reinterpret_cast<unsigned short&>(v)) * 0x100000001b3ull;
    printf("%d %d %d %d %d %d %d %.3f %.2f %016llx\n", MX, Down, Width, n, experts, batches, warps,
           ms * 1000, gb * 1e3 / ms, (unsigned long long)hash);
    fflush(stdout);
}

int main(int argc, char** argv) {
    Device d;
    auto& p = d.pool;
    MoeScratch tmp(p);
    auto w = p.get<Byte>(128 * D * D), s = p.get<Byte>(128 * D * D / 16);
    auto am = p.get<float>(128);
    Matrix m{w, s, am, 1.f / 1536.f};
    GPU(cudaMemsetAsync(w, 0x32, 128 * D * D, d.s));
    GPU(cudaMemsetAsync(am, 0x3e, 128 * 4, d.s));
    GPU(cudaMemsetAsync(tmp.max, 0x40, MaxRows * 8 * 4, d.s));
    GPU(cudaMemsetAsync(tmp.a, 0x23, MaxRows * 8 * I, d.s));
    printf("mx down width n experts groups warps us GB/s fnv\n");
    for (int arg = 1; arg < argc; arg++) {
        int n, experts;
        if (sscanf(argv[arg], "%d,%d", &n, &experts) != 2 || experts < 8 || experts > 128 || n < 1 ||
            n > MaxRows)
            return 1;
        std::vector<int> ids(n * 8);
        for (int r = 0; r < n * 8; r++) ids[r] = r % experts;
        GPU(cudaMemcpyAsync(tmp.ids, ids.data(), n * 8 * 4, cudaMemcpyHostToDevice, d.s));
        for (bool mx : {false, true}) {
            GPU(cudaMemsetAsync(s, mx ? 126 : 0x38, 128 * D * D / 16, d.s));
            GPU(cudaMemsetAsync(tmp.sc, mx ? 127 : 0x38, MaxRows * 8 * I / 16, d.s));
            d.sync();
            for (int warps : {1, 2, 3, 4, 6, 8}) {
                if (setting("WARPS", 0) && setting("WARPS", 0) != warps) continue;
                int iters = std::max(2, setting("ITERS", 36) / (n <= 16 ? 1 : n / 16));
#define TEST(bits, width)                                                                                  \
    measure<bits, false, width>(d, m, tmp, n, experts, warps, iters);                                      \
    measure<bits, true, width>(d, m, tmp, n, experts, warps, iters)
                if (flag("SIZES")) {
                    if (mx) {
                        TEST(true, 16);
                        TEST(true, 32);
                        TEST(true, 64);
                        TEST(true, 96);
                        TEST(true, 128);
                    } else {
                        TEST(false, 16);
                        TEST(false, 32);
                        TEST(false, 64);
                        TEST(false, 96);
                        TEST(false, 128);
                    }
                } else if (n <= 16) {
                    if (mx) {
                        TEST(true, 8);
                    } else {
                        TEST(false, 8);
                    }
                } else {
                    if (mx) {
                        TEST(true, 32);
                    } else {
                        TEST(false, 32);
                    }
                }
#undef TEST
            }
        }
    }
}
