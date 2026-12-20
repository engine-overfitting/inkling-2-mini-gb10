// Compare prefill tile shapes on irregular expert groups.
// Build with dense.cu. Every candidate must match the original product.
#include "../runtime/cuda/moe.cu"
#include "../runtime/cuda/prompt.cuh"
#include <random>

__global__ void bytes(U* data, U seed, U mask, U bias) {
    U x = blockIdx.x * blockDim.x + threadIdx.x;
    U h = x + seed;
    h = (h ^ (h >> 16)) * 0x85ebca6b;
    h = (h ^ (h >> 13)) * 0xc2b2ae35;
    data[x] = ((h ^ (h >> 16)) & mask) + bias;
}

__global__ void differences(const U* a, const U* b, U* count) {
    U i = blockIdx.x * blockDim.x + threadIdx.x;
    if (a[i] != b[i]) atomicAdd(count, 1u);
}

struct Bench {
    Device d;
    MoeScratch tmp{d.pool};
    Grouped grouped;
    Matrix weight{};
    U* errors;
    cudaEvent_t start, stop;
    int n;

    Bench() {
        grouped.reserve(d.pool);
        auto w = d.pool.get<Byte>(128 * D * D);
        auto s = d.pool.get<Byte>(128 * D * D / 16);
        auto m = d.pool.get<float>(128);
        errors = d.pool.get<U>(1);
        GPU(cudaMemsetAsync(m, 0x3f, 128 * 4, d.s));
        GPU(cudaMemsetAsync(tmp.max, 0x40, MaxRows * 8 * 4, d.s));
        weight = {w, s, m, 1.f / 1536.f};
        GPU(cudaEventCreate(&start));
        GPU(cudaEventCreate(&stop));
    }

    ~Bench() {
        cudaEventDestroy(start);
        cudaEventDestroy(stop);
    }

    void input(int count, bool mx) {
        n = count;
        std::mt19937 gen(103);
        std::vector<int> ids(8 * n);
        for (int i = 0; i < n; i++) {
            bool used[128] = {};
            for (int j = 0; j < 8; j++) {
                int k;
                do {
                    k = gen() % (gen() % 4 == 0 ? 32 : 128);
                } while (used[k]);
                used[k] = true;
                ids[i * 8 + j] = k;
            }
        }
        GPU(cudaMemcpyAsync(tmp.ids, ids.data(), ids.size() * 4, cudaMemcpyHostToDevice, d.s));
        int size = 128 * D * D;
        U mask = mx ? 0xbfbfbfbf : ~0u;
        U sc = mx ? 0x7c7c7c7c : 0x38383838;
        bytes<<<size / 1024, 256, 0, d.s>>>((U*)weight.w, 907, mask, 0);
        bytes<<<size / 16 / 1024, 256, 0, d.s>>>((U*)weight.scale, 33, 0x03030303, sc);
        bytes<<<MaxRows * 8 * I / 1024, 256, 0, d.s>>>((U*)tmp.a, 167, mask, 0);
        bytes<<<MaxRows * 8 * I / 16 / 1024, 256, 0, d.s>>>((U*)tmp.sc, 985, 0x03030303, sc);
        d.sync();
    }

    template <bool MX, bool Down, int Width, int Tile, bool Gather> void measure(int warps = 4) {
        if (144 % (warps * (Tile == 0 ? 1 : Tile))) return;
        group_routes<Width><<<1, 256, 0, d.s>>>(tmp.ids, tmp.groups, tmp.perm, n * 8, nullptr);
        int jobs = std::min(n * 8, 128 + 8 * n / Width);
        auto run = [&] {
            if constexpr (!Tile) {
                multiply<MX, Down, Width><<<dim3(144 / warps, jobs), 32 * warps, 0, d.s>>>(
                    weight, tmp.groups, tmp.perm, tmp.a, tmp.sc, tmp.max, tmp.gu);
            } else
                prompt_mul<MX, Down, Width, Tile, Gather>(d, weight, tmp, tmp.out, grouped, jobs, warps);
        };
        run();
        GPU(cudaEventRecord(start, d.s));
        int repeats = setting("REPEAT", 3);
        for (int i = 0; i < repeats; i++) run();
        GPU(cudaEventRecord(stop, d.s));
        d.sync();
        float ms;
        GPU(cudaEventElapsedTime(&ms, start, stop));
        U count = 0;
        if (Tile) {
            GPU(cudaMemsetAsync(errors, 0, 4, d.s));
            differences<<<n * 8 * D / 512, 256, 0, d.s>>>((U*)tmp.out, (U*)tmp.gu, errors);
            GPU(cudaMemcpyAsync(&count, errors, 4, cudaMemcpyDeviceToHost, d.s));
            d.sync();
        }
        printf("%d %d %d %d %d %d %d %.4f %u\n", n, MX, Down, Width, Tile, Gather, warps, ms / repeats,
               count);
        fflush(stdout);
        if (count) throw std::runtime_error("mismatched prefill product");
    }

    template <bool MX, bool Down> void sweep() {
        measure<MX, Down, 32, 0, false>();
        for (int w : {2, 4}) {
            if (setting("WARPS", 0) && setting("WARPS", 0) != w) continue;
#define BOTH(Width, Tile)                                                                                  \
    measure<MX, Down, Width, Tile, false>(w);                                                              \
    measure<MX, Down, Width, Tile, true>(w)
            BOTH(32, 1);
            BOTH(32, 2);
            BOTH(32, 3);
            BOTH(32, 4);
            BOTH(64, 1);
            BOTH(64, 2);
            BOTH(64, 3);
            BOTH(16, 4);
#undef BOTH
        }
        measure<MX, Down, 32, 0, false>();
    }
};

int main(int argc, char** argv) {
    Bench bench;
    puts("rows mx down width tile gather warps ms errors");
    for (int i = 1; i < argc; i++) {
        int n = atoi(argv[i]);
        if (n < 256 || n > 4096 || n % 64) return 1;
        bench.input(n, false);
        bench.sweep<false, false>();
        bench.sweep<false, true>();
        bench.input(n, true);
        bench.sweep<true, false>();
        bench.sweep<true, true>();
    }
}
