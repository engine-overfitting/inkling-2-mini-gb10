// Direct comparison of prefill controller arithmetic against the cuBLAS path.
#include "../runtime/cuda/pointwise.cuh"

namespace {
#include "../runtime/cuda/blend.cuh"
}

__global__ void random_rows(U seed, B* dst, float* wide, int n) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    unsigned x = i + seed;
    x = (x ^ (x >> 16)) * 0x85ebca6bu;
    x = (x ^ (x >> 13)) * 0xc2b2ae35u;
    float v = float(int(x ^ (x >> 16))) * (1.f / 2147483648.f);
    if (wide) wide[i] = v;
    if (dst) dst[i] = B(v);
}

int main() {
    Device d;
    auto& p = d.pool;
    Controller c{};
    int seed = 201;
    auto fill = [&](int n) {
        auto buf = p.get<B>(n);
        random_rows<<<div_up(n, 256), 256, 0, d.s>>>(seed += 12771, buf, nullptr, n);
        return buf;
    };
    c.gain = {fill(64 * D), D, 64};
    c.forget = {fill(64 * D), D, 64};
    c.gain.prepare(d, 16);
    c.forget.prepare(d, 16);
    auto z = fill(MaxRows * 64), scale = fill(D);
    auto a = p.get<float>(MaxRows * D), b = p.get<float>(MaxRows * D);
    random_rows<<<MaxRows * D / 256, 256, 0, d.s>>>(73139, nullptr, a, MaxRows * D);
    random_rows<<<MaxRows * D / 256, 256, 0, d.s>>>(80213, nullptr, b, MaxRows * D);
    auto gain = p.get<float>(MaxRows * D), forget = p.get<float>(MaxRows * D);
    auto y = p.get<B>(MaxRows * D);
    cudaEvent_t begin, end;
    GPU(cudaEventCreate(&begin));
    GPU(cudaEventCreate(&end));
    for (int n : {257, 1024, 4096, 4095}) {
        std::vector<B> reference(n * D), result(n * D);
        for (int mode : {0, 1, 1, 0}) {
            auto invoke = [&] {
                if (mode)
                    blend_prompt(d, c, z, a, b, scale, y, n);
                else {
                    c.gain.run(d, z, n, gain, true);
                    c.forget.run(d, z, n, forget, true);
                    control<<<n, 256, 0, d.s>>>(a, b, gain, forget, scale, y);
                }
            };
            invoke();
            int count = 65536 / n;
            GPU(cudaEventRecord(begin, d.s));
            for (int i = 0; i < count; i++) invoke();
            GPU(cudaEventRecord(end, d.s));
            GPU(cudaMemcpyAsync(result.data(), y, n * D * 2, cudaMemcpyDeviceToHost, d.s));
            d.sync();
            float time;
            GPU(cudaEventElapsedTime(&time, begin, end));
            if (!mode) reference = result;
            size_t errors = 0;
            double ss = 0., norm = 0.;
            for (int i = 0; i < n * D; i++) {
                auto u = float(reference[i]), v = float(result[i]);
                errors += u != v;
                ss += (u - v) * (u - v);
                norm += u * u;
            }
            printf("rows=%d fused=%d ms=%.4f differ=%zu rel=%.7g\n", n, mode, time / count, errors,
                   sqrt(ss / norm));
        }
    }
    GPU(cudaEventDestroy(begin));
    GPU(cudaEventDestroy(end));
}
