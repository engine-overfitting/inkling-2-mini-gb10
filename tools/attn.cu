// Isolated attention, including the relative projection and split reduction.
// Synthetic vectors. Results measure kernel cost, never end-to-end tokens/s.
#include "../runtime/cuda/cache.cuh"
#include <vector>
#include <random>
#include <limits>
#include <cmath>

int main(int argc, char** argv) {
    Device d;
    Pool& pool = d.pool;
    AttnScratch t(pool);
    auto rel = pool.get<B>(16 * 1024);
    bool wide = flag("GB10_BF16_KV");
    int cap = Context;
    size_t total = size_t(cap) * K * 2 * (wide ? 2 : 1);
    Byte* kv = pool.get<Byte>(total);
    KV data = {kv, kv + total / 2, cap, !flag("LOCAL"), wide};
    data.reserve(pool);
    std::mt19937 gen(42);
    std::normal_distribution<float> normal;
    auto init = [&](void* p, int n, float scale) {
        std::vector<B> buf(n);
        for (auto& v : buf) v = B(normal(gen) * scale);
        GPU(cudaMemcpyAsync(p, buf.data(), n * 2, cudaMemcpyHostToDevice, d.s));
        d.sync();
    };
    init(t.q, MaxRows * Q, 1.f);
    init(t.r, MaxRows * 384, .5f);
    init(t.gate, MaxRows * Q, 1.f);
    init(t.sink, MaxRows * 24, 1.f);
    init(rel, 16 * 1024, .125f);
    std::vector<B> base(1 << 19);
    for (auto& v : base) v = B(normal(gen));
    std::vector<F8> small(1 << 20);
    for (auto& v : small) v = F8(normal(gen));
    GPU(cudaMemcpyAsync(kv, wide ? (void*)base.data() : (void*)small.data(), 1 << 20,
                        cudaMemcpyHostToDevice, d.s));
    for (size_t i = 1 << 20; i < total; i *= 2)
        GPU(cudaMemcpyAsync(kv + i, kv, i, cudaMemcpyDeviceToDevice, d.s));
    if (data.fill) data.stage(d, 0, data.distant(cap));
    if (data.cold) data.compact(d, 0, data.frontier(cap));
    d.sync();
    cudaEvent_t begin, end;
    GPU(cudaEventCreate(&begin));
    GPU(cudaEventCreate(&end));
    for (int arg = 1; arg < argc; arg++) {
        int n = atoi(argv[arg]);
        if (n < 1 || n > MaxRows) return 1;
        for (int len : {4096, 32768, 131072, 262144, 1048576}) {
            if (setting("LIMIT", Context) < len || setting("MIN_CTX", 0) > len) continue;
            int count = setting("ITERS", n > 256 ? 1 : std::min(100, 1 + (1 << 22) / len));
            auto run = [&] { t.run(d, data, rel, {len - n, nullptr}, n); };
            if (n <= 256 || len <= 4096) run();
            GPU(cudaEventRecord(begin, d.s));
            for (int rep = 0; rep < count; rep++) run();
            GPU(cudaEventRecord(end, d.s));
            d.sync();
            float ms = 0;
            GPU(cudaEventElapsedTime(&ms, begin, end));
            ms /= count;
            std::vector<B> vals(n * Q);
            GPU(cudaMemcpyAsync(vals.data(), t.attended, n * Q * 2, cudaMemcpyDeviceToHost, d.s));
            d.sync();
            double ss = 0;
            uint64_t hash = 0;
            for (auto v : vals) {
                ss += float(v) * float(v);
                hash = (hash * 0x100000001b3ull) ^ reinterpret_cast<unsigned short&>(v);
            }
            if (!std::isfinite(ss)) throw std::runtime_error("nonfinite result");
            double change = 0;
            if (data.fill && n > MaxCheck && len > data.fill_from && flag("COMPARE")) {
                KV control = data;
                control.fill = nullptr;
                t.run(d, control, rel, {len - n, nullptr}, n);
                std::vector<B> exact(n * Q);
                GPU(cudaMemcpyAsync(exact.data(), t.attended, n * Q * 2, cudaMemcpyDeviceToHost, d.s));
                d.sync();
                double norm = 0, err = 0;
                for (int i = 0; i < n * Q; i++) {
                    double x = float(exact[i]), y = float(vals[i]);
                    norm += x * x;
                    err += (x - y) * (x - y);
                }
                change = std::sqrt(err / norm);
            }
            double keys = data.global ? len - 0.5 * (n - 1) : std::min(1024, len);
            double TF = 4. * Q * n * keys / (ms * 1.e9);
            double bw = double(total) * (data.global ? len : n + 1024) / (cap * ms * 1.e6);
            printf("n=%4d ctx=%7d ms=%10.4f logicalGB/s=%7.2f TF/s=%6.2f sumsq=%.5f fnv=%016llx rel=%.6f\n",
                   n, len, ms, bw, TF, ss, (unsigned long long)hash, change);
            fflush(stdout);
        }
    }
}
