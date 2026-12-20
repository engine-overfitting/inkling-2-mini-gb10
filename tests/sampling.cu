// A tiny-support target inside the real 200,058-token vocabulary. Exercise
// CUDA selection without any model or tokenizer. No model text is assumed.
#include "../runtime/cuda/sample.cuh"
#include <array>
#include <random>
#include <cmath>
#include <algorithm>

// Put the first rejection at each legal position in chains of all widths.
// The p mass in vocabulary order is (1, 9, 8, 14)/32. Every proposal is
// the first ID. A copy removes only that atom. A uniform 16-way draft also
// subtracts 2/32 from the second atom. The other 14 draft IDs have p=0.
static bool rejection_positions(Device& d, Sampler& sampler) {
    auto x = d.pool.get<float>(MaxCheck * Padded);
    std::vector<float> host(MaxCheck * Padded, -10000.f);
    auto support = [](int r) { return std::array<int, 4>{17 + r, 1023 + r * 64, 131072 + r, V - r - 1}; };
    for (int r = 0; r < MaxCheck; r++) {
        auto ids = support(r);
        int mass[] = {1, 9, 8, 14};
        for (int j = 0; j < 4; j++) host[r * Padded + ids[j]] = std::log(float(mass[j]));
        host[(r + 1) * Padded - 1] = 1000.f; // Never normalize over the padding.
    }
    GPU(cudaMemcpyAsync(x, host.data(), host.size() * sizeof(float), cudaMemcpyHostToDevice, d.s));
    d.sync();

    int cases = 0;
    for (int count : {1, 16})
        for (int n = 1; n <= MaxCheck; n++)
            for (int stop = 0; stop < n; stop++)
                for (float u : {0.f, .26f, .45f, .53f, .9999999f}) {
                    Offer q[MaxCheck] = {};
                    for (int r = 0; r < n - 1; r++) {
                        auto& a = q[r];
                        auto ids = support(r);
                        a.count = count;
                        a.token = ids[0];
                        a.accept = r == stop ? .75f : .015625f;
                        for (int j = 0; j < count; j++) {
                            a.ids[j] = j < 2 ? ids[j] : 8192 + r * 16 + j;
                            a.q[j] = 1.f / count;
                        }
                    }
                    q[stop].draw = u;
                    int got[MaxCheck];
                    sampler.pick(d, x, n, 1, q, got);
                    const bool bonus = stop == n - 1;
                    int mass[] = {bonus ? 1 : 0, !bonus && count == 16 ? 7 : 9, 8, 14};
                    double z = double(u) * (mass[0] + mass[1] + mass[2] + mass[3]);
                    int j = 0;
                    while (j < 3 && z >= mass[j]) z -= mass[j++];
                    int expected = support(stop)[j];
                    for (int r = 0; r <= stop; r++)
                        if (got[r] != (r == stop ? expected : -1)) {
                            fprintf(stderr, "count=%d n=%d stop=%d u=%g row=%d got=%d final=%d\n", count, n,
                                    stop, u, r, got[r], expected);
                            return false;
                        }
                    cases++;
                }
    printf("All %d first-rejection and bonus draws matched through width %d\n", cases, MaxCheck);
    return true;
}

int main(int argc, char** argv) {
    Device d;
    Sampler sampler(d.pool);
    if (!rejection_positions(d, sampler)) return 6;
    auto x = d.pool.get<float>(2 * Padded);
    std::mt19937 rng(231);
    std::uniform_real_distribution<float> unit(0, 1);
    int iters = argc > 1 ? std::stoi(argv[1]) : 16384;
    std::vector<float> host(2 * Padded, -10000.f);
    std::array<int, 5> ids = {0, 1023, 1024, 128222, V - 1};
    std::array<double, 5> p = {.08, .18, .24, .34, .16};
    std::array<double, 5> q = {.45, 0., 0., .2, .35};
    auto upload = [&] {
        GPU(cudaMemcpyAsync(x, host.data(), host.size() * 4, cudaMemcpyHostToDevice, d.s));
        d.sync();
    };
    int result[2];
    Offer prop[2] = {};
    // Include an exact tie spanning two partitions. Choose the low ID.
    host[1023] = host[V - 1] = host[1024] = 9;
    host[Padded + V - 1] = 5;
    host[2 * Padded - 1] = 10; // outside the valid vocabulary
    upload();
    sampler.pick(d, x, 2, 0, prop, result);
    if (result[0] != 1023 || result[1] != V - 1) return 2;
    for (float temp : {1.f, .37f}) {
        for (int i = 0; i < 5; i++) host[ids[i]] = std::log(p[i]) * temp;
        upload();
        int counts[5] = {}, accepted = 0;
        for (int i = 0; i < iters; i++) {
            auto& a = prop[0];
            a.count = 0;
            float r = unit(rng);
            for (int j = 0; j < 5; j++) {
                if (!q[j]) continue;
                if (r >= 0 && r < q[j]) a.token = ids[j];
                r -= q[j];
                a.ids[a.count] = ids[j];
                a.q[a.count++] = q[j];
            }
            a.draw = unit(rng);
            a.accept = unit(rng);
            prop[1].draw = unit(rng);
            sampler.pick(d, x, 2, temp, prop, result);
            bool ok = result[0] == -1;
            if (ok && result[1] != V - 1) return 3;
            int id = ok ? a.token : result[0];
            auto j = std::find(ids.begin(), ids.end(), id);
            if (j == ids.end()) return 4;
            counts[j - ids.begin()]++;
            accepted += ok;
        }
        double chi = 0, expect = 0;
        printf("temperature=%g trials=%d counts=", temp, iters);
        for (int i = 0; i < 5; i++) {
            double n = iters * p[i];
            chi += (counts[i] - n) * (counts[i] - n) / n;
            expect += std::min(p[i], q[i]);
            printf("%d,", counts[i]);
        }
        printf(" chi2=%.3f df=4 acceptance=%.5f expected=%.5f\n", chi, double(accepted) / iters, expect);
        fflush(stdout);
        if (chi > 30 || std::abs(accepted - expect * iters) > 6 * std::sqrt(expect * (1 - expect) * iters))
            return 5;
    }
    return 0;
}
