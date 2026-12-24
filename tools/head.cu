// Score shortlists on recorded last-layer vectors. Compile with dense.cu,
// screen.cu, sample.cu and -lcublas. Models are the official archives.
// GB10_HEAD_STUDY=1 compares projection widths, 2 the heads that start from
// the two-bit proxy, 3 only the ones with a setting, 4 the number of pinned
// rows. A second argument gives
// the temperature of the distances (the choice of tokens stays at 1).
// Without GB10_HEAD_STUDY the greedy paths are checked.
#include "../runtime/cuda/sample.cuh"
#include <fstream>
#include <iostream>
#include <string>

template <class F> float time_ms(Device& d, F f) {
    cudaEvent_t start, end;
    GPU(cudaEventCreate(&start));
    GPU(cudaEventCreate(&end));
    for (int i = 0; i < 5; i++) f();
    GPU(cudaEventRecord(start, d.s));
    for (int i = 0; i < 50; i++) f();
    GPU(cudaEventRecord(end, d.s));
    d.sync();
    float t;
    GPU(cudaEventElapsedTime(&t, start, end));
    GPU(cudaEventDestroy(start));
    GPU(cudaEventDestroy(end));
    return t / 50;
}

__global__ void coverage(const float* a, const float* b, U* counts) {
    int r = blockIdx.x * 256 + threadIdx.x;
    if (r >= V) return;
    int i = blockIdx.y * Padded + r;
    bool retained = b[i] != -CUDART_INF_F;
    U mask = __activemask();
    U kept = __ballot_sync(mask, retained);
    U wrong = __ballot_sync(mask, retained && __float_as_uint(a[i]) != __float_as_uint(b[i]));
    if (!lane()) {
        atomicAdd(counts, __popc(kept));
        atomicAdd(counts + 1, __popc(wrong));
    }
}

__global__ void cap(float* x) {
    int r = blockIdx.x * 256 + threadIdx.x;
    if (r < V) {
        auto& v = x[blockIdx.y * Padded + r];
        v = 30.f * tanh_fast(v * (1.f / 30.f));
    }
}

__global__ void tricky(const B* w, B* x) {
    int r = blockIdx.y, f = blockIdx.x * 256 + threadIdx.x;
    float a = float(w[((r * 7901 + 99) % V) * D + f]);
    float b = float(w[((r * 177013 + 59) % V) * D + f]);
    float v = 0;
    switch (r % 6) {
        case 1:
            v = 1e-6f * a;
            break;
        case 2:
            v = 1000.f * (a + b);
            break;
        case 3:
            v = 64.f * (a + b);
            break;
        case 4:
            v = (f == r ? 1024.f : 0.f);
            break;
        case 5:
            v = -512.f * a;
            break;
    }
    x[r * D + f] = B(v);
}

// The KL here conditions on an identical final hidden row. Compare the
// normalized distributions at T=1, including the vocabulary tail.
__global__ void conditional_error(const float* reference, const float* candidate, float2* stats) {
    int row = blockIdx.x;
    auto a = reference + row * Padded;
    auto b = candidate + row * Padded;
    float u = -CUDART_INF_F, v = u;
    for (int i = threadIdx.x; i < V; i += blockDim.x) {
        u = fmaxf(u, a[i]);
        v = fmaxf(v, b[i]);
    }
    u = reduce<true>(u);
    v = reduce<true>(v);
    double sum = 0, approx = 0;
    for (int i = threadIdx.x; i < V; i += blockDim.x) {
        sum += expf(a[i] - u);
        approx += expf(b[i] - v);
    }
    double pa = reduce(float(sum)), pb = reduce(float(approx));
    double rel = log(pb / pa) + double(v) - double(u);
    double kl = 0, tv = 0;
    for (int i = threadIdx.x; i < V; i += blockDim.x) {
        double p = expf(a[i] - u) / pa, q = expf(b[i] - v) / pb;
        kl += p * (double(a[i]) - double(b[i]) + rel) + q - p;
        tv += fabs(p - q);
    }
    float2 val = {reduce(float(kl)), .5f * reduce(float(tv))};
    if (!threadIdx.x) stats[row] = val;
}

// Same distances after the output cap, at any temperature, plus the mass of
// the tokens that a refinement left alone, under the reference and under the
// candidate.
struct Distance {
    float kl, tv, tail, estimate;
    int refined;
};

__global__ void staged_error(const float* reference, const float* first, const float* candidate,
                             Distance* stats, float inv) {
    int row = blockIdx.x;
    auto a = reference + row * Padded, b = candidate + row * Padded, f = first + row * Padded;
    auto cap = [inv](float v) { return 30.f * tanh_fast(v * (1.f / 30.f)) * inv; };
    float u = -CUDART_INF_F, v = u;
    for (int i = threadIdx.x; i < V; i += blockDim.x) {
        u = fmaxf(u, cap(a[i]));
        v = fmaxf(v, cap(b[i]));
    }
    u = reduce<true>(u);
    v = reduce<true>(v);
    double sum = 0, approx = 0;
    for (int i = threadIdx.x; i < V; i += blockDim.x) {
        sum += expf(cap(a[i]) - u);
        approx += expf(cap(b[i]) - v);
    }
    double pa = reduce(float(sum)), pb = reduce(float(approx));
    double rel = log(pb / pa) + double(v) - double(u);
    double kl = 0, tv = 0, tail = 0, estimate = 0;
    int refined = 0;
    for (int i = threadIdx.x; i < V; i += blockDim.x) {
        double p = expf(cap(a[i]) - u) / pa, q = expf(cap(b[i]) - v) / pb;
        kl += p * (double(cap(a[i])) - double(cap(b[i])) + rel) + q - p;
        tv += fabs(p - q);
        if (b[i] == f[i]) {
            tail += p;
            estimate += q;
        } else
            refined++;
    }
    Distance val;
    val.kl = reduce(float(kl));
    val.tv = .5f * reduce(float(tv));
    val.tail = reduce(float(tail));
    val.estimate = reduce(float(estimate));
    val.refined = int(reduce(float(refined)));
    if (!threadIdx.x) stats[row] = val;
}

__global__ void borrow(const float* source, const int* ids, float* logits, int size) {
    int i = blockIdx.x * 256 + threadIdx.x, t = blockIdx.y;
    if (i >= size) return;
    int r = ids[t * size + i];
    if (r < V) logits[t * Padded + r] = source[t * Padded + r];
}

// Heads for sampling that read less than a four-bit copy of the matrix.
// The MMA layout interleaves four rows in every 32-byte sector, so a gather
// of single four-bit rows from it moves as many bytes as the BF16 rows. The
// byte columns count all gathered rows that way.
void stages(Device& d, Screen& index, Linear bf, B* v, int rows, float* saved, float* logits,
            Sampler& sampler, float inv, int mode) {
    Linear four{bf.weight, Padded, D};
    four.prepare(d, 4);
    index.fit(d);
    auto first = d.pool.get<float>(MaxCheck * Padded);
    auto other = d.pool.get<float>(MaxCheck * Padded);
    auto scores = d.pool.get<Distance>(rows);
    std::vector<Distance> errors(rows);
    constexpr double Row = D * 2, Two = double(Padded) * D / 4,
                     Four = double(Padded) * D / 2 + double(Padded) * D / 32;

    struct Arm {
        std::string name;
        bool four;
        int keep;    // per bin, BF16
        int gather;  // per bin, four-bit values, before keep
        float least; // probability floor, BF16
        int cap;
        float lift = 1.f; // multiple of the expected tail offset
        int pins = 0;     // rows with the largest residual, always BF16
    };

    const Arm hybrid{"hybrid", true, 8, 0, 0, 0};
    std::vector<Arm> arms = {hybrid, {"four", true, 0, 0, 0, 0}};
    for (float lift : {0.f, 1.f}) arms.push_back({"two", false, 0, 0, 0, 0, lift});
    for (int keep : {8, 16, 32, 64}) arms.push_back({"two-bins", false, keep, 0, 0, 0});
    for (int gather : {16, 32, 64}) arms.push_back({"two-four-bins", false, 8, gather, 0, 0});
    for (float least : {1e-5f, 1e-6f, 3e-7f, 1e-7f, 5e-8f, 3e-8f, 1e-8f})
        for (int cap : {8192, 16384, 32768}) {
            if ((least > 3e-7f) != (cap == 8192)) continue;
            arms.push_back({"two-floor", false, 0, 0, least, cap});
        }
    for (float lift : {0.f, 2.f, 3.f, 5.f})
        for (float least : {1e-7f, 5e-8f}) arms.push_back({"two-floor", false, 0, 0, least, 16384, lift});
    for (float least : {1e-3f, 1e-4f, 3e-5f, 1e-5f, 3e-6f})
        arms.push_back({"four-floor", true, 0, 0, least, 2048});
    if (mode == 3) {
        arms = {hybrid, {"two-floor", false, 0, 0, 5e-8f, 16384, Screen::TailLift}};
        for (float least : {5e-8f, 1e-8f, 1e-9f})
            arms.push_back({"two-floor", false, 0, 0, least, 16384, Screen::TailLift, 256});
        for (float least : {1e-5f, 1e-7f}) arms.push_back({"four-floor", true, 0, 0, least, 2048});
    }
    if (mode == 4) {
        arms = {hybrid};
        for (float least : {1e-7f, 5e-8f})
            for (float lift : {2.f, 3.f})
                for (int pins : {0, 64, 256, 1024, 4096})
                    arms.push_back({"two-floor", false, 0, 0, least, 16384, lift, pins});
    }
    arms.push_back(hybrid);
    for (auto& arm : arms) {
        auto start = [&](const B* x, int n) {
            if (arm.four)
                four.run(d, x, n, logits, true);
            else
                index.estimate(d, x, n, logits, arm.lift);
        };
        auto finish = [&](const B* x, int n) {
            if (arm.gather) {
                index.shortlist(d, n, logits, arm.gather);
                borrow<<<dim3(arm.gather, n), 256, 0, d.s>>>(other, index.ids, logits, arm.gather * 256);
            }
            if (arm.keep) index.polish(d, x, n, logits, arm.keep);
            if (arm.least > 0) index.refine_above(d, x, n, logits, arm.least, arm.cap, arm.pins);
        };
        int wrong = 0;
        for (int i = 0; i < rows; i += 8) {
            int n = std::min(rows - i, 8), expected[8], actual[8];
            auto x = v + i * D;
            bf.run(d, x, n, saved, true);
            if (arm.gather) four.run(d, x, n, other, true);
            start(x, n);
            GPU(cudaMemcpyAsync(first, logits, n * size_t(Padded) * 4, cudaMemcpyDeviceToDevice, d.s));
            finish(x, n);
            staged_error<<<n, 512, 0, d.s>>>(saved, first, logits, scores + i, inv);
            for (auto target : {saved, logits}) cap<<<dim3(div_up(V, 256), n), 256, 0, d.s>>>(target);
            sampler.pick(d, saved, n, 0, nullptr, expected);
            sampler.pick(d, logits, n, 0, nullptr, actual);
            for (int j = 0; j < n; j++) wrong += expected[j] != actual[j];
        }
        GPU(cudaMemcpyAsync(errors.data(), scores, sizeof(Distance) * rows, cudaMemcpyDeviceToHost, d.s));
        d.sync();
        double kl = 0, tv = 0, tail = 0, estimate = 0, refined = 0;
        float max_kl = 0, max_tail = 0;
        int most = 0;
        for (auto& e : errors) {
            if (!std::isfinite(e.kl)) throw std::runtime_error("bad distribution");
            kl += e.kl / rows;
            tv += e.tv / rows;
            tail += e.tail / rows;
            estimate += e.estimate / rows;
            refined += double(e.refined) / rows;
            max_kl = std::max(max_kl, e.kl);
            max_tail = std::max(max_tail, e.tail);
            most = std::max(most, e.refined);
        }
        double fixed = arm.four ? Four : Two;
        double extra = (arm.keep ? arm.keep * 256 : refined) + arm.gather * 256;
        printf("%s,%d,%d,%g,%d,%g,%d,%d,%.6g,%.6g,%.6g,%.6g,%.6g,%.6g,%.1f,%d,%d", arm.name.c_str(),
               arm.gather, arm.keep, arm.least, arm.cap, arm.lift, rows, wrong, kl, max_kl, tv, tail,
               max_tail, estimate, refined, most, arm.pins);
        for (int n : {1, 4, 8}) printf(",%.1f", (fixed + n * extra * Row) / 1e6);
        for (int n : {1, 4, 8}) {
            // The refined count depends on the row: walk through the file.
            int turn = 0;
            printf(",%.4f", arm.gather ? 0.f : time_ms(d, [&] {
                       auto x = v + (turn++ * 37 % (rows / n)) * n * D;
                       start(x, n);
                       finish(x, n);
                   }));
        }
        puts("");
        fflush(stdout);
    }
}

void study(Device& d, Screen& index, Linear bf, B* v, int rows, float* saved, float* logits,
           Sampler& sampler) {
    auto scores = d.pool.get<float2>(rows);
    std::vector<float2> errors(rows);
    int expected[MaxCheck], actual[MaxCheck];
    for (int bits : {8, 6, 5, 4}) {
        Linear h{bf.weight, Padded, D};
        h.prepare(d, bits);
        for (int keep : {0, 2, 4, 8}) {
            if (bits >= 6 && keep > 2) continue;
            int mismatches = 0;
            auto project = [&](const B* x, int n) {
                h.run(d, x, n, logits, true);
                if (keep) index.polish(d, x, n, logits, keep);
            };
            for (int i = 0; i < rows; i += 8) {
                int n = std::min(rows - i, 8);
                bf.run(d, v + i * D, n, saved, true);
                project(v + i * D, n);
                for (auto target : {saved, logits}) cap<<<dim3(div_up(V, 256), n), 256, 0, d.s>>>(target);
                conditional_error<<<n, 512, 0, d.s>>>(saved, logits, scores + i);
                sampler.pick(d, saved, n, 0, nullptr, expected);
                sampler.pick(d, logits, n, 0, nullptr, actual);
                for (int j = 0; j < n; j++) mismatches += expected[j] != actual[j];
            }
            GPU(cudaMemcpyAsync(errors.data(), scores, sizeof(float2) * rows, cudaMemcpyDeviceToHost, d.s));
            d.sync();
            double sum = 0, tv = 0;
            float largest = 0;
            for (auto v : errors) {
                if (!std::isfinite(v.x) || !std::isfinite(v.y))
                    throw std::runtime_error("bad distribution");
                sum += v.x;
                tv += v.y;
                largest = std::max(largest, v.x);
            }
            printf("bits=%d keep=%d rows=%d wrong=%d kl=%.7g tv=%.7g max_kl=%.7g", bits, keep, rows,
                   mismatches, sum / rows, tv / rows, largest);
            for (int n : {1, 4, 7, 8})
                if (n <= rows) printf(" n%d_ms=%.4f", n, time_ms(d, [&] { project(v, n); }));
            puts("");
            fflush(stdout);
        }
    }
}

int main(int argc, char** argv) {
    if (argc != 2 && argc != 3) {
        std::cerr << "usage: head hidden.bf16 [temperature]\n";
        return 1;
    }
    Device d;
    auto& p = d.pool;
    auto load = [&](std::string fn, size_t offset, size_t bytes) {
        std::ifstream file(fn, std::ios::binary);
        file.seekg(offset);
        std::vector<char> buf(bytes);
        if (!file.read(buf.data(), bytes)) throw std::runtime_error("read " + fn);
        auto out = p.get<B>(bytes / 2);
        GPU(cudaMemcpyAsync(out, buf.data(), bytes, cudaMemcpyHostToDevice, d.s));
        d.sync();
        return out;
    };
    auto model = std::string(getenv("INKLING_SNAPSHOT")) + "/model-00001-of-00001.safetensors";
    B* w = load(model, 8 + 148408 + 2292595872ull, Padded * D * 2);
    auto size = size_t(std::ifstream(argv[1], std::ios::binary | std::ios::ate).tellg());
    if (!size || size > 1ull << 30 || size % (2 * D)) throw std::runtime_error("invalid vector file");
    B* v = load(argv[1], 0, size);
    int rows = size / (2 * D);
    Screen index;
    index.init(d, w);
    Linear bf{w, Padded, D}, q = bf;
    bf.prepare(d, 16);
    q.prepare(d, 8);
    Guard guard;
    Linear plane = bf;
    plane.prepare(d, 12);
    guard.init(d, plane);
    auto saved = p.get<float>(MaxCheck * Padded);
    auto counts = p.get<U>(2);
    auto stress = p.get<B>(MaxCheck * D);
    tricky<<<dim3(D / 256, MaxCheck), 256, 0, d.s>>>(w, stress);
    Sampler s(p);
    float* logits = p.get<float>(MaxCheck * Padded);
    d.sync();
    float temp = argc == 3 ? std::stof(argv[2]) : 1.f;
    if (!(temp > 0)) throw std::runtime_error("the temperature must be positive");
    if (int mode = setting("GB10_HEAD_STUDY", 0); mode >= 2) {
        puts(
            "series,gather,keep,least,cap,lift,rows,wrong,kl,max_kl,tv,tail,max_tail,tail_estimate,refined,"
            "max_refined,pins,n1_mb,n4_mb,n8_mb,n1_ms,n4_ms,n8_ms");
        stages(d, index, bf, v, rows, saved, logits, s, 1.f / temp, mode);
        return 0;
    }
    if (flag("GB10_HEAD_STUDY")) {
        study(d, index, bf, v, rows, saved, logits, s);
        return 0;
    }
    auto run = [&](int kind, B* x, int n) {
        if (kind == 0)
            bf.run(d, x, n, logits, true);
        else if (kind == 1)
            q.run(d, x, n, logits, true);
        else if (kind == -1)
            plane.run(d, x, n, logits, true);
        else if (kind == -2)
            guard.search(d, x, n, logits);
        else
            index.search(d, x, n, logits, kind);
    };
    std::vector<int> expected(rows), got(rows);
    bool failed = false;
    for (int kind : {0, -1, -2, 1, 2, 4, 8, 16}) {
        GPU(cudaMemsetAsync(counts, 0, 2 * sizeof(U), d.s));
        int wrong = 0;
        for (int i = 0; i < rows; i += 8) {
            int n = std::min(rows - i, 8);
            if (kind == -2) bf.run(d, v + i * D, n, saved, true);
            run(kind, v + i * D, n);
            if (kind == -2) coverage<<<dim3(div_up(V, 256), n), 256, 0, d.s>>>(saved, logits, counts);
            cap<<<dim3(div_up(V, 256), n), 256, 0, d.s>>>(logits);
            s.pick(d, logits, n, 0, nullptr, got.data() + i);
            for (int j = i; j < i + n; j++) {
                if (!kind) expected[j] = got[j];
                wrong += got[j] != expected[j];
            }
        }
        if (kind <= 0 && wrong) failed = true;
        if (kind == -2) {
            U data[2];
            GPU(cudaMemcpyAsync(data, counts, sizeof(data), cudaMemcpyDeviceToHost, d.s));
            d.sync();
            printf("retained=%.7f changed=%u ", double(data[0]) / (rows * V), data[1]);
            if (data[1]) failed = true;
        }
        printf("head=%s bin_keep=%d wrong=%d n=%d match=%.6f",
               kind == 0    ? "bf16"
               : kind == 1  ? "int8"
               : kind == -1 ? "plane"
               : kind == -2 ? "guard"
                            : "screen",
               kind < 2 ? 0 : kind, wrong, rows, 1. - double(wrong) / rows);
        for (int n : {1, 4, 7, 8, 16})
            if (n <= rows) {
                float ms = time_ms(d, [&] { run(kind, v, n); });
                printf(" n%d_ms=%.4f", n, ms);
            }
        puts("");
        fflush(stdout);
    }
    for (int n : {1, 2, 5, 8, 9, 12, 16}) {
        int first[MaxCheck], second[MaxCheck];
        for (int mode : {0, -2}) {
            run(mode, stress, n);
            cap<<<dim3(div_up(V, 256), n), 256, 0, d.s>>>(logits);
            s.pick(d, logits, n, 0, nullptr, mode == 0 ? first : second);
        }
        for (int j = 0; j < n; j++)
            if (first[j] != second[j]) failed = true;
    }
    if (failed) throw std::runtime_error("different greedy result on BF16 paths");
    puts("BF16 greedy checks passed");
}
