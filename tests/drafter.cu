// DFlash2's query block on random weights of the real shapes. The fused
// kernels must agree with the separate ones up to rounding, and the shared
// read of the key and value weights (GB10_DRAFT_SHARE) must not change a
// bit. All five layers use one set of weights, which keeps the test at
// about 3 GiB.
#include "../runtime/cuda/draft.cu"
#include <algorithm>
#include <cmath>
#include <cstring>

// The members of other units that draft.cu names but this test never calls.
Weights::Weights(Device&, const char*, Archive) {
    throw std::logic_error("no archive here");
}
size_t Weights::offset(const std::string&, size_t) const {
    throw std::logic_error("no archive here");
}
void AttnScratch::proposal(Device&, KV, int, int, const B*, B*) {
    throw std::logic_error("no recurrent drafter here");
}
void KV::reserve(Pool&) {
    throw std::logic_error("no recurrent drafter here");
}

namespace {
// Zeroed storage for a class whose constructor reads a checkpoint.
template <class T> union Blank {
    T value;
    Blank() { std::memset(static_cast<void*>(this), 0, sizeof(*this)); }
    ~Blank() {}
};

__global__ void noise(B* out, size_t n, float scale, float shift, unsigned seed) {
    size_t at = size_t(blockIdx.x) * 4096 + threadIdx.x;
    for (int i = 0; i < 4096; i += 256, at += 256) {
        if (at >= n) return;
        unsigned long long z = (at + 1) * 0x9e3779b97f4a7c15ull + seed * 0xbf58476d1ce4e5b9ull;
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
        z ^= z >> 31;
        out[at] = B(shift + scale * (float(z >> 40) / 8388608.f - 1.f));
    }
}

unsigned next_seed = 1;
B* random(Device& d, size_t n, float scale, float shift = 0) {
    B* p = d.pool.get<B>(n);
    noise<<<div_up(n, size_t(4096)), 256, 0, d.s>>>(p, n, scale, shift, next_seed++);
    return p;
}

Linear matrix(Device& d, int n, int k, int bits) {
    Linear l{random(d, size_t(n) * k, std::sqrt(3.f / k)), n, k};
    if (bits) l.prepare(d, bits);
    return l;
}

struct Path {
    const char* name;
    bool fused, narrow;
    bool share;
};

constexpr int Lengths[] = {5, 1500, 5000}, Rows[] = {1, 3, 9, 16};
bool brief = false; // one proposal per path, for the race detector

// Fill the draft history, then propose after 1, 3, 9 and 16 new rows.
std::vector<DraftScores> replay(Model& m, Draft& a, const Path& path) {
    a.fused = path.fused;
    a.narrow = path.narrow;
    a.share = path.share;
    for (auto& g : a.graphs) {
        if (g) GPU(cudaGraphExecDestroy(g));
        g = nullptr;
    }
    std::vector<DraftScores> out;
    for (int start : Lengths) {
        if (brief && start != 1500) continue;
        for (auto& l : a.layers)
            for (B* p : {l.keys, l.values}) GPU(cudaMemsetAsync(p, 0, K * 2 * W * sizeof(B), m.d.s));
        int pos = start, from = start > MaxCheck ? start : 0;
        a.condition(m, 0, from);
        for (int n : Rows) {
            if (brief && n != 9) continue;
            DraftScores r;
            a.condition(m, from, pos + n);
            a.propose(m, pos + n, 1000 + pos + n, &r);
            out.push_back(r);
            from = pos += n;
        }
    }
    m.d.sync();
    return out;
}

// Share of candidates in common and the largest score difference on them.
void compare(const std::vector<DraftScores>& x, const std::vector<DraftScores>& y, double& shared,
             double& error) {
    int same = 0, total = 0;
    error = 0;
    for (size_t r = 0; r < x.size(); r++)
        for (int i = 0; i < 7; i++)
            for (int j = 0; j < 16; j++) {
                total++;
                auto end = y[r].id[i] + 16, at = std::find(y[r].id[i], end, x[r].id[i][j]);
                if (at == end) continue;
                same++;
                if (!i)
                    error = std::max(error, std::fabs(double(x[r].score[0][0][j]) -
                                                      y[r].score[0][0][at - y[r].id[i]]));
            }
    shared = double(same) / total;
}

} // namespace

int main(int argc, char** argv) {
    brief = argc > 1 && !std::strcmp(argv[1], "brief");
    setenv("GB10_DRAFT_FUSE", "1", 1);
    setenv("GB10_DRAFT_SHARE", "1", 1);
    setenv("GB10_EARLY", "1", 1);
    setenv("GB10_WARM", "4096", 1);
    try {
        static Blank<Model> storage;
        static Blank<Draft> drafter;
        Model& m = storage.value;
        Draft& a = drafter.value;
        new (&m.d) Device;
        auto& d = m.d;
        m.draft_keep = 4;
        m.embed = random(d, size_t(Padded) * D, 1.f);
        m.embed_norm = random(d, D, .5f, 1.f);
        m.taps = random(d, size_t(Ring) * 4 * D, 1.f);
        m.index.init(d, m.embed);
        a.fc = matrix(d, D, 4 * D, 6);
        a.hp = matrix(d, 256, D, 0);
        a.projected_norm = random(d, D, .5f, 1.f);
        a.last_norm = random(d, D, .05f, .1f);
        a.pred = random(d, size_t(Padded) * 256, .3f);
        a.succ = random(d, size_t(Padded) * 256, .3f);
        auto& l = a.layers[0];
        for (int j = 0; j < 2; j++) {
            l.conv[j] = matrix(d, 576, D, 6);
            l.kernel[j] = random(d, 4 * D, .5f, .5f);
            l.norm[j] = random(d, D, .5f, 1.f);
        }
        l.q = matrix(d, W, D, 6);
        l.k = matrix(d, K, D, 6);
        l.v = matrix(d, K, D, 6);
        l.o = matrix(d, D, W, 6);
        l.gate = matrix(d, F, D, 4);
        l.up = matrix(d, F, D, 4);
        l.down = matrix(d, D, F, 4);
        l.qn = random(d, 128, .5f, 1.f);
        l.kn = random(d, 128, .5f, 1.f);
        for (int j = 1; j < 5; j++) a.layers[j] = l;
        auto& t = m.layers[0];
        t.q = t.gate = t.k = t.v = t.r = t.sink = l.q;
        a.reserve(m);
        if (!a.fused || !a.share) throw std::runtime_error("fused path not selected");

        const Path paths[] = {{"separate", false, false, false}, {"fused", true, false, false},
                              {"fused, shared read", true, false, true}, {"eight-bit", true, true, false},
                              {"eight-bit, shared read", true, true, true}};
        std::vector<std::vector<DraftScores>> runs;
        for (auto& p : paths) runs.push_back(replay(m, a, p));
        bool ok = true;
        const int reference[] = {0, 0, 1, 0, 3};
        for (int i = 1; i < 5; i++) {
            auto &x = runs[i], &y = runs[reference[i]];
            bool equal = !std::memcmp(x.data(), y.data(), x.size() * sizeof(DraftScores));
            double shared, error;
            compare(x, y, shared, error);
            // Only the shared read claims the bits of their reference.
            bool good = paths[i].share ? equal : shared > .8 && error < .5;
            ok &= good;
            printf("%s against %s: %zu proposals, %s, %.4f of the candidates shared, "
                   "first scores within %.4f%s\n",
                   paths[i].name, paths[reference[i]].name, x.size(), equal ? "same bits" : "other bits",
                   shared, error, good ? "" : "  FAILED");
        }
        for (auto g : a.graphs)
            if (g) GPU(cudaGraphExecDestroy(g));
        m.d.~Device();
        return ok ? 0 : 1;
    } catch (const std::exception& e) {
        fprintf(stderr, "%s\n", e.what());
        return 2;
    }
}
