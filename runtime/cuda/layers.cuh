#pragma once
#include "cache.cuh"
#include <map>

struct Controller {
    Linear down, gain, forget;
};

struct Layer {
    Linear q, r, gate, sink, k, v, o;
    Linear dyn[2];
    const B *rel, *clip[2], *norm[4], *conv[4];
    const float *qa, *qm, *cross[4];
    Controller control[4];
    Experts experts;
    bool global;
    void init(Device&, Weights&, int, Byte*);
};

struct Stack {
    B* x[5];
};

struct State {
    KV kv;
    B* hist[4];
};

struct Stream {
    const B* x;
    B* hist;
    const B* w;
    int width;

    DEV float raw(int t, int c, int pos) const {
        if (t >= 0) return float(x[t * width + c]);
        if (pos + t < 0) return 0.f;
        return float(hist[((pos + t) % History) * width + c]);
    }

    DEV B conv(int t, int c, int pos, const B* dyn = nullptr) const {
        float v = 0;
#pragma unroll
        for (int j = 0; j < 4; j++) {
            float a = dyn ? float(w[j * width + c]) + float(dyn[t * 32 + (c / 128) * 4 + j])
                          : float(w[c * 4 + j]);
            v = fmaf(a, raw(dyn ? t - j : t - 3 + j, c, pos), v);
        }
        return B((v + raw(t, c, pos)) * (dyn ? 1.f / 3.f : 0.447213595499958f));
    }

    // conv() for the channels c and c + 1 (c even), with every load issued
    // before the first use. The static weights need 8-byte alignment.
    DEV float2 conv2(int t, int c, int pos, const B* dyn) const {
        float2 row[4], a[4];
#pragma unroll
        for (int j = 0; j < 4; j++) {
            int s = t - 3 + j;
            bool live = pos + s >= 0;
            const B* p = s >= 0 ? x + s * width : hist + (live ? (pos + s) % History : 0) * width;
            float2 u = widen(*reinterpret_cast<const U*>(p + c));
            row[j] = live ? u : float2{0, 0};
        }
        if (dyn) {
#pragma unroll
            for (int j = 0; j < 4; j++) {
                float2 u = widen(*reinterpret_cast<const U*>(w + j * width + c));
                float add = float(dyn[t * 32 + (c / 128) * 4 + j]);
                a[3 - j] = {u.x + add, u.y + add};
            }
        } else {
            uint2 u = reinterpret_cast<const uint2*>(w)[c], v = reinterpret_cast<const uint2*>(w)[c + 1];
            float2 e[4] = {widen(u.x), widen(u.y), widen(v.x), widen(v.y)};
            a[0] = {e[0].x, e[2].x};
            a[1] = {e[0].y, e[2].y};
            a[2] = {e[1].x, e[3].x};
            a[3] = {e[1].y, e[3].y};
        }
        float2 v = {0, 0};
#pragma unroll
        for (int k = 0; k < 4; k++) {
            int j = dyn ? 3 - k : k;
            v.x = fmaf(a[j].x, row[j].x, v.x);
            v.y = fmaf(a[j].y, row[j].y, v.y);
        }
        float scale = dyn ? 1.f / 3.f : 0.447213595499958f;
        return {float(B((v.x + row[3].x) * scale)), float(B((v.y + row[3].y) * scale))};
    }
};

struct Inputs {
    Stream a[4];
};

struct Pair {
    const B *x, *y;
};

struct Model {
    Device d;
    Weights weights;
    AttnScratch att;
    MoeScratch moe;
    State states[48];
    Layer layers[24];
    Linear head;
    Screen index;
    Guard guard;
    int draft_keep = 0, greedy_keep = 0, polish = 0, head_screen = 0, head_floor = 0, head_pins = 0;
    bool screen = false;
    const B *embed, *embed_norm, *norm;
    const float* final;
    int capacity, compact_until = 0, staged_until = 0;
    int *ids, *position; // position[1] is the progress word of the herald
    Span* spans = nullptr;
    int *stages = nullptr, heralds = 0, herald_at = 0;
    std::map<int, cudaGraphExec_t> graphs;
    B *blocks[7], *x, *key, *value, *dyn, *av, *mv, *proj, *mlp, *taps, *hidden, *pair, *z;
    float *dest, *msg, *gain, *forget, *logits;
    bool perturb = false, paired = false;
    Model(const char*, int);
    ~Model();
    void plan_herald();
    void add_herald(cudaGraph_t);
    Beacon beacon(Position pos, int n, int stage, int at) const;
    void forward(Position pos, int n, int checks);
    void invoke(int pos, int n, int checks);
    void compact_prefix(int pos, bool prepare);
    void blend(const Layer&, int, const float*, const float*, B*, int, bool paired_row = false);
    bool blend3(const Layer&, const float*, int, bool paired_rows = false);
    bool controller_gates(const Controller*, const B* const*, float* const*, float* const*, int, int,
                          const float* const* a = nullptr, const float* const* b = nullptr);
};
