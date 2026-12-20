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
    int draft_keep = 0, greedy_keep = 0, polish = 0;
    bool screen = false;
    const B *embed, *embed_norm, *norm;
    const float* final;
    int capacity, compact_until = 0, staged_until = 0;
    int *ids, *position;
    std::map<int, cudaGraphExec_t> graphs;
    B *blocks[7], *x, *key, *value, *dyn, *av, *mv, *proj, *mlp, *taps, *hidden, *pair, *z;
    float *dest, *msg, *gain, *forget, *logits;
    bool perturb = false, paired = false;
    Model(const char*, int);
    ~Model();
    void forward(Position pos, int n, int checks);
    void invoke(int pos, int n, int checks);
    void compact_prefix(int pos, bool prepare);
    void blend(const Layer&, int, const float*, const float*, B*, int);
    bool blend3(const Layer&, const float*, int);
    bool controller_gates(const Controller*, const B* const*, float* const*, float* const*, int, int);
};
