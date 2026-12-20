#pragma once
#include "base.cuh"

struct Offer {
    int token;
    int count;
    int ids[16];
    float q[16];
    float accept;
    float draw;
};

struct Sampler {
    Offer* proposals;
    float *tmp, *probs, *overlap;
    int* out;
    explicit Sampler(Pool&);
    void pick(Device&, float*, int, float, const Offer*, int*);
};
