#pragma once
#include "layers.cuh"

struct DraftScores {
    int id[7][16];
    float score[7][16][16];
};

struct DraftLayer {
    Linear conv[2], q, k, v, o, gate, up, down;
    const B *kernel[2], *norm[2], *qn, *kn;
    B *keys, *values;
};

struct Draft {
    Weights w;
    DraftLayer layers[5];
    Linear fc, hp, head;
    const B *projected_norm, *last_norm, *pred, *succ;
    B *features, *context, *k, *v, *q, *query, *piece, *prob, *hid, *residual, *proj, *cv, *delta, *ga, *up,
        *low;
    float *logits, *stage;
    int* top;
    DraftScores* scores;
    Draft(Model&, const char*);
    void reserve(Model&);
    void condition(Model&, int, int);
    void propose(Model&, int, int, DraftScores*);
    ~Draft();

    // GB10_DRAFT_FUSE: the query block as one captured graph (proposal.cuh).
    bool fused = false, narrow = false;
    cudaGraphExec_t graphs[MaxCheck + 1]{};
    int pending = 0;
    // GB10_DRAFT_SHARE: one read of the key and value weights serves the
    // block and the committed rows.
    bool share = false;
    cudaEvent_t* mark = nullptr; // GB10_CLOCK: end of the query block
    int* at = nullptr;
    float *part, *listed, *best;
    float2* stat;
    B* rows;
    void prepare_fused(Model&);
    void condition_fused(Model&, int n);
    void place_long(Model&, const DraftLayer&, int n);
    void block(Model&, int n);
    void launch(Model&, int pos, int anchor);
};

struct MarkovRow {
    int id[16];
    float logit[16], q[16];
    int selected;
};

static_assert(sizeof(MarkovRow) == 49 * 4);

struct MtpLayer {
    Linear q, k, v, o, up, gate, down, context_k, context_v;
    const B *pre, *post, *feature, *qn, *kn, *context_norm;
    B *keys, *values;
};

// The official MTP sidecar. The query stack shares GQA, RoPE and
// projection code with DFlash. Its Markov chain runs left to right.
struct Mtp {
    Weights w;
    MtpLayer layers[3];
    B *alpha, *q, *query, *piece, *prob, *k, *v, *context, *hid, *residual, *delta, *gate, *up;
    B *input, *state, *latent;
    const B *mask, *last, *frontier, *rnn, *bias, *correction, *offset, *table;
    float *stage, *logits, *fixed;
    MarkovRow* scores;
    int keep;
    // The optional global projection is a derived view of committed
    // features. [first, cursor) is the only persistent valid interval.
    KV global{};
    int first = 0, cursor = 0, window = 0;
    void advance(Model&, int pos, bool flush);
    Mtp(Model&, const char*);
    void propose(Model&, int, int, int, const float*, float, MarkovRow*);
};
