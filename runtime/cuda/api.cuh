#pragma once
#include "draft.cuh"
#include "sample.cuh"
#include "image.cuh"
#include <memory>
#include <exception>
#include <time.h>

namespace {
thread_local std::string error;

// GB10_CLOCK=1 prints where the time of each verification round goes:
// microseconds on the host from the entry of gb_eval, and the device spans
// of the graph and of the sampling kernels from events on the stream.
struct Clock {
    bool on = flag("GB10_CLOCK");
    cudaEvent_t mark[4]{}, draft[3]{};
    bool drafted = false;
    timespec origin{};
    double host[4]{};

    void begin(cudaStream_t s) {
        if (!on) return;
        if (!mark[0])
            for (auto set : {mark, mark + 1, mark + 2, mark + 3, draft, draft + 1, draft + 2})
                GPU(cudaEventCreate(set));
        clock_gettime(CLOCK_MONOTONIC, &origin);
        GPU(cudaEventRecord(mark[0], s));
    }

    void lap(int i) {
        if (!on) return;
        timespec t;
        clock_gettime(CLOCK_MONOTONIC, &t);
        host[i] = (t.tv_sec - origin.tv_sec) * 1e6 + (t.tv_nsec - origin.tv_nsec) * 1e-3;
    }

    void record(int i, cudaStream_t s) {
        if (on) GPU(cudaEventRecord(mark[i], s));
    }

    // host: graph submitted, graph done, sampling done.
    void print(int n) {
        if (!on) return;
        float graph, gap, pick;
        GPU(cudaEventElapsedTime(&graph, mark[0], mark[1]));
        GPU(cudaEventElapsedTime(&gap, mark[1], mark[2]));
        GPU(cudaEventElapsedTime(&pick, mark[2], mark[3]));
        fprintf(stderr, "CLOCK %d %.1f %.1f %.1f %.1f %.1f %.1f\n", n, host[0], host[1], host[3],
                graph * 1e3, gap * 1e3, pick * 1e3);
        if (!drafted) return;
        drafted = false;
        GPU(cudaEventElapsedTime(&gap, draft[2], mark[0]));
        fprintf(stderr, "DRAFTED %.1f %.1f %.1f %.1f\n", span[0], span[1], span[2], gap * 1e3);
    }

    // Spans around a proposal: from the last sampled ID to the first draft
    // launch, the input projection, the query block, then (above) from its
    // end to the next verification.
    float span[3]{};
    void propose() {
        if (!on) return;
        cudaEvent_t e[4] = {mark[3], draft[0], draft[1], draft[2]};
        for (int i = 0; i < 3; i++) {
            GPU(cudaEventElapsedTime(&span[i], e[i], e[i + 1]));
            span[i] *= 1e3f;
        }
        drafted = true;
    }
};

struct Runtime {
    Model m;
    Byte* saved = nullptr;
    int saved_pos = -1;
    Sampler sampler;
    std::unique_ptr<Draft> draft;
    std::unique_ptr<Mtp> mtp;
    Clock clock;

    Runtime(const char* path, int capacity, const char* aux, bool builtin)
        : m(path, capacity), sampler(m.d.pool) {
        if (builtin)
            mtp = std::make_unique<Mtp>(m, aux);
        else if (aux)
            draft = std::make_unique<Draft>(m, aux);
    }
};
} // namespace

extern "C" const char* gb_error() {
    return error.c_str();
}

extern "C" Runtime* gb_open(const char* path, const char* draft, int capacity, bool builtin) {
    try {
        if (capacity < 1 || capacity > Context) throw std::runtime_error("invalid capacity");
        if (builtin && !draft) throw std::runtime_error("missing MTP file");
        auto r = std::make_unique<Runtime>(path, capacity, draft, builtin);
        fprintf(stderr, "Device storage %.3f GiB, context %d\n", r->m.d.pool.bytes / 1073741824., capacity);
        return r.release();
    } catch (const std::exception& e) {
        error = e.what();
        return nullptr;
    }
}

extern "C" void gb_close(Runtime* engine) {
    delete engine;
}

extern "C" int gb_image(Runtime* engine, int pos, int fd, uint64_t offset, bool save) {
    try {
        image::copy(engine->m, pos, fd, offset, save);
        if (!save) {
            engine->saved_pos = -1;
            engine->m.compact_until = 0;
            engine->m.staged_until = 0;
            if (engine->mtp) engine->mtp->first = engine->mtp->cursor = std::max(0, pos - 2047);
        }
        return 0;
    } catch (const std::exception& e) {
        error = e.what();
        return -1;
    }
}

extern "C" int gb_eval(Runtime* engine, int pos, const int* ids, int n, int rows, const char* trace,
                       float* output, bool greedy) {
    try {
        Model& m = engine->m;
        if (pos < 0 || n < 1 || n > MaxRows || pos > m.capacity - n || rows < 0 || rows > n ||
            rows > MaxCheck)
            throw std::runtime_error("invalid forward dimensions");
        m.d.trace = trace ? trace : "";
        engine->clock.begin(m.d.s);
        m.screen = greedy && (m.greedy_keep || m.guard.radius);
        GPU(cudaMemcpyAsync(m.ids, ids, n * sizeof(int), cudaMemcpyHostToDevice, m.d.s));
        if (engine->mtp) engine->mtp->advance(m, pos, false);
        m.invoke(pos, n, rows);
        engine->clock.record(1, m.d.s);
        engine->clock.lap(0);
        if (m.moe.traffic) {
            int batches[48];
            GPU(cudaMemcpyAsync(batches, m.moe.traffic, sizeof(batches), cudaMemcpyDeviceToHost, m.d.s));
            m.d.sync();
            int f4 = 0, f8 = 0;
            for (int visit = 0; visit < 48; visit++) (visit < 44 ? f4 : f8) += batches[visit];
            fprintf(stderr, "TRAFFIC %d %d %d %d\n", pos, n, f4, f8);
            // Per visit, to regress the expert launches of a kernel trace.
            static const bool visits = setting("GB10_TRAFFIC", 0) > 1;
            if (visits) {
                std::string line = "ROUTES " + std::to_string(pos) + " " + std::to_string(n);
                for (int jobs : batches) line += " " + std::to_string(jobs);
                fprintf(stderr, "%s\n", line.c_str());
            }
        }
        if (output && rows)
            GPU(cudaMemcpy2DAsync(output, V * sizeof(float), m.logits, Padded * sizeof(float),
                                  V * sizeof(float), rows, cudaMemcpyDeviceToHost, m.d.s));
        // Optional calibration vectors. Only --probe requests host logits.
        if (output && rows && flag("GB10_PROBE_HIDDEN")) {
            std::vector<B> hidden(rows * D);
            GPU(cudaMemcpyAsync(hidden.data(), m.hidden + (n - rows) * D, rows * D * sizeof(B),
                                cudaMemcpyDeviceToHost, m.d.s));
            m.d.sync();
            auto f = fopen("hidden.bf16", "ab");
            if (!f) throw std::runtime_error("cannot open hidden.bf16");
            bool ok = fwrite(hidden.data(), sizeof(B), hidden.size(), f) == hidden.size();
            if (fclose(f) || !ok) throw std::runtime_error("cannot write hidden states");
        }
        // A sampled verification always continues with gb_pick on the same
        // stream, which waits for both. Its kernels can then be queued
        // behind the graph instead of after a host round trip.
        static bool pipe = setting("GB10_PIPE", 0) != 0;
        if (!(pipe && rows && !output && !m.moe.traffic && m.d.trace.empty())) m.d.sync();
        engine->clock.lap(1);
        return 0;
    } catch (const std::exception& e) {
        error = e.what();
        return -1;
    }
}

extern "C" int gb_propose(Runtime* engine, int start, int pos, int token, DraftScores* scores) {
    try {
        auto& m = engine->m;
        if (!engine->draft || start < 0 || pos < start || pos >= m.capacity || token < 0 || token >= V)
            throw std::runtime_error("bad draft request");
        auto& clock = engine->clock;
        if (clock.on) {
            engine->draft->mark = &clock.draft[2];
            GPU(cudaEventRecord(clock.draft[0], m.d.s));
        }
        engine->draft->condition(m, start, pos);
        if (clock.on) GPU(cudaEventRecord(clock.draft[1], m.d.s));
        engine->draft->propose(m, pos, token, scores);
        if (engine->draft->fused) clock.propose();
        return 0;
    } catch (const std::exception& e) {
        error = e.what();
        return -1;
    }
}

extern "C" int gb_recur(Runtime* r, int start, int pos, int token, const float* draws, float temp,
                        MarkovRow* out) {
    try {
        if (!r->mtp || start < 0 || pos < start || pos >= r->m.capacity || token < 0 || token >= V)
            throw std::runtime_error("bad recurrent draft request");
        r->mtp->propose(r->m, start, pos, token, draws, temp, out);
        return 0;
    } catch (const std::exception& e) {
        error = e.what();
        return -1;
    }
}

extern "C" int gb_pick(Runtime* engine, int n, float temp, const Offer* q, int* tokens) {
    try {
        auto& m = engine->m;
        if (n < 1 || n > MaxCheck) throw std::runtime_error("invalid row count");
        engine->clock.record(2, m.d.s);
        engine->sampler.pick(m.d, m.logits, n, temp, q, tokens);
        engine->clock.lap(3);
        engine->clock.record(3, m.d.s);
        if (engine->clock.on) m.d.sync();
        engine->clock.print(n);
        return 0;
    } catch (const std::exception& e) {
        error = e.what();
        return -1;
    }
}

// A checkpoint owns just the mutable tail. All global entries below the
// checkpoint are immutable until the host invalidates the checkpoint.
extern "C" int gb_checkpoint(Runtime* r, int pos, bool save) {
    try {
        auto& m = r->m;
        if (pos < 0 || pos > m.capacity || (!save && r->saved_pos != pos))
            throw std::runtime_error("checkpoint unavailable");
        if (r->mtp) r->mtp->advance(m, pos, save);
        // Build the packed view of the immutable prefix here, not in the
        // first reply round: replies read it under every bridge setting.
        if (save) m.compact_prefix(pos, true);
        if (!r->saved) r->saved = m.d.pool.get<Byte>(320ull << 20);
        Byte* cursor = r->saved;
        auto copy = [&](void* data, size_t row, int height = 1, size_t pitch = 0) {
            if (!row) return;
            if (!pitch) pitch = row;
            if (cursor + row * height > r->saved + (320ull << 20))
                throw std::runtime_error("snapshot overflow");
            GPU(cudaMemcpy2DAsync(save ? cursor : data, save ? row : pitch, save ? data : cursor,
                                  save ? pitch : row, row, height, cudaMemcpyDeviceToDevice, m.d.s));
            cursor += row * height;
        };
        auto tail = [&](void* base, int end, int keep, int batch, size_t width) {
            int count = std::min(end, keep);
            int first = (end - count) % Ring;
            int left = std::min(count, Ring - first);
            copy(static_cast<Byte*>(base) + first * width, width * left, batch, width * Ring);
            copy(base, width * (count - left), batch, width * Ring);
        };
        tail(m.taps, pos, 2048, 1, 4 * D * sizeof(B));
        for (auto& state : m.states) {
            for (int j = 0; j < 4; j++) copy(state.hist[j], History * (j < 2 ? K : D) * sizeof(B));
            // Retain the complete tile that straddles the causal frontier.
            if (!state.kv.global)
                tail(state.kv.keys, div_up(pos, 16) * 16, 1040, 16, 128 * (state.kv.wide ? 2 : 1));
        }
        m.d.sync();
        if (save) r->saved_pos = pos;
        return 0;
    } catch (const std::exception& e) {
        error = e.what();
        return -1;
    }
}
