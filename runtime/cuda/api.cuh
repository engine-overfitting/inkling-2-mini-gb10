#pragma once
#include "draft.cuh"
#include "sample.cuh"
#include "image.cuh"
#include <memory>
#include <exception>

namespace {
thread_local std::string error;

struct Runtime {
    Model m;
    Byte* saved = nullptr;
    int saved_pos = -1;
    Sampler sampler;
    std::unique_ptr<Draft> draft;
    std::unique_ptr<Mtp> mtp;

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
        m.screen = greedy && (m.greedy_keep || m.guard.radius);
        GPU(cudaMemcpyAsync(m.ids, ids, n * sizeof(int), cudaMemcpyHostToDevice, m.d.s));
        if (engine->mtp) engine->mtp->advance(m, pos, false);
        m.invoke(pos, n, rows);
        if (m.moe.traffic) {
            int batches[48];
            GPU(cudaMemcpyAsync(batches, m.moe.traffic, sizeof(batches), cudaMemcpyDeviceToHost, m.d.s));
            m.d.sync();
            int f4 = 0, f8 = 0;
            for (int visit = 0; visit < 48; visit++) (visit < 44 ? f4 : f8) += batches[visit];
            fprintf(stderr, "TRAFFIC %d %d %d %d\n", pos, n, f4, f8);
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
        engine->draft->condition(m, start, pos);
        engine->draft->propose(m, pos, token, scores);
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
        engine->sampler.pick(m.d, m.logits, n, temp, q, tokens);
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
