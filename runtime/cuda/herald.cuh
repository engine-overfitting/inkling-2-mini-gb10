#pragma once

// A verification round reads its large weight products at nearly the rate
// of the bus, and the bus idles in part while the small kernels between
// them run. A product cannot ask L2 for the weights of the next one as it
// finishes: its own last loads then queue behind that request, and the
// small kernels wait for them. The herald is one small grid without edges
// in the verification graph. It runs beside all other launches, watches a
// progress word that the products write, and asks L2 for the next weights
// at about the rate of the bus. It reads immutable weights only and writes
// nothing, so no result can depend on it.
struct Orders {
    static constexpr int Stages = 3 * 48 + 1;
    static constexpr unsigned Chunk = 4096; // bytes of one request
    // A global scan of more rows evicts what was requested before it.
    static constexpr int Longest = 8192;
    const Span* spans;
    const int* first; // Stages + 1 offsets into spans
    const int *progress, *pos;
};

__global__ void herald(const __grid_constant__ Orders o) {
    if (threadIdx.x) return;
    auto progress = reinterpret_cast<const volatile int*>(o.progress);
    for (int stage = 1; stage < Orders::Stages; stage++) {
        const int from = o.first[stage], to = o.first[stage + 1];
        if (from == to) continue;
        // The output projection of a global visit, before its scan.
        if (stage % 18 == 16 && *o.pos > Orders::Longest) continue;
        const auto start = clock64();
        int now;
        while ((now = *progress) < stage) {
            // The other launches never wait for this grid. Should they not
            // run beside it, give up instead of holding the graph.
            if (clock64() - start > 50000000) return;
            __nanosleep(200);
        }
        if (now > stage) continue; // too late to be of use
        for (int j = from; j < to; j++) {
            const Span s = o.spans[j];
            for (size_t a = size_t(blockIdx.x) * Orders::Chunk; a < s.bytes;
                 a += size_t(gridDim.x) * Orders::Chunk)
                warm(s.p + a, unsigned(s.bytes - a), Orders::Chunk);
        }
    }
}
