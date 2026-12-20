#pragma once

// A document image contains no device addresses. Store complete KV tiles
// and the live segments of the three rings. The loader derives every
// transfer from the current capacity and the validated token count.
// Images may move between capacities. Cache precision is part of the ABI.
namespace image {
constexpr size_t Chunk = 16ull << 20;

struct Segment {
    Byte* dev;
    size_t offset, size;
    int first, last;
};

struct Layout {
    std::vector<Segment> segments;
    const int width;
    size_t bytes = 0;

    explicit Layout(Model& m, int pos) : width(m.states[0].kv.wide ? 2 : 1) {
        tail(m.taps, pos, 2047, Ring, 4 * D * sizeof(B));
        for (auto& state : m.states) {
            for (int i = 0; i < 4; i++) tail(state.hist[i], pos, 3, History, (i < 2 ? K : D) * sizeof(B));
            KV k = state.kv;
            int lo = k.global ? 0 : std::max(pos - 1023, 0);
            int first = (lo / 16 * 16) % k.capacity;
            int span = (div_up(pos, 16) - lo / 16) * 16;
            int left = std::min(span, k.capacity - first);
            size_t stride = 128 * width;
            for (auto table : {k.keys, k.values}) {
                for (int h = 0; h < 8; h++) {
                    auto row = static_cast<Byte*>(table) + stride * h * k.capacity;
                    int end = (pos - 1 + 16) % 16 + 1;
                    add(row + stride * first, stride * left, lo % 16, span > left ? 16 : end);
                    add(row, stride * (span - left), 0, end);
                }
            }
        }
    }

    void add(Byte* ptr, size_t size, int first = 0, int last = 16) {
        while (size) {
            size_t n = std::min(size, Chunk);
            segments.push_back({ptr, bytes, n, first, n == size ? last : 16});
            bytes += n;
            ptr += n;
            first = 0;
            size -= n;
        }
    }

    void tail(void* data, int pos, int keep, int ring, size_t stride) {
        int n = std::min(pos, keep);
        int first = (pos - n) % ring;
        int left = std::min(n, ring - first);
        auto base = static_cast<Byte*>(data);
        add(base + first * stride, left * stride);
        add(base, (n - left) * stride);
    }

    // The last tile can contain unaccepted proposals or stale data from
    // an earlier conversation. Clear every byte outside the live window.
    void scrub(Byte* data, const Segment& seg) const {
        auto clear = [&](Byte* tile, int lo, int hi) {
            for (int i = 0; i < 16 * 128; i++) {
                int row = (i / 32) % 8 + ((i / 2) % 2) * 8;
                if (row < lo || row >= hi) memset(tile + width * i, 0, width);
            }
        };
        if (seg.first) clear(data, seg.first, 16);
        if (seg.last < 16) clear(data + seg.size - width * 16 * 128, 0, seg.last);
    }
};

struct Header {
    uint64_t magic, position, width, bytes, segments, digest;
};

static_assert(sizeof(Header) == 48);

inline void transfer(int fd, void* data, size_t n, size_t offset, bool save) {
    Byte* ptr = static_cast<Byte*>(data);
    while (n) {
        auto done = save ? pwrite(fd, ptr, n, offset) : pread(fd, ptr, n, offset);
        if (done < 0 && errno == EINTR) continue;
        if (done <= 0) throw std::runtime_error("session image I/O failed");
        ptr += done;
        n -= done;
        offset += done;
    }
}

// Accidental corruption detection for trusted, local images.
inline uint64_t digest(const Byte* data, size_t n) {
    uint64_t h = 14695981039346656037ull;
    for (size_t i = 0; i < n; i += 8) {
        uint64_t word;
        memcpy(&word, data + i, 8);
        h = (h ^ word) * 1099511628211ull;
    }
    return h;
}

void copy(Model& m, int pos, int fd, size_t at, bool save) {
    if (pos < 0 || pos >= m.capacity) throw std::runtime_error("invalid image position");
    Layout layout(m, pos);
    Header manifest{0x314b564e494247ull, uint64_t(pos),          uint64_t(layout.width),
                    layout.bytes,        layout.segments.size(), 0};
    size_t start = at + sizeof(Header);
    if (!save) {
        Header actual;
        transfer(fd, &actual, sizeof(actual), at, false);
        struct stat st{};
        if (memcmp(&manifest, &actual, offsetof(Header, digest)) || fstat(fd, &st) ||
            size_t(st.st_size) != start + layout.bytes)
            throw std::runtime_error("incompatible image length, KV format or version");
        manifest.digest = actual.digest;
    }
    if (layout.bytes == 0) {
        if (save) transfer(fd, &manifest, sizeof(manifest), at, true);
        return;
    }
    m.d.sync();
    // Restore to staging first. Bad reads and checksum failures leave
    // an existing session intact. The staging pool dies after the copy.
    Pool temporary;
    Byte* staged = save ? nullptr : temporary.get<Byte>(layout.bytes);
    size_t hold = std::min(Chunk, layout.bytes);
    int workers = int(std::min(size_t(8), div_up(layout.bytes, Chunk)));
    Byte* buffer;
    GPU(cudaMallocHost(&buffer, workers * hold));
    std::unique_ptr<Byte, decltype(&cudaFreeHost)> release(buffer, cudaFreeHost);
    std::vector<uint64_t> hashes(layout.segments.size());
    std::atomic<size_t> next{0};
    std::vector<std::future<void>> jobs;
    for (int worker = 0; worker < workers; worker++) {
        jobs.push_back(std::async(std::launch::async, [&, worker] {
            cudaStream_t stream;
            GPU(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
            std::unique_ptr<CUstream_st, decltype(&cudaStreamDestroy)> guard(stream, cudaStreamDestroy);
            auto block = buffer + worker * hold;
            for (;;) {
                size_t i = next.fetch_add(1);
                if (i >= layout.segments.size()) break;
                auto seg = layout.segments[i];
                if (save) {
                    GPU(cudaMemcpyAsync(block, seg.dev, seg.size, cudaMemcpyDeviceToHost, stream));
                    GPU(cudaStreamSynchronize(stream));
                    layout.scrub(block, seg);
                } else
                    transfer(fd, block, seg.size, start + seg.offset, false);
                hashes[i] = digest(block, seg.size);
                if (save)
                    transfer(fd, block, seg.size, start + seg.offset, true);
                else {
                    GPU(cudaMemcpyAsync(staged + seg.offset, block, seg.size, cudaMemcpyHostToDevice,
                                        stream));
                    GPU(cudaStreamSynchronize(stream));
                }
            }
        }));
    }
    for (auto& job : jobs) job.get();
    uint64_t hash = digest(reinterpret_cast<const Byte*>(hashes.data()), hashes.size() * 8);
    if (save) {
        manifest.digest = hash;
        transfer(fd, &manifest, sizeof(manifest), at, true);
    } else {
        if (manifest.digest != hash) throw std::runtime_error("image checksum mismatch");
        for (auto seg : layout.segments)
            GPU(cudaMemcpyAsync(seg.dev, staged + seg.offset, seg.size, cudaMemcpyDeviceToDevice, m.d.s));
        m.d.sync();
    }
}
} // namespace image
