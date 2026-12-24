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

// Transfers that leave the page cache as it is. Moving 16 GiB through the
// cache competes with the pool for free pages and evicts the checkpoint.
struct Direct {
    static constexpr size_t Page = 4096;
    int cached, fd;

    Direct(int source, bool save) : cached(source) {
        auto name = "/proc/self/fd/" + std::to_string(source);
        fd = open(name.c_str(), (save ? O_WRONLY : O_RDONLY) | O_CLOEXEC | O_DIRECT);
    }

    ~Direct() {
        if (fd >= 0) close(fd);
    }

    Direct(const Direct&) = delete;
    Direct& operator=(const Direct&) = delete;

    // Take a segment from the cache if all of it is there, else read the
    // aligned file blocks around it. The buffer needs two spare pages.
    // Returns the segment's first byte, or null if the filesystem or the
    // memory does not support the transfer.
    Byte* read(Byte* block, size_t n, size_t offset) const {
        iovec whole{block, n};
        if (preadv2(cached, &whole, 1, offset, RWF_NOWAIT) == ssize_t(n)) return block;
        size_t front = offset % Page, want = front + n, done = 0;
        while (fd >= 0 && done < want) {
            auto got = pread(fd, block + done, div_up(want, Page) * Page - done, offset - front + done);
            if (got < 0 && errno == EINTR) continue;
            if (got <= 0 || (size_t(got) % Page && done + got < want)) return nullptr;
            done += got;
        }
        return fd >= 0 ? block + front : nullptr;
    }

    // Write the whole file blocks inside a segment directly and its two ends
    // through the cache. The data start at the same offset within a page as
    // in the file. Whatever the direct write leaves takes the buffered path.
    void write(Byte* data, size_t n, size_t offset) const {
        size_t head = std::min(n, (Page - offset % Page) % Page);
        size_t body = (n - head) / Page * Page, done = 0;
        while (fd >= 0 && done < body) {
            auto put = pwrite(fd, data + head + done, body - done, offset + head + done);
            if (put < 0 && errno == EINTR) continue;
            if (put <= 0 || size_t(put) % Page) break;
            done += put;
        }
        if (head) transfer(cached, data, head, offset, true);
        size_t rest = head + done;
        if (rest < n) transfer(cached, data + rest, n - rest, offset + rest, true);
    }
};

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
    // Two spare pages per worker for the aligned ends of a direct transfer.
    size_t slot = div_up(hold, Direct::Page) * Direct::Page + 2 * Direct::Page;
    std::unique_ptr<Direct> direct;
    if (setting("GB10_IMAGE_DIRECT", 1)) direct = std::make_unique<Direct>(fd, save);
    Byte* buffer;
    GPU(cudaMallocHost(&buffer, workers * slot));
    std::unique_ptr<Byte, decltype(&cudaFreeHost)> release(buffer, cudaFreeHost);
    std::vector<uint64_t> hashes(layout.segments.size());
    std::atomic<size_t> next{0};
    std::vector<std::future<void>> jobs;
    for (int worker = 0; worker < workers; worker++) {
        jobs.push_back(std::async(std::launch::async, [&, worker] {
            cudaStream_t stream;
            GPU(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
            std::unique_ptr<CUstream_st, decltype(&cudaStreamDestroy)> guard(stream, cudaStreamDestroy);
            auto block = buffer + worker * slot;
            for (;;) {
                size_t i = next.fetch_add(1);
                if (i >= layout.segments.size()) break;
                auto seg = layout.segments[i];
                auto data = block;
                if (save) {
                    data = block + (start + seg.offset) % Direct::Page;
                    GPU(cudaMemcpyAsync(data, seg.dev, seg.size, cudaMemcpyDeviceToHost, stream));
                    GPU(cudaStreamSynchronize(stream));
                    layout.scrub(data, seg);
                } else {
                    data = direct ? direct->read(block, seg.size, start + seg.offset) : nullptr;
                    if (!data) transfer(fd, data = block, seg.size, start + seg.offset, false);
                }
                hashes[i] = digest(data, seg.size);
                if (save) {
                    if (direct)
                        direct->write(data, seg.size, start + seg.offset);
                    else
                        transfer(fd, data, seg.size, start + seg.offset, true);
                } else {
                    GPU(cudaMemcpyAsync(staged + seg.offset, data, seg.size, cudaMemcpyHostToDevice,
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
