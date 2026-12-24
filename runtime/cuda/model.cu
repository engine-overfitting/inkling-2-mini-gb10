#include "pointwise.cuh"
#include "early.cuh"
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/uio.h>
#include <unistd.h>
#include <future>
#include <atomic>
#include <cerrno>

namespace {
#include "blend.cuh"
#include "pair.cuh"
#include "fuse.cuh"
#include "herald.cuh"

struct File {
    int fd;
    void* bytes;
    size_t size;

    File(const char* path, size_t expected) : size(expected) {
        fd = open(path, O_RDONLY | O_CLOEXEC);
        if (fd < 0) throw std::runtime_error(std::string(path) + ": " + strerror(errno));
        struct stat st{};
        if (fstat(fd, &st) || size_t(st.st_size) != expected) {
            close(fd);
            throw std::runtime_error(std::string(path) + ": unexpected checkpoint length");
        }
        bytes = mmap(nullptr, size, PROT_READ, MAP_PRIVATE, fd, 0);
        if (bytes == MAP_FAILED) {
            close(fd);
            throw std::runtime_error("mmap failed");
        }
    }

    ~File() {
        close(fd);
        munmap(bytes, size);
    }

    // cudaMemcpy from a pageable 19 GB mapping serializes CPU staging.
    // A small pool of independent pinned readers keeps the copy queue full.
    void load(Byte* out, size_t base, size_t len, int readers) {
        constexpr size_t chunk = 32u << 20;
        Byte* data;
        GPU(cudaMallocHost(&data, readers * chunk));
        std::unique_ptr<Byte, decltype(&cudaFreeHost)> release(data, cudaFreeHost);
        std::atomic<size_t> next{0};
        std::vector<std::future<void>> jobs;
        for (int i = 0; i < readers; i++)
            jobs.push_back(std::async(std::launch::async, [&, i] {
                cudaStream_t stream;
                GPU(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
                std::unique_ptr<CUstream_st, decltype(&cudaStreamDestroy)> guard(stream, cudaStreamDestroy);
                auto buf = data + i * chunk;
                for (;;) {
                    size_t off = next.fetch_add(chunk);
                    if (off >= len) break;
                    size_t count = std::min(chunk, len - off), done = 0;
                    while (done < count) {
                        auto n = pread(fd, buf + done, count - done, base + off + done);
                        if (n < 0 && errno == EINTR) continue;
                        if (n <= 0) throw std::runtime_error("checkpoint read failed");
                        done += size_t(n);
                    }
                    GPU(cudaMemcpyAsync(out + off, buf, count, cudaMemcpyHostToDevice, stream));
                    GPU(cudaStreamSynchronize(stream));
                }
            }));
        for (auto& job : jobs) job.get();
    }
};
} // namespace

// The release archives have a fixed tensor manifest. Check the exact header
// fingerprint before scanning any offsets. This detects layout changes,
// not malicious modifications to tensor data. Use trusted checkpoints.
Weights::Weights(Device& d, const char* path, Archive kind) {
    struct Format {
        size_t bytes, header;
        uint64_t fingerprint;
    };

    constexpr Format formats[] = {{19526019168ull, 148408u, 0xe182a836e94e5dacull},
                                  {989975616ull, 8760u, 0x77d103180a33373eull},
                                  {635801416ull, 5664u, 0xee368daf007453baull}};
    auto fmt = formats[static_cast<int>(kind)];
    File f(path, fmt.bytes);
    size_t n = *static_cast<const uint64_t*>(f.bytes);
    if (n != fmt.header) throw std::runtime_error("unexpected header length");
    header.assign(static_cast<const char*>(f.bytes) + 8, n);
    uint64_t hash = 14695981039346656037ull;
    for (unsigned char c : header) hash = (hash ^ c) * 1099511628211ull;
    if (hash != fmt.fingerprint) throw std::runtime_error("unsupported tensor manifest");
    size_t bytes = f.size - n - 8;
    // The archive's expert tables start at offset 1184 modulo 4096.
    // Align the reordered MMA operands to complete cache lines.
    int front = kind == Archive::Model ? setting("GB10_PADDING", 2912) : 0;
    if (front < 0 || front > 4096 || front % 16) throw std::runtime_error("invalid checkpoint padding");
    data = d.pool.get<Byte>(bytes + front) + front;
    int readers = setting("GB10_READERS", 8);
    if (readers >= 1 && readers <= 20)
        f.load(data, n + 8, bytes, readers);
    else
        GPU(cudaMemcpyAsync(data, static_cast<const Byte*>(f.bytes) + 8 + n, bytes, cudaMemcpyHostToDevice,
                            d.s));
    d.sync();
}

size_t Weights::offset(const std::string& key, size_t bytes) const {
    auto i = header.find('"' + key + '"');
    if (i == std::string::npos) throw std::runtime_error("missing " + key);
    i = header.find('[', header.find("\"data_offsets\"", i));
    const char* start = header.c_str() + i + 1;
    char* end;
    auto a = strtoull(start, &end, 10);
    auto b = strtoull(end + 1, nullptr, 10);
    if (b - a != bytes) throw std::runtime_error("wrong size " + key);
    return a;
}

void Layer::init(Device& d, Weights& w, int index, Byte* tmp) {
    std::string base = "model.llm.layers." + std::to_string(index) + ".";
    auto a = base + "attn.";
    global = index % 6 == 5;
    q = w.linear(a + "wq_du.weight", Q);
    r = w.linear(a + "wr_du.weight", 384);
    gate = w.linear(a + "gate_attn.weight", Q);
    sink = w.linear(a + "attn_sink_proj.weight", 24);
    k = w.linear(a + "wk_dv.weight", K);
    v = w.linear(a + "wv_dv.weight", K);
    o = w.linear(a + "wo_ud.weight", D, Q);
    int bits = setting("GB10_DENSE", 16);
    for (auto matrix : {&q, &r, &gate, &k, &v, &o, &sink}) matrix->prepare(d, bits);
    rel = w.at(a + "rel_logits_proj.proj", 16 * 1024);
    clip[0] = w.at(a + "q_l2_clip.scale", Q);
    clip[1] = w.at(a + "rel_l2_clip.scale", 384);
    for (int j = 0; j < 2; j++) {
        std::string name = a + (j ? "v_sconv." : "k_sconv.");
        conv[j] = w.at(name + (global ? "static_w" : "weight"), 4 * K);
        if (global) {
            dyn[j] = w.linear(name + "weight_proj", 32);
            dyn[j].prepare(d, bits);
        }
    }
    conv[2] = w.at(base + "attn_sconv.weight", 4 * D);
    conv[3] = w.at(base + "mlp_sconv.weight", 4 * D);
    const char* ns[] = {"q", "k", "v"};
    for (int j = 0; j < 3; j++)
        norm[j] = w.at(base + (global ? std::string(ns[j]) + "_input_norm.weight" : "attn_norm.weight"), D);
    norm[3] = w.at(base + "mlp_norm.weight", D);
    qa = index ? w.at<float>("model.llm.attn_res.attn_queries." + std::to_string(index - 1),
                             D * (global ? 3 : 1))
               : nullptr;
    qm = w.at<float>("model.llm.attn_res.mlp_queries." + std::to_string(index), D);
    if (index >= 6 && index < 18) {
        auto common =
            w.at<float>("model.llm.middle_cycle_cross_pass_queries", 24 * D) + 2 * (index - 6) * D;
        auto kv = w.at<float>("model.llm.middle_cycle_cross_pass_kv_queries", 24 * D) + 2 * (index - 6) * D;
        cross[0] = common;
        cross[1] = kv;
        cross[2] = kv + D;
        cross[3] = common + D;
        const char* stream[] = {"attn", "k", "v", "mlp"};
        for (int j = 0; j < 4; j++) {
            auto c = base + "controllers." + stream[j] + ".";
            control[j].down = w.linear(c + "down_weight", 64, 2 * D);
            control[j].gain = w.linear(c + "gain_weight", D, 64);
            control[j].forget = w.linear(c + "forget_weight", D, 64);
            if (flag("GB10_BLEND")) {
                control[j].gain.prepare(d, 16);
                control[j].forget.prepare(d, 16);
            }
            if (fusion() & ThinRows) {
                control[j].down.thin(d);
                if (control[j].gain.pack) {
                    control[j].gain.thin(d);
                    control[j].forget.thin(d);
                }
            }
        }
    }
    auto path = base + "mlp.";
    experts.router = w.at(path + "gate.weight", 128 * D);
    experts.bias = w.at<float>(path + "gate.bias", 128);
    if (fusion() & ThinRows) {
        Linear router{experts.router, 128, D};
        router.thin(d);
        experts.router_plane = router.plane;
    }
    bool mx = experts.mx = index >= 20;
    for (int side = 0; side < 2; side++) {
        auto p = path + "experts." + (side ? "w2" : "w13") + "_weight";
        auto& m = side ? experts.down : experts.up;
        size_t count = 128ull * D * (side ? I : D);
        m.w = w.at<Byte>(p, count / (mx ? 1 : 2));
        m.scale = w.at<Byte>(p + "_scale", count / (mx ? 32 : 16));
        if (!mx) {
            m.amax = w.at<float>(p + "_amax", 128);
            float den;
            GPU(cudaMemcpyAsync(&den, w.at<float>(p + "_outer_scale_denominator", 1), 4,
                                cudaMemcpyDeviceToHost, d.s));
            d.sync();
            m.factor = 1.f / (1536.f * den);
        }
    }
    experts.prepare(d, tmp);
}

Model::Model(const char* path, int cap)
    : weights(d, path, Archive::Model), att(d.pool), moe(d.pool), capacity(cap) {
    auto& p = d.pool;
    embed = weights.at("model.llm.embed.weight", Padded * D);
    embed_norm = weights.at("model.llm.embed_norm.weight", D);
    norm = weights.at("model.llm.norm.weight", D);
    final = weights.at<float>("model.llm.attn_res.output_query", D);
    head = weights.linear("model.llm.unembed.weight", Padded);
    head.prepare(d, setting("GB10_HEAD", 16));
    draft_keep = setting("GB10_DRAFT_SCREEN", 0);
    greedy_keep = setting("GB10_GREEDY_SCREEN", 0);
    polish = setting("GB10_HEAD_REFINE", 0);
    head_screen = setting("GB10_HEAD_SCREEN", 0);
    if (head_screen < 0) throw std::runtime_error("GB10_HEAD_SCREEN must not be negative");
    head_pins = setting("GB10_HEAD_PINS", 0);
    if (head_pins < 0 || head_pins > Screen::MaxPinned) throw std::runtime_error("invalid GB10_HEAD_PINS");
    head_floor = setting("GB10_HEAD_FLOOR", 0);
    if (head_floor < 0) throw std::runtime_error("GB10_HEAD_FLOOR must not be negative");
    if (draft_keep || greedy_keep || polish || head_screen || head_floor) index.init(d, head.weight);
    if (head_screen || head_floor) index.fit(d);
    if (flag("GB10_GUARD")) guard.init(d, head);
    // A single layer's W13 scratch is reused for all 48 reorders.
    {
        Pool temporary;
        auto tmp = temporary.get<Byte>(128ull * D * D * 33 / 32);
        for (int i = 0; i < 24; i++) layers[i].init(d, weights, i, tmp);
        d.sync();
    }
    bool wide = flag("GB10_BF16_KV");
    for (int j = 0; j < 48; j++) {
        auto& s = states[j];
        for (int k = 0; k < 4; k++) s.hist[k] = p.get<B>(History * (k < 2 ? K : D));
        bool global = j % 6 == 5;
        int limit = global ? div_up(cap, 16) * 16 : Ring;
        size_t bytes = size_t(limit) * K * (wide ? 2 : 1);
        auto kv = p.get<Byte>(2 * bytes);
        GPU(cudaMemsetAsync(kv, 0, 2 * bytes, d.s));
        s.kv = {kv, kv + bytes, limit, global, wide};
        s.kv.reserve(p);
    }
    constexpr int M = MaxRows * D;
    ids = p.get<int>(MaxRows);
    position = p.get<int>(2);
    for (auto& b : blocks) b = p.get<B>(M);
    x = p.get<B>(3 * M);
    key = p.get<B>(MaxRows * K);
    value = p.get<B>(MaxRows * K);
    dyn = p.get<B>(MaxRows * 64);
    av = p.get<B>(M);
    mv = p.get<B>(M);
    proj = p.get<B>(M);
    mlp = p.get<B>(M);
    paired = flag("GB10_PAIR");
    pair = p.get<B>((paired ? 8 : 2) * M);
    z = p.get<B>(MaxRows * 64);
    dest = p.get<float>(3 * M);
    msg = p.get<float>(4 * M);
    gain = p.get<float>(M);
    forget = p.get<float>(M);
    hidden = p.get<B>(M);
    taps = p.get<B>(Ring * 4 * D);
    logits = p.get<float>(MaxCheck * Padded);
    perturb = flag("GB10_PERTURB");
    plan_herald();
    d.sync();
}

static int layer_of(int visit) {
    return visit < 6 ? visit : visit >= 42 ? visit - 24 : 6 + (visit - 6) % 12;
}

// What the herald requests, and when. Stage 3v + 1 begins as the input
// projections of visit v finish, 3v + 2 as its output projection and 3v + 3
// as its down product does.
// GB10_HERALD: 1 the next input projections, 2 the output projection,
// 4 before them the weights of the small kernels in between.
void Model::plan_herald() {
    const int parts = setting("GB10_HERALD", 0);
    if (parts < 0 || parts > 7) throw std::runtime_error("GB10_HERALD: 0 to 7");
    // Only the compact dense products report their progress.
    if (!parts || !layers[0].o.group_scale) return;
    // A few blocks ask at one to two times the rate of the bus. More fill
    // the memory queue, which the small kernels then wait behind, and many
    // keep the capped expert products from being scheduled.
    heralds = setting("GB10_HERALD_BLOCKS", 4);
    if (heralds < 1 || heralds > 16) throw std::runtime_error("GB10_HERALD_BLOCKS: 1 to 16");
    herald_at = std::max(0, setting("GB10_HERALD_AT", 0));
    std::vector<Span> list;
    std::vector<int> first(Orders::Stages + 1);
    auto put = [&](const void* p, size_t bytes) {
        if (p && bytes) list.push_back({static_cast<const Byte*>(p), unsigned(bytes)});
    };
    auto compact = [&](const Linear& op) {
        if (!op.group_scale) return;
        const size_t groups = size_t(div_up(op.n, 16)) * (op.k / 64);
        put(op.pack, groups * op.bits * 128);
        put(op.group_scale, groups * 32);
    };
    // A small BF16 product as few_rows() or gates() reads it.
    auto small = [&](const Linear& op) {
        const void* p = op.pack && op.bits == 16 ? static_cast<const void*>(op.pack) : op.weight;
        put(p, size_t(op.n) * op.k * 2);
    };
    auto control = [&](const Controller& c) {
        small(c.down);
        small(c.gain);
        small(c.forget);
    };
    auto repeated = [](int visit) { return visit >= 18 && visit < 42; };
    for (int stage = 1; stage < Orders::Stages; stage++) {
        first[stage] = int(list.size());
        const int visit = (stage - 1) / 3;
        const Layer& l = layers[layer_of(visit)];
        if (stage % 3 == 1) {
            if (parts & 2) compact(l.o);
        } else if (stage % 3 == 2) {
            if (parts & 4) {
                put(l.conv[2], D * 8);
                put(l.qm, D * 4);
                put(l.norm[3], D * 2);
                if (repeated(visit)) control(l.control[3]);
                put(l.experts.router, size_t(128) * D * 2);
            }
        } else if (visit < 47) {
            const Layer& next = layers[layer_of(visit + 1)];
            if (parts & 4) {
                put(l.conv[3], D * 8);
                put(next.qa, (next.global ? 3 : 1) * D * 4);
                if (repeated(visit + 1)) {
                    for (auto q : next.cross) put(q, D * 4);
                    for (int j = 0; j < 3; j++) control(next.control[j]);
                }
            }
            if (parts & 1) {
                for (auto op : {&next.q, &next.gate, &next.k, &next.v, &next.r, &next.sink}) compact(*op);
                if (next.global)
                    for (auto& op : next.dyn) compact(op);
            }
        }
    }
    first[Orders::Stages] = int(list.size());
    spans = d.pool.get<Span>(list.size() + 1);
    stages = d.pool.get<int>(first.size());
    if (!list.empty())
        GPU(cudaMemcpy(spans, list.data(), list.size() * sizeof(Span), cudaMemcpyHostToDevice));
    GPU(cudaMemcpy(stages, first.data(), first.size() * sizeof(int), cudaMemcpyHostToDevice));
}

void Model::add_herald(cudaGraph_t g) {
    if (!heralds) return;
    Orders o{spans, stages, position + 1, position};
    void* args[] = {&o};
    cudaKernelNodeParams p{};
    p.func = reinterpret_cast<void*>(herald);
    p.gridDim = dim3(heralds);
    p.blockDim = dim3(32);
    p.kernelParams = args;
    cudaGraphNode_t node;
    GPU(cudaGraphAddKernelNode(&node, g, nullptr, 0, &p));
}

Beacon Model::beacon(Position pos, int n, int stage, int at) const {
    Beacon b;
    if (heralds && pos.device && n <= MaxCheck) b.progress = position + 1;
    b.stage = stage;
    b.at = at;
    return b;
}

void Model::blend(const Layer& l, int index, const float* a, const float* b, B* out, int n,
                  bool paired_row) {
    auto& c = l.control[index];
    const B* input = pair;
    if (paired_row)
        input += 2 * index * MaxCheck * D;
    else if (paired && n > 256 && d.trace.empty())
        input += 2 * index * n * D;
    else
        normalize_pair<<<dim3(n, 2), 256, 0, d.s>>>(a, b, pair);
    c.down.run(d, input, n, z);
    if (c.gain.pack && n > 256) return blend_prompt(d, c, z, a, b, l.norm[index], out, n);
    // Use the same cuBLAS products for short inputs with or without
    // prompt packing. Only the large eight-row tiles need the packed view.
    const B* hidden = z;
    float *g = gain, *f = forget;
    if ((fusion() & FuseGates) && controller_gates(&c, &hidden, &g, &f, 1, n, &a, &b)) {
        settle<<<n, 256, 0, d.s>>>(Normals{{gain}, {l.norm[index]}, {out}});
        return;
    }
    if (!controller_gates(&c, &hidden, &g, &f, 1, n)) {
        Linear{c.gain.weight, D, 64}.run(d, z, n, gain, true);
        Linear{c.forget.weight, D, 64}.run(d, z, n, forget, true);
    }
    control<<<n, 256, 0, d.s>>>(a, b, gain, forget, l.norm[index], out);
}

// Both controller products of up to three blends in one launch of
// gates(), which reproduces the cuBLAS bits for 2 to 16 rows.
bool Model::controller_gates(const Controller* c, const B* const* hidden, float* const* g, float* const* f,
                             int count, int n, const float* const* a, const float* const* b) {
    static bool own = setting("GB10_GATES", 0) != 0;
    if (!own || n < 2 || n > MaxCheck) return false;
    Gates p{};
    bool packed = a != nullptr;
    for (int j = 0; j < count; j++) {
        p.z[j] = hidden[j];
        p.gain_w[j] = c[j].gain.weight;
        p.forget_w[j] = c[j].forget.weight;
        p.gain[j] = g[j];
        p.forget[j] = f[j];
        if (a) {
            p.a[j] = a[j];
            p.b[j] = b[j];
            packed = packed && c[j].gain.pack && c[j].gain.bits == 16 && c[j].forget.pack;
            p.gain_pack[j] = reinterpret_cast<const uint4*>(c[j].gain.pack);
            p.forget_pack[j] = reinterpret_cast<const uint4*>(c[j].forget.pack);
            p.gain_plane[j] = c[j].gain.plane;
            p.forget_plane[j] = c[j].forget.plane;
        }
    }
    static const unsigned warmth = setting("GB10_WARM_GATES", 0);
    auto kernel = packed && p.gain_plane[0] ? gates<true, true, true>
                  : packed                  ? gates<true, true>
                  : a                       ? gates<true, false>
                                            : gates<false, false>;
    kernel<<<dim3(D / 64, div_up(n, 8), count), 128, 0, d.s>>>(p, n, warmth);
    return true;
}

// The three attention-side blends of a verification visit in three
// launches of our own kernels instead of nine. The cuBLAS products keep
// their shapes, strides and 2 KiB-aligned operands. Each blend gets its
// own slice of the scratch buffers, MaxCheck rows apart.
bool Model::blend3(const Layer& l, const float* source, int n, bool paired_rows) {
    static bool batched = setting("GB10_BLEND3", 0) != 0;
    if (!batched || n > MaxCheck || (paired && n > 256)) return false;
    const int span = n * D, slot = MaxCheck * D;
    Blends s{};
    const Linear* down[3];
    const B* input[3];
    B* hidden[3];
    for (int j = 0; j < 3; j++) {
        auto& c = l.control[j];
        if (c.gain.pack && n > 256) return false;
        s.a[j] = source + (l.global ? j * span : 0);
        s.b[j] = msg + j * span;
        s.pair[j] = pair + j * 2 * slot;
        s.gain[j] = gain + j * slot;
        s.forget[j] = forget + j * slot;
        s.scale[j] = l.norm[j];
        s.out[j] = x + j * span;
        down[j] = &c.down;
        input[j] = s.pair[j];
        hidden[j] = z + j * MaxCheck * 64;
    }
    if (!paired_rows) normalize_pairs<<<dim3(n, 2, 3), 256, 0, d.s>>>(s);
    if (!rows3(d, down, input, hidden, n))
        for (int j = 0; j < 3; j++) down[j]->run(d, input[j], n, hidden[j]);
    float *g[3], *f[3];
    for (int j = 0; j < 3; j++) {
        g[j] = const_cast<float*>(s.gain[j]);
        f[j] = const_cast<float*>(s.forget[j]);
    }
    if ((fusion() & FuseGates) && controller_gates(l.control, hidden, g, f, 3, n, s.a, s.b)) {
        settle<<<dim3(n, 1, 3), 256, 0, d.s>>>(Normals{
            {g[0], g[1], g[2]}, {s.scale[0], s.scale[1], s.scale[2]}, {s.out[0], s.out[1], s.out[2]}});
        return true;
    }
    if (!controller_gates(l.control, hidden, g, f, 3, n))
        for (int j = 0; j < 3; j++) {
            auto& c = l.control[j];
            Linear{c.gain.weight, D, 64}.run(d, hidden[j], n, g[j], true);
            Linear{c.forget.weight, D, 64}.run(d, hidden[j], n, f[j], true);
        }
    controls<<<dim3(n, 1, 3), 256, 0, d.s>>>(s);
    return true;
}

Model::~Model() {
    for (auto& it : graphs) cudaGraphExecDestroy(it.second);
}

void Model::compact_prefix(int pos, bool prepare) {
    if (!states[5].kv.cold && !states[5].kv.far0) return;
    // A rewind may replace any row starting at pos. Retain only
    // complete, immutable blocks in the optional derived view.
    compact_until = std::min(compact_until, pos & ~1023);
    int target = states[5].kv.frontier(pos);
    if (prepare && target > compact_until) {
        for (int j = 5; j < 48; j += 6) states[j].kv.compact(d, compact_until, target);
        compact_until = target;
    }
}

void Model::invoke(int pos, int n, int checks) {
    if (states[5].kv.fill) {
        staged_until = std::min(staged_until, pos & ~31);
        int target = states[5].kv.distant(pos);
        // A follow-up split over the history consumes the compact or
        // canonical view. After mounting an image avoid transposing up
        // to 16 GiB until a later prompt will actually read it.
        if (target > staged_until && split_count(true, pos + n, n) == 1) {
            for (int j = 5; j < 48; j += 6) states[j].kv.stage(d, staged_until, target);
            staged_until = target;
        }
    }
    compact_prefix(pos, n <= MaxCheck || (n <= 256 && bridge() >= 2));
    static bool graph = setting("GB10_GRAPH", 1) != 0;
    if (!graph || checks != n || n > MaxCheck || !d.trace.empty()) {
        forward({pos, nullptr}, n, checks);
        return;
    }
    const int start[2] = {pos, 0};
    GPU(cudaMemcpyAsync(position, start, sizeof(start), cudaMemcpyHostToDevice, d.s));
    int key = (n + (screen ? 32 : 0)) * 2048 + split_count(true, pos + n, n);
    if (att.screens(states[5].kv, pos)) key |= 1 << 24;
    auto& exec = graphs[key];
    if (!exec) {
        cudaGraph_t g = nullptr;
        GPU(cudaStreamBeginCapture(d.s, cudaStreamCaptureModeThreadLocal));
        try {
            forward({pos, position}, n, checks);
        } catch (...) {
            cudaStreamEndCapture(d.s, &g);
            if (g) cudaGraphDestroy(g);
            throw;
        }
        GPU(cudaStreamEndCapture(d.s, &g));
        static int overlap = setting("GB10_EARLY", 0);
        if (overlap) {
            int links = early::link(g);
            if (overlap > 1) fprintf(stderr, "EARLY key=%d links=%d\n", key, links);
        }
        add_herald(g);
        auto e = cudaGraphInstantiate(&exec, g, 0);
        GPU(cudaGraphDestroy(g));
        GPU(e);
    }
    GPU(cudaGraphLaunch(exec, d.s));
}

void Model::forward(Position pos, int n, int checks) {
    const int span = n * D;
    // At most sixteen live writes. They cannot alias the three rows that
    // a convolution may need from the preceding verification.
    bool save_inline = (tighten() & 2) && n <= MaxCheck;
    auto stream = d.s;
    dim3 full(9, n);
    embedding<<<n, 256, 0, stream>>>(embed, embed_norm, ids, blocks[0], perturb);
    d.visit = 99;
    d.probe("embed", blocks[0], span);
    Stack stack{{blocks[0]}}, bank{};
    int count = 1;
    // Fused launches (GB10_FUSE) for verification rows. `pending` holds the
    // block update that the next visit's first launch performs.
    static const bool batched = setting("GB10_BLEND3", 0) != 0;
    const int fuse = save_inline && d.trace.empty() ? fusion() : 0;
    Compose pending{};
    if (fuse)
        for (auto& l : layers)
            for (auto c : l.conv)
                if (reinterpret_cast<uintptr_t>(c) % 8)
                    throw std::runtime_error("GB10_FUSE needs aligned weights");
    Open from = Stored;
    for (int visit = 0; visit < 48; visit++) {
        d.visit = visit;
        int index = layer_of(visit);
        int pass = index >= 6 && index < 18 ? (visit - 6) / 12 : 0;
        bool first = index % 6 == 0;
        if (index == 6 && pass) {
            bank.x[0] = stack.x[2];
            bank.x[1] = stack.x[3];
            count = 2;
        }
        const bool tapped = visit == 5 || visit == 23 || visit == 41;
        if (tapped && from == Stored)
            tap<<<full, 256, 0, stream>>>(stack.x[count - 1], taps, pos, (visit - 5) / 18);
        auto& l = layers[index];
        auto& state = states[visit];
        int streams = l.global ? 3 : 1;
        bool combine = paired && pass && n > 256 && d.trace.empty();
        const bool start = (fuse & FuseVisit) && l.qa && (!pass || batched);
        if (start) {
            Compose p = pending;
            p.stack = stack;
            p.query = l.qa;
            p.pos = pos;
            for (int j = 0; j < streams; j++) p.norm[j] = l.norm[j];
            p.out = x;
            if (tapped) p.tap = taps + (visit - 5) / 18 * D;
            if (pass) {
                p.bank = bank;
                for (int j = 0; j < 4; j++) p.cross[j] = l.cross[j];
                p.msg = msg;
                p.pair = pair;
                p.slot = 2 * MaxCheck * D;
                p.raw = dest;
                p.copies = l.global ? 1 : 3;
            }
            launch_compose(d, p, count, streams, from, dim3(n, pass ? 5 : 1));
            from = Stored;
        } else if (combine) {
            if (l.global)
                prepare_inputs<3>(d, count, n, stack, nullptr, l.qa, dest, pair);
            else
                prepare_inputs<1>(d, count, n, stack, nullptr, l.qa, dest, pair, true);
        } else
            for (int j = 0; j < streams; j++) {
                attend_blocks(d, count, n, stack, nullptr, l.qa ? l.qa + j * D : nullptr, l.norm[j],
                              x + j * span, pass ? dest + j * span : nullptr);
            }
        if (pass) {
            if (start) {
            } else if (combine)
                prepare_controls<2, 4>
                    <<<n, 256, 0, stream>>>(bank, nullptr, l.cross[0], l.cross[1], msg, pair + D, false);
            else if ((tighten() & 8) && n <= MaxCheck)
                mix<2, true, true><<<dim3(n, 4), 256, 0, stream>>>(bank, nullptr, l.cross[0], nullptr,
                                                                   nullptr, msg, l.cross[1]);
            else
                for (int j = 0; j < 4; j++)
                    attend_blocks(d, 2, n, bank, nullptr, l.cross[j], nullptr, nullptr, msg + j * span);
            d.probe("messages", msg, 4 * span);
            if (!blend3(l, dest, n, start))
                for (int j = 0; j < 3; j++)
                    blend(l, j, dest + (l.global ? j * span : 0), msg + j * span, x + j * span, n);
        }
        auto xk = x + ((pass || l.global) ? span : 0);
        auto xv = x + ((pass || l.global) ? 2 * span : 0);
        if (!d.trace.empty() && xk == x) {
            GPU(cudaMemcpyAsync(x + span, x, span * sizeof(B), cudaMemcpyDeviceToDevice, stream));
            GPU(cudaMemcpyAsync(x + 2 * span, x, span * sizeof(B), cudaMemcpyDeviceToDevice, stream));
        }
        d.probe("attn_in", x, 3 * span);
        const Beacon projected = beacon(pos, n, 3 * visit + 1, 0);
        if (l.global)
            parallel(d, n,
                     {{l.q, x, att.q},
                      {l.gate, x, att.gate},
                      {l.k, xk, key},
                      {l.v, xv, value},
                      {l.r, x, att.r},
                      {l.sink, x, att.sink},
                      {l.dyn[0], xk, dyn},
                      {l.dyn[1], xv, dyn + n * 32}},
                     projected);
        else
            parallel(d, n,
                     {{l.q, x, att.q},
                      {l.gate, x, att.gate},
                      {l.k, xk, key},
                      {l.v, xv, value},
                      {l.r, x, att.r},
                      {l.sink, x, att.sink}},
                     projected);
        d.probe("conv_k", key, n * K);
        d.probe("conv_v", value, n * K);
        Inputs in{};
        B* sources[] = {key, value, proj, mv};
        for (int j = 0; j < 4; j++) in.a[j] = {sources[j], state.hist[j], l.conv[j], j < 2 ? K : D};
        const bool biased = fuse & FuseBias;
        if (biased)
            prepare_bias<<<3 * n, 256, 0, stream>>>(att.q, att.r, l.clip[0], l.clip[1], l.rel, att.bias,
                                                    pos, l.global, fusion() & WarmOperands ? 4096 : 0);
        else
            prepare_q<<<dim3(24, n), 128, 0, stream>>>(att.q, att.r, l.clip[0], l.clip[1], pos, l.global);
        ((fuse & FuseLate) ? prepare_kv<true> : prepare_kv<false>)<<<dim3(8, n, 2), 64, 0, stream>>>(
            in, state.kv, dyn, n, pos, d.trace.empty() ? nullptr : av, mlp, save_inline);
        d.probe("k", av, n * K);
        d.probe("v", mlp, n * K);
        d.probe("q", att.q, n * Q);
        d.probe("rel_q", att.r, n * 384);
        att.run(d, state.kv, l.rel, pos, n, biased);
        // A multi-second eager chunk can otherwise be completely queued
        // before the process watchdog asks the host to pause. Bound the
        // outstanding work at long lengths. Decode graphs never wait here.
        static bool fences = setting("GB10_FILL_FENCES", 1) != 0;
        if (fences && l.global && n > MaxCheck && size_t(n) * (pos.host + n) > (128u << 20)) d.sync();
        d.probe("attn_core", att.attended, n * Q);
        const Beacon output = beacon(pos, n, 3 * visit + 2, 0);
        l.o.run(d, att.attended, n, proj, false, 0, &output);
        d.probe("attn_out", proj, span);
        const bool joined = fuse & FuseAttended;
        if (!joined) static_conv<<<full, 256, 0, stream>>>(in.a[2], av, pos, save_inline);
        d.probe("attn_conv_out", av, span);
        auto prev = first ? nullptr : stack.x[count - 1];
        if (first) stack.x[count++] = av;
        // The message half of this pair was written at the start of the visit.
        const bool halves = joined && start && pass;
        if (joined) {
            Compose p{};
            p.stack = stack;
            p.query = l.qm;
            p.norm[0] = l.norm[3];
            p.out = mlp;
            p.raw = pass ? dest : nullptr;
            p.pair = halves ? pair + 3 * 2 * MaxCheck * D : nullptr;
            p.copies = 1;
            p.src = in.a[2];
            p.prev = first ? nullptr : prev;
            p.made = av;
            p.pos = pos;
            launch_compose(d, p, count, 1, Attended, dim3(n));
        } else if (combine)
            prepare_inputs<1>(d, count, n, stack, first ? nullptr : av, l.qm, dest, pair + 6 * span);
        else
            attend_blocks(d, count, n, stack, first ? nullptr : av, l.qm, l.norm[3], mlp,
                          pass ? dest : nullptr);
        if (pass) blend(l, 3, dest, msg + 3 * span, mlp, n, halves);
        d.probe("moe_in", mlp, span);
        // The next visit's first launch can take over the block update unless
        // it starts a repeated pass, whose messages read this block.
        const bool defer =
            (fuse & FuseVisit) && visit != 17 && visit != 29 && (batched || visit < 17 || visit > 40);
        moe.beacon = beacon(pos, n, 3 * visit + 3, herald_at);
        moe.run(d, l.experts, mlp, mv, n);
        d.probe("moe_out", mv, span);
        // A new pass always writes the other core pair. The previous
        // pair stays immutable through both controller reads.
        if (first) {
            int id = index == 0 ? 1 : index == 18 ? 6 : 2 + (pass % 2) * 2 + (index == 12);
            stack.x[count - 1] = blocks[id];
        }
        if (defer) {
            pending = {};
            pending.src = in.a[3];
            pending.prev = prev;
            pending.addend = av;
            pending.made = stack.x[count - 1];
            from = Moe;
        } else
            update<<<full, 256, 0, stream>>>(in.a[3], prev, av, stack.x[count - 1], pos, save_inline);
        d.probe("partial", stack.x[count - 1], span);
        if (!save_inline) remember<<<dim3(D / 256, std::min(History, n), 4), 256, 0, stream>>>(in, n, pos);
    }
    d.visit = 99;
    if (from != Stored) {
        Compose p = pending;
        p.stack = stack;
        p.query = final;
        p.norm[0] = norm;
        p.out = hidden;
        p.pos = pos;
        launch_compose(d, p, count, 1, from, dim3(n));
    } else
        attend_blocks(d, count, n, stack, nullptr, final, norm, hidden);
    tap<<<full, 256, 0, stream>>>(hidden, taps, pos, 3);
    d.probe("final_hidden", hidden, span);
    if (checks) {
        if (screen && guard.radius)
            guard.search(d, hidden + (n - checks) * D, checks, logits);
        else if (screen)
            index.search(d, hidden + (n - checks) * D, checks, logits, greedy_keep);
        else {
            auto last = hidden + (n - checks) * D;
            if (head_screen) {
                index.estimate(d, last, checks, logits);
                index.refine_above(d, last, checks, logits, 1.f / head_screen, 16384, head_pins);
            } else {
                head.run(d, last, checks, logits, true);
                if (head_floor)
                    index.refine_above(d, last, checks, logits, 1.f / head_floor, 2048);
                else if (polish)
                    index.polish(d, last, checks, logits, polish);
            }
        }
        softcap<<<dim3(div_up(V, 256), checks), 256, 0, stream>>>(logits);
    }
    GPU(cudaGetLastError());
}

#include "api.cuh"
