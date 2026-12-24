#pragma once
// Programmatic dependent launch inside a captured verification graph.
// A listed kernel calls ready() in every block before it reads or writes
// anything an earlier kernel touches, so it may be scheduled as soon as all
// blocks of its predecessor have started. Kernel arithmetic is unchanged.
// cuBLAS and every unlisted kernel keep a full completion edge.
namespace early {
inline bool listed(const char* name) {
    static const char* names[] = {"remember",     "tap",          "embedding",   "static_conv", "update",
                                  "mix",          "normalize_pair", "control",   "prepare_q",   "prepare_kv",
                                  "softcap",      "narrow",       "compact_single", "split_k",  "plane_k",
                                  "many",         "few_rows",     "select8",     "group_routes", "encode4",
                                  "encode8",      "multiply",     "sum8",        "pack_query",  "project",
                                  "filter",       "refine",       "reset_logits", "few_rows3", "normalize_pairs",
                                  "controls",     "gates",        "part_mass",   "above",       "refine_list",
                                  "open_block",   "side_conv",    "close_block", "rotate_block", "draft_scan",
                                  "draft_merge",  "gate_up",      "rescore_list", "best16",      "link_scores",
                                  "head_rows",
                                  "place_context", "norm_rows",   "compose",     "settle",      "prepare_bias",
                                  "route"};
    // Accept only kernels of this executable's anonymous namespaces:
    // _ZN<len>_GLOBAL__N_...<len><name>... in mangled form.
    if (std::strncmp(name, "_ZN", 3)) return false;
    const char* p = name + 3;
    char* end;
    long a = std::strtol(p, &end, 10);
    if (a <= 0 || std::strncmp(end, "_GLOBAL__N_", 11)) return false;
    p = end + a;
    long b = std::strtol(p, &end, 10);
    if (b <= 0) return false;
    if ((fusion() & EncodeDrained) && b == 7 &&
        (!std::strncmp(end, "encode4ILb1E", 12) || !std::strncmp(end, "encode8ILb1E", 12)))
        return false;
    for (auto n : names)
        if (long(std::strlen(n)) == b && !std::strncmp(end, n, b)) return true;
    return false;
}

inline bool kernel(cudaGraphNode_t n, const char** name) {
    cudaGraphNodeType type;
    GPU(cudaGraphNodeGetType(n, &type));
    if (type != cudaGraphNodeTypeKernel) return false;
    cudaKernelNodeParams p{};
    *name = nullptr;
    if (cudaGraphKernelNodeGetParams(n, &p) != cudaSuccess || cudaFuncGetName(name, p.func) != cudaSuccess)
        *name = nullptr;
    cudaGetLastError();
    return true;
}

// Returns the number of edges converted.
inline int link(cudaGraph_t g) {
    size_t count = 0;
    GPU(cudaGraphGetEdges(g, nullptr, nullptr, nullptr, &count));
    std::vector<cudaGraphNode_t> from(count), to(count);
    std::vector<cudaGraphEdgeData> data(count);
    GPU(cudaGraphGetEdges(g, from.data(), to.data(), data.data(), &count));
    int changed = 0;
    for (size_t i = 0; i < count; i++) {
        const char *a, *b;
        if (data[i].type != cudaGraphDependencyTypeDefault || data[i].from_port != cudaGraphKernelNodePortDefault)
            continue;
        if (!kernel(from[i], &a) || !kernel(to[i], &b) || !b || !listed(b)) continue;
        cudaGraphEdgeData e{};
        e.from_port = cudaGraphKernelNodePortProgrammatic;
        e.type = cudaGraphDependencyTypeProgrammatic;
        GPU(cudaGraphRemoveDependencies(g, &from[i], &to[i], &data[i], 1));
        GPU(cudaGraphAddDependencies(g, &from[i], &to[i], &e, 1));
        changed++;
    }
    return changed;
}
} // namespace early
