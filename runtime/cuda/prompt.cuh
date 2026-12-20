#pragma once

// Long prompts have hundreds of assignments per expert. A route can
// supply many output tiles. Compare gathering it at every MMA against a
// single gather per assignment, in the order expected by the B operand.
struct Grouped {
    uint2* words;
    Byte* scale;

    void reserve(Pool& p) {
        constexpr size_t slots = MaxRows * 8 + 128 * 64;
        words = p.get<uint2>(slots * D / 8);
        scale = p.get<Byte>(slots * D / 16);
    }
};

template <bool MX, bool Down, int Width>
__global__ void gather_inputs(const int* __restrict__ jobs, const int* __restrict__ perm,
                              const Byte* __restrict__ a, const Byte* __restrict__ scales, Grouped packed) {
    constexpr int Steps = (Down ? I : D) / (MX ? 32 : 64);
    using Scale = std::conditional_t<MX, Byte, U>;
    int id = blockIdx.y;
    if (id >= jobs[0]) return;
    int off = jobs[2 * id + 1], live = jobs[2 * id + 2];
    int step = blockIdx.x, chunk = warp();
    int row = chunk * 8 + lane() / 4, l = lane() % 4;
    int src = row < live ? perm[off + row] / (Down ? 1 : 8) : 0;
    int idx = src * Steps + step;
    auto x = reinterpret_cast<const U*>(a) + 8 * idx;
    int group = (id * Steps + step) * Width;
    uint2 pair = {x[MX ? 2 * l : l], x[MX ? 2 * l + 1 : l + 4]};
    packed.words[group * 4 + threadIdx.x] = pair;
    if (!l)
        reinterpret_cast<Scale*>(packed.scale)[group + row] = reinterpret_cast<const Scale*>(scales)[idx];
}

// A warp owns Tile adjacent groups of 16 channels. Each MMA reads the
// same activation fragments as the next channel group. Accumulation and
// summation still run in the original input and router orders.
template <bool MX, bool Down, int Width, int Tile, bool Gather>
__global__ void prompt_product(Matrix w, const int* __restrict__ jobs, const int* __restrict__ perm,
                               const Byte* __restrict__ a, const Byte* __restrict__ scales,
                               const float* __restrict__ maxima, B* __restrict__ out, Grouped packed) {
    constexpr int Steps = (Down ? I : D) / (MX ? 32 : 64);
    constexpr int Rows = Width / 8;
    using Scale = std::conditional_t<MX, Byte, U>;
    int id = blockIdx.y;
    if (id >= jobs[0]) return;
    int off = jobs[2 * id + 1], live = jobs[2 * id + 2], e = off / MaxRows;
    int g = lane() / 4, l = lane() % 4;
    int tile = Tile * (blockIdx.x * (blockDim.x / 32) + warp());
    int base = (e * (D / 16) + tile) * Steps;
    float c[Tile][Rows][4] = {};
    int src[Rows];
    if (!Gather) {
#pragma unroll
        for (int j = 0; j < Rows; j++) {
            int slot = j * 8 + g;
            src[j] = slot < live ? perm[off + slot] / (Down ? 1 : 8) : 0;
        }
    }
#pragma unroll 2
    for (int k = 0; k < Steps; k++) {
        uint4 weight[Tile];
        U sf[Tile];
#pragma unroll
        for (int m = 0; m < Tile; m++) {
            int at = base + m * Steps + k;
            weight[m] = reinterpret_cast<const uint4*>(w.w)[at * 32 + lane()];
            sf[m] = reinterpret_cast<const Scale*>(w.scale)[at * 16 + g * 2 + l % 2];
        }
#pragma unroll
        for (int j = 0; j < Rows; j++) {
            uint2 x;
            U scale;
            if (Gather) {
                int at = (id * Steps + k) * Width + 8 * j;
                x = packed.words[at * 4 + lane()];
                scale = reinterpret_cast<const Scale*>(packed.scale)[at + g];
            } else {
                int at = src[j] * Steps + k;
                auto input = reinterpret_cast<const U*>(a) + 8 * at;
                x = {input[MX ? 2 * l : l], input[MX ? 2 * l + 1 : l + 4]};
                scale = reinterpret_cast<const Scale*>(scales)[at];
            }
#pragma unroll
            for (int m = 0; m < Tile; m++) product<MX>(c[m][j], weight[m], x.x, x.y, sf[m], scale);
        }
    }
#pragma unroll
    for (int j = 0; j < Rows; j++) {
#pragma unroll
        for (int z = 0; z < 2; z++) {
            int r = j * 8 + 2 * l + z;
            if (r < live) {
                int slot = perm[off + r];
                float factor = MX ? 1.f : (maxima[slot / (Down ? 1 : 8)] * w.amax[e]) * w.factor;
                B* dst = out + slot * D + tile * 16 + g;
#pragma unroll
                for (int m = 0; m < Tile; m++) {
                    dst[16 * m] = B(c[m][j][z] * factor);
                    dst[16 * m + 8] = B(c[m][j][z + 2] * factor);
                }
            }
        }
    }
}

template <bool MX, bool Down, int Width, int Tile, bool Gather>
void prompt_mul(Device& d, Matrix w, MoeScratch& tmp, B* out, Grouped packed, int jobs, int warps) {
    constexpr int Steps = (Down ? I : D) / (MX ? 32 : 64);
    if (Gather)
        gather_inputs<MX, Down, Width>
            <<<dim3(Steps, jobs), 4 * Width, 0, d.s>>>(tmp.groups, tmp.perm, tmp.a, tmp.sc, packed);
    dim3 grid((D / 16) / (warps * Tile), jobs);
    prompt_product<MX, Down, Width, Tile, Gather>
        <<<grid, 32 * warps, 0, d.s>>>(w, tmp.groups, tmp.perm, tmp.a, tmp.sc, tmp.max, out, packed);
}
