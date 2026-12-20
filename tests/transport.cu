// Independent host decoder for the actual compressed MMA register order.
#include "../runtime/cuda/base.cuh"
#include <random>
#include <array>
#include <cmath>

namespace {
#include "../runtime/cuda/transport.cuh"

template <int Bits> __global__ void expand_mx(const U* src, uint4* dst) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    dst[i] = read_mx<Bits>(src, i / 32);
}

__global__ void expand_scales(const U* src, U* dst, int steps) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int row = i / (steps * 16), j = i % (steps * 16);
    auto p = src + row * (steps - steps / 4) * 16;
    if (j >= steps / 4 * 64)
        dst[i] = p[j - steps / 4 * 16];
    else if (j % 64 < 48)
        dst[i] = plain(p[j / 64 * 48 + j % 64]);
    else {
        p += j / 64 * 48 + j % 16;
        dst[i] = fourth(p[0], p[16], p[32]);
    }
}

int expected(int code, int bits) {
    static constexpr int six[] = {70,  83,  89,  92,  95,  97,  98,  101, 103, 104, 105,
                                  106, 107, 108, 109, 110, 111, 112, 113, 114, 115, 116,
                                  117, 118, 119, 120, 121, 122, 123, 124, 125, 126};
    static constexpr int five[] = {80,  93,  98,  103, 106, 109, 112, 113,
                                   114, 115, 116, 119, 121, 122, 123, 125};
    auto value = [](int x) { return std::ldexp((x >= 8 ? 8 : 0) + x % 8, std::max(1, x / 8) - 10); };
    auto table = bits == 6 ? six : five;
    int best = 0;
    double a = value(code & 127);
    for (int j = 1; j < (1 << (bits - 1)); j++)
        if (std::abs(value(table[j]) - a) < std::abs(value(table[best]) - a)) best = j;
    return table[best] | (code & 128);
}
} // namespace

int main() {
    Device d;
    constexpr int tiles = 2304;
    std::mt19937 rng(8279);
    Matrix w{};
    auto input = d.pool.get<Byte>(tiles * 512);
    auto output = d.pool.get<Byte>(tiles * 512);
    std::vector<Byte> data(tiles * 512), result(tiles * 512);
    w.w = w.scale = input;
    for (auto& v : data) v = 64 + (rng() % 64);
    auto upload = [&]() {
        GPU(cudaMemcpyAsync(input, data.data(), data.size(), cudaMemcpyHostToDevice, d.s));
    };
    auto get = [&]() {
        GPU(cudaMemcpyAsync(result.data(), output, result.size(), cudaMemcpyDeviceToHost, d.s));
        d.sync();
    };
    upload();
    for (int steps : {18, 36}) {
        pack_transport(d, w, false, 6, tiles, steps);
        expand_scales<<<tiles / 16, 256, 0, d.s>>>(w.narrow, reinterpret_cast<U*>(output), steps);
        get();
        if (memcmp(result.data(), data.data(), tiles * 64)) return 1;
    }
    data[tiles * 64 - 1] = 63;
    upload();
    bool refused = false;
    try {
        pack_transport(d, w, false, 6, tiles, 18);
    } catch (const std::runtime_error& e) {
        refused = std::string(e.what()).find("NVFP4 scale") != std::string::npos;
    }
    if (!refused) return 2;
    puts("NVFP4 scale alphabet round trip and out-of-range rejection passed");
    for (auto& v : data) v = (rng() % 127) | ((rng() % 2) * 128);
    upload();
    for (int bits : {5, 6}) {
        pack_transport(d, w, true, bits, tiles);
        auto out = reinterpret_cast<uint4*>(output);
        if (bits == 6)
            expand_mx<6><<<tiles / 8, 256, 0, d.s>>>(w.narrow, out);
        else
            expand_mx<5><<<tiles / 8, 256, 0, d.s>>>(w.narrow, out);
        get();
        std::array<int, 256> ref{};
        for (int i = 0; i < 256; i++) ref[i] = expected(i, bits);
        for (int i = 0; i < int(data.size()); i++) {
            int want = ref[data[i]];
            if (result[i] != want) {
                fprintf(stderr, "at %d, code %d, got %d, expected %d\n", i, data[i], result[i], want);
                return 3;
            }
        }
        printf("%d bits, %zu unpacked E4M3 values agree with host nearest centroids\n", bits, data.size());
    }
}
