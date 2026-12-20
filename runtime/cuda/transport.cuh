#pragma once

// The upper two bits of every positive E4M3 scale in this NVFP4
// checkpoint are 01. Keep six bits and verify this invariant at load.
// A lane reads three scale words per four tensor core operations.
// The 18-step down projection ends with two uncompressed scale words.
__global__ void scale_plane(const U* src, U* dst, int steps, int* failed) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int row = i / (steps * 16), j = i % (steps * 16);
    auto base = src + row * steps * 16;
    auto target = dst + row * (steps - steps / 4) * 16;
    if ((base[j] & 0xc0c0c0c0u) != 0x40404040u) atomicExch(failed, 1);
    if (j >= steps / 4 * 64)
        target[j - steps / 4 * 16] = base[j];
    else if (j % 64 < 48) {
        U extra = base[j / 64 * 64 + 48 + j % 16];
        U h = (extra << (6 - 2 * (j % 64 / 16))) & 0xc0c0c0c0u;
        target[j / 64 * 48 + j % 64] = (base[j] & 0x3f3f3f3fu) | h;
    }
}

DEV U plain(U a) {
    return 0x40404040u | (a & 0x3f3f3f3fu);
}

DEV U fourth(U a, U b, U c) {
    return 0x40404040u | ((a >> 6) & 0x03030303u) | ((b >> 4) & 0x0c0c0c0cu) | ((c >> 2) & 0x30303030u);
}

// Optional lossy weight transport for the final four MXFP8 layers.
// Keep E8M0 scales intact. The 6-bit alphabet exactly reproduces all 24
// high magnitude levels; eight centroids cover the rest. With 5 bits,
// use a 16-entry magnitude table. Decode directly to E4M3 MMA registers.
// The cuts and values were fit offline on a uniformly spaced sample of
// native weight blocks, without prompts or model outputs.
template <int Bits> DEV U quant_code(int i) {
    if constexpr (Bits == 6) {
        return (i >= 79) + (i >= 87) + (i >= 91) + (i >= 94) + (i >= 97) + (i >= 98) + (i >= 100) +
               max(0, i - 102);
    }
    return (i >= 89) + (i >= 97) + (i >= 101) + (i >= 105) + (i >= 108) + (i >= 111) + (i >= 113) +
           (i >= 114) + (i >= 115) + (i >= 116) + (i >= 118) + (i >= 121) + (i >= 122) + (i >= 123) +
           (i >= 125);
}

template <int Bits> __global__ void compress_mx(const uint4* src, U* output) {
    __shared__ U code[128];
    if (threadIdx.x < 128) code[threadIdx.x] = quant_code<Bits>(threadIdx.x);
    __syncthreads();
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    uint4 w = src[i];
    U out[4] = {}, sign = 0;
#pragma unroll
    for (int j = 0; j < 4; j++) {
        U v = reinterpret_cast<U*>(&w)[j];
        sign |= (v & 0x80808080u) >> (7 - j);
#pragma unroll
        for (int k = 0; k < 4; k++) {
            U mag = code[(v >> (8 * k)) & 127u];
            out[j] |= mag << (k * (Bits == 6 ? 8 : 4));
        }
        if (Bits == 6) out[j] |= v & 0x80808080u;
    }
    U* p = output + i / 32 * (Bits * 16);
    if constexpr (Bits == 6) {
        auto d = out[3];
        reinterpret_cast<uint2*>(p)[lane()] = {out[0] | ((d & 0x03030303u) << 5),
                                               out[1] | ((d & 0x0c0c0c0cu) << 3)};
        p[64 + lane()] = out[2] | ((d & 0x10101010u) << 1) | ((d & 0x80808080u) >> 1);
    } else {
        reinterpret_cast<uint2*>(p)[lane()] = {out[0] | (out[1] << 16), out[2] | (out[3] << 16)};
        auto other = __shfl_xor_sync(~0u, sign, 16);
        if (lane() < 16) p[64 + lane()] = sign | (other << 4);
    }
}

DEV U mx6(U r) {
    U mag = r & 0x1f1f1f1fu;
    U tag = mag + 0x78787878u, mask;
    asm("prmt.b32 %0, %1, %1, 0xba98;" : "=r"(mask) : "r"(tag));
    U idx = (r & 0x00070007u) | ((r >> 4) & 0x00700070u);
    idx |= idx >> 8;
    U low = __byte_perm(0x5c595346u, 0x6562615fu, idx);
    return ((mag + 0x5f5f5f5fu) & mask) | (low & ~mask) | (r & 0x80808080u);
}

DEV U mx5(U idx, U sign) {
    U mask;
    asm("prmt.b32 %0, 0x7f7f7f7f, 0x7f7f7f7f, %1;" : "=r"(mask) : "r"(idx));
    U lower = __byte_perm(0x67625d50u, 0x71706d6au, idx);
    U upper = __byte_perm(0x77747372u, 0x7d7b7a79u, idx);
    return (lower & mask) | (upper & ~mask) | (sign & 0x80808080u);
}

template <int Bits> DEV uint4 read_mx(const U* base, int tile) {
    auto p = base + tile * (Bits * 16);
    auto a = reinterpret_cast<const uint2*>(p)[lane()];
    if constexpr (Bits == 6) {
        U c = p[64 + lane()];
        U d = ((a.x >> 5) & 0x03030303u) | ((a.y >> 3) & 0x0c0c0c0cu) | ((c >> 1) & 0x10101010u) |
              ((c << 1) & 0x80808080u);
        return {mx6(a.x), mx6(a.y), mx6(c), mx6(d)};
    } else {
        U h = p[64 + lane() % 16] >> (4 * (lane() / 16));
        return {mx5(a.x, h << 7), mx5(a.x >> 16, h << 6), mx5(a.y, h << 5), mx5(a.y >> 16, h << 4)};
    }
}

inline void pack_transport(Device& d, Matrix& w, bool mx, int bits, int tiles, int steps = 0) {
    if (!bits) return;
    if (mx) {
        auto dest = d.pool.get<U>(size_t(tiles) * 16 * bits);
        auto src = reinterpret_cast<const uint4*>(w.w);
        if (bits == 6)
            compress_mx<6><<<tiles / 8, 256, 0, d.s>>>(src, dest);
        else if (bits == 5)
            compress_mx<5><<<tiles / 8, 256, 0, d.s>>>(src, dest);
        else
            throw std::runtime_error("GB10_MX must be 5, 6 or 8");
        w.narrow = dest;
    } else {
        if (!steps || tiles % steps) throw std::runtime_error("bad scale packing shape");
        auto dest = d.pool.get<U>(size_t(tiles / steps) * (steps - steps / 4) * 16);
        auto failure = d.pool.get<int>(1);
        GPU(cudaMemsetAsync(failure, 0, sizeof(int), d.s));
        scale_plane<<<tiles / 16, 256, 0, d.s>>>(reinterpret_cast<const U*>(w.scale), dest, steps, failure);
        int flag;
        GPU(cudaMemcpyAsync(&flag, failure, sizeof(int), cudaMemcpyDeviceToHost, d.s));
        d.sync();
        if (flag) throw std::runtime_error("NVFP4 scale outside the six-bit encoding");
        w.narrow = dest;
    }
}
