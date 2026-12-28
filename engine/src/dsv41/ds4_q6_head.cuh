// DeepSeek 1214 output.weight, 5120 x 129280 Q6_K. Each pair of rows
// occupies 8400 bytes. A tile holds four Q6_K blocks, with four groups of
// aligned loads for the low and high fields. The original FP16 block factors
// occupy the last 80 bytes of the pair. All fields are copied verbatim.
#pragma once
#include "ds4_iq.cuh"
#include <cuda_fp16.h>
namespace strata::ds4::gguf::head6 {
constexpr int kPitch = 4200;
constexpr int kCols = 5120;
constexpr int kTiles = 5;
constexpr int kBlocks = 4;
constexpr int kPlane = 832;
using Job = iq::MvJob;

template<bool Undo>
__global__ void reorder(uint8_t* w) {
    __shared__ __align__(16) uint8_t tmp[2 * kPitch];
    uint8_t* p = w + (size_t) blockIdx.x * (2 * kPitch);
    for (int i = threadIdx.x; i < 2 * kPitch / 16; i += blockDim.x)
        ((uint4*) tmp)[i] = ((const uint4*) p)[i];
    __syncthreads();
    for (int i = threadIdx.x; i < 2 * kPitch; i += blockDim.x) {
        const int id = i / 210;
        const int j = i % 210;
        const int tile = id / 4;
        const int part = id % 4;
        int offset;
        if (j < 128) {
            offset = tile * kPlane + ((j / 16) & 1) * 256 + (part * 4 + j / 32) * 16 + (j & 15);
        } else if (j < 192) {
            offset = tile * kPlane + 512 + ((j / 16) & 1) * 128 + (part * 2 + (j - 128) / 32) * 16 + (j & 15);
        } else if (j < 208) {
            offset = tile * kPlane + 768 + 16 * part + j - 192;
        } else {
            offset = kPlane * 10 + 2 * id + j - 208;
        }
        if constexpr (Undo) p[i] = tmp[offset];
        else p[offset] = tmp[i];
    }
}

__device__ __forceinline__ int unpack(unsigned lo, unsigned hi, int sl, int sh) {
    const unsigned v = ((lo >> sl) & 0x0f0f0f0fu) | (((hi >> sh) & 0x03030303u) << 4);
    // Each byte is in [0,63]. Adding 96 cannot carry between bytes.
    return (int) ((v + 0x60606060u) ^ 0x80808080u);
}
__device__ __forceinline__ int inner(int4 w, int4 x) {
    return __dp4a(w.w, x.w, __dp4a(w.z, x.z, __dp4a(w.y, x.y, __dp4a(w.x, x.x, 0))));
}

template<int M, int Warps>
__global__ void __launch_bounds__(Warps * 32) project(Job job) {
    const int row = blockIdx.x * Warps + (threadIdx.x >> 5);
    if (row >= job.n) return;
    const int lane = threadIdx.x & 31;
    const int ib = lane & 7;
    const int block = lane >> 3;
    const int quarter = ib & 3;
    const int low = 4 * block + (ib >> 2) * 2 + (ib & 1);
    const int high = 2 * block + (ib >> 2);
    const int sl = 4 * (quarter >> 1), sh = 2 * quarter;
    const uint8_t* base = job.w + (size_t) (row >> 1) * 2 * kPitch;
    float sum[M] = {};
#pragma unroll 1
    for (int z = 0; z < kTiles; ++z) {
        const int tile = (row & 1) * kTiles + z;
        const uint8_t* p = base + kPlane * tile;
        const uint4* words = (const uint4*) p;
        const uint4 a = words[low];
        const uint4 b = words[low + 16];
        const uint4 c = words[32 + high];
        const uint4 d = words[40 + high];
        const char2 sc = ((const char2*) (p + 768))[lane];
        const float h = __half2float(((const __half*) (base + kPlane * 10))[tile * kBlocks + block]);
        const int4 wa = make_int4(unpack(a.x, c.x, sl, sh), unpack(a.y, c.y, sl, sh),
                                  unpack(a.z, c.z, sl, sh), unpack(a.w, c.w, sl, sh));
        const int4 wb = make_int4(unpack(b.x, d.x, sl, sh), unpack(b.y, d.y, sl, sh),
                                  unpack(b.z, d.z, sl, sh), unpack(b.w, d.w, sl, sh));
#pragma unroll
        for (int t = 0; t < M; ++t) {
            const int k = t * (kCols / 32) + 32 * z + lane;
            const int4* x = ((const int4*) job.xq) + 2 * k;
            const int i = sc.x * inner(wa, x[0]) + sc.y * inner(wb, x[1]);
            sum[t] = fmaf(job.xd[k], __fmul_rn(h, (float) i), sum[t]);
        }
    }
#pragma unroll
    for (int t = 0; t < M; ++t) {
        float v = sum[t];
#pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) v += __shfl_xor_sync(0xffffffffu, v, offset);
        if (!lane) job.y[t * job.ycs + row] = job.alpha * v + (job.bias ? job.bias[row] : 0.0f);
    }
}
template<int W>
inline bool launch(const Job& j, cudaStream_t s) {
    if (j.n <= 0 || (j.n & 1) || j.k != kCols || j.type != iq::kQ6_K || j.ld != kPitch ||
        ((uintptr_t) j.w & 15u) || ((uintptr_t) j.xq & 15u)) return false;
    const unsigned grid = (j.n + W - 1) / W;
#define Q6_EXACT(C) case C: project<C,W><<<grid, 32 * W, 0, s>>>(j); break
    switch (j.ncol) {
        Q6_EXACT(1); Q6_EXACT(2); Q6_EXACT(3); Q6_EXACT(4);
        Q6_EXACT(5); Q6_EXACT(6); Q6_EXACT(7); Q6_EXACT(8);
        default: return false;
    }
#undef Q6_EXACT
    return cudaPeekAtLastError() == cudaSuccess;
}
}  // namespace strata::ds4::gguf::head6
