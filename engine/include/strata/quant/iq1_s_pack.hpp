// Optional CPU representation for the IQ1_S and IQ1_M x Q8_K AVX2 dot products.
// The original GGUF matrices remain available for transfers and other CPU paths.
#pragma once

#include <cstddef>
#include <cstdint>

namespace strata::quant::avx2 {

// Packed bytes in one row of n weights. Zero means the width is invalid.
constexpr std::size_t iq1_s_pack_bytes(int n) noexcept {
    return n > 0 && n % 256 == 0 ? std::size_t(n / 256) * 70 : 0;
}

// Call on an AVX2 + FMA + F16C CPU. Pack nr full rows from ordinary IQ1_S,
// separated by src_stride bytes, into nr contiguous rows. The caller owns
// both buffers. They must be disjoint. The destination needs no alignment.
void iq1_s_pack(int n, int nr, const uint8_t* src, std::size_t src_stride, uint8_t* dst);

// Same row contract as iq1_s_rows. The weights and their byte stride now
// refer to the packed matrix. act[t] points to n / 256 ordinary Q8_K blocks.
// Only out[t][r0..r1) is written. Each call uses independent stack storage.
void iq1_s_packed_rows(int n, const uint8_t* packed, std::size_t packed_stride, const void* const* act,
                       int nt, float* const* out, int r0, int r1);

// IQ1_M has a per-octet delta sign and a per-16-weight scale.
// The same row and activation contracts apply, using the IQ1_M layout.
constexpr std::size_t iq1_m_pack_bytes(int n) noexcept {
    return n > 0 && n % 256 == 0 ? std::size_t(n / 256) * 82 : 0;
}
void iq1_m_pack(int n, int nr, const uint8_t* src, std::size_t src_stride, uint8_t* dst);
void iq1_m_packed_rows(int n, const uint8_t* packed, std::size_t packed_stride, const void* const* act,
                       int nt, float* const* out, int r0, int r1);

// Prompt light kernels use signed Q8 with one FP32 scale for each 32
// values. Keep those scales separate through the same reduction as CUDA.
struct alignas(32) Iq1LightBlock {
    int8_t qs[256];
    float scale[8];
    int16_t sum[16];   // low then high half-sums of the eight 32-value groups
    // Paired order for the transposed IQ1 prepack. Raw IQ1 and IQ2_XXS
    // still use qs and sum, so one input serves any mixture of formats.
    int8_t pairs[256];
    int16_t pair_sum[16];
    int16_t first[16], second[16];  // octet sums within each 16-value half
};

// One input row, n / 256 output blocks. qs contains n CUDA quantized
// values in [-127, 127], scale contains their n / 32 scales in order.
void iq1_s_light_prepare(int n, const int8_t* qs, const float* scale, Iq1LightBlock* act);

// Process nt prepared inputs in batches of up to eight. Use the GGUF
// IQ1_S matrix or the existing 70-byte packed representation. Only
// out[t][r0..r1) is written. stride is the row stride in bytes.
void iq1_s_light_rows(int n, const uint8_t* w, std::size_t stride, bool packed,
                      const Iq1LightBlock* const* act, int nt, float* const* out, int r0, int r1);

// IQ1_M uses the same prepared light inputs, with an independent
// scale per half group and a delta sign per octet of weights.
void iq1_m_light_rows(int n, const uint8_t* w, std::size_t stride, bool packed,
                      const Iq1LightBlock* const* act, int nt, float* const* out, int r0, int r1);

// IQ2_XXS packs are for the Q8 prompt projection only. Q8_K decode
// and device transfers continue to use original 66-byte GGUF blocks.
constexpr std::size_t iq2_xxs_light_pack_bytes(int n) noexcept {
    return n > 0 && n % 256 == 0 ? std::size_t(n / 256) * 106 : 0;
}
void iq2_xxs_light_pack(int n, int nr, const uint8_t* src, std::size_t src_stride, uint8_t* dst);
void iq2_xxs_light_rows(int n, const uint8_t* w, std::size_t stride, bool packed,
                        const Iq1LightBlock* const* act, int nt, float* const* out, int r0, int r1);

}  // namespace strata::quant::avx2
