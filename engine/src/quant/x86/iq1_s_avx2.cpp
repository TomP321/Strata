// IQ1_S expert rows on AVX2. Q8_K may contain -128, so leave the signed
// byte products and the eight float lanes exactly as in dot_iq1_s_q8_K.
#include "tier_common.hpp"
#include <cstring>

namespace strata::quant::avx2 {
#include "x86_helpers.inc"

namespace {
inline __m256i grid(const uint8_t* v, unsigned bits) {
    return _mm256_set_epi64x(iq1s_grid[v[3] | ((bits >> 1) & 0x700)], iq1s_grid[v[2] | ((bits << 2) & 0x700)],
                             iq1s_grid[v[1] | ((bits << 5) & 0x700)], iq1s_grid[v[0] | ((bits << 8) & 0x700)]);
}

// The scale of a group of 32 multiplies two consecutive sums of 16. Widen
// before adding. The correction stays a separate scalar FMA per block.
inline int correction(__m128i x, const int16_t* b) {
    const __m128i lo = _mm_madd_epi16(_mm_unpacklo_epi16(x, x), _mm_loadu_si128((const __m128i*) b));
    const __m128i hi = _mm_madd_epi16(_mm_unpackhi_epi16(x, x), _mm_loadu_si128((const __m128i*) (b + 8)));
    const __m128i a = _mm_add_epi32(lo, hi);
    const __m128i p = _mm_add_epi32(a, _mm_srli_si128(a, 8));
    return _mm_cvtsi128_si32(_mm_add_epi32(p, _mm_srli_si128(p, 4)));
}

template<int M>
inline void dot(int n, const block_iq1_s* x, const void* const* act, float* value) {
    __m256 base[M];
    float corr[M] = {};
    for (int t = 0; t < M; ++t) base[t] = _mm256_setzero_ps();
    for (int i = 0; i < n / 256; ++i) {
        __m256i acc[M];
        for (int t = 0; t < M; ++t) acc[t] = _mm256_setzero_si256();
        const __m128i high = _mm_loadu_si128((const __m128i*) x[i].qh);
        const __m128i one = _mm_set1_epi16(1);
        const __m128i scales = _mm_or_si128(one, _mm_and_si128(_mm_srli_epi16(high, 11), _mm_set1_epi16(14)));
        const __m128i signed_scales = _mm_sign_epi16(scales, _mm_or_si128(one, high));
        // Spread the same eight scales across both halves of the AVX register.
        // Each pair uses two fixed byte shuffles instead of scalar shifts and broadcasts.
        const __m256i both = _mm256_broadcastsi128_si256(scales);
#pragma GCC unroll 4
        for (int k = 0; k < 8; k += 2) {
            const __m256i g0 = grid(x[i].qs + 4 * k, x[i].qh[k]);
            const __m256i g1 = grid(x[i].qs + 4 * k + 4, x[i].qh[k + 1]);
            const __m256i f0 = _mm256_shuffle_epi8(both, _mm256_set1_epi16((2 * k) * 257 + 256));
            const __m256i f1 = _mm256_shuffle_epi8(both, _mm256_set1_epi16((2 * k + 2) * 257 + 256));
            for (int t = 0; t < M; ++t) {
                const int8_t* y = ((const block_q8_K*) act[t])[i].qs + 32 * k;
                const __m256i p0 = mul_add_epi8(g0, _mm256_loadu_si256((const __m256i*) y));
                const __m256i p1 = mul_add_epi8(g1, _mm256_loadu_si256((const __m256i*) (y + 32)));
                acc[t] = _mm256_add_epi32(acc[t], _mm256_add_epi32(_mm256_madd_epi16(p0, f0), _mm256_madd_epi16(p1, f1)));
            }
        }
        const float h = h2f(x[i].d);
        for (int t = 0; t < M; ++t) {
            const auto& y = ((const block_q8_K*) act[t])[i];
            const float d = y.d * h;
            base[t] = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(acc[t]), base[t]);
            corr[t] += d * correction(signed_scales, y.bsums);
        }
    }
    for (int t = 0; t < M; ++t) value[t] = hsum_float_8(base[t]) + IQ1S_DELTA * corr[t];
}

template<int M>
void rows(int n, const uint8_t* w, size_t rb, const void* const* act, float* const* out, int r0, int r1) {
    for (int r = r0; r < r1; ++r) {
        float v[M];
        dot<M>(n, (const block_iq1_s*) (w + rb * r), act, v);
        for (int t = 0; t < M; ++t) out[t][r] = v[t];
    }
}
}  // namespace

void iq1_s_rows(int n, const uint8_t* w, size_t rb, const void* const* act, int nt, float* const* out, int r0, int r1) {
    // All tokens routed to this expert share the grid lookups.
    int first = 0;
    for (; first + 4 <= nt; first += 4) rows<4>(n, w, rb, act + first, out + first, r0, r1);
    switch (nt - first) {
        case 3: rows<3>(n, w, rb, act + first, out + first, r0, r1); break;
        case 2: rows<2>(n, w, rb, act + first, out + first, r0, r1); break;
        case 1: rows<1>(n, w, rb, act + first, out + first, r0, r1); break;
    }
}
}  // namespace strata::quant::avx2
