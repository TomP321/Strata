// CPU-only IQ1_S and IQ1_M packing. Keep the integer lanes and floating-point
// reduction of dot_iq1_s_q8_K and z1_dot_iq1m respectively.
#include "strata/quant/iq1_s_pack.hpp"
#include "tier_common.hpp"

#include <cstring>
#include <type_traits>

namespace strata::quant::avx2 {
#include "x86_helpers.inc"

namespace {
constexpr size_t kBlockBytes = iq1_s_pack_bytes(QK_K), kMBlockBytes = iq1_m_pack_bytes(QK_K);
static_assert(sizeof(block_iq1_m) == 56 && kMBlockBytes == 82);
static_assert(QK_K == 256 && sizeof(block_iq1_s) == 50 && kBlockBytes == 70);

// The grid contains only -1, 0 and 1. Their low two bits are 3, 0 and 1.
// After shifting those bits to the top of a byte they give -64, 0 and 64,
// exactly the three signs needed by VPSIGNB.
inline __m256i group_grid(const uint8_t* q, unsigned h) {
    const __m256i grid = _mm256_set_epi64x(iq1s_grid[q[3] | ((h >> 1) & 0x700)], iq1s_grid[q[2] | ((h << 2) & 0x700)],
                                          iq1s_grid[q[1] | ((h << 5) & 0x700)], iq1s_grid[q[0] | ((h << 8) & 0x700)]);
    return grid;
}

inline __m256i group_codes(const block_iq1_s& b, int k) {
    return _mm256_and_si256(group_grid(b.qs + 4 * k, b.qh[k]), _mm256_set1_epi8(3));
}

inline __m256i group_codes(const block_iq1_m& b, int k) {
    const uint8_t* q = b.qs + 4 * k;
    const unsigned h = b.qh[2 * k] | ((unsigned) b.qh[2 * k + 1] << 8);
    const __m256i grid = _mm256_set_epi64x(iq1s_grid[q[3] | ((h >> 4) & 0x700)], iq1s_grid[q[2] | (h & 0x700)],
                                          iq1s_grid[q[1] | ((h << 4) & 0x700)], iq1s_grid[q[0] | ((h << 8) & 0x700)]);
    return _mm256_and_si256(grid, _mm256_set1_epi8(3));
}

// Rotate the eight groups in pairs, then transpose 16-bit pairs within
// the two independent 128-bit halves. In group g, output v[k] now holds
// pair (k + 2 * (g / 2)) % 8. Prompt sums keep all eight pairs of each
// group together. For decode, one shuffle realigns each partial sum.
inline void transpose_pairs(const __m256i* src, __m256i* v) {
    const __m256i g[8] = {
        src[0], src[1],
        _mm256_shuffle_epi32(src[2], 0x39), _mm256_shuffle_epi32(src[3], 0x39),
        _mm256_shuffle_epi32(src[4], 0x4e), _mm256_shuffle_epi32(src[5], 0x4e),
        _mm256_shuffle_epi32(src[6], 0x93), _mm256_shuffle_epi32(src[7], 0x93)
    };
    __m256i a[8], b[8];
#pragma GCC unroll 4
    for (int k = 0; k < 8; k += 2) {
        a[k] = _mm256_unpacklo_epi16(g[k], g[k + 1]);
        a[k + 1] = _mm256_unpackhi_epi16(g[k], g[k + 1]);
    }
#pragma GCC unroll 2
    for (int k = 0; k < 8; k += 4) {
        b[k]     = _mm256_unpacklo_epi32(a[k], a[k + 2]);
        b[k + 1] = _mm256_unpackhi_epi32(a[k], a[k + 2]);
        b[k + 2] = _mm256_unpacklo_epi32(a[k + 1], a[k + 3]);
        b[k + 3] = _mm256_unpackhi_epi32(a[k + 1], a[k + 3]);
    }
#pragma GCC unroll 4
    for (int k = 0; k < 4; ++k) {
        v[2 * k] = _mm256_unpacklo_epi64(b[k], b[k + 4]);
        v[2 * k + 1] = _mm256_unpackhi_epi64(b[k], b[k + 4]);
    }
}

// Bytes 0..63 hold v[0..3], then v[4..7], in ascending two-bit fields.
// The same representation serves Q8_K decode and per-32 prompt scales.
template<class Block>
inline void pack_codes(const Block& b, uint8_t* dst) {
    __m256i groups[8], v[8];
#pragma GCC unroll 8
    for (int k = 0; k < 8; ++k) groups[k] = group_codes(b, k);
    transpose_pairs(groups, v);
    for (int k = 0; k < 8; k += 4) {
        const auto lo = _mm256_or_si256(v[k], _mm256_slli_epi16(v[k + 1], 2));
        const auto hi = _mm256_or_si256(_mm256_slli_epi16(v[k + 2], 4), _mm256_slli_epi16(v[k + 3], 6));
        _mm256_storeu_si256((__m256i*) (dst + 8 * k), _mm256_or_si256(lo, hi));
    }
}

// IQ1_S keeps the sign and three scale bits from each high nibble.
// The four bytes at offset 64 precede the original FP16 block scale.
inline void pack_block(const block_iq1_s& b, uint8_t* dst) {
    pack_codes(b, dst);
    for (int i = 0; i < 4; ++i)
        dst[64 + i] = uint8_t((b.qh[2 * i] >> 12) | ((b.qh[2 * i + 1] >> 8) & 0xf0));
    std::memcpy(dst + 68, &b.d, sizeof(b.d));
}

inline __m128i signed_scales_s(const uint8_t* w) {
    int32_t bits;
    std::memcpy(&bits, w + 64, sizeof(bits));
    const auto x = _mm_cvtsi32_si128(bits);
    const auto idx = _mm_unpacklo_epi8(x, _mm_srli_epi16(x, 4));
    const auto odd = _mm_setr_epi8(1,3,5,7,9,11,13,15,-1,-3,-5,-7,-9,-11,-13,-15);
    return _mm_shuffle_epi8(odd, _mm_and_si128(idx, _mm_set1_epi8(15)));
}

// IQ1_M stores one byte per 16 weights. Its low nibble holds the shared
// odd magnitude and bits 7 and 6 are the two octet signs. Doubling a byte
// exposes the second sign without creating a zero input to VPSIGN.
inline void pack_block(const block_iq1_m& b, uint8_t* dst) {
    pack_codes(b, dst);
    uint16_t sc[4];
    std::memcpy(sc, b.scales, sizeof(sc));
    for (int k = 0; k < 16; ++k) {
        const int scale = 1 + 2 * ((sc[k / 4] >> (3 * (k % 4))) & 7);
        dst[64 + k] = uint8_t(scale | ((b.qh[k] & 8) << 4) | ((b.qh[k] & 128) >> 1));
    }
    const uint16_t half = (uint16_t) ((sc[0] >> 12) | ((sc[1] >> 8) & 0xf0) | ((sc[2] >> 4) & 0xf00) | (sc[3] & 0xf000));
    std::memcpy(dst + 80, &half, sizeof(half));
}

constexpr size_t kXxsBytes = iq2_xxs_light_pack_bytes(QK_K);
static_assert(sizeof(block_iq2_xxs) == 66 && kXxsBytes == 106);
inline __m256i light_pair_order(__m256i x);

// IQ2_XXS has three magnitudes (8, 25, 43). Code each in two bits
// by shifting right four, and use the third bit for the sign.
inline void pack_block(const block_iq2_xxs& b, uint8_t* dst) {
    __m256i g[8], v[8];
    for (int j = 0; j < 8; ++j) {
        const auto* p = (const uint8_t*) b.qs + 8 * j;
        uint32_t bits;
        std::memcpy(&bits, p + 4, sizeof(bits));
        dst[96 + j] = uint8_t(2 * (bits >> 28) + 1);
        const auto grid = _mm256_set_epi64x(iq2xxs_grid[p[3]], iq2xxs_grid[p[2]], iq2xxs_grid[p[1]], iq2xxs_grid[p[0]]);
        const auto sign = _mm256_set_epi64x(ksigns64[(bits >> 21) & 127], ksigns64[(bits >> 14) & 127],
                                            ksigns64[(bits >> 7) & 127], ksigns64[bits & 127]);
        const auto mag = _mm256_and_si256(_mm256_srli_epi16(grid, 4), _mm256_set1_epi8(3));
        g[j] = _mm256_or_si256(mag, _mm256_and_si256(sign, _mm256_set1_epi8(4)));
    }
    transpose_pairs(g, v);
    for (auto& x : v) x = light_pair_order(x);
    // Each of the 32 byte positions packs eight codes into three planes.
    // Codes 0..5 take the low six bits per plane. The remaining fields
    // are the magnitudes of 6 and 7, then both of their sign bits.
    const auto mask = _mm256_set1_epi8(3), sign = _mm256_set1_epi8(4);
    const auto signs = _mm256_or_si256(_mm256_slli_epi16(_mm256_and_si256(v[6], sign), 4),
                                       _mm256_slli_epi16(_mm256_and_si256(v[7], sign), 5));
    for (int j = 0; j < 3; ++j) {
        const auto lo = _mm256_or_si256(v[2 * j], _mm256_slli_epi16(v[2 * j + 1], 3));
        const auto hi = j == 2 ? signs : _mm256_slli_epi16(_mm256_and_si256(v[j + 6], mask), 6);
        _mm256_storeu_si256((__m256i*) (dst + 32 * j), _mm256_or_si256(lo, hi));
    }
    std::memcpy(dst + 104, &b.d, sizeof(b.d));
}

inline int correction(__m128i sc, __m128i sums) {
    const auto a = _mm_madd_epi16(sc, sums);
    const auto p = _mm_add_epi32(a, _mm_srli_si128(a, 8));
    return _mm_cvtsi128_si32(_mm_add_epi32(p, _mm_srli_si128(p, 4)));
}

struct DecodeQ {
    __m256i x[8];
    __m128i sums;
    float d;
};

inline void decode_prepare(const block_q8_K& src, DecodeQ& dst) {
    __m256i orig[8];
#pragma GCC unroll 8
    for (int k = 0; k < 8; ++k) orig[k] = _mm256_loadu_si256((const __m256i*) (src.qs + 32 * k));
    transpose_pairs(orig, dst.x);
    dst.d = src.d;
    // Q8_K stores sums of 16 bytes. Two together fit in an int16.
    const auto lo = _mm_loadu_si128((const __m128i*) src.bsums);
    const auto hi = _mm_loadu_si128((const __m128i*) (src.bsums + 8));
    dst.sums = _mm_hadd_epi16(lo, hi);
}

// Restore the eight original decode lanes (four adjacent signed products
// from each group). Four groups fit in int16: 4 * 4 * 128 * 15 = 30720.
// Widen before adding the last two partial sums.
inline __m256i decode_lanes(const __m256i* sums) {
    const auto a = _mm256_add_epi16(sums[0], _mm256_shuffle_epi32(sums[1], 0x93));
    const auto b = _mm256_add_epi16(_mm256_shuffle_epi32(sums[2], 0x4e), _mm256_shuffle_epi32(sums[3], 0x39));
    return _mm256_madd_epi16(_mm256_add_epi16(a, b), _mm256_set1_epi16(1));
}

template<int M, bool Medium>
inline void dot(int nb, const uint8_t* w, const void* const* act, const DecodeQ* qp, float* result) {
    constexpr size_t step = Medium ? kMBlockBytes : kBlockBytes;
    __m256 base[M] = {}, adjust[M] = {};
    float corr[M] = {};
    for (int i = 0; i < nb; ++i, w += step) {
        DecodeQ local[M];
        if (!qp)
            for (int t = 0; t < M; ++t) decode_prepare(((const block_q8_K*) act[t])[i], local[t]);
        __m256i mag, dir[4];
        __m128i signed_scales;
        if constexpr (Medium) {
            const auto idx = _mm256_setr_epi8(0,0,2,2,4,4,6,6,8,8,10,10,12,12,14,14,
                                               1,1,3,3,5,5,7,7,9,9,11,11,13,13,15,15);
            // The delta sign follows the original octet. After rotation
            // each vector uses both octets, in adjacent pairs of groups.
            const auto lo = _mm_loadu_si128((const __m128i*) (w + 64));
            const auto a = _mm256_shuffle_epi8(_mm256_broadcastsi128_si256(lo), idx);
            const auto b = _mm256_add_epi8(a, a);
            mag = _mm256_and_si256(a, _mm256_set1_epi8(15));
            dir[0] = _mm256_blend_epi32(a, b, 0xcc);
            dir[1] = _mm256_blend_epi32(a, b, 0x66);
            dir[2] = _mm256_blend_epi32(a, b, 0x33);
            dir[3] = _mm256_blend_epi32(a, b, 0x99);
        } else {
            signed_scales = signed_scales_s(w);
            const auto m = _mm_abs_epi8(signed_scales);
            mag = _mm256_broadcastsi128_si256(_mm_unpacklo_epi8(m, m));
        }
        __m256i sums[M][4] = {}, delta[M][4] = {};
#pragma GCC unroll 2
        for (int h = 0; h < 2; ++h) {
            const auto codes = _mm256_loadu_si256((const __m256i*) (w + 32 * h));
#pragma GCC unroll 4
            for (int j = 0; j < 4; ++j) {
                const auto sign = _mm256_and_si256(_mm256_slli_epi16(codes, 6 - 2 * j), _mm256_set1_epi8(-64));
                for (int t = 0; t < M; ++t) {
                    const auto q = (qp ? qp[t * nb + i] : local[t]).x[4 * h + j];
                    const int g = 2 * h + (j >> 1);
                    const auto y = _mm256_sign_epi8(q, sign);
                    sums[t][g] = _mm256_add_epi16(sums[t][g], _mm256_maddubs_epi16(mag, y));
                    if constexpr (Medium) {
                        const auto z = _mm256_sign_epi8(q, dir[g]);
                        delta[t][g] = _mm256_add_epi16(delta[t][g], _mm256_maddubs_epi16(mag, z));
                    }
                }
            }
        }
        uint16_t half;
        std::memcpy(&half, w + step - 2, sizeof(half));
        const float h = h2f(half);
        for (int t = 0; t < M; ++t) {
            const auto& x = qp ? qp[t * nb + i] : local[t];
            const float d = x.d * h;
            base[t] = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(decode_lanes(sums[t])), base[t]);
            if constexpr (Medium)
                adjust[t] = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(decode_lanes(delta[t])), adjust[t]);
            else
                corr[t] += d * correction(_mm_cvtepi8_epi16(signed_scales), x.sums);
        }
    }
    for (int t = 0; t < M; ++t) {
        if constexpr (Medium) result[t] = hsum_float_8(base[t]) + IQ1M_DELTA * hsum_float_8(adjust[t]);
        else result[t] = hsum_float_8(base[t]) + IQ1S_DELTA * corr[t];
    }
}

template<int M, bool Medium>
void rows(int nb, const uint8_t* w, size_t rb, const void* const* act, float* const* out, int r0, int r1) {
    // All DSV4.1 expert widths fit. For wider matrices transpose a single
    // block at a time instead of growing the stack with the row width.
    constexpr int max_blocks = 5120 / QK_K;
    DecodeQ q[M * max_blocks];
    if (nb <= max_blocks)
        for (int t = 0; t < M; ++t)
            for (int i = 0; i < nb; ++i) decode_prepare(((const block_q8_K*) act[t])[i], q[t * nb + i]);
    for (int r = r0; r < r1; ++r) {
        float v[M];
        dot<M, Medium>(nb, w + rb * r, act, nb <= max_blocks ? q : nullptr, v);
        for (int t = 0; t < M; ++t) out[t][r] = v[t];
    }
}

template<class Block, size_t Bytes>
void pack(int n, int nr, const uint8_t* src, size_t src_stride, uint8_t* dst) {
    assert(n > 0 && n % QK_K == 0 && nr >= 0 && src_stride >= (size_t) (n / QK_K) * sizeof(Block));
    for (int r = 0; r < nr; ++r) {
        const uint8_t* row = src + r * src_stride;
        for (int i = 0; i < n / QK_K; ++i, dst += Bytes) {
            Block b;
            std::memcpy(&b, row + i * sizeof(b), sizeof(b));
            pack_block(b, dst);
        }
    }
}

template<bool Medium>
void packed_rows(int n, const uint8_t* packed, size_t packed_stride, const void* const* act,
                    int nt, float* const* out, int r0, int r1) {
    assert(n > 0 && n % QK_K == 0 && nt >= 0 && r0 >= 0 && r1 >= r0);
    assert(packed_stride >= (Medium ? iq1_m_pack_bytes(n) : iq1_s_pack_bytes(n)));
    const int nb = n / QK_K;
    int first = 0;
    for (; first + 4 <= nt; first += 4) rows<4, Medium>(nb, packed, packed_stride, act + first, out + first, r0, r1);
    switch (nt - first) {
        case 3: rows<3, Medium>(nb, packed, packed_stride, act + first, out + first, r0, r1); break;
        case 2: rows<2, Medium>(nb, packed, packed_stride, act + first, out + first, r0, r1); break;
        case 1: rows<1, Medium>(nb, packed, packed_stride, act + first, out + first, r0, r1); break;
    }
}

// CUDA's light_kernel_rows accumulates one group of 32 per warp lane,
// then uses XOR distances 16, 8, 4, 2, 1. Each step rounds to FP32.
inline float light_sum(const __m256* s) {
    const __m256 a = _mm256_add_ps(_mm256_add_ps(s[0], s[2]), _mm256_add_ps(s[1], s[3]));
    const __m128 b = _mm_add_ps(_mm256_castps256_ps128(a), _mm256_extractf128_ps(a, 1));
    const __m128 c = _mm_add_ps(b, _mm_movehl_ps(b, b));
    return _mm_cvtss_f32(_mm_add_ss(c, _mm_shuffle_ps(c, c, 0x55)));
}

inline __m256i light_halves(const __m256i* g) {
    const __m256i t0 = _mm256_hadd_epi16(g[0], g[1]);
    const __m256i t1 = _mm256_hadd_epi16(g[2], g[3]);
    const __m256i t2 = _mm256_hadd_epi16(g[4], g[5]);
    const __m256i t3 = _mm256_hadd_epi16(g[6], g[7]);
    const __m256i a = _mm256_hadd_epi16(t0, t1);
    const __m256i b = _mm256_hadd_epi16(t2, t3);
    return _mm256_hadd_epi16(a, b);
}

inline __m128i light_groups(const __m256i* g) {
    const __m256i s = light_halves(g);
    return _mm_add_epi16(_mm256_castsi256_si128(s), _mm256_extracti128_si256(s, 1));
}

inline __m256 light_sub_dot(const __m256i* g, const Iq1LightBlock& a, __m256i scales, __m256 d) {
    // The biased grid 0..2 gives one dot in [-8128, 8128].
    // Subtract the bias as part of the signed scale correction.
    const __m128i v0 = light_groups(g);
    const __m128i v1 = _mm_add_epi16(_mm_load_si128((const __m128i*) a.sum),
                                      _mm_load_si128((const __m128i*) (a.sum + 8)));
    const __m256i v = _mm256_set_m128i(_mm_unpackhi_epi16(v0, v1), _mm_unpacklo_epi16(v0, v1));
    const __m256i dots = _mm256_madd_epi16(v, scales);
    return _mm256_mul_ps(d, _mm256_cvtepi32_ps(dots));
}

template<int M>
inline void light_block(const uint8_t* w, const Iq1LightBlock* const* act, int i, __m256 (&acc)[M][4]) {
    uint16_t half;
    __m128i sc;
    const __m128i high = _mm_loadu_si128((const __m128i*) (w + 34));
    const __m128i one = _mm_set1_epi16(1);
    const __m128i mag = _mm_or_si128(one, _mm_and_si128(_mm_srli_epi16(high, 11), _mm_set1_epi16(14)));
    const __m128i signed_scales = _mm_sign_epi16(mag, _mm_or_si128(high, one));
    sc = _mm_packs_epi16(signed_scales, signed_scales);
    std::memcpy(&half, w, sizeof(half));
    const __m128i mag8 = _mm_slli_epi16(_mm_cvtepi8_epi16(_mm_abs_epi8(sc)), 3);
    const __m128i corr = _mm_sub_epi16(_mm_cvtepi8_epi16(sc), mag8);
    const __m256i scales = _mm256_set_m128i(_mm_unpackhi_epi16(mag8, corr), _mm_unpacklo_epi16(mag8, corr));
    const __m256 d = _mm256_set1_ps(h2f(half) * 0.125f);
    __m256i groups[M][8];
#pragma GCC unroll 2
    for (int k = 0; k < 8; k += 4) {
#pragma GCC unroll 4
        for (int j = 0; j < 4; ++j) {
            __m256i v;
            uint16_t high;
            std::memcpy(&high, w + 34 + 2 * (k + j), sizeof(high));
            v = _mm256_add_epi8(group_grid(w + 2 + 4 * (k + j), high), _mm256_set1_epi8(1));
            for (int t = 0; t < M; ++t) {
                const __m256i q = _mm256_load_si256((const __m256i*) (act[t][i].qs + 32 * (k + j)));
                groups[t][k + j] = _mm256_maddubs_epi16(v, q);
            }
        }
    }
    for (int t = 0; t < M; ++t) {
        const auto& a = act[t][i];
        const __m256 sub = light_sub_dot(groups[t], a, scales, d);
        acc[t][i & 3] = _mm256_fmadd_ps(_mm256_load_ps(a.scale), sub, acc[t][i & 3]);
    }
}


// Interleave the low and high 16-value halves of the eight Q8 groups.
inline __m256i light_pair_halves(__m256i halves) {
    const __m128i lo = _mm256_castsi256_si128(halves), hi = _mm256_extracti128_si256(halves, 1);
    return _mm256_set_m128i(_mm_unpackhi_epi16(lo, hi), _mm_unpacklo_epi16(lo, hi));
}

inline __m256i iq1_m_scales(const uint8_t* w, uint16_t& half) {
    uint16_t sc[4];
    std::memcpy(sc, w + 48, sizeof(sc));
    half = (uint16_t) ((sc[0] >> 12) | ((sc[1] >> 8) & 0xf0) | ((sc[2] >> 4) & 0xf00) | (sc[3] & 0xf000));
    const __m128i bits = _mm_loadl_epi64((const __m128i*) sc);
    const __m128i dup = _mm_unpacklo_epi16(bits, bits);
    const __m128i pairs = _mm_blend_epi16(dup, _mm_srli_epi16(dup, 6), 0xaa);
    const __m256i v = _mm256_set_m128i(_mm_srli_epi16(pairs, 3), pairs);
    return _mm256_or_si256(_mm256_and_si256(_mm256_slli_epi16(v, 1), _mm256_set1_epi16(14)), _mm256_set1_epi16(1));
}

inline __m256i iq1_m_raw_codes(const uint8_t* w, int k) {
    const uint8_t* q = w + k * 4;
    uint16_t h;
    std::memcpy(&h, w + 32 + k * 2, sizeof(h));
    const __m256i grid = _mm256_set_epi64x(iq1s_grid[q[3] | ((h >> 4) & 0x700)], iq1s_grid[q[2] | (h & 0x700)],
                                          iq1s_grid[q[1] | ((h << 4) & 0x700)], iq1s_grid[q[0] | ((h << 8) & 0x700)]);
    const __m256i base = _mm256_and_si256(_mm256_slli_epi16(grid, 3), _mm256_set1_epi8(-8));
    // Each octet uses its own delta sign (bits 3, 7, 11, 15).
    constexpr unsigned long long repeat = 0x0001000100010001ULL;
    const __m256i mask = _mm256_set_epi64x((long long) (32768 * repeat), 2048 * repeat, 128 * repeat, 8 * repeat);
    const __m256i neg = _mm256_cmpeq_epi16(_mm256_and_si256(_mm256_set1_epi16((short) h), mask), mask);
    return _mm256_add_epi8(base, _mm256_or_si256(neg, _mm256_set1_epi8(1)));
}

template<int M>
inline void light_block_m(const uint8_t* w, const Iq1LightBlock* const* act, int i, __m256 (&acc)[M][4]) {
    uint16_t half;
    const __m256i scales = iq1_m_scales(w, half);
    const __m256i pairs = light_pair_halves(scales);
    const __m256 d = _mm256_set1_ps(h2f(half) * 0.125f);
    __m256i groups[M][8];
#pragma GCC unroll 2
    for (int k = 0; k < 8; k += 4) {
#pragma GCC unroll 4
        for (int j = 0; j < 4; ++j) {
            __m256i v;
            v = iq1_m_raw_codes(w, k + j);
            // Shift [-9, 9] to [0, 18] once per weight, independent of the input count.
            v = _mm256_add_epi8(v, _mm256_set1_epi8(9));
            for (int t = 0; t < M; ++t) {
                const __m256i q = _mm256_load_si256((const __m256i*) (act[t][i].qs + 32 * (k + j)));
                groups[t][k + j] = _mm256_maddubs_epi16(v, q);
            }
        }
    }
    for (int t = 0; t < M; ++t) {
        // VPMADDUBSW is exact (two terms <= 4572). The subsequent
        // horizontal sums and subtraction are modulo 65536. The unbiased
        // half-sum fits in int16 (16 * 127 * 9 = 18288) before widening.
        const __m256i qsum = _mm256_load_si256((const __m256i*) act[t][i].sum);
        const __m256i bias = _mm256_mullo_epi16(qsum, _mm256_set1_epi16(9));
        const __m256i sums = light_pair_halves(_mm256_sub_epi16(light_halves(groups[t]), bias));
        const __m256 sub = _mm256_mul_ps(d, _mm256_cvtepi32_ps(_mm256_madd_epi16(sums, pairs)));
        acc[t][i & 3] = _mm256_fmadd_ps(_mm256_load_ps(act[t][i].scale), sub, acc[t][i & 3]);
    }
}

// Interleave the two 16-value halves of each group. Each adjacent pair
// of int16 sums now contributes to a single group with one FP32 scale.
inline __m256i light_pair_order(__m256i x) {
    const auto p = _mm256_setr_epi8(0,1,8,9,2,3,10,11,4,5,12,13,6,7,14,15,
                                     0,1,8,9,2,3,10,11,4,5,12,13,6,7,14,15);
    return _mm256_shuffle_epi8(_mm256_permute4x64_epi64(x, 0xd8), p);
}

template<bool Medium>
inline __m256i light_packed_sums(__m256i partial, const Iq1LightBlock& a, __m256i sc0, __m256i sc1) {
    const auto sum = _mm256_load_si256((const __m256i*) a.pair_sum);
    const auto v = _mm256_slli_epi16(_mm256_sub_epi16(sum, partial), 3);
    // One delta sign per IQ1_S group, or one per IQ1_M octet.
    // 16 * 127 * 9 = 18288 before widening with the shared magnitude.
    __m256i corr;
    if constexpr (Medium) {
        const auto lo = _mm256_sign_epi16(_mm256_load_si256((const __m256i*) a.first), sc0);
        const auto hi = _mm256_sign_epi16(_mm256_load_si256((const __m256i*) a.second), sc1);
        corr = _mm256_add_epi16(lo, hi);
    } else {
        corr = _mm256_sign_epi16(sum, sc0);
    }
    return _mm256_madd_epi16(_mm256_add_epi16(v, corr), _mm256_abs_epi16(sc0));
}

template<int M, bool Medium>
inline void light_packed_block(const uint8_t* w, const Iq1LightBlock* const* act, int i, __m256 (&acc)[M][4]) {
    __m256i v[8];
#pragma GCC unroll 2
    for (int h = 0; h < 2; ++h) {
        // XOR maps signed {-1, 0, 1} to {2, 1, 0}. Subtracting the
        // partial dot from sum(q) gives the signed dot without a carry.
        const auto cc = _mm256_loadu_si256((const __m256i*) (w + 32 * h));
        const auto codes = light_pair_order(_mm256_xor_si256(cc, _mm256_set1_epi8(85)));
#pragma GCC unroll 4
        for (int j = 0; j < 4; ++j)
            v[4 * h + j] = _mm256_and_si256(_mm256_srli_epi16(codes, 2 * j), _mm256_set1_epi8(3));
    }
    __m256i sc0, sc1 = _mm256_setzero_si256();
    if constexpr (Medium) {
        const auto x = _mm_loadu_si128((const __m128i*) (w + 64));
        sc0 = _mm256_cvtepi8_epi16(_mm_sign_epi8(_mm_and_si128(x, _mm_set1_epi8(15)), x));
        sc1 = _mm256_cvtepi8_epi16(_mm_add_epi8(x, x));
    } else {
        const auto s = signed_scales_s(w);
        sc0 = _mm256_cvtepi8_epi16(_mm_unpacklo_epi8(s, s));
    }
    uint16_t half;
    std::memcpy(&half, w + (Medium ? kMBlockBytes : kBlockBytes) - 2, sizeof(half));
    const auto d = _mm256_set1_ps(h2f(half) * 0.125f);
    __m256i dots[M] = {};
    // Reuse a pair across inputs for small batches. Reduce one input at a
    // time for larger batches to limit register pressure.
    if constexpr (M <= 2) {
#pragma GCC unroll 8
        for (int k = 0; k < 8; ++k)
            for (int t = 0; t < M; ++t) {
                const auto q = _mm256_load_si256((const __m256i*) (act[t][i].pairs + 32 * k));
                dots[t] = _mm256_add_epi16(dots[t], _mm256_maddubs_epi16(v[k], q));
            }
    }
    for (int t = 0; t < M; ++t) {
        const auto& a = act[t][i];
        if constexpr (M > 2) {
#pragma GCC unroll 8
            for (int k = 0; k < 8; ++k) {
                const auto q = _mm256_load_si256((const __m256i*) (a.pairs + 32 * k));
                dots[t] = _mm256_add_epi16(dots[t], _mm256_maddubs_epi16(v[k], q));
            }
        }
        const auto s = light_packed_sums<Medium>(dots[t], a, sc0, sc1);
        const auto sub = _mm256_mul_ps(d, _mm256_cvtepi32_ps(s));
        acc[t][i & 3] = _mm256_fmadd_ps(_mm256_load_ps(a.scale), sub, acc[t][i & 3]);
    }
}

template<int M, bool Packed, bool Medium>
void light_rows(int nb, const uint8_t* w, size_t stride, const Iq1LightBlock* const* act,
                float* const* out, int r0, int r1) {
    constexpr size_t step = Medium ? (Packed ? kMBlockBytes : sizeof(block_iq1_m))
                                   : (Packed ? kBlockBytes : sizeof(block_iq1_s));
    for (int r = r0; r < r1; ++r) {
        const uint8_t* row = w + (size_t) r * stride;
        __m256 acc[M][4] = {};
        for (int i = 0; i < nb; ++i) {
            if constexpr (Packed) light_packed_block<M, Medium>(row + i * step, act, i, acc);
            else if constexpr (Medium) light_block_m<M>(row + i * step, act, i, acc);
            else light_block<M>(row + i * step, act, i, acc);
        }
        for (int t = 0; t < M; ++t) out[t][r] = light_sum(acc[t]);
    }
}

// A prompt expert with 3..8 picks can reuse the decoded block across
// the entire batch. Keep the four independent warp accumulators per pick.
template<typename F>
inline void light_batches(int nt, F run) {
    for (int t = 0; t < nt; t += 8) {
        switch (nt - t) {
            case 1: run(t, std::integral_constant<int, 1>{}); break;
            case 2: run(t, std::integral_constant<int, 2>{}); break;
            case 3: run(t, std::integral_constant<int, 3>{}); break;
            case 4: run(t, std::integral_constant<int, 4>{}); break;
            case 5: run(t, std::integral_constant<int, 5>{}); break;
            case 6: run(t, std::integral_constant<int, 6>{}); break;
            case 7: run(t, std::integral_constant<int, 7>{}); break;
            default: run(t, std::integral_constant<int, 8>{}); break;
        }
    }
}

template<bool Medium>
void light_dispatch(int n, const uint8_t* w, size_t stride, bool packed,
                      const Iq1LightBlock* const* act, int nt, float* const* out, int r0, int r1) {
    assert(n > 0 && n % QK_K == 0 && nt >= 0 && r0 >= 0 && r1 >= r0);
    const int nb = n / QK_K;
    assert(stride >= (size_t) nb * (Medium ? (packed ? kMBlockBytes : sizeof(block_iq1_m))
                                            : (packed ? kBlockBytes : sizeof(block_iq1_s))));
    light_batches(nt, [&](int t, auto size) {
        constexpr int M = decltype(size)::value;
        if (packed) light_rows<M, true, Medium>(nb, w, stride, act + t, out + t, r0, r1);
        else light_rows<M, false, Medium>(nb, w, stride, act + t, out + t, r0, r1);
    });
}

// IQ2_XXS down projection from the original GGUF layout.
template<int M>
inline void light_block_xxs(const uint8_t* w, const Iq1LightBlock* const* act, int i, __m256 (&acc)[M][4]) {
    uint16_t half;
    std::memcpy(&half, w, sizeof(half));
    const __m256 d = _mm256_set1_ps(h2f(half) * 0.125f);
    __m256i groups[M][8];
    int32_t scales[8];
    for (int j = 0; j < 8; ++j) {
        const uint8_t* p = w + 2 + j * 8;
        uint32_t bits;
        std::memcpy(&bits, p + 4, sizeof(bits));
        scales[j] = 2 * (int) (bits >> 28) + 1;
        const __m256i grid = _mm256_set_epi64x(iq2xxs_grid[p[3]], iq2xxs_grid[p[2]], iq2xxs_grid[p[1]], iq2xxs_grid[p[0]]);
        const __m256i mask = _mm256_set_epi64x(ksigns64[(bits >> 21) & 127], ksigns64[(bits >> 14) & 127],
                                              ksigns64[(bits >> 7) & 127], ksigns64[bits & 127]);
        const __m256i dir = _mm256_or_si256(mask, _mm256_set1_epi8(1));
        for (int t = 0; t < M; ++t) {
            const __m256i q = _mm256_load_si256((const __m256i*) (act[t][i].qs + 32 * j));
            // Only the two-value sum uses 16 bits. Widen before further reduction.
            const __m256i pair = _mm256_maddubs_epi16(grid, _mm256_sign_epi8(q, dir));
            groups[t][j] = _mm256_madd_epi16(pair, _mm256_set1_epi16(1));
        }
    }
    const __m256i mag = _mm256_loadu_si256((const __m256i*) scales);
    for (int t = 0; t < M; ++t) {
        const auto* g = groups[t];
        const __m256i a = _mm256_hadd_epi32(_mm256_hadd_epi32(g[0], g[1]), _mm256_hadd_epi32(g[2], g[3]));
        const __m256i b = _mm256_hadd_epi32(_mm256_hadd_epi32(g[4], g[5]), _mm256_hadd_epi32(g[6], g[7]));
        const __m128i lo = _mm_add_epi32(_mm256_castsi256_si128(a), _mm256_extracti128_si256(a, 1));
        const __m128i hi = _mm_add_epi32(_mm256_castsi256_si128(b), _mm256_extracti128_si256(b, 1));
        const __m256i dots = _mm256_mullo_epi32(_mm256_set_m128i(hi, lo), mag);
        const __m256 sub = _mm256_mul_ps(d, _mm256_cvtepi32_ps(dots));
        acc[t][i & 3] = _mm256_fmadd_ps(_mm256_load_ps(act[t][i].scale), sub, acc[t][i & 3]);
    }
}

// Decode signed magnitudes with a bias of 43 for VPMADDUBSW. An
// adjacent pair fits in int16 (2 * 86 * 127). Widen before accumulating
// and subtract the bias times the original Q8 sum in each group.
template<int M>
inline void packed_xxs_block(const uint8_t* w, const Iq1LightBlock* const* act, int i, __m256 (&acc)[M][4]) {
    const auto lut = _mm256_broadcastsi128_si256(_mm_setr_epi8(51,68,86,0,35,18,0,0,0,0,0,0,0,0,0,0));
    const auto mask = _mm256_set1_epi8(3), sign = _mm256_set1_epi8(4);
    __m256i plane[3], v[8];
#pragma GCC unroll 3
    for (int j = 0; j < 3; ++j) {
        plane[j] = _mm256_loadu_si256((const __m256i*) (w + 32 * j));
        v[2 * j] = plane[j];
        v[2 * j + 1] = _mm256_srli_epi16(plane[j], 3);
    }
    v[6] = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(plane[0], 6), mask),
                           _mm256_and_si256(_mm256_srli_epi16(plane[2], 4), sign));
    v[7] = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(plane[1], 6), mask),
                           _mm256_and_si256(_mm256_srli_epi16(plane[2], 5), sign));
#pragma GCC unroll 8
    for (auto& x : v) x = _mm256_shuffle_epi8(lut, _mm256_and_si256(x, _mm256_set1_epi8(7)));
    const auto mag = _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i*) (w + 96)));
    uint16_t half;
    std::memcpy(&half, w + 104, sizeof(half));
    const auto d = _mm256_set1_ps(h2f(half) * 0.125f);
    for (int t = 0; t < M; ++t) {
        const auto& a = act[t][i];
        __m256i dot = _mm256_setzero_si256();
#pragma GCC unroll 8
        for (int j = 0; j < 8; ++j) {
            const auto q = _mm256_load_si256((const __m256i*) (a.pairs + j * 32));
            const auto pair = _mm256_maddubs_epi16(v[j], q);
            dot = _mm256_add_epi32(dot, _mm256_madd_epi16(pair, _mm256_set1_epi16(1)));
        }
        const auto bias = _mm256_madd_epi16(_mm256_load_si256((const __m256i*) a.pair_sum), _mm256_set1_epi16(43));
        const auto dots = _mm256_mullo_epi32(_mm256_sub_epi32(dot, bias), mag);
        const auto sub = _mm256_mul_ps(d, _mm256_cvtepi32_ps(dots));
        acc[t][i & 3] = _mm256_fmadd_ps(_mm256_load_ps(a.scale), sub, acc[t][i & 3]);
    }
}

template<int M, bool Packed>
void light_rows_xxs(int nb, const uint8_t* w, size_t stride, const Iq1LightBlock* const* act,
                    float* const* out, int r0, int r1) {
    for (int r = r0; r < r1; ++r) {
        const uint8_t* row = w + (size_t) r * stride;
        __m256 acc[M][4] = {};
        for (int i = 0; i < nb; ++i) {
            if constexpr (Packed) packed_xxs_block<M>(row + i * kXxsBytes, act, i, acc);
            else light_block_xxs<M>(row + i * sizeof(block_iq2_xxs), act, i, acc);
        }
        for (int t = 0; t < M; ++t) out[t][r] = light_sum(acc[t]);
    }
}
}  // namespace

void iq1_s_pack(int n, int nr, const uint8_t* src, size_t src_stride, uint8_t* dst) {
    pack<block_iq1_s, kBlockBytes>(n, nr, src, src_stride, dst);
}

void iq1_m_pack(int n, int nr, const uint8_t* src, size_t src_stride, uint8_t* dst) {
    pack<block_iq1_m, kMBlockBytes>(n, nr, src, src_stride, dst);
}

void iq1_s_packed_rows(int n, const uint8_t* packed, size_t packed_stride, const void* const* act,
                       int nt, float* const* out, int r0, int r1) {
    packed_rows<false>(n, packed, packed_stride, act, nt, out, r0, r1);
}

void iq1_m_packed_rows(int n, const uint8_t* packed, size_t packed_stride, const void* const* act,
                       int nt, float* const* out, int r0, int r1) {
    packed_rows<true>(n, packed, packed_stride, act, nt, out, r0, r1);
}

void iq1_s_light_prepare(int n, const int8_t* qs, const float* scale, Iq1LightBlock* act) {
    assert(n > 0 && n % QK_K == 0);
    for (int i = 0; i < n / QK_K; ++i) {
        auto& dst = act[i];
        std::memcpy(dst.scale, scale + i * 8, sizeof(dst.scale));
        __m256i groups[8], pairs[8], sums[4];
#pragma GCC unroll 8
        for (int j = 0; j < 8; ++j) {
            groups[j] = _mm256_loadu_si256((const __m256i*) (qs + i * QK_K + 32 * j));
            _mm256_store_si256((__m256i*) (dst.qs + 32 * j), groups[j]);
        }
        transpose_pairs(groups, pairs);
        const auto one = _mm256_set1_epi8(1);
#pragma GCC unroll 4
        for (int j = 0; j < 4; ++j) {
            const auto a = light_pair_order(pairs[2 * j]), b = light_pair_order(pairs[2 * j + 1]);
            _mm256_store_si256((__m256i*) (dst.pairs + 64 * j), a);
            _mm256_store_si256((__m256i*) (dst.pairs + 64 * j + 32), b);
            sums[j] = _mm256_add_epi16(_mm256_maddubs_epi16(one, a), _mm256_maddubs_epi16(one, b));
        }
        // Undo the rotation of the four partial sums from transpose_pairs.
        // The first octet in successive pairs of groups uses sums 01, 30,
        // 23 and 12. Even the full half-sum fits int16 (16 * 127).
        const auto first = _mm256_add_epi16(_mm256_blend_epi32(sums[0], sums[2], 0xf0),
                                            _mm256_blend_epi32(sums[1], sums[3], 0x3c));
        const auto second = _mm256_add_epi16(_mm256_blend_epi32(sums[2], sums[0], 0xf0),
                                             _mm256_blend_epi32(sums[3], sums[1], 0x3c));
        const auto both = _mm256_add_epi16(first, second);
        _mm256_store_si256((__m256i*) dst.first, first);
        _mm256_store_si256((__m256i*) dst.second, second);
        _mm256_store_si256((__m256i*) dst.pair_sum, both);
        const auto idx = _mm256_setr_epi8(0,1,4,5,8,9,12,13,2,3,6,7,10,11,14,15,
                                          0,1,4,5,8,9,12,13,2,3,6,7,10,11,14,15);
        _mm256_store_si256((__m256i*) dst.sum, _mm256_permute4x64_epi64(_mm256_shuffle_epi8(both, idx), 0xd8));
    }
}

void iq1_s_light_rows(int n, const uint8_t* w, size_t stride, bool packed,
                      const Iq1LightBlock* const* act, int nt, float* const* out, int r0, int r1) {
    light_dispatch<false>(n, w, stride, packed, act, nt, out, r0, r1);
}

void iq1_m_light_rows(int n, const uint8_t* w, size_t stride, bool packed,
                      const Iq1LightBlock* const* act, int nt, float* const* out, int r0, int r1) {
    light_dispatch<true>(n, w, stride, packed, act, nt, out, r0, r1);
}

void iq2_xxs_light_pack(int n, int nr, const uint8_t* src, size_t src_stride, uint8_t* dst) {
    pack<block_iq2_xxs, kXxsBytes>(n, nr, src, src_stride, dst);
}

void iq2_xxs_light_rows(int n, const uint8_t* w, size_t stride, bool packed,
                        const Iq1LightBlock* const* act, int nt, float* const* out, int r0, int r1) {
    assert(n > 0 && n % QK_K == 0 && nt >= 0 && r0 >= 0 && r1 >= r0);
    const int nb = n / QK_K;
    assert(stride >= (size_t) nb * (packed ? kXxsBytes : sizeof(block_iq2_xxs)));
    light_batches(nt, [&](int t, auto size) {
        constexpr int M = decltype(size)::value;
        if (packed) light_rows_xxs<M, true>(nb, w, stride, act + t, out + t, r0, r1);
        else light_rows_xxs<M, false>(nb, w, stride, act + t, out + t, r0, r1);
    });
}

}  // namespace strata::quant::avx2
