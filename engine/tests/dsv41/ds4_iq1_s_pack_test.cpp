// Check packed CPU rows against both the existing AVX2 rows and its dot oracle.
#include "strata/quant/iq1_s_pack.hpp"
#include "strata/quant/isa.hpp"
#include "strata/quant/fp16.hpp"
#define GGML_COMMON_DECL_C
#define GGML_COMMON_IMPL_C
#include "strata/quant/strata-quant-common.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <type_traits>
#include <vector>

namespace strata::quant::avx2 {
void dot_iq1_s_q8_K(int, float*, const void*, const void*);
void z1_dot_iq1m(int, float*, const void*, const void*);
void z1_fast_rows(int, const void*, size_t, const void* const*, int, float* const*, int, int, float);
void iq1_s_rows(int, const uint8_t*, size_t, const void* const*, int, float* const*, int, int);
}

namespace {
namespace avx2 = strata::quant::avx2;
static_assert(avx2::iq1_s_pack_bytes(0) == 0 && avx2::iq1_s_pack_bytes(255) == 0);
static_assert(avx2::iq1_s_pack_bytes(2304) == 630 && avx2::iq1_s_pack_bytes(5120) == 1400);
static_assert(avx2::iq1_m_pack_bytes(0) == 0 && avx2::iq1_m_pack_bytes(255) == 0);
static_assert(avx2::iq1_m_pack_bytes(2304) == 738 && avx2::iq1_m_pack_bytes(5120) == 1640);

void fill_weights(block_iq1_s& b, int mode, int row, std::mt19937& rng) {
    b.d = (uint16_t) (0x2800 + rng() % 0x1000);
    for (auto& v : b.qs) v = (uint8_t) rng();
    for (auto& v : b.qh) v = (uint16_t) rng();
    if (mode == 3) {
        // Grid zero has all signs negative. With scale 15 and input -128,
        // this reaches -30720 in every partial lane before widening.
        b.d = 0x7bff;
        for (auto& v : b.qs) v = 0;
        for (auto& v : b.qh) v = 0xf000;
    }
    if (mode == 10) {
        b.d = 0x7bff;
        for (auto& v : b.qs) v = 0xff;
        for (auto& v : b.qh) v = 0x7fff;
    }
    if (mode == 4) b.d = 1;       // Smallest positive half subnormal.
    if (mode == 5) b.d = 0x8000;  // Negative zero.
    if (mode == 6) b.d = (uint16_t) ((rng() & 0x8000) | (rng() % 0x7c00));
    if (mode == 9) {
        // Visit all 2048 codebook entries in every one of the 32 positions.
        for (int k = 0; k < 8; ++k) {
            unsigned high = (unsigned) ((row + k) % 16) << 12;
            for (int j = 0; j < 4; ++j) {
                const unsigned code = (row + 137 * k + 17 * j) % 2048;
                b.qs[4 * k + j] = (uint8_t) code;
                high |= (code >> 8) << (3 * j);
            }
            b.qh[k] = (uint16_t) high;
        }
    }
}

void fill_weights(block_iq1_m& b, int mode, int row, std::mt19937& rng) {
    uint16_t half = (uint16_t) (0x2800 + rng() % 0x1000);
    for (auto& v : b.qs) v = (uint8_t) rng();
    for (auto& v : b.qh) v = (uint8_t) rng();
    if (mode == 3) {
        half = 0x7bff;
        for (auto& v : b.qs) v = 0;
        for (auto& v : b.qh) v = 0x88;
    }
    if (mode == 10) {
        // Entry 2047, positive delta. Before subtracting the bias the
        // 16-value sum is +/-36576 for constant inputs of +/-127.
        half = 0x7bff;
        for (auto& v : b.qs) v = 0xff;
        for (auto& v : b.qh) v = 0x77;
    }
    if (mode == 4) half = 1;
    if (mode == 5) half = 0x8000;
    if (mode == 6) half = (uint16_t) ((rng() & 0x8000) | (rng() % 0x7c00));
    if (mode == 9) {
        for (auto& v : b.qh) v = 0;
        for (int j = 0; j < 32; ++j) {
            const unsigned code = (row + 137 * j) % 2048;
            const unsigned nibble = (code >> 8) | (((row + j) & 1) << 3);
            b.qs[j] = (uint8_t) code;
            b.qh[j / 2] |= (uint8_t) (nibble << (4 * (j % 2)));
        }
    }
    uint16_t scales[4];
    for (int j = 0; j < 4; ++j) {
        const unsigned scale = mode == 3 || mode == 10 ? 0xfff : rng() & 0xfff;
        scales[j] = (uint16_t) (scale | (((half >> (4 * j)) & 15) << 12));
    }
    std::memcpy(b.scales, scales, sizeof(scales));
}

template<bool Medium>
bool check(int n, int nt, int mode) {
    using Block = std::conditional_t<Medium, block_iq1_m, block_iq1_s>;
    constexpr auto pack = Medium ? avx2::iq1_m_pack : avx2::iq1_s_pack;
    constexpr auto bytes = Medium ? avx2::iq1_m_pack_bytes : avx2::iq1_s_pack_bytes;
    constexpr auto rows = Medium ? avx2::iq1_m_packed_rows : avx2::iq1_s_packed_rows;
    constexpr auto dot = Medium ? avx2::z1_dot_iq1m : avx2::dot_iq1_s_q8_K;
    const int nr = mode == 9 ? 2048 : 37;
    const int r0 = mode == 9 ? 0 : 1, r1 = nr - r0;
    const int nb = n / QK_K;
    const size_t rb = nb * sizeof(Block), pb = bytes(n);
    std::mt19937 rng(1214 + 131 * n + 7 * nt + mode);
    std::vector<Block> w(nr * nb);
    std::vector<block_q8_K> x(nt * nb);
    for (int r = 0; r < nr; ++r)
        for (int i = 0; i < nb; ++i) fill_weights(w[r * nb + i], mode, r, rng);
    for (auto& b : x) {
        b.d = ((int) (rng() % 4096) - 2048) / 4096.0f;
        for (auto& v : b.qs)
            v = mode == 0 || mode == 3 ? -128 : mode == 1 ? 127 : mode == 2 ? 0 : (int8_t) rng();
        for (int j = 0; j < QK_K / 16; ++j) {
            int sum = 0;
            for (int i = 0; i < 16; ++i) sum += b.qs[16 * j + i];
            b.bsums[j] = (int16_t) sum;
        }
    }

    // Exercise odd row strides and unaligned buffers as well as a contiguous matrix.
    std::vector<uint8_t> src(1 + nr * (rb + 3));
    for (int r = 0; r < nr; ++r) std::memcpy(src.data() + 1 + r * (rb + 3), w.data() + r * nb, rb);
    std::vector<uint8_t> packed(3 + nr * pb + 1, 0x5a);
    pack(n, nr, src.data() + 1, rb + 3, packed.data() + 3);
    if (packed[2] != 0x5a || packed.back() != 0x5a) return false;
    std::vector<uint8_t> padded(nr * (pb + 5), 0x6e);
    for (int r = 0; r < nr; ++r) {
        uint8_t* row = padded.data() + r * (pb + 5);
        pack(n, 1, (const uint8_t*) (w.data() + r * nb), rb, row);
        if (row[pb] != 0x6e || std::memcmp(row, packed.data() + 3 + r * pb, pb)) return false;
    }

    std::vector<float> oracle(nt * nr, -7.25f), raw = oracle, result = oracle, strided = oracle;
    std::vector<const void*> ap(nt);
    std::vector<float*> a(nt), b(nt), c(nt);
    for (int t = 0; t < nt; ++t) {
        ap[t] = x.data() + t * nb;
        a[t] = raw.data() + t * nr;
        b[t] = result.data() + t * nr;
        c[t] = strided.data() + t * nr;
        for (int r = r0; r < r1; ++r)
            dot(n, &oracle[t * nr + r], w.data() + r * nb, ap[t]);
    }
    if constexpr (Medium)
        avx2::z1_fast_rows(n, w.data(), rb, ap.data(), nt, a.data(), r0, r1, 1.0f);
    else
        avx2::iq1_s_rows(n, (const uint8_t*) w.data(), rb, ap.data(), nt, a.data(), r0, r1);
    rows(n, packed.data() + 3, pb, ap.data(), nt, b.data(), r0, r1);
    rows(n, padded.data(), pb + 5, ap.data(), nt, c.data(), r0, r0);
    rows(n, padded.data(), pb + 5, ap.data(), 0, c.data(), 0, nr);
    rows(n, padded.data(), pb + 5, ap.data(), nt, c.data(), r0, r1);
    for (size_t j = 0; j < oracle.size(); ++j) {
        if (!std::isfinite(oracle[j]) || std::memcmp(&oracle[j], &raw[j], sizeof(float)) ||
            std::memcmp(&oracle[j], &result[j], sizeof(float)) || std::memcmp(&oracle[j], &strided[j], sizeof(float))) {
            std::fprintf(stderr, "IQ1_%c packed mismatch n=%d nt=%d mode=%d index=%zu\n",
                         Medium ? 'M' : 'S', n, nt, mode, j);
            return false;
        }
    }
    return true;
}

static_assert(sizeof(avx2::Iq1LightBlock) == 672 && alignof(avx2::Iq1LightBlock) == 32);

// CUDA light_kernel_rows in scalar form. Read the GGUF block and the
// device codebook directly, including the delta sign folded into each code.
template<class Block>
float light_reference(int n, const Block* w, const int8_t* qs, const float* scale) {
    static constexpr uint32_t codes[4096][2] = {
#include "../../src/dsv41/ds4_iq1m_codes.inc"
    };
    float lane[32] = {};
    for (int k = 0; k < n / 32; ++k) {
        const auto& b = w[k / 8];
        const int j = k % 8;
        uint16_t half;
        int sum = 0;
        for (int p = 0; p < 4; ++p) {
            int grid, mag;
            if constexpr (std::is_same_v<Block, block_iq1_m>) {
                uint16_t sc[4];
                std::memcpy(sc, b.scales, sizeof(sc));
                half = (uint16_t) ((sc[0] >> 12) | ((sc[1] >> 8) & 0xf0) | ((sc[2] >> 4) & 0xf00) | (sc[3] & 0xf000));
                const int h = b.qh[2 * j + p / 2] >> (4 * (p % 2));
                grid = b.qs[4 * j + p] | ((h & 15) << 8);
                mag = 2 * ((sc[j / 2] >> (6 * (j % 2) + 3 * (p / 2))) & 7) + 1;
            } else {
                half = b.d;
                const int h = b.qh[j];
                grid = b.qs[4 * j + p] | (((h >> (3 * p)) & 7) << 8) | ((h >> 15) << 11);
                mag = 2 * ((h >> 12) & 7) + 1;
            }
            int8_t bytes[8];
            std::memcpy(bytes, codes[grid], sizeof(bytes));
            for (int q = 0; q < 8; ++q) sum += mag * bytes[q] * qs[32 * k + 8 * p + q];
        }
        const float sub = (strata::quant::fp16_to_fp32(half) * 0.125f) * (float) sum;
        lane[k & 31] = std::fma(scale[k], sub, lane[k & 31]);
    }
    for (int step = 16; step >= 1; step >>= 1)
        for (int i = 0; i < step; ++i) lane[i] += lane[i + step];
    return lane[0];
}

template<bool Medium>
bool check_light(int n, int nt, int mode) {
    using Block = std::conditional_t<Medium, block_iq1_m, block_iq1_s>;
    constexpr auto pack = Medium ? avx2::iq1_m_pack : avx2::iq1_s_pack;
    constexpr auto bytes = Medium ? avx2::iq1_m_pack_bytes : avx2::iq1_s_pack_bytes;
    constexpr auto rows = Medium ? avx2::iq1_m_light_rows : avx2::iq1_s_light_rows;
    const int nb = n / QK_K;
    const int nr = mode == 9 && n == 256 ? 2048 : 37;
    const int r0 = mode == 9 ? 0 : 1, r1 = nr - r0;
    const size_t rb = nb * sizeof(Block) + 3, pb = bytes(n) + 5;
    std::mt19937 rng(1214 + 131 * n + 7 * nt + mode);
    std::vector<Block> w(nr * nb);
    std::vector<uint8_t> raw(1 + rb * nr, 0x6e), packed(3 + pb * nr, 0x5a);
    for (int r = 0; r < nr; ++r) {
        for (int i = 0; i < nb; ++i) fill_weights(w[r * nb + i], mode, r, rng);
        std::memcpy(raw.data() + 1 + r * rb, w.data() + r * nb, rb - 3);
        pack(n, 1, raw.data() + 1 + r * rb, rb, packed.data() + 3 + r * pb);
    }
    std::vector<int8_t> qs(n);
    std::vector<float> scale(n / 32);
    std::vector<avx2::Iq1LightBlock> act(nt * nb);
    std::vector<const avx2::Iq1LightBlock*> ap(nt);
    std::vector<float> oracle(nt * nr, -7.25f), result = oracle, result_packed = oracle;
    std::vector<float*> a(nt), b(nt);
    for (int t = 0; t < nt; ++t) {
        for (auto& v : qs) v = mode == 0 || mode == 3 ? -127 : mode == 1 ? 127 : mode == 2 ? 0 : (int) (rng() % 255) - 127;
        if (mode == 10) for (auto& v : qs) v = t % 2 ? -127 : 127;
        for (auto& d : scale) d = mode == 2 ? 0.0f : (float) (1 + rng() % 1000000) * 1.0e-7f;
        avx2::iq1_s_light_prepare(n, qs.data(), scale.data(), act.data() + t * nb);
        ap[t] = act.data() + t * nb;
        a[t] = result.data() + t * nr;
        b[t] = result_packed.data() + t * nr;
        for (int r = r0; r < r1; ++r)
            oracle[t * nr + r] = light_reference(n, w.data() + r * nb, qs.data(), scale.data());
    }
    rows(n, raw.data() + 1, rb, false, ap.data(), 0, a.data(), 0, nr);
    rows(n, raw.data() + 1, rb, false, ap.data(), nt, a.data(), r0, r1);
    rows(n, packed.data() + 3, pb, true, ap.data(), nt, b.data(), r0, r0);
    rows(n, packed.data() + 3, pb, true, ap.data(), nt, b.data(), r0, r1);
    for (size_t j = 0; j < oracle.size(); ++j) {
        if (!std::isfinite(oracle[j]) || std::memcmp(&oracle[j], &result[j], sizeof(float)) ||
            std::memcmp(&oracle[j], &result_packed[j], sizeof(float))) {
            std::fprintf(stderr, "IQ1_%c light mismatch n=%d nt=%d mode=%d index=%zu\n",
                         Medium ? 'M' : 'S', n, nt, mode, j);
            return false;
        }
    }
    return true;
}

float light_reference_xxs(int n, const block_iq2_xxs* w, const int8_t* qs, const float* scale) {
    float lane[32] = {};
    for (int k = 0; k < n / 32; ++k) {
        const auto& b = w[k / 8];
        const uint8_t* p = (const uint8_t*) b.qs + 8 * (k % 8);
        uint32_t bits;
        std::memcpy(&bits, p + 4, sizeof(bits));
        int sum = 0;
        for (int r = 0; r < 4; ++r) {
            const unsigned h = (bits >> (7 * r)) & 127;
            const int signs = ksigns_iq2xs[h];
            const uint64_t word = iq2xxs_grid[p[r]];
            for (int q = 0; q < 8; ++q) {
                const int mag = (int) ((word >> (8 * q)) & 255);
                sum += ((signs & (1 << q)) ? -mag : mag) * qs[k * 32 + 8 * r + q];
            }
        }
        const float sub = (strata::quant::fp16_to_fp32(b.d) * 0.125f) * (float) ((2 * (int) (bits >> 28) + 1) * sum);
        lane[k & 31] = std::fma(scale[k], sub, lane[k & 31]);
    }
    for (int step = 16; step >= 1; step >>= 1)
        for (int i = 0; i < step; ++i) lane[i] += lane[i + step];
    return lane[0];
}

bool check_light_xxs(int n, int nt, int mode) {
    const int nb = n / QK_K;
    const int nr = mode == 9 && n == 256 ? 2048 : 37;
    const int r0 = mode == 9 ? 0 : 1, r1 = nr - r0;
    const size_t rb = nb * sizeof(block_iq2_xxs) + 3;
    std::mt19937 rng(1214 + 131 * n + 7 * nt + mode);
    std::vector<block_iq2_xxs> w(nr * nb);
    std::vector<uint8_t> raw(1 + rb * nr, 0x6e);
    for (int r = 0; r < nr; ++r) {
        for (int i = 0; i < nb; ++i) {
            auto& b = w[r * nb + i];
            b.d = (uint16_t) ((rng() & 0x8000) | (rng() % 0x7c00));
            if (mode == 3) b.d = 0x7bff;
            if (mode == 4) b.d = 1;
            if (mode == 5) b.d = 0x8000;
            for (auto& v : b.qs) v = mode == 3 ? 0xffff : (uint16_t) rng();
        }
        std::memcpy(raw.data() + 1 + r * rb, w.data() + r * nb, rb - 3);
    }
    std::vector<int8_t> qs(n);
    std::vector<float> scale(n / 32);
    std::vector<avx2::Iq1LightBlock> act(nt * nb);
    std::vector<const avx2::Iq1LightBlock*> ap(nt);
    std::vector<float> oracle(nt * nr, -7.25f), result = oracle;
    std::vector<float*> a(nt);
    for (int t = 0; t < nt; ++t) {
        for (auto& v : qs) v = mode == 0 || mode == 3 ? -127 : mode == 1 ? 127 : mode == 2 ? 0 : (int) (rng() % 255) - 127;
        for (auto& d : scale) d = mode == 2 ? 0.0f : (float) (1 + rng() % 1000000) * 1.0e-7f;
        avx2::iq1_s_light_prepare(n, qs.data(), scale.data(), act.data() + t * nb);
        ap[t] = act.data() + t * nb;
        a[t] = result.data() + t * nr;
        for (int r = r0; r < r1; ++r)
            oracle[t * nr + r] = light_reference_xxs(n, w.data() + r * nb, qs.data(), scale.data());
    }
    const size_t bytes = avx2::iq2_xxs_light_pack_bytes(n);
    std::vector<uint8_t> copy(2 + nr * bytes, 0x6e);
    avx2::iq2_xxs_light_pack(n, nr, raw.data() + 1, rb, copy.data() + 1);
    if (copy.front() != 0x6e || copy.back() != 0x6e) return false;
    for (bool packed : {false, true}) {
        std::fill(result.begin(), result.end(), -7.25f);
        const auto* src = (packed ? copy.data() : raw.data()) + 1;
        const size_t stride = packed ? bytes : rb;
        avx2::iq2_xxs_light_rows(n, src, stride, packed, ap.data(), 0, a.data(), 0, nr);
        avx2::iq2_xxs_light_rows(n, src, stride, packed, ap.data(), nt, a.data(), r0, r1);
        for (size_t j = 0; j < oracle.size(); ++j) {
            if (!std::isfinite(oracle[j]) || std::memcmp(&oracle[j], &result[j], sizeof(float))) {
                std::fprintf(stderr, "IQ2_XXS light mismatch n=%d nt=%d mode=%d index=%zu\n", n, nt, mode, j);
                return false;
            }
        }
    }
    return true;
}
}  // namespace

int main() {
    if (!strata::quant::caps().avx2) return 77;
    // Include a width larger than the fixed-size transposed Q8_K buffer.
    for (int n : {256, 2304, 5120, 5376})
        for (int nt = 1; nt <= 9; ++nt)
            for (int mode = 0; mode < 9; ++mode)
                if (!check<false>(n, nt, mode) || !check<true>(n, nt, mode)) return 1;
    for (int n : {256, 2304, 5120})
        for (int nt : {1, 2, 3, 4, 5, 6, 7, 8, 9, 15, 16})
            for (int mode = 0; mode < 10; ++mode)
                if (!check_light<false>(n, nt, mode) ||
                    !check_light<true>(n, nt, mode) || !check_light_xxs(n, nt, mode)) return 1;
    for (int n : {256, 2304, 5120})
        if (!check_light<false>(n, 8, 10) || !check_light<true>(n, 8, 10)) return 1;
    return check<false>(256, 3, 9) && check<true>(256, 3, 9) ? 0 : 1;
}
