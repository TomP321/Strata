// Compare the Mix-128G IQ1_S row path with one ordinary AVX2 dot per token.
// Include partial row ranges, a tail after four activations, and signed -128.
#include "strata/quant/isa.hpp"
#define GGML_COMMON_DECL_C
#include "strata/quant/strata-quant-common.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace strata::quant::avx2 {
void dot_iq1_s_q8_K(int, float*, const void*, const void*);
void iq1_s_rows(int, const uint8_t*, size_t, const void* const*, int, float* const*, int, int);
}

namespace {
bool check(int n, int nt, int pattern) {
    constexpr int rows = 37;
    const int blocks = n / QK_K;
    const size_t pitch = blocks * sizeof(block_iq1_s);
    std::mt19937 rng(1214 + n + nt + pattern);
    std::vector<block_iq1_s> w(rows * blocks);
    std::vector<block_q8_K> x(nt * blocks);
    for (auto& b : w) {
        b.d = (uint16_t) (0x2800 + rng() % 0x1000);
        for (auto& v : b.qs) v = (uint8_t) rng();
        for (auto& v : b.qh) v = (uint16_t) rng();
    }
    for (auto& b : x) {
        b.d = ((int) (rng() % 4096) - 2048) / 4096.0f;
        for (auto& v : b.qs)
            v = pattern == 0 ? -128 : pattern == 1 ? 127 : pattern == 2 ? 0 : (int8_t) rng();
        for (int j = 0; j < QK_K / 16; ++j) {
            int sum = 0;
            for (int k = 0; k < 16; ++k) sum += b.qs[16 * j + k];
            b.bsums[j] = (int16_t) sum;
        }
    }
    std::vector<float> expected(rows * nt, -7.25f), result = expected;
    std::vector<const void*> act(nt);
    std::vector<float*> out(nt);
    for (int t = 0; t < nt; ++t) {
        act[t] = x.data() + t * blocks;
        out[t] = result.data() + t * rows;
        for (int r = 1; r < rows - 1; ++r)
            strata::quant::avx2::dot_iq1_s_q8_K(n, expected.data() + t * rows + r, w.data() + r * blocks, act[t]);
    }
    strata::quant::avx2::iq1_s_rows(n, (const uint8_t*) w.data(), pitch, act.data(), nt, out.data(), 1, rows - 1);
    for (size_t j = 0; j < result.size(); ++j)
        if (!std::isfinite(expected[j]) || std::memcmp(&result[j], &expected[j], sizeof(float)) != 0) {
            std::fprintf(stderr, "IQ1_S n=%d nt=%d pattern=%d row=%zu\n", n, nt, pattern, j);
            return false;
        }
    return true;
}
}  // namespace

int main() {
    if (!strata::quant::caps().avx2) return 77;
    for (int n : {2304, 5120})
        for (int nt = 1; nt <= 9; ++nt)
            for (int pattern = 0; pattern < 6; ++pattern)
                if (!check(n, nt, pattern)) return 1;
    return 0;
}
