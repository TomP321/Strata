// src/quant/x86/fast.inc - IQ1_M x Q8_K for a single token, included by dot_avx2.cpp after zen1.inc.
// Each 256 weights take 56 bytes. The matching Q8_K block takes 292 bytes, with a float scale first.
// Use dot_iq1_m_q8_K_mt_avx2 for other widths, fewer than 32 rows or more than one token.

template <int M> inline void z1_fast_dot(int n, const uint8_t* w, const void* const* a, float* value) {
    const __m256i ones = _mm256_set1_epi8(1);
    __m256 base[M], adjust[M];
    for (int t = 0; t < M; ++t) {
        base[t] = _mm256_setzero_ps();
        adjust[t] = base[t];
    }
    for (int i = 0; i < n / 256; ++i, w += 56) {
        uint64_t scales;
        memcpy(&scales, w + 48, 8);
        const uint16_t half =
            (uint16_t) (((scales >> 12) & 15) | ((scales >> 24) & 240) | ((scales >> 36) & 3840) | ((scales >> 48) & 61440));
        const float factor = h2f(half);
        const __m256i fields = _mm256_srlv_epi64(_mm256_set1_epi64x(scales), _mm256_set_epi64x(9, 3, 6, 0));
        const __m256i scale =
            _mm256_add_epi16(_mm256_set1_epi16(1), _mm256_slli_epi16(_mm256_and_si256(fields, _mm256_set1_epi16(7)), 1));
        __m256i main[M], delta[M];
        for (int t = 0; t < M; ++t) {
            main[t] = _mm256_setzero_si256();
            delta[t] = main[t];
        }
        for (int j = 0; j < 4; ++j) {
            uint32_t hi;
            memcpy(&hi, w + 32 + 4 * j, 4);
            const __m256i g0 = z1_grid(w + 8 * j, hi), g1 = z1_grid(w + 8 * j + 4, hi >> 16);
            // High nibbles give signs at the byte's sign bit. Place the low nibble signs alongside them.
            const uint64_t q = uint64_t(hi) | (uint64_t(hi) << 36);
            const auto sg = _mm256_or_si256(_mm256_set1_epi64x(q), ones);
            const auto d0 = _mm256_shuffle_epi8(
                sg, _mm256_set_epi64x(0x0101010101010101LL, 0x0505050505050505LL, 0x0000000000000000LL, 0x0404040404040404LL));
            const auto d1 = _mm256_shuffle_epi8(
                sg, _mm256_set_epi64x(0x0303030303030303LL, 0x0707070707070707LL, 0x0202020202020202LL, 0x0606060606060606LL));
            const __m256i s0 = _mm256_shuffle_epi8(scale, _mm256_set1_epi16(0x0100 + 0x202 * j));
            const __m256i s1 = _mm256_shuffle_epi8(scale, _mm256_set1_epi16(0x0908 + 0x202 * j));
            for (int t = 0; t < M; ++t) {
                const uint8_t* act = static_cast<const uint8_t*>(a[t]) + 292 * i + 4 + 64 * j;
                const __m256i lo = _mm256_loadu_si256((const __m256i*) act);
                const __m256i up = _mm256_loadu_si256((const __m256i*) (act + 32));
                // Grid values are in {-1,0,1}. VPSIGNB also zeros all zero coefficients.
                const auto term = [&](__m256i src, __m256i signs, __m256i weight) {
                    return _mm256_madd_epi16(_mm256_maddubs_epi16(ones, _mm256_sign_epi8(src, signs)), weight);
                };
                main[t] = _mm256_add_epi32(main[t], _mm256_add_epi32(term(lo, g0, s0), term(up, g1, s1)));
                delta[t] = _mm256_add_epi32(delta[t], _mm256_add_epi32(term(lo, d0, s0), term(up, d1, s1)));
            }
        }
        for (int t = 0; t < M; ++t) {
            float scale8;
            memcpy(&scale8, static_cast<const uint8_t*>(a[t]) + 292 * i, 4);
            const __m256 d = _mm256_set1_ps(factor * scale8);
            base[t] = _mm256_fmadd_ps(d, _mm256_cvtepi32_ps(main[t]), base[t]);
            adjust[t] = _mm256_fmadd_ps(d, _mm256_cvtepi32_ps(delta[t]), adjust[t]);
        }
    }
    for (int t = 0; t < M; ++t) value[t] = hsum_float_8(base[t]) + IQ1M_DELTA * hsum_float_8(adjust[t]);
}

void z1_fast_rows(int n, const void* weights, size_t stride, const void* const* act, int nt, float* const* out, int begin,
                  int end, float scale) {
    if (nt != 1 || (n != 5120 && n != 2304) || end - begin < 32) {
        dot_iq1_m_q8_K_mt_avx2(n, weights, stride, act, nt, out, begin, end, scale);
        return;
    }
    for (int r = begin; r < end; r++) {
        float v;
        z1_fast_dot<1>(n, (const uint8_t*) weights + stride * r, act, &v);
        out[0][r] = v * scale;
    }
}
