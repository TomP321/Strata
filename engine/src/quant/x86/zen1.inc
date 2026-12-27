// IQ1_M on Zen 1. Uses Strata's quantization tables and the existing AVX2 reduction order.
inline __m256i z1_grid(const uint8_t* v, unsigned bits) {
    return _mm256_set_epi64x(iq1s_grid[v[3] + ((bits >> 4) & 1792)], iq1s_grid[v[2] + (bits & 1792)],
                             iq1s_grid[v[1] + ((bits << 4) & 1792)], iq1s_grid[v[0] + ((bits << 8) & 1792)]);
}

inline __m256i z1_dir(unsigned bits) {
    // Each high nibble bit selects the sign of a group of eight.
    const __m256i groups = _mm256_set_epi64x(0x0101010101010101LL, 0x0101010101010101LL, 0, 0);
    const __m256i bitsel =
        _mm256_set_epi64x(0x8080808080808080ULL, 0x0808080808080808LL, 0x8080808080808080ULL, 0x0808080808080808LL);
    const __m256i src = _mm256_shuffle_epi8(_mm256_set1_epi16((short) bits), groups);
    return _mm256_or_si256(_mm256_set1_epi8(1), _mm256_cmpeq_epi8(_mm256_and_si256(src, bitsel), bitsel));
}

template <int M> inline void z1_iq1m_batch(int n, const uint8_t* w, const void* const* a, float* value) {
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
            const __m256i d0 = z1_dir(hi), d1 = z1_dir(hi >> 16);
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

void z1_dot_iq1m(int n, float* s, const void* w, const void* a) {
    z1_iq1m_batch<1>(n, (const uint8_t*) w, &a, s);
}

void dot_iq1_m_q8_K_mt_avx2(int n, const void* weights, size_t stride, const void* const* act, int nt, float* const* out,
                            int begin, int end, float scale) {
    for (int row = begin; row < end; ++row) {
        const auto w = static_cast<const uint8_t*>(weights) + stride * row;
        int pos = 0;
        while (pos < nt) {
            float values[4];
            const int count = nt - pos >= 4 ? 4 : nt - pos;
            switch (count) {
            case 4:
                z1_iq1m_batch<4>(n, w, act + pos, values);
                break;
            case 3:
                z1_iq1m_batch<3>(n, w, act + pos, values);
                break;
            case 2:
                z1_iq1m_batch<2>(n, w, act + pos, values);
                break;
            default:
                z1_iq1m_batch<1>(n, w, act + pos, values);
                break;
            }
            for (int t = 0; t < count; ++t) out[pos + t][row] = values[t] * scale;
            pos += count;
        }
    }
}

// Share the IQ2 grid and sign lookups for up to four prompt or verification tokens.
inline uint64_t z2_signs(int index) {
    uint64_t v;
    memcpy(&v, keven_signs_q2xs + 8 * index, 8);
    return v;
}

template <bool xs, int M> inline void z2_batch(int n, const uint8_t* w, const void* const* a, float* values) {
    constexpr int stride = xs ? 74 : 66;
    __m256 total[M];
    for (int t = 0; t < M; ++t) total[t] = _mm256_setzero_ps();
    for (int b = 0; b < n / 256; ++b, w += stride) {
        uint16_t half;
        memcpy(&half, w, 2);
        __m256i sums[M];
        for (int t = 0; t < M; ++t) sums[t] = _mm256_setzero_si256();
        for (int g = 0; g < 8; ++g) {
            const uint8_t* p = w + 2 + 8 * g;
            __m256i grid, dir, gain;
            if constexpr (xs) {
                uint16_t q[4];
                memcpy(q, p, sizeof(q));
                grid = _mm256_set_epi64x(iq2xs_grid[q[3] & 511], iq2xs_grid[q[2] & 511], iq2xs_grid[q[1] & 511],
                                         iq2xs_grid[q[0] & 511]);
                dir = _mm256_set_epi64x(z2_signs(q[3] >> 9), z2_signs(q[2] >> 9), z2_signs(q[1] >> 9), z2_signs(q[0] >> 9));
                const int hi = w[66 + g] >> 4, lo = w[66 + g] & 15;
                gain = _mm256_set_m128i(_mm_set1_epi16(2 * hi + 1), _mm_set1_epi16(2 * lo + 1));
            } else {
                uint32_t bits;
                memcpy(&bits, p + 4, sizeof(bits));
                grid = _mm256_set_epi64x(iq2xxs_grid[p[3]], iq2xxs_grid[p[2]], iq2xxs_grid[p[1]], iq2xxs_grid[p[0]]);
                dir = _mm256_set_epi64x(z2_signs((bits >> 21) & 127), z2_signs((bits >> 14) & 127), z2_signs((bits >> 7) & 127),
                                        z2_signs(bits & 127));
                gain = _mm256_set1_epi16(2 * (bits >> 28) + 1);
            }
            for (int t = 0; t < M; ++t) {
                const auto* src = static_cast<const uint8_t*>(a[t]) + 292 * b + 4 + g * 32;
                const __m256i v = _mm256_loadu_si256((const __m256i*) src);
                const __m256i pair = _mm256_maddubs_epi16(grid, _mm256_sign_epi8(v, dir));
                sums[t] = _mm256_add_epi32(sums[t], _mm256_madd_epi16(pair, gain));
            }
        }
        for (int t = 0; t < M; ++t) {
            float d;
            memcpy(&d, static_cast<const uint8_t*>(a[t]) + 292 * b, 4);
            total[t] = _mm256_fmadd_ps(_mm256_set1_ps(h2f(half) * d), _mm256_cvtepi32_ps(sums[t]), total[t]);
        }
    }
    for (int t = 0; t < M; ++t) values[t] = 0.125f * hsum_float_8(total[t]);
}
template <bool xs>
void z2_rows(int n, const void* weights, size_t stride, const void* const* act, int nt, float* const* out, int begin, int end,
             float scale) {
    for (int row = begin; row < end; ++row) {
        const auto w = static_cast<const uint8_t*>(weights) + stride * row;
        for (int pos = 0; pos < nt; pos += 4) {
            float values[4];
            const int count = nt - pos >= 4 ? 4 : nt - pos;
            switch (count) {
            case 4:
                z2_batch<xs, 4>(n, w, act + pos, values);
                break;
            case 3:
                z2_batch<xs, 3>(n, w, act + pos, values);
                break;
            case 2:
                z2_batch<xs, 2>(n, w, act + pos, values);
                break;
            default:
                z2_batch<xs, 1>(n, w, act + pos, values);
                break;
            }
            for (int t = 0; t < count; ++t) out[pos + t][row] = values[t] * scale;
        }
    }
}
