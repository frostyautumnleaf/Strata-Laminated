// src/kernels/cpu/expert_avx2.cpp - the canonical Q2_0 pack's expert rows on a CPU without AVX-512 (Intel Haswell /
// Broadwell and later without it, AMD Zen 1-3).  Compiled for AVX2 + FMA + F16C only.
//
// The arithmetic and the float summation order are those of expert.cpp's 256-bit row dot (STRATA_CPU_YMM=1): the
// VBMI unpack becomes shifts and interleaves, vpdpbusd becomes vpmaddubsw + vpmaddwd (codes 0..3 against int8
// within +-127 cannot saturate, so the integers are the same).  The AVX-512 default (512-bit) sums in another
// order, so the two machines differ in the last bits.  A token's rows are the same bits alone or in a group.
#include "expert_isa.hpp"
#include "expert_oracle_parts.hpp"

#include <immintrin.h>

#include <cmath>
#include <cstring>

namespace strata::kernels::cpu {
namespace {

inline float h2f_avx2(const uint8_t* p) {
    uint16_t h;
    std::memcpy(&h, p, 2);
    return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128((int) h)));
}

// 16 bytes of 2-bit codes (code i in byte i/4, bits 2*(i%4)) -> the codes of the block's two activation chunks
inline void unpack64_avx2(const uint8_t* codes, __m256i& lo, __m256i& hi) {
    const __m128i b = _mm_loadu_si128((const __m128i*) codes);
    const __m128i m3 = _mm_set1_epi8(3);
    const __m128i c0 = _mm_and_si128(b, m3);
    const __m128i c1 = _mm_and_si128(_mm_srli_epi16(b, 2), m3);
    const __m128i c2 = _mm_and_si128(_mm_srli_epi16(b, 4), m3);
    const __m128i c3 = _mm_and_si128(_mm_srli_epi16(b, 6), m3);
    const __m128i a0 = _mm_unpacklo_epi8(c0, c1), a1 = _mm_unpacklo_epi8(c2, c3);
    const __m128i b0 = _mm_unpackhi_epi8(c0, c1), b1 = _mm_unpackhi_epi8(c2, c3);
    lo = _mm256_set_m128i(_mm_unpackhi_epi16(a0, a1), _mm_unpacklo_epi16(a0, a1));
    hi = _mm256_set_m128i(_mm_unpackhi_epi16(b0, b1), _mm_unpacklo_epi16(b0, b1));
}

inline __m256 chunk_dot_avx2(__m256i codes, const int8_t* q) {
    const __m256i s = _mm256_maddubs_epi16(codes, _mm256_load_si256((const __m256i*) q));
    return _mm256_cvtepi32_ps(_mm256_madd_epi16(s, _mm256_set1_epi16(1)));
}

inline float hsum_avx2(__m256 v) {
    const __m128 s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    return _mm_cvtss_f32(_mm_hadd_ps(_mm_hadd_ps(s, s), s));
}

template <int NT>
inline void row_dot_avx2(const uint8_t* codes, const uint8_t* scales, const ActQ* const* a, int nblocks, float* res) {
    __m256 acc[NT];
    float corr[NT];
    for (int t = 0; t < NT; ++t) { acc[t] = _mm256_setzero_ps(); corr[t] = 0.f; }
    for (int b = 0; b < nblocks; ++b) {
        const float d = h2f_avx2(scales + 2 * b);
        __m256i lo, hi;
        unpack64_avx2(codes + b * 16, lo, hi);
        for (int t = 0; t < NT; ++t) {
            const __m256 slo = chunk_dot_avx2(lo, a[t]->q + b * QK);
            const __m256 shi = chunk_dot_avx2(hi, a[t]->q + b * QK + QKA);
            acc[t] = _mm256_fmadd_ps(_mm256_set1_ps(d * a[t]->scale[2 * b]), slo, acc[t]);
            acc[t] = _mm256_fmadd_ps(_mm256_set1_ps(d * a[t]->scale[2 * b + 1]), shi, acc[t]);
            corr[t] += d * (a[t]->hx[2 * b] + a[t]->hx[2 * b + 1]);
        }
    }
    for (int t = 0; t < NT; ++t) res[t] = hsum_avx2(acc[t]) - corr[t];
}

template <int NT>
void gu_rows_avx2(const uint8_t* blob, const ActQ* const* a1, float* const* ff, int r0, int r1) {
    float g[NT], u[NT];
    for (int r = r0; r < r1; ++r) {
        row_dot_avx2<NT>(blob + O_GU_CODES + (size_t) (2 * r) * ROW_GU,
                         blob + O_GU_SCALES + (size_t) (2 * r) * SC_GU * 2, a1, SC_GU, g);
        row_dot_avx2<NT>(blob + O_GU_CODES + (size_t) (2 * r + 1) * ROW_GU,
                         blob + O_GU_SCALES + (size_t) (2 * r + 1) * SC_GU * 2, a1, SC_GU, u);
        for (int t = 0; t < NT; ++t) ff[t][r] = (g[t] / (1.f + std::exp(-g[t]))) * u[t];
    }
}

template <int NT>
void down_rows_avx2(const uint8_t* blob, const ActQ* const* a2, float* const* out, int r0, int r1) {
    float o[NT];
    for (int r = r0; r < r1; ++r) {
        row_dot_avx2<NT>(blob + O_D_CODES + (size_t) r * ROW_D, blob + O_D_SCALES + (size_t) r * SC_D * 2, a2, SC_D, o);
        for (int t = 0; t < NT; ++t) out[t][r] = o[t];
    }
}

}  // namespace

void s2_act_quant_avx2(const float* x, int n, ActQ& a) {
    if (expert_oracle_q8_0_enabled()) quantize_oracle_q8_0(x, n, a);
    else act_quant_q8_1_avx2(x, n, a);
}

void s2_expert_gu_rows_multi_avx2(const uint8_t* blob, const ActQ* const* a1, int n_tokens, float* const* ff, int r0,
                                  int r1) {
    if (expert_oracle_q8_0_enabled()) {   // the test oracle's own dot, one token at a time
        for (int t = 0; t < n_tokens; ++t)
            for (int r = r0; r < r1; ++r) {
                const float g = row_dot_oracle(blob + O_GU_CODES + (size_t) (2 * r) * ROW_GU,
                                               blob + O_GU_SCALES + (size_t) (2 * r) * SC_GU * 2, *a1[t], SC_GU);
                const float u = row_dot_oracle(blob + O_GU_CODES + (size_t) (2 * r + 1) * ROW_GU,
                                               blob + O_GU_SCALES + (size_t) (2 * r + 1) * SC_GU * 2, *a1[t], SC_GU);
                ff[t][r] = (g / (1.f + std::exp(-g))) * u;
            }
        return;
    }
    // groups of at most 4: more accumulators than that do not fit the 16 ymm registers
    for (int t0 = 0; t0 < n_tokens; t0 += 4) {
        switch (n_tokens - t0) {
            case 1: gu_rows_avx2<1>(blob, a1 + t0, ff + t0, r0, r1); break;
            case 2: gu_rows_avx2<2>(blob, a1 + t0, ff + t0, r0, r1); break;
            case 3: gu_rows_avx2<3>(blob, a1 + t0, ff + t0, r0, r1); break;
            default: gu_rows_avx2<4>(blob, a1 + t0, ff + t0, r0, r1); break;
        }
    }
}

void s2_expert_down_rows_multi_avx2(const uint8_t* blob, const ActQ* const* a2, int n_tokens, float* const* out, int r0,
                                    int r1) {
    if (expert_oracle_q8_0_enabled()) {
        for (int t = 0; t < n_tokens; ++t)
            for (int r = r0; r < r1; ++r)
                out[t][r] = row_dot_oracle(blob + O_D_CODES + (size_t) r * ROW_D,
                                           blob + O_D_SCALES + (size_t) r * SC_D * 2, *a2[t], SC_D);
        return;
    }
    for (int t0 = 0; t0 < n_tokens; t0 += 4) {
        switch (n_tokens - t0) {
            case 1: down_rows_avx2<1>(blob, a2 + t0, out + t0, r0, r1); break;
            case 2: down_rows_avx2<2>(blob, a2 + t0, out + t0, r0, r1); break;
            case 3: down_rows_avx2<3>(blob, a2 + t0, out + t0, r0, r1); break;
            default: down_rows_avx2<4>(blob, a2 + t0, out + t0, r0, r1); break;
        }
    }
}

}  // namespace strata::kernels::cpu
