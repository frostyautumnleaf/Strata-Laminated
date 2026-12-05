// src/kernels/cpu/kq_multi_avx2.cpp - see include/strata/kernels/cpu/kq_multi_avx2.hpp.
//
// The block dots below are Basalt's src/kernels/cpu/kq_avx2.cpp (MIT, (c) 2026 Jesus Gulfo; notices/BASALT-MIT.txt),
// which follows ggml-cpu's AVX2 integer chain (MIT) with the token loop moved inside the block loop: the weights of a
// block are loaded and unpacked once for all the tokens.
#include "strata/kernels/cpu/kq_multi_avx2.hpp"

#define GGML_COMMON_DECL_CPP
#include "ggml-common.h"   // block_q4_K, block_q5_K, block_q6_K, block_q8_K

#include <immintrin.h>

#include <cmath>
#include <cstring>

namespace strata::kernels::cpu {
namespace {

constexpr int MAXT = 8;   // tokens per pass over the weights

inline float h2f(uint16_t u) { return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128((int) u))); }
inline float half_at(const void* block, int i) {
    uint16_t h;
    std::memcpy(&h, (const uint8_t*) block + 2 * i, 2);
    return h2f(h);
}

inline float hsum_float_8(const __m256 x) {
    __m128 res = _mm256_extractf128_ps(x, 1);
    res = _mm_add_ps(res, _mm256_castps256_ps128(x));
    res = _mm_add_ps(res, _mm_movehl_ps(res, res));
    res = _mm_add_ss(res, _mm_movehdup_ps(res));
    return _mm_cvtss_f32(res);
}
alignas(32) const uint8_t k_shuffle_k4[256] = {
     0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1,
     2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3,
     4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5,
     6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7,
     8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9,
    10,11,10,11,10,11,10,11,10,11,10,11,10,11,10,11,10,11,10,11,10,11,10,11,10,11,10,11,10,11,10,11,
    12,13,12,13,12,13,12,13,12,13,12,13,12,13,12,13,12,13,12,13,12,13,12,13,12,13,12,13,12,13,12,13,
    14,15,14,15,14,15,14,15,14,15,14,15,14,15,14,15,14,15,14,15,14,15,14,15,14,15,14,15,14,15,14,15};
inline __m256i get_scale_shuffle_k4(int i) { return _mm256_load_si256((const __m256i*) k_shuffle_k4 + i); }

alignas(16) const uint8_t k_shuffle_q6k[128] = {
     0, 0, 0, 0, 0, 0, 0, 0,  1, 1, 1, 1, 1, 1, 1, 1,
     2, 2, 2, 2, 2, 2, 2, 2,  3, 3, 3, 3, 3, 3, 3, 3,
     4, 4, 4, 4, 4, 4, 4, 4,  5, 5, 5, 5, 5, 5, 5, 5,
     6, 6, 6, 6, 6, 6, 6, 6,  7, 7, 7, 7, 7, 7, 7, 7,
     8, 8, 8, 8, 8, 8, 8, 8,  9, 9, 9, 9, 9, 9, 9, 9,
    10,10,10,10,10,10,10,10, 11,11,11,11,11,11,11,11,
    12,12,12,12,12,12,12,12, 13,13,13,13,13,13,13,13,
    14,14,14,14,14,14,14,14, 15,15,15,15,15,15,15,15};
inline __m128i get_scale_shuffle_q6k(int i) { return _mm_load_si128((const __m128i*) k_shuffle_q6k + i); }

template<int NT>
void q4k_dot(const block_q4_K* x, int nb, const void* const* act, float* res) {
    static const uint32_t kmask1 = 0x3f3f3f3f, kmask2 = 0x0f0f0f0f, kmask3 = 0x03030303;
    const __m256i m4 = _mm256_set1_epi8(0xF);
    __m256 acc[NT];
    __m128 acc_m[NT];
    for (int t = 0; t < NT; ++t) { acc[t] = _mm256_setzero_ps(); acc_m[t] = _mm_setzero_ps(); }
    for (int i = 0; i < nb; ++i) {
        const float xd = half_at(&x[i], 0), xdmin = half_at(&x[i], 1);
        uint32_t utmp[4];
        std::memcpy(utmp, x[i].scales, 12);
        utmp[3] = ((utmp[2] >> 4) & kmask2) | (((utmp[1] >> 6) & kmask3) << 4);
        const uint32_t uaux = utmp[1] & kmask1;
        utmp[1] = (utmp[2] & kmask2) | (((utmp[0] >> 6) & kmask3) << 4);
        utmp[2] = uaux;
        utmp[0] &= kmask1;
        const __m256i mins_and_scales = _mm256_cvtepu8_epi16(_mm_set_epi32((int) utmp[3], (int) utmp[2],
                                                                           (int) utmp[1], (int) utmp[0]));
        const __m128i mins = _mm256_extracti128_si256(mins_and_scales, 1);
        const __m128i sc128 = _mm256_extracti128_si256(mins_and_scales, 0);
        const __m256i scales = _mm256_insertf128_si256(_mm256_castsi128_si256(sc128), sc128, 1);
        __m256i sumi[NT];
        for (int t = 0; t < NT; ++t) {
            const block_q8_K* y = (const block_q8_K*) act[t] + i;
            const float dmin = -y->d * xdmin;
            const __m256i q8sums = _mm256_loadu_si256((const __m256i*) y->bsums);
            const __m128i q8s = _mm_hadd_epi16(_mm256_extracti128_si256(q8sums, 0), _mm256_extracti128_si256(q8sums, 1));
            const __m128i prod = _mm_madd_epi16(mins, q8s);
            acc_m[t] = _mm_fmadd_ps(_mm_set1_ps(dmin), _mm_cvtepi32_ps(prod), acc_m[t]);
            sumi[t] = _mm256_setzero_si256();
        }
        for (int j = 0; j < QK_K / 64; ++j) {
            const int q8_off = j * 64;
            {
                const __m256i scale_l = _mm256_shuffle_epi8(scales, get_scale_shuffle_k4(2 * j + 0));
                const __m256i q4l = _mm256_and_si256(_mm256_loadu_si256((const __m256i*) (x[i].qs + j * 32)), m4);
                for (int t = 0; t < NT; ++t) {
                    const __m256i q8l = _mm256_loadu_si256((const __m256i*) (((const block_q8_K*) act[t] + i)->qs + q8_off));
                    sumi[t] = _mm256_add_epi32(sumi[t], _mm256_madd_epi16(scale_l, _mm256_maddubs_epi16(q4l, q8l)));
                }
            }
            {
                const __m256i scale_h = _mm256_shuffle_epi8(scales, get_scale_shuffle_k4(2 * j + 1));
                const __m256i q4h = _mm256_and_si256(_mm256_srli_epi16(_mm256_loadu_si256((const __m256i*) (x[i].qs + j * 32)), 4), m4);
                for (int t = 0; t < NT; ++t) {
                    const __m256i q8h = _mm256_loadu_si256((const __m256i*) (((const block_q8_K*) act[t] + i)->qs + q8_off + 32));
                    sumi[t] = _mm256_add_epi32(sumi[t], _mm256_madd_epi16(scale_h, _mm256_maddubs_epi16(q4h, q8h)));
                }
            }
        }
        for (int t = 0; t < NT; ++t) {
            const float d = ((const block_q8_K*) act[t] + i)->d * xd;
            acc[t] = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(sumi[t]), acc[t]);
        }
    }
    for (int t = 0; t < NT; ++t) {
        __m128 m = acc_m[t];
        m = _mm_add_ps(m, _mm_movehl_ps(m, m));
        m = _mm_add_ss(m, _mm_movehdup_ps(m));
        res[t] = hsum_float_8(acc[t]) + _mm_cvtss_f32(m);
    }
}

// ---- Q5_K x Q8_K (ggml_vec_dot_q5_K_q8_K)
template<int NT, int B>
inline void q5k_step(const __m256i q5bits, const __m256i hbits, const __m256i scales, const __m256i m4,
                     const void* const* act, int i, __m256i* sumi) {
    const __m256i scale = _mm256_shuffle_epi8(scales, get_scale_shuffle_k4(B));
    const __m256i q5l = (B & 1) == 0 ? _mm256_and_si256(q5bits, m4)
                                     : _mm256_and_si256(_mm256_srli_epi16(q5bits, 4), m4);
    const __m256i q5h = _mm256_slli_epi16(_mm256_srli_epi16(_mm256_and_si256(hbits, _mm256_set1_epi8((char) (1u << B))), B), 4);
    const __m256i q5 = _mm256_add_epi8(q5l, q5h);
    constexpr int q8_off = B * 32;
    for (int t = 0; t < NT; ++t) {
        const __m256i q8 = _mm256_loadu_si256((const __m256i*) (((const block_q8_K*) act[t] + i)->qs + q8_off));
        sumi[t] = _mm256_add_epi32(sumi[t], _mm256_madd_epi16(scale, _mm256_maddubs_epi16(q5, q8)));
    }
}

template<int NT>
void q5k_dot(const block_q5_K* x, int nb, const void* const* act, float* res) {
    static const uint32_t kmask1 = 0x3f3f3f3f, kmask2 = 0x0f0f0f0f, kmask3 = 0x03030303;
    const __m256i m4 = _mm256_set1_epi8(0xF);
    const __m128i mzero = _mm_setzero_si128();
    __m256 acc[NT];
    float summs[NT];
    for (int t = 0; t < NT; ++t) { acc[t] = _mm256_setzero_ps(); summs[t] = 0.f; }
    for (int i = 0; i < nb; ++i) {
        const float xd = half_at(&x[i], 0), xdmin = half_at(&x[i], 1);
        uint32_t utmp[4];
        std::memcpy(utmp, x[i].scales, 12);
        utmp[3] = ((utmp[2] >> 4) & kmask2) | (((utmp[1] >> 6) & kmask3) << 4);
        const uint32_t uaux = utmp[1] & kmask1;
        utmp[1] = (utmp[2] & kmask2) | (((utmp[0] >> 6) & kmask3) << 4);
        utmp[2] = uaux;
        utmp[0] &= kmask1;
        const __m256i mins_and_scales = _mm256_cvtepu8_epi16(_mm_set_epi32((int) utmp[3], (int) utmp[2],
                                                                           (int) utmp[1], (int) utmp[0]));
        const __m128i mins = _mm256_extracti128_si256(mins_and_scales, 1);
        const __m128i sc128 = _mm256_extracti128_si256(mins_and_scales, 0);
        const __m256i scales = _mm256_insertf128_si256(_mm256_castsi128_si256(sc128), sc128, 1);
        __m256i sumi[NT];
        for (int t = 0; t < NT; ++t) {
            const block_q8_K* y = (const block_q8_K*) act[t] + i;
            const float dmin = -y->d * xdmin;
            const __m256i q8sums = _mm256_loadu_si256((const __m256i*) y->bsums);
            const __m128i q8s = _mm_hadd_epi16(_mm256_extracti128_si256(q8sums, 0), _mm256_extracti128_si256(q8sums, 1));
            const __m128i prod = _mm_madd_epi16(mins, q8s);
            const __m128i hsum = _mm_hadd_epi32(_mm_hadd_epi32(prod, mzero), mzero);
            summs[t] += dmin * (float) _mm_extract_epi32(hsum, 0);
            sumi[t] = _mm256_setzero_si256();
        }
        const __m256i hbits = _mm256_loadu_si256((const __m256i*) x[i].qh);
        const __m256i qs0 = _mm256_loadu_si256((const __m256i*) (x[i].qs + 0));
        q5k_step<NT, 0>(qs0, hbits, scales, m4, act, i, sumi);
        q5k_step<NT, 1>(qs0, hbits, scales, m4, act, i, sumi);
        const __m256i qs1 = _mm256_loadu_si256((const __m256i*) (x[i].qs + 32));
        q5k_step<NT, 2>(qs1, hbits, scales, m4, act, i, sumi);
        q5k_step<NT, 3>(qs1, hbits, scales, m4, act, i, sumi);
        const __m256i qs2 = _mm256_loadu_si256((const __m256i*) (x[i].qs + 64));
        q5k_step<NT, 4>(qs2, hbits, scales, m4, act, i, sumi);
        q5k_step<NT, 5>(qs2, hbits, scales, m4, act, i, sumi);
        const __m256i qs3 = _mm256_loadu_si256((const __m256i*) (x[i].qs + 96));
        q5k_step<NT, 6>(qs3, hbits, scales, m4, act, i, sumi);
        q5k_step<NT, 7>(qs3, hbits, scales, m4, act, i, sumi);
        for (int t = 0; t < NT; ++t) {
            const float d = ((const block_q8_K*) act[t] + i)->d * xd;
            acc[t] = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(sumi[t]), acc[t]);
        }
    }
    for (int t = 0; t < NT; ++t) res[t] = hsum_float_8(acc[t]) + summs[t];
}

// ---- Q6_K x Q8_K (ggml_vec_dot_q6_K_q8_K)
template<int NT, int K>
inline void q6k_step(const __m256i q4bits, const __m256i q4bitsH, const __m128i scales, int is_base, int q8_base,
                     const __m256i m4, const __m256i m2, const __m256i m32s, const void* const* act, int i,
                     __m256i* sumi) {
    const __m256i q4l = (K < 2) ? _mm256_and_si256(q4bits, m4)
                                : _mm256_and_si256(_mm256_srli_epi16(q4bits, 4), m4);
    const __m256i q4h = (K == 0) ? _mm256_slli_epi16(_mm256_and_si256(q4bitsH, m2), 4)
                                 : _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(q4bitsH, 2 * K), m2), 4);
    const __m256i q4 = _mm256_or_si256(q4l, q4h);
    const __m256i sc = _mm256_cvtepi8_epi16(_mm_shuffle_epi8(scales, get_scale_shuffle_q6k(is_base + K)));
    const int q8_off = q8_base + K * 32;
    for (int t = 0; t < NT; ++t) {
        const __m256i q8 = _mm256_loadu_si256((const __m256i*) (((const block_q8_K*) act[t] + i)->qs + q8_off));
        const __m256i p16 = _mm256_sub_epi16(_mm256_maddubs_epi16(q4, q8), _mm256_maddubs_epi16(m32s, q8));
        sumi[t] = _mm256_add_epi32(sumi[t], _mm256_madd_epi16(sc, p16));
    }
}

template<int NT>
void q6k_dot(const block_q6_K* x, int nb, const void* const* act, float* res) {
    const __m256i m4 = _mm256_set1_epi8(0xF);
    const __m256i m2 = _mm256_set1_epi8(3);
    const __m256i m32s = _mm256_set1_epi8(32);
    __m256 acc[NT];
    for (int t = 0; t < NT; ++t) acc[t] = _mm256_setzero_ps();
    for (int i = 0; i < nb; ++i) {
        const float xd = h2f(x[i].d);
        const __m128i scales = _mm_loadu_si128((const __m128i*) x[i].scales);
        __m256i sumi[NT];
        for (int t = 0; t < NT; ++t) sumi[t] = _mm256_setzero_si256();
        for (int j = 0; j < QK_K / 128; ++j) {
            const __m256i ql0 = _mm256_loadu_si256((const __m256i*) (x[i].ql + j * 64 + 0));
            const __m256i ql1 = _mm256_loadu_si256((const __m256i*) (x[i].ql + j * 64 + 32));
            const __m256i qh = _mm256_loadu_si256((const __m256i*) (x[i].qh + j * 32));
            const int is = j * 4;
            const int q8_base = j * 128;
            q6k_step<NT, 0>(ql0, qh, scales, is, q8_base, m4, m2, m32s, act, i, sumi);
            q6k_step<NT, 1>(ql1, qh, scales, is, q8_base, m4, m2, m32s, act, i, sumi);
            q6k_step<NT, 2>(ql0, qh, scales, is, q8_base, m4, m2, m32s, act, i, sumi);
            q6k_step<NT, 3>(ql1, qh, scales, is, q8_base, m4, m2, m32s, act, i, sumi);
        }
        for (int t = 0; t < NT; ++t) {
            const float d = ((const block_q8_K*) act[t] + i)->d * xd;
            acc[t] = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(sumi[t]), acc[t]);
        }
    }
    for (int t = 0; t < NT; ++t) res[t] = hsum_float_8(acc[t]);
}

template <int NT>
void rows_nt(int type, const uint8_t* w, size_t row_bytes, int n, const void* const* act, float* const* out, int r0,
             int r1) {
    const int nb = n / QK_K;
    float s[NT];
    for (int r = r0; r < r1; ++r) {
        const uint8_t* row = w + (size_t) (r - r0) * row_bytes;
        if (type == 12) q4k_dot<NT>((const block_q4_K*) row, nb, act, s);
        else if (type == 13) q5k_dot<NT>((const block_q5_K*) row, nb, act, s);
        else q6k_dot<NT>((const block_q6_K*) row, nb, act, s);
        for (int t = 0; t < NT; ++t) out[t][r] = s[t];
    }
}

// as rows_nt, with `w` at row r0
void rows_from(int type, const uint8_t* w, size_t row_bytes, int n, const void* const* act, int nt, float* const* out,
               int r0, int r1) {
    switch (nt) {
        case 1: rows_nt<1>(type, w, row_bytes, n, act, out, r0, r1); break;
        case 2: rows_nt<2>(type, w, row_bytes, n, act, out, r0, r1); break;
        case 3: rows_nt<3>(type, w, row_bytes, n, act, out, r0, r1); break;
        case 4: rows_nt<4>(type, w, row_bytes, n, act, out, r0, r1); break;
        case 5: rows_nt<5>(type, w, row_bytes, n, act, out, r0, r1); break;
        case 6: rows_nt<6>(type, w, row_bytes, n, act, out, r0, r1); break;
        case 7: rows_nt<7>(type, w, row_bytes, n, act, out, r0, r1); break;
        case 8: rows_nt<8>(type, w, row_bytes, n, act, out, r0, r1); break;
        default: break;
    }
}

}  // namespace

void kqm_rows(int type, const uint8_t* w, size_t row_bytes, int n, const void* const* act, int nt, float* const* out,
              int r0, int r1) {
    if (nt <= 0 || r0 >= r1) return;
    for (int t0 = 0; t0 < nt; t0 += MAXT)
        rows_from(type, w + (size_t) r0 * row_bytes, row_bytes, n, act + t0, nt - t0 < MAXT ? nt - t0 : MAXT, out + t0, r0, r1);
}

void kqm_gu_rows(int type, const uint8_t* blob, size_t gu_row, size_t up_off, int n, const void* const* act, int nt,
                 float* const* ff, int r0, int r1) {
    if (nt <= 0 || r0 >= r1) return;
    constexpr int kTile = 64;
    float ub[MAXT][kTile];
    for (int t0 = 0; t0 < nt; t0 += MAXT) {
        const int m = nt - t0 < MAXT ? nt - t0 : MAXT;
        float* up[MAXT];
        for (int t = 0; t < m; ++t) up[t] = ub[t];
        for (int a = r0; a < r1; a += kTile) {
            const int b = a + kTile < r1 ? a + kTile : r1;
            rows_from(type, blob + (size_t) a * gu_row, gu_row, n, act + t0, m, ff + t0, a, b);
            rows_from(type, blob + up_off + (size_t) a * gu_row, gu_row, n, act + t0, m, up, 0, b - a);
            for (int t = 0; t < m; ++t)
                for (int r = a; r < b; ++r) {
                    const float g = ff[t0 + t][r], u = ub[t][r - a];
                    ff[t0 + t][r] = (g / (1.f + std::exp(-g))) * u;   // native_gu_rows' own SwiGLU expression
                }
        }
    }
}

}  // namespace strata::kernels::cpu
