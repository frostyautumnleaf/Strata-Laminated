// src/kernels/cpu/kq_multi_parity.cpp - the multi-token Q4_K / Q5_K / Q6_K expert rows (kq_multi_avx2.cpp) on
// random blocks, 1 to 33 tokens and row sub-ranges, against the build's one-token dot and a double-precision reference.
//   Q4_K, Q5_K  the same bits as the one-token dot (rows and gate/up with its SwiGLU)
//   Q6_K        the same bits at every number of tokens, and as close to the double reference as float sums allow
//
//     kq_multi_parity          exits 77 (skipped) on a CPU without AVX2
#include "strata/kernels/cpu/expert_layout.hpp"
#include "strata/kernels/cpu/kq_multi_avx2.hpp"
#include "strata/kernels/cpu/pool_quant.hpp"
#include "strata/quant/dequant.hpp"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

namespace cpu = strata::kernels::cpu;
namespace pq = strata::kernels::cpu::pq;

namespace {

uint32_t g_seed = 20261205u;
uint32_t rnd() { g_seed = g_seed * 1664525u + 1013904223u; return g_seed >> 8; }

uint16_t half_bits(float f) {   // a normal f16 for f in [2^-14, 2^15]
    uint32_t u;
    std::memcpy(&u, &f, 4);
    const int e = (int) ((u >> 23) & 0xff) - 127 + 15;
    return (uint16_t) (((u >> 16) & 0x8000) | ((uint32_t) e << 10) | ((u >> 13) & 0x3ff));
}

const char* tname(int t) { return t == 12 ? "Q4_K" : t == 13 ? "Q5_K" : "Q6_K"; }

// `rows` rows of n values: every byte random, the fp16 scale fields set to a sane range
std::vector<uint8_t> make_weights(int type, int rows, int n, size_t& rb) {
    rb = pq::row_size_of(type, n);
    const size_t bb = pq::type_size_of(type), nb = rb / bb;
    std::vector<uint8_t> w((size_t) rows * rb);
    for (auto& b : w) b = (uint8_t) rnd();
    for (int r = 0; r < rows; ++r)
        for (size_t k = 0; k < nb; ++k) {
            uint8_t* d = &w[(size_t) r * rb + k * bb];
            const uint16_t h0 = half_bits(0.002f + (float) (rnd() % 1000) * 0.00001f);
            std::memcpy(d + (type == 14 ? bb - 2 : 0), &h0, 2);   // Q6_K keeps d after its codes and scales
            if (type != 14) {
                const uint16_t h1 = half_bits(0.01f + (float) (rnd() % 500) * 0.001f);
                std::memcpy(d + 2, &h1, 2);
            }
        }
    return w;
}

// Q8_K activations: quantized from random floats by the layer's quantizer
std::vector<std::vector<uint8_t>> make_acts(int type, int n, int nt) {
    const int at = pq::traits(type).vec_dot_type;
    const pq::Tr ta = pq::traits(at);
    std::vector<std::vector<uint8_t>> acts((size_t) nt, std::vector<uint8_t>(pq::row_size_of(at, n)));
    std::vector<float> x((size_t) n);
    for (int t = 0; t < nt; ++t) {
        const float scale = (t % 5 == 0) ? 8.f : 1.f;
        for (auto& v : x) v = ((float) (rnd() % 2001) - 1000.f) * 0.001f * scale;
        ta.from_float(x.data(), acts[(size_t) t].data(), n);
    }
    return acts;
}

double exact(int type, const uint8_t* row, const uint8_t* act, int n) {   // block_q8_K: float d, int8 qs[256], bsums
    std::vector<float> w((size_t) n);
    strata::quant::dequant_row((strata::quant::Type) type, row, w.data(), n);
    double sum = 0;
    for (int k = 0; k < n / 256; ++k) {
        float d;
        std::memcpy(&d, act + (size_t) k * 292, 4);
        const int8_t* q = (const int8_t*) (act + (size_t) k * 292 + 4);
        double s = 0;
        for (int i = 0; i < 256; ++i) s += (double) w[(size_t) k * 256 + i] * q[i];
        sum += s * d;
    }
    return sum;
}

int check(int type, int n, int rows, int& cases) {
    int bad = 0;
    const pq::Tr tr = pq::traits(type);
    size_t rb = 0;
    const std::vector<uint8_t> w = make_weights(type, 2 * rows, n, rb);   // gate rows then up rows
    const int NT = 33;
    const auto acts = make_acts(type, n, NT);
    const void* ap[33];
    for (int t = 0; t < NT; ++t) ap[t] = acts[(size_t) t].data();
    std::vector<float> alone((size_t) NT * rows);   // the kernel's own one-token rows: what every group must give
    for (int t = 0; t < NT; ++t) {
        float* out = &alone[(size_t) t * rows];
        cpu::kqm_rows(type, w.data(), rb, n, ap + t, 1, &out, 0, rows);
    }
    if (type == 14) {
        double err = 0, ref2 = 0;
        for (int t = 0; t < 4; ++t)
            for (int r = 0; r < rows; ++r) {
                const double e = exact(type, w.data() + (size_t) r * rb, acts[(size_t) t].data(), n);
                err += (alone[(size_t) t * rows + r] - e) * (alone[(size_t) t * rows + r] - e);
                ref2 += e * e;
            }
        ++cases;
        if (!(std::sqrt(err / ref2) < 1e-6)) {
            ++bad;
            std::printf("  FAIL Q6_K n=%d: rms relative error %.3e against the double reference\n", n, std::sqrt(err / ref2));
        }
    } else {
        ++cases;
        for (int t = 0; t < NT; ++t)
            for (int r = 0; r < rows; ++r) {
                float s = 0.f;
                tr.dot(n, &s, w.data() + (size_t) r * rb, ap[t]);
                if (std::memcmp(&s, &alone[(size_t) t * rows + r], 4) != 0) {
                    std::printf("  FAIL %s n=%d token %d row %d differs from the one-token dot\n", tname(type), n, t, r);
                    return bad + 1;
                }
            }
    }
    for (const int nt : {2, 3, 4, 5, 6, 7, 8, 9, 16, 17, 33}) {
        std::vector<float> got((size_t) nt * rows, 0.f);
        std::vector<float*> gp((size_t) nt);
        for (int t = 0; t < nt; ++t) gp[(size_t) t] = &got[(size_t) t * rows];
        cpu::kqm_rows(type, w.data(), rb, n, ap, nt, gp.data(), 0, rows);
        ++cases;
        if (std::memcmp(got.data(), alone.data(), got.size() * sizeof(float)) != 0) {
            ++bad;
            std::printf("  FAIL %s rows n=%d nt=%d\n", tname(type), n, nt);
        }
        std::fill(got.begin(), got.end(), 0.f);   // a row sub-range (the pool hands a thread a range)
        cpu::kqm_rows(type, w.data(), rb, n, ap, nt, gp.data(), 3, rows - 2);
        ++cases;
        for (int t = 0; t < nt; ++t)
            if (std::memcmp(&got[(size_t) t * rows + 3], &alone[(size_t) t * rows + 3], (size_t) (rows - 5) * 4) != 0 ||
                got[(size_t) t * rows + 2] != 0.f || got[(size_t) t * rows + rows - 2] != 0.f) {
                ++bad;
                std::printf("  FAIL %s row range n=%d nt=%d\n", tname(type), n, nt);
                break;
            }
        if (type == 14) continue;
        for (const int r0 : {0, 5}) {   // gate/up with SwiGLU, from the first row and from inside a 64-row tile
            std::vector<float> gu((size_t) nt * rows, 0.f);
            for (int t = 0; t < nt; ++t) gp[(size_t) t] = &gu[(size_t) t * rows];
            cpu::kqm_gu_rows(type, w.data(), rb, (size_t) rows * rb, n, ap, nt, gp.data(), r0, rows);
            ++cases;
            bool same = true;
            for (int t = 0; t < nt && same; ++t)
                for (int r = r0; r < rows && same; ++r) {
                    float g = 0.f, u = 0.f;
                    tr.dot(n, &g, w.data() + (size_t) r * rb, ap[t]);
                    tr.dot(n, &u, w.data() + (size_t) (rows + r) * rb, ap[t]);
                    const float want = (g / (1.f + std::exp(-g))) * u;
                    same = std::memcmp(&want, &gu[(size_t) t * rows + r], 4) == 0;
                }
            if (!same) {
                ++bad;
                std::printf("  FAIL %s gate/up n=%d nt=%d from row %d\n", tname(type), n, nt, r0);
            }
        }
    }
    return bad;
}

}  // namespace

int main() {
    if (!cpu::cpu_avx2_ok()) {
        std::printf("kq_multi_parity: no AVX2, skipped\n");
        return 77;
    }
    int bad = 0, cases = 0;
    for (const int type : {12, 13, 14})
        for (const int n : {256, 512, 2048})
            bad += check(type, n, 150, cases);
    std::printf("kq_multi_parity: %d cases, %d failed\n", cases, bad);
    return bad != 0;
}
