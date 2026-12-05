// src/kernels/cpu/expert_dispatch.cpp - the public names of the canonical Q2_0 pack's expert kernel (expert.hpp):
// expert.cpp's AVX-512 form where cpu_avx512_ok(), else expert_avx2.cpp's.  Compiled for the x86-64 baseline, and
// cpu_require_expert_support() has already refused a CPU that has neither.  STRATA_FORCE_AVX2=1 takes the AVX2 form.
#include "expert_isa.hpp"
#include "strata/kernels/cpu/expert_layout.hpp"

namespace strata::kernels::cpu {

void act_quant_q8_1(const float* x, int n, ActQ& a) {
    if (cpu_vnni_ok()) act_quant_q8_1_512(x, n, a);   // the quantizer needs no VBMI
    else s2_act_quant_avx2(x, n, a);
}

void s2_expert_gu_rows_multi(const uint8_t* blob, const ActQ* const* a1, int n_tokens, float* const* ff, int r0, int r1) {
    if (cpu_avx512_ok()) s2_expert_gu_rows_multi_512(blob, a1, n_tokens, ff, r0, r1);
    else s2_expert_gu_rows_multi_avx2(blob, a1, n_tokens, ff, r0, r1);
}

void s2_expert_down_rows_multi(const uint8_t* blob, const ActQ* const* a2, int n_tokens, float* const* out, int r0, int r1) {
    if (cpu_avx512_ok()) s2_expert_down_rows_multi_512(blob, a2, n_tokens, out, r0, r1);
    else s2_expert_down_rows_multi_avx2(blob, a2, n_tokens, out, r0, r1);
}

void s2_expert_gu_rows(const uint8_t* blob, const ActQ& a1, float* ff, int r0, int r1) {
    if (cpu_avx512_ok()) { s2_expert_gu_rows_512(blob, a1, ff, r0, r1); return; }
    const ActQ* a = &a1;
    s2_expert_gu_rows_multi_avx2(blob, &a, 1, &ff, r0, r1);
}

void s2_expert_down_rows(const uint8_t* blob, const ActQ& a2, float* out, int r0, int r1) {
    if (cpu_avx512_ok()) { s2_expert_down_rows_512(blob, a2, out, r0, r1); return; }
    const ActQ* a = &a2;
    s2_expert_down_rows_multi_avx2(blob, &a, 1, &out, r0, r1);
}

void s2_expert_vnni_q(const uint8_t* blob, const ActQ& a1, float* out, ExpertScratch& ws) {
    if (cpu_avx512_ok()) { s2_expert_vnni_q_512(blob, a1, out, ws); return; }
    s2_expert_gu_rows(blob, a1, ws.ff, 0, FF);
    act_quant_q8_1(ws.ff, FF, ws.a2);
    s2_expert_down_rows(blob, ws.a2, out, 0, H);
}

void s2_expert_vnni(const uint8_t* blob, const float* x, float* out, ExpertScratch& ws) {
    act_quant_q8_1(x, H, ws.a1);
    s2_expert_vnni_q(blob, ws.a1, out, ws);
}

void s2_expert_vnni_multi(const uint8_t* blob, const ActQ* const* a1, int n_tokens, float* const* out,
                          ExpertScratchMulti& ws) {
    if (cpu_avx512_ok()) { s2_expert_vnni_multi_512(blob, a1, n_tokens, out, ws); return; }
    if (n_tokens < 1 || n_tokens > MAXT) {
        for (int t = 0; t < n_tokens; ++t) s2_expert_vnni_q(blob, *a1[t], out[t], ws.single);
        return;
    }
    float* ff[MAXT];
    const ActQ* a2[MAXT];
    for (int t = 0; t < n_tokens; ++t) ff[t] = ws.ff[t];
    s2_expert_gu_rows_multi_avx2(blob, a1, n_tokens, ff, 0, FF);
    for (int t = 0; t < n_tokens; ++t) {
        act_quant_q8_1(ws.ff[t], FF, ws.a2[t]);
        a2[t] = &ws.a2[t];
    }
    s2_expert_down_rows_multi_avx2(blob, a2, n_tokens, out, 0, H);
}

}  // namespace strata::kernels::cpu
