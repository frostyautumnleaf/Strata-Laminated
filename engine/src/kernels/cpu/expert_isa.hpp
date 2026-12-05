// src/kernels/cpu/expert_isa.hpp - the two builds of the canonical Q2_0 pack's expert kernel: expert.cpp (AVX-512,
// `_512`) and expert_avx2.cpp (AVX2, `_avx2`).  The public names of expert.hpp pick one (expert_dispatch.cpp).
#pragma once

#include "strata/kernels/cpu/expert.hpp"

namespace strata::kernels::cpu {

void act_quant_q8_1_512(const float* x, int n, ActQ& a);
void s2_expert_vnni_512(const uint8_t* blob, const float* x, float* out, ExpertScratch& ws);
void s2_expert_vnni_q_512(const uint8_t* blob, const ActQ& a1, float* out, ExpertScratch& ws);
void s2_expert_gu_rows_512(const uint8_t* blob, const ActQ& a1, float* ff, int r0, int r1);
void s2_expert_down_rows_512(const uint8_t* blob, const ActQ& a2, float* out, int r0, int r1);
void s2_expert_gu_rows_multi_512(const uint8_t* blob, const ActQ* const* a1, int n_tokens, float* const* ff, int r0, int r1);
void s2_expert_down_rows_multi_512(const uint8_t* blob, const ActQ* const* a2, int n_tokens, float* const* out, int r0, int r1);
void s2_expert_vnni_multi_512(const uint8_t* blob, const ActQ* const* a1, int n_tokens, float* const* out, ExpertScratchMulti& ws);

/// The activation quantizer with the oracle contract honoured (act_quant_q8_1_avx2 alone does not).
void s2_act_quant_avx2(const float* x, int n, ActQ& a);
void s2_expert_gu_rows_multi_avx2(const uint8_t* blob, const ActQ* const* a1, int n_tokens, float* const* ff, int r0, int r1);
void s2_expert_down_rows_multi_avx2(const uint8_t* blob, const ActQ* const* a2, int n_tokens, float* const* out, int r0, int r1);

}  // namespace strata::kernels::cpu
