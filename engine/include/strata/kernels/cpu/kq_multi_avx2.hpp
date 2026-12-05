// include/strata/kernels/cpu/kq_multi_avx2.hpp - AVX2 multi-token dot products for Q4_K, Q5_K and Q6_K expert rows
// against Q8_K activations (on by default without AVX-512, STRATA_KQ_MULTI=0 turns them off; native_expert.cpp).
// Adapted from Basalt (notices/BASALT-MIT.txt).
//
// Q4_K and Q5_K give the same bits as the one-token dot.  Q6_K differs from it in the last places of the float result.
// Every type gives a token the same bits whatever the number of tokens in the call.
#pragma once

#include <cstddef>
#include <cstdint>

namespace strata::kernels::cpu {

/// ff[t][r] = silu(gate_r . act[t]) * (up_r . act[t]) for rows [r0, r1); gate rows at blob, up rows at blob + up_off.
/// type: Q4_K (12) or Q5_K (13).
void kqm_gu_rows(int type, const uint8_t* blob, size_t gu_row, size_t up_off, int n, const void* const* act, int nt,
                 float* const* ff, int r0, int r1);
/// out[t][r] = w_r . act[t] for rows [r0, r1).  type: Q4_K (12), Q5_K (13) or Q6_K (14).
void kqm_rows(int type, const uint8_t* w, size_t row_bytes, int n, const void* const* act, int nt, float* const* out,
              int r0, int r1);

}  // namespace strata::kernels::cpu
