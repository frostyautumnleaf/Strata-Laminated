// include/strata/kernels/native_mma.hpp - a verify window's dense projections of 2-8 tokens on the int8 tensor cores
// (src/kernels/cuda/native_mma.cu): a CTA's 16-row tiles of the GGUF blocks (Q6_K, Q5_K, Q4_K, IQ4_XS) copied into
// shared memory a stage ahead and decoded once into mma's A, the window's tokens its N.
// Ported from Lamina (https://github.com/eddoursul/Lamina, MIT). CUDA only, compute capability 8.0 and newer.
#pragma once

namespace strata::kernels {

// y = W x for `ncols` (2-8) columns of n_in whose interleaved q8_1 copy x_il native_q8_1_interleave wrote, where a table
// measured (by Lamina, on an RTX 3090) puts that format, row count and column count on the tensor cores; false (nothing
// launched): the caller takes the dp4a kernels.  A column's values do not depend on ncols; they are native_mmvq's to
// float rounding (the integer sums exact, the scales applied per q8_1 block in another order).  Weights: GGUF blocks,
// Q6_K's rows at 4-byte and the others' at 16-byte multiples (else false); y: column j at y + j * n_out.
bool native_mma_takes(int ggml_type, const void* weights, int n_in, int n_out, int ncols);
bool native_mma(int ggml_type, const void* weights, const void* x_il, float* y, int n_in, int n_out, int ncols,
                void* stream);

}  // namespace strata::kernels
