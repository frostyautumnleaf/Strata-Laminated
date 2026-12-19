// src/gemma/gemma_gemm.hpp - tensor-core matrix products for big batches (see gemma_gemm.cu)
#pragma once
#include <cstddef>
#include <cuda_runtime.h>

namespace strata::gemma {

constexpr int GEMM_MIN_COLS = 32;                          // fewer columns: the quantized mat-vec kernels are as fast
constexpr size_t GEMM_MAX_WEIGHT_ELEMS = size_t(96) << 20;  // the half-precision copy of one weight matrix (the 262144-row head is left to the mat-vec kernels)

// out[c * N + row] = sum_k W[row][k] * x[c][k] for c < ncols; false when this path does not take the call (the caller then uses launch_mmvq's kernels).
// Set GEMMA_NO_GEMM=1 to turn it off.
struct LoraRef { const float* A; const float* B; int r; float scale; };   // y += scale * B (A x), A: [r][K], B: [N][r]
// lora (may be null): merged into the dense copy of the weight on the way, so it costs next to nothing
struct ClipRef { float imin, imax, omin, omax; };   // the picture tower clamps the input and the output of its linears
bool launch_gemm(int type, const void* W, int N, int K, const float* xf, float* out, int ncols, cudaStream_t s, const LoraRef* lora = nullptr, const ClipRef* clip = nullptr);
bool gemm_available();
// y[n][N] += scale * B (A x) in fp32 on cuBLAS (A: [r][K], B: [N][r]; t: scratch of n * r floats); false: use the plain kernels
bool launch_lora_gemm(const float* A, const float* B, int r, float scale, const float* x, float* t, float* y, int n, int K, int N, cudaStream_t s);
// the cuBLAS handle (a cublasHandle_t) bound to this stream, created on first use; nullptr when cuBLAS cannot start
void* gemm_handle(cudaStream_t s);

}  // namespace strata::gemma
