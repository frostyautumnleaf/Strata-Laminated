// src/gemma/gemma_kernels.cuh - the CUDA kernels of strata-gemma: quantized matrix-vector products (decode and small prompt batches), norms, rope,
// the KV cache store and a split-KV attention that works for sliding-window and full layers.
#pragma once
#include <cstdint>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace strata::gemma {

constexpr int MAX_COLS = 16;   // columns (tokens) one matrix pass serves

// one 32-element block of a quantized activation: ds = (scale, scale * sum(q))
struct Q81 { __half2 ds; int8_t qs[32]; };
static_assert(sizeof(Q81) == 36, "Q81 layout");

void launch_quant(const float* x, Q81* y, int K, int n, cudaStream_t s);
// out[c * N + row] = sum_k W[row][k] * x[c][k], c < ncols (<= any; passes of MAX_COLS inside)
void launch_mmvq(int type, const void* W, int N, int K, const Q81* xq, const float* xf, float* out, int ncols, cudaStream_t s);
// the same product plus an optional low-rank adapter (A: [r][K], B: [N][r], scale): out = W x + scale * B (A x).  xq may be null for a big batch (the tensor-core path takes xf)
void launch_mmvq_lora(int type, const void* W, int N, int K, const Q81* xq, const float* xf, float* out, int ncols, cudaStream_t s, const float* la, const float* lb, int r, float ls, float* lt);

// y = [add +] rms_norm(x) * w   (w may be null: no weight).  rows of `dim`.
void launch_rms(const float* x, const float* w, const float* add, float* y, int rows, int dim, float eps, cudaStream_t s);
void launch_geglu(const float* g, const float* u, float* out, size_t n, bool gelu, cudaStream_t s);
void launch_add(float* x, const float* y, size_t n, cudaStream_t s);
void launch_scale(float* x, float v, size_t n, cudaStream_t s);
void launch_sigmoid_mul(float* x, const float* gate, size_t n, cudaStream_t s);
void launch_softcap(float* x, size_t n, float scale, float cap, cudaStream_t s);
// y[n][N] += scale * B (A x): the low-rank adapter of a looped model (A: [r][K], B: [N][r], rank <= 64); t: scratch of n * r floats
void launch_lora(const float* A, const float* B, int r, float scale, const float* x, float* t, float* y, int n, int K, int N, cudaStream_t s);
// x = xin + g * (x - xin): the gate of a repeated layer
void launch_gate_mix(float* x, const float* xin, const float* g, int n, int E, cudaStream_t s);
// PLE: out[t][i] = gelu(g[t][i]) * pli[t][il * pd + i]
void launch_ple_gate(const float* g, const float* pli, float* out, int n, int pd, int stride, int il, cudaStream_t s);

// q: [n][heads][hd] normed (weight w, may be null) and rotated in place
void launch_qprep(float* q, int n, int heads, int hd, const float* w, float eps, const int* pos, const float* freqs, int rope_mode, cudaStream_t s);
// k, v: [n][kvh][hd] fresh projections -> half caches [kvh][cap][hd] at slot pos % cap
void launch_kvstore(const float* k, const float* v, int n, int kvh, int hd, const float* kw, bool vnorm, float eps, const int* pos, const float* freqs,
                    int rope_mode, __half* kc, __half* vc, int cap, cudaStream_t s);
// attention over the cache; out: [n][heads][hd].  window 0: full.  part: scratch of n*heads*nsplit*(hd+2) floats
void launch_attention(const float* q, const __half* kc, const __half* vc, float* out, float* part, int n, int heads, int kvh, int hd, int cap, int window,
                      float scale, const int* pos, int nsplit, cudaStream_t s);

}  // namespace strata::gemma
