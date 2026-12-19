// src/gemma/gemma_gemm.cu - tensor-core matrix products for batches of many tokens (picture towers, long prompts).
//
// The quantized mat-vec kernels of gemma_kernels.cu read the whole weight matrix once per 16 tokens, so a 1800-token prompt or a 3600-patch
// picture streams every weight a hundred times.  For a big batch it is cheaper to dequantize the weight once into half precision and let
// cuBLAS multiply it with the whole batch on the tensor cores (fp16 inputs, fp32 accumulation).  The activations get a power-of-two scale
// per row first, so an outlier row cannot overflow half precision; the scale is undone exactly on the output.
//
// Precision: the quantized path rounds every activation to 8 bits per 32 values (Q8_1); this path rounds it to 11 significant bits
// and dequantizes the weight to the same 11 bits, so it is at least as close to the exact product.
#include "gemma_gemm.hpp"

#include "gemma_gguf.hpp"
#include "gemma_kernels.cuh"

#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <mutex>

namespace strata::gemma {

namespace {

__device__ __forceinline__ float bf2f(uint16_t b) { return __uint_as_float(static_cast<uint32_t>(b) << 16); }

__device__ __forceinline__ void k4_sm(int j, const uint8_t* q, int& d, int& m) {
    if (j < 4) { d = q[j] & 63; m = q[j + 4] & 63; }
    else { d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4); m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4); }
}

// one thread per output element; i indexes the dense [N][K] matrix (K multiple of the block size)
template <int TYPE, typename OT>
__global__ void k_dequant(const uint8_t* __restrict__ w, OT* __restrict__ out, size_t n) {
    for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += static_cast<size_t>(gridDim.x) * blockDim.x) {
        float v = 0.f;
        if constexpr (TYPE == T_F32) {
            v = reinterpret_cast<const float*>(w)[i];
        } else if constexpr (TYPE == T_F16) {
            v = __half2float(reinterpret_cast<const __half*>(w)[i]);
        } else if constexpr (TYPE == T_BF16) {
            v = bf2f(reinterpret_cast<const uint16_t*>(w)[i]);
        } else if constexpr (TYPE == T_Q8_0) {
            const uint8_t* b = w + (i >> 5) * 34;
            v = __half2float(*reinterpret_cast<const __half*>(b)) * static_cast<int8_t>(b[2 + (i & 31)]);
        } else if constexpr (TYPE == T_Q4_0) {
            const uint8_t* b = w + (i >> 5) * 18;
            const int j = static_cast<int>(i & 31);
            const int q = j < 16 ? (b[2 + j] & 15) : (b[2 + j - 16] >> 4);
            v = __half2float(*reinterpret_cast<const __half*>(b)) * (q - 8);
        } else if constexpr (TYPE == T_Q4_K || TYPE == T_Q5_K) {
            constexpr bool k5 = TYPE == T_Q5_K;
            const uint8_t* b = w + (i >> 8) * (k5 ? 176 : 144);
            const int r = static_cast<int>(i & 255), c = r >> 6, within = r & 63, sub = within >> 5, l = within & 31;
            const float d = __half2float(*reinterpret_cast<const __half*>(b)), dmin = __half2float(*reinterpret_cast<const __half*>(b + 2));
            const uint8_t* sc = b + 4;
            const uint8_t* qs = b + (k5 ? 48 : 16);
            int sd, sm;
            k4_sm(2 * c + sub, sc, sd, sm);
            int q = sub ? (qs[32 * c + l] >> 4) : (qs[32 * c + l] & 15);
            if (k5) q += ((b[16 + l] >> (2 * c + sub)) & 1) << 4;
            v = d * sd * q - dmin * sm;
        } else if constexpr (TYPE == T_Q6_K) {
            const uint8_t* b = w + (i >> 8) * 210;
            const int r = static_cast<int>(i & 255), hh = r >> 7, rr = r & 127, quad = rr >> 5, l = rr & 31;
            const uint8_t* ql = b + hh * 64;
            const uint8_t* qh = b + 128 + hh * 32;
            const int8_t* sc = reinterpret_cast<const int8_t*>(b + 192) + hh * 8;
            const int lo = (quad & 1) ? ql[l + 32] : ql[l];
            const int nib = quad < 2 ? (lo & 15) : (lo >> 4);
            const int q = (nib | (((qh[l] >> (2 * quad)) & 3) << 4)) - 32;
            v = __half2float(*reinterpret_cast<const __half*>(b + 208)) * sc[(l >> 4) + 2 * quad] * q;
        }
        if constexpr (sizeof(OT) == 2) out[i] = __float2half(v); else out[i] = v;
    }
}

// x [n][K] fp32 -> h [n][K] fp16 scaled by a power of two so the row's largest value lands in [256, 512); inv[n] = 1 / scale
__global__ void k_prep(const float* __restrict__ x, __half* __restrict__ h, float* __restrict__ inv, int K) {
    const float* xr = x + static_cast<size_t>(blockIdx.x) * K;
    __half* hr = h + static_cast<size_t>(blockIdx.x) * K;
    float m = 0.f;
    for (int k = threadIdx.x; k < K; k += blockDim.x) m = fmaxf(m, fabsf(xr[k]));
    __shared__ float red[32];
    for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = m;
    __syncthreads();
    __shared__ float sc, isc;
    if (threadIdx.x == 0) {
        float a = 0.f;
        for (int i = 0; i < static_cast<int>(blockDim.x) / 32; ++i) a = fmaxf(a, red[i]);
        int e = 0;
        if (a > 0.f && isfinite(a)) { frexpf(a, &e); }   // a = f * 2^e, f in [0.5, 1)
        // scale so that a * scale is in [256, 512): 2^(9 - e)
        const int se = (a > 0.f && isfinite(a)) ? 9 - e : 0;
        sc = ldexpf(1.f, se);
        isc = ldexpf(1.f, -se);
        inv[blockIdx.x] = isc;
    }
    __syncthreads();
    for (int k = threadIdx.x; k < K; k += blockDim.x) hr[k] = __float2half(xr[k] * sc);
}

__global__ void k_rowscale(float* __restrict__ o, const float* __restrict__ inv, int N, size_t total) {
    for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < total; i += static_cast<size_t>(gridDim.x) * blockDim.x) o[i] *= inv[i / N];
}

struct Ctx {
    cublasHandle_t h = nullptr;
    __half* w = nullptr; size_t wcap = 0;
    __half* x = nullptr; size_t xcap = 0;
    float* inv = nullptr; size_t icap = 0;
};

std::mutex g_mu;
std::map<std::pair<int, cudaStream_t>, Ctx*>& table() { static std::map<std::pair<int, cudaStream_t>, Ctx*> t; return t; }

Ctx* ctx_for(cudaStream_t s) {
    int dev = 0;
    cudaGetDevice(&dev);
    std::lock_guard<std::mutex> lk(g_mu);
    Ctx*& c = table()[{dev, s}];
    if (!c) {
        c = new Ctx();
        if (cublasCreate(&c->h) != CUBLAS_STATUS_SUCCESS) { delete c; c = nullptr; return nullptr; }
        cublasSetStream(c->h, s);
        cublasSetMathMode(c->h, CUBLAS_DEFAULT_MATH);
    }
    return c;
}

template <typename T>
bool grow(T*& p, size_t& cap, size_t need) {
    if (need <= cap) return true;
    if (p) cudaFree(p);
    p = nullptr; cap = 0;
    if (cudaMalloc(&p, need * sizeof(T)) != cudaSuccess) { cudaGetLastError(); return false; }
    cap = need;
    return true;
}

bool env_off() { static const bool off = std::getenv("GEMMA_NO_GEMM") != nullptr; return off; }

template <typename OT>
void dequant_to(int type, const void* W, size_t n, OT* out, cudaStream_t s) {
    const int blocks = static_cast<int>(std::min<size_t>((n + 255) / 256, 8192));
    const uint8_t* w = static_cast<const uint8_t*>(W);
    switch (type) {
        case T_F32: k_dequant<T_F32, OT><<<blocks, 256, 0, s>>>(w, out, n); break;
        case T_F16: k_dequant<T_F16, OT><<<blocks, 256, 0, s>>>(w, out, n); break;
        case T_BF16: k_dequant<T_BF16, OT><<<blocks, 256, 0, s>>>(w, out, n); break;
        case T_Q8_0: k_dequant<T_Q8_0, OT><<<blocks, 256, 0, s>>>(w, out, n); break;
        case T_Q4_0: k_dequant<T_Q4_0, OT><<<blocks, 256, 0, s>>>(w, out, n); break;
        case T_Q4_K: k_dequant<T_Q4_K, OT><<<blocks, 256, 0, s>>>(w, out, n); break;
        case T_Q5_K: k_dequant<T_Q5_K, OT><<<blocks, 256, 0, s>>>(w, out, n); break;
        case T_Q6_K: k_dequant<T_Q6_K, OT><<<blocks, 256, 0, s>>>(w, out, n); break;
        default: break;
    }
}
void dequant_to_half(int type, const void* W, size_t n, __half* out, cudaStream_t s) { dequant_to<__half>(type, W, n, out, s); }

bool supported(int type, int K) {
    switch (type) {
        case T_F32: case T_F16: case T_BF16: return true;
        case T_Q8_0: case T_Q4_0: return K % 32 == 0;
        case T_Q4_K: case T_Q5_K: case T_Q6_K: return K % 256 == 0;
        default: return false;
    }
}

}  // namespace

bool gemm_available() { return !env_off(); }

void* gemm_handle(cudaStream_t s) {
    Ctx* c = ctx_for(s);
    return c ? c->h : nullptr;
}

bool launch_gemm(int type, const void* W, int N, int K, const float* xf, float* out, int ncols, cudaStream_t s) {
    if (env_off() || !xf || ncols < GEMM_MIN_COLS || !supported(type, K)) return false;
    const size_t welems = static_cast<size_t>(N) * K;
    if (welems > GEMM_MAX_WEIGHT_ELEMS) return false;
    Ctx* c = ctx_for(s);
    if (!c) return false;
    static const bool ref32 = std::getenv("GEMMA_GEMM_FP32") != nullptr;   // debugging: exact fp32 product, the yardstick for the half-precision path
    if (ref32) {
        static float* wf = nullptr; static size_t wfcap = 0;
        if (!grow(wf, wfcap, welems)) return false;
        dequant_to<float>(type, W, welems, wf, s);
        const float one = 1.f, zero = 0.f;
        cublasSetMathMode(c->h, CUBLAS_PEDANTIC_MATH);
        const cublasStatus_t st = cublasGemmEx(c->h, CUBLAS_OP_T, CUBLAS_OP_N, N, ncols, K, &one, wf, CUDA_R_32F, K, xf, CUDA_R_32F, K, &zero, out, CUDA_R_32F, N, CUBLAS_COMPUTE_32F_PEDANTIC,
                                               CUBLAS_GEMM_DEFAULT);
        cublasSetMathMode(c->h, CUBLAS_DEFAULT_MATH);
        return st == CUBLAS_STATUS_SUCCESS;
    }
    const bool direct = type == T_F16;
    if (!direct && !grow(c->w, c->wcap, welems)) return false;
    if (!grow(c->x, c->xcap, static_cast<size_t>(ncols) * K) || !grow(c->inv, c->icap, static_cast<size_t>(ncols))) return false;
    const __half* wh = direct ? static_cast<const __half*>(W) : c->w;
    if (!direct) dequant_to_half(type, W, welems, c->w, s);
    k_prep<<<ncols, 256, 0, s>>>(xf, c->x, c->inv, K);
    const float one = 1.f, zero = 0.f;
    const cublasStatus_t st = cublasGemmEx(c->h, CUBLAS_OP_T, CUBLAS_OP_N, N, ncols, K, &one, wh, CUDA_R_16F, K, c->x, CUDA_R_16F, K, &zero, out, CUDA_R_32F, N, CUBLAS_COMPUTE_32F,
                                           CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    if (st != CUBLAS_STATUS_SUCCESS) { fprintf(stderr, "strata-gemma: cublas gemm failed (%d), using the quantized kernels\n", static_cast<int>(st)); return false; }
    const size_t total = static_cast<size_t>(ncols) * N;
    k_rowscale<<<static_cast<int>(std::min<size_t>((total + 255) / 256, 8192)), 256, 0, s>>>(out, c->inv, N, total);
    return true;
}

// y[n][N] += scale * B (A x) with fp32 products: t = x A^T (n x r), y += scale * t B^T.  A: [r][K], B: [N][r].
bool launch_lora_gemm(const float* A, const float* B, int r, float scale, const float* x, float* t, float* y, int n, int K, int N, cudaStream_t s) {
    if (env_off() || n < GEMM_MIN_COLS) return false;
    Ctx* c = ctx_for(s);
    if (!c) return false;
    const float one = 1.f, zero = 0.f;
    if (cublasGemmEx(c->h, CUBLAS_OP_T, CUBLAS_OP_N, r, n, K, &one, A, CUDA_R_32F, K, x, CUDA_R_32F, K, &zero, t, CUDA_R_32F, r, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT) != CUBLAS_STATUS_SUCCESS) return false;
    return cublasGemmEx(c->h, CUBLAS_OP_T, CUBLAS_OP_N, N, n, r, &scale, B, CUDA_R_32F, r, t, CUDA_R_32F, r, &one, y, CUDA_R_32F, N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT) == CUBLAS_STATUS_SUCCESS;
}

}  // namespace strata::gemma
