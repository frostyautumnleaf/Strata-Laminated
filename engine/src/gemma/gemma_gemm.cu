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
// the value of element i of the dense [N][K] matrix
template <int TYPE>
__device__ __forceinline__ float elem(const uint8_t* __restrict__ w, size_t i) {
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
    return v;
}

// eight consecutive elements per thread (K is a multiple of 8, so they share a row).  la/lb (may be null): the low-rank adapter merged on the way, w + ls * B A
// (A: [r][K], B: [rows][r]), computed in fp32 before the single rounding to the output type
template <int TYPE, typename OT>
__global__ void k_dequant(const uint8_t* __restrict__ w, OT* __restrict__ out, size_t n, const float* __restrict__ la, const float* __restrict__ lb, int r, float ls, int K) {
    for (size_t i8 = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i8 < n / 8; i8 += static_cast<size_t>(gridDim.x) * blockDim.x) {
        const size_t i = i8 * 8;
        float v[8];
#pragma unroll
        for (int u = 0; u < 8; ++u) v[u] = elem<TYPE>(w, i + u);
        if (la) {
            const size_t row = i / K, k = i % K;
            const float* br = lb + row * r;
            float d[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
            for (int j = 0; j < r; ++j) {
                const float b = br[j];
                const float4 a0 = *reinterpret_cast<const float4*>(la + static_cast<size_t>(j) * K + k);
                const float4 a1 = *reinterpret_cast<const float4*>(la + static_cast<size_t>(j) * K + k + 4);
                d[0] += b * a0.x; d[1] += b * a0.y; d[2] += b * a0.z; d[3] += b * a0.w;
                d[4] += b * a1.x; d[5] += b * a1.y; d[6] += b * a1.z; d[7] += b * a1.w;
            }
#pragma unroll
            for (int u = 0; u < 8; ++u) v[u] += ls * d[u];
        }
        if constexpr (sizeof(OT) == 2) {
            __half2 h2[4];
#pragma unroll
            for (int u = 0; u < 4; ++u) h2[u] = __floats2half2_rn(v[2 * u], v[2 * u + 1]);
            *reinterpret_cast<uint4*>(out + i) = *reinterpret_cast<uint4*>(h2);
        } else {
            *reinterpret_cast<float4*>(out + i) = make_float4(v[0], v[1], v[2], v[3]);
            *reinterpret_cast<float4*>(out + i + 4) = make_float4(v[4], v[5], v[6], v[7]);
        }
    }
}

// the same with the adapter merged: a block takes 256 columns of 64 rows, keeps the 256 columns of A in shared memory (r <= 32) and reuses them for every row
constexpr int LORA_TR = 64, LORA_TK = 256, LORA_MAX_R = 32;
template <int TYPE, typename OT>
__global__ void k_dequant_lora(const uint8_t* __restrict__ w, OT* __restrict__ out, int N, int K, const float* __restrict__ la, const float* __restrict__ lb, int r, float ls) {
    extern __shared__ float At[];   // [r][LORA_TK]
    const int kt = blockIdx.x * LORA_TK;
    for (int idx = threadIdx.x; idx < r * LORA_TK; idx += blockDim.x) {
        const int j = idx / LORA_TK, c = idx % LORA_TK;
        At[idx] = kt + c < K ? la[static_cast<size_t>(j) * K + kt + c] : 0.f;
    }
    __syncthreads();
    const int lane = threadIdx.x & 31, wp = threadIdx.x >> 5;
    const int k = kt + lane * 8;
    if (k >= K) return;
    // each warp takes 8 rows of the block's 64, four at a time: one read of A from shared memory serves four rows
    for (int g = 0; g < 2; ++g) {
        const int row0 = blockIdx.y * LORA_TR + wp * 8 + g * 4;
        if (row0 >= N) break;
        float v[4][8], d[4][8];
#pragma unroll
        for (int rr = 0; rr < 4; ++rr) {
#pragma unroll
            for (int u = 0; u < 8; ++u) { v[rr][u] = row0 + rr < N ? elem<TYPE>(w, static_cast<size_t>(row0 + rr) * K + k + u) : 0.f; d[rr][u] = 0.f; }
        }
        for (int j = 0; j < r; ++j) {
            const float4 a0 = *reinterpret_cast<const float4*>(At + j * LORA_TK + lane * 8);
            const float4 a1 = *reinterpret_cast<const float4*>(At + j * LORA_TK + lane * 8 + 4);
#pragma unroll
            for (int rr = 0; rr < 4; ++rr) {
                const float b = row0 + rr < N ? lb[static_cast<size_t>(row0 + rr) * r + j] : 0.f;
                d[rr][0] += b * a0.x; d[rr][1] += b * a0.y; d[rr][2] += b * a0.z; d[rr][3] += b * a0.w;
                d[rr][4] += b * a1.x; d[rr][5] += b * a1.y; d[rr][6] += b * a1.z; d[rr][7] += b * a1.w;
            }
        }
#pragma unroll
        for (int rr = 0; rr < 4; ++rr) {
            if (row0 + rr >= N) break;
            const size_t i = static_cast<size_t>(row0 + rr) * K + k;
#pragma unroll
            for (int u = 0; u < 8; ++u) v[rr][u] += ls * d[rr][u];
            if constexpr (sizeof(OT) == 2) {
                __half2 h2[4];
#pragma unroll
                for (int u = 0; u < 4; ++u) h2[u] = __floats2half2_rn(v[rr][2 * u], v[rr][2 * u + 1]);
                *reinterpret_cast<uint4*>(out + i) = *reinterpret_cast<uint4*>(h2);
            } else {
                *reinterpret_cast<float4*>(out + i) = make_float4(v[rr][0], v[rr][1], v[rr][2], v[rr][3]);
                *reinterpret_cast<float4*>(out + i + 4) = make_float4(v[rr][4], v[rr][5], v[rr][6], v[rr][7]);
            }
        }
    }
}

// x [n][K] fp32 -> h [n][K] fp16 scaled by a power of two so the row's largest value lands in [256, 512); inv[n] = 1 / scale
__global__ void k_prep(const float* __restrict__ x, __half* __restrict__ h, float* __restrict__ inv, int K, float cmin, float cmax) {
    const float* xr = x + static_cast<size_t>(blockIdx.x) * K;
    __half* hr = h + static_cast<size_t>(blockIdx.x) * K;
    float m = 0.f;
    for (int k = threadIdx.x; k < K; k += blockDim.x) m = fmaxf(m, fabsf(fminf(fmaxf(xr[k], cmin), cmax)));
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
    for (int k = threadIdx.x; k < K; k += blockDim.x) hr[k] = __float2half(fminf(fmaxf(xr[k], cmin), cmax) * sc);
}

__global__ void k_rowscale(float* __restrict__ o, const float* __restrict__ inv, int N, size_t total, float omin, float omax) {
    for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < total; i += static_cast<size_t>(gridDim.x) * blockDim.x) o[i] = fminf(fmaxf(o[i] * inv[i / N], omin), omax);
}

// ---- prompt attention
// q fp32 [n][heads][hd] -> half, laid out [kvh][nblocks][G][Bq][hd] so that the G query heads of a key/value head and one block of queries are one dense matrix
__global__ void k_att_q16(const float* __restrict__ q, __half* __restrict__ q16, int n, int heads, int G, int hd, int Bq, int nblocks) {
    const size_t total = static_cast<size_t>(n) * heads * hd;
    for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < total; i += static_cast<size_t>(gridDim.x) * blockDim.x) {
        const int d = static_cast<int>(i % hd);
        const size_t th = i / hd;
        const int h = static_cast<int>(th % heads), t = static_cast<int>(th / heads);
        const int g = h / G, gi = h % G, b = t / Bq, tl = t % Bq;
        q16[((((static_cast<size_t>(g) * nblocks + b) * G + gi) * Bq + tl) * hd) + d] = __float2half(q[i]);
    }
}
// one row of scores per (key/value head, query head of the group, query of the block): P = exp(s * scale - max) over the keys the query may see (0 elsewhere), rs = their sum
__global__ void k_att_softmax(const float* __restrict__ S, __half* __restrict__ P, float* __restrict__ rs, int nk, int nkp, int Bq, int Gq_rows, int pfirst, int klo, int window) {
    const size_t row = blockIdx.x;
    const int tl = static_cast<int>(row % Bq);
    const int p = pfirst + tl;                                   // position of this query
    const int lo = window > 0 ? max(klo, p - window + 1) : klo;  // first visible key position
    const int hi = min(p, klo + nk - 1);                         // last visible key position
    const float* sr = S + row * nkp;
    __half* pr = P + row * nkp;
    float m = -INFINITY;
    for (int j = threadIdx.x; j < nk; j += blockDim.x) { const int a = klo + j; if (a >= lo && a <= hi) m = fmaxf(m, sr[j]); }
    __shared__ float red[32];
    for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = m;
    __syncthreads();
    float M = -INFINITY;
    for (int i = 0; i < static_cast<int>(blockDim.x) / 32; ++i) M = fmaxf(M, red[i]);
    __syncthreads();
    float sum = 0.f;
    for (int j = threadIdx.x; j < nkp; j += blockDim.x) {
        float e = 0.f;
        if (j < nk) { const int a = klo + j; if (a >= lo && a <= hi) e = __expf(sr[j] - M); }
        sum += e;
        pr[j] = __float2half(e);
    }
    for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = sum;
    __syncthreads();
    if (threadIdx.x == 0) { float t = 0.f; for (int i = 0; i < static_cast<int>(blockDim.x) / 32; ++i) t += red[i]; rs[row] = t; }
    (void)Gq_rows;
}
// O [kvh][G*Bq][hd] (unnormalised) -> out [n][heads][hd], divided by the row sums
__global__ void k_att_out(const float* __restrict__ O, const float* __restrict__ rs, float* __restrict__ out, int n, int heads, int G, int hd, int Bq, int b) {
    const int tl = blockIdx.x, h = blockIdx.y;
    const int t = b * Bq + tl;
    if (t >= n) return;
    const int g = h / G, gi = h % G;
    const size_t row = (static_cast<size_t>(g) * G + gi) * Bq + tl;   // within the [kvh][G][Bq] rows of this block
    const float r = 1.f / fmaxf(rs[row], 1e-30f);
    const float* o = O + row * hd;
    float* d = out + (static_cast<size_t>(t) * heads + h) * hd;
    for (int i = threadIdx.x; i < hd; i += blockDim.x) d[i] = o[i] * r;
}

struct Ctx {
    cublasHandle_t h = nullptr;
    __half* w = nullptr; size_t wcap = 0;
    __half* x = nullptr; size_t xcap = 0;
    float* inv = nullptr; size_t icap = 0;
    char* att = nullptr; size_t attcap = 0;   // prompt attention scratch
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
void dequant_to(int type, const void* W, size_t n, OT* out, cudaStream_t s, const float* la = nullptr, const float* lb = nullptr, int r = 0, float ls = 0.f, int K = 1) {
    const uint8_t* w = static_cast<const uint8_t*>(W);
    if (la) {
        const int N = static_cast<int>(n / K);
        const dim3 grid((K + LORA_TK - 1) / LORA_TK, (N + LORA_TR - 1) / LORA_TR);
        const size_t sm = static_cast<size_t>(r) * LORA_TK * sizeof(float);
        switch (type) {
            case T_F32: k_dequant_lora<T_F32, OT><<<grid, 256, sm, s>>>(w, out, N, K, la, lb, r, ls); break;
            case T_F16: k_dequant_lora<T_F16, OT><<<grid, 256, sm, s>>>(w, out, N, K, la, lb, r, ls); break;
            case T_BF16: k_dequant_lora<T_BF16, OT><<<grid, 256, sm, s>>>(w, out, N, K, la, lb, r, ls); break;
            case T_Q8_0: k_dequant_lora<T_Q8_0, OT><<<grid, 256, sm, s>>>(w, out, N, K, la, lb, r, ls); break;
            case T_Q4_0: k_dequant_lora<T_Q4_0, OT><<<grid, 256, sm, s>>>(w, out, N, K, la, lb, r, ls); break;
            case T_Q4_K: k_dequant_lora<T_Q4_K, OT><<<grid, 256, sm, s>>>(w, out, N, K, la, lb, r, ls); break;
            case T_Q5_K: k_dequant_lora<T_Q5_K, OT><<<grid, 256, sm, s>>>(w, out, N, K, la, lb, r, ls); break;
            case T_Q6_K: k_dequant_lora<T_Q6_K, OT><<<grid, 256, sm, s>>>(w, out, N, K, la, lb, r, ls); break;
            default: break;
        }
        return;
    }
    const int blocks = static_cast<int>(std::min<size_t>((n / 8 + 255) / 256, 16384));
    switch (type) {
        case T_F32: k_dequant<T_F32, OT><<<blocks, 256, 0, s>>>(w, out, n, nullptr, nullptr, 0, 0.f, K); break;
        case T_F16: k_dequant<T_F16, OT><<<blocks, 256, 0, s>>>(w, out, n, nullptr, nullptr, 0, 0.f, K); break;
        case T_BF16: k_dequant<T_BF16, OT><<<blocks, 256, 0, s>>>(w, out, n, nullptr, nullptr, 0, 0.f, K); break;
        case T_Q8_0: k_dequant<T_Q8_0, OT><<<blocks, 256, 0, s>>>(w, out, n, nullptr, nullptr, 0, 0.f, K); break;
        case T_Q4_0: k_dequant<T_Q4_0, OT><<<blocks, 256, 0, s>>>(w, out, n, nullptr, nullptr, 0, 0.f, K); break;
        case T_Q4_K: k_dequant<T_Q4_K, OT><<<blocks, 256, 0, s>>>(w, out, n, nullptr, nullptr, 0, 0.f, K); break;
        case T_Q5_K: k_dequant<T_Q5_K, OT><<<blocks, 256, 0, s>>>(w, out, n, nullptr, nullptr, 0, 0.f, K); break;
        case T_Q6_K: k_dequant<T_Q6_K, OT><<<blocks, 256, 0, s>>>(w, out, n, nullptr, nullptr, 0, 0.f, K); break;
        default: break;
    }
}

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

bool launch_gemm(int type, const void* W, int N, int K, const float* xf, float* out, int ncols, cudaStream_t s, const LoraRef* lora, const ClipRef* clip) {
    if (env_off() || !xf || ncols < GEMM_MIN_COLS || !supported(type, K)) return false;
    const size_t welems = static_cast<size_t>(N) * K;
    if (welems > GEMM_MAX_WEIGHT_ELEMS) return false;
    if (lora && (lora->r > LORA_MAX_R || lora->r < 1 || K % 8 != 0)) return false;   // the caller then multiplies without the adapter and adds it on its own
    Ctx* c = ctx_for(s);
    if (!c) return false;
    static const bool ref32 = std::getenv("GEMMA_GEMM_FP32") != nullptr;   // debugging: exact fp32 product, the yardstick for the half-precision path
    if (ref32) {
        static float* wf = nullptr; static size_t wfcap = 0;
        if (!grow(wf, wfcap, welems)) return false;
        dequant_to<float>(type, W, welems, wf, s, lora ? lora->A : nullptr, lora ? lora->B : nullptr, lora ? lora->r : 0, lora ? lora->scale : 0.f, K);
        const float one = 1.f, zero = 0.f;
        cublasSetMathMode(c->h, CUBLAS_PEDANTIC_MATH);
        const cublasStatus_t st = cublasGemmEx(c->h, CUBLAS_OP_T, CUBLAS_OP_N, N, ncols, K, &one, wf, CUDA_R_32F, K, xf, CUDA_R_32F, K, &zero, out, CUDA_R_32F, N, CUBLAS_COMPUTE_32F_PEDANTIC,
                                               CUBLAS_GEMM_DEFAULT);
        cublasSetMathMode(c->h, CUBLAS_DEFAULT_MATH);
        return st == CUBLAS_STATUS_SUCCESS;
    }
    const bool direct = type == T_F16 && !lora;
    if (!direct && !grow(c->w, c->wcap, welems)) return false;
    if (!grow(c->x, c->xcap, static_cast<size_t>(ncols) * K) || !grow(c->inv, c->icap, static_cast<size_t>(ncols))) return false;
    const __half* wh = direct ? static_cast<const __half*>(W) : c->w;
    if (!direct) dequant_to<__half>(type, W, welems, c->w, s, lora ? lora->A : nullptr, lora ? lora->B : nullptr, lora ? lora->r : 0, lora ? lora->scale : 0.f, K);
    const float imin = clip ? clip->imin : -3.4e38f, imax = clip ? clip->imax : 3.4e38f, omin = clip ? clip->omin : -3.4e38f, omax = clip ? clip->omax : 3.4e38f;
    k_prep<<<ncols, 256, 0, s>>>(xf, c->x, c->inv, K, imin, imax);
    const float one = 1.f, zero = 0.f;
    const cublasStatus_t st = cublasGemmEx(c->h, CUBLAS_OP_T, CUBLAS_OP_N, N, ncols, K, &one, wh, CUDA_R_16F, K, c->x, CUDA_R_16F, K, &zero, out, CUDA_R_32F, N, CUBLAS_COMPUTE_32F,
                                           CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    if (st != CUBLAS_STATUS_SUCCESS) { fprintf(stderr, "strata-gemma: cublas gemm failed (%d), using the quantized kernels\n", static_cast<int>(st)); return false; }
    const size_t total = static_cast<size_t>(ncols) * N;
    k_rowscale<<<static_cast<int>(std::min<size_t>((total + 255) / 256, 8192)), 256, 0, s>>>(out, c->inv, N, total, omin, omax);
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


bool launch_attention_tc(const float* q, const __half* kc, const __half* vc, float* out, int n, int heads, int kvh, int hd, int cap, int window, float scale, int pos0, cudaStream_t s) {
    static const bool off = std::getenv("GEMMA_ATT_OLD") != nullptr;
    if (off || n < GEMM_MIN_COLS || kvh <= 0 || heads % kvh || hd % 8 || hd > 512) return false;
    Ctx* c = ctx_for(s);
    if (!c) return false;
    const int G = heads / kvh;
    // block of queries: the score matrices of one block stay under a fixed budget
    const size_t budget = size_t(32) << 20;   // score elements (fp32 scores + half probabilities)
    int Bq = std::min(n, 512);
    auto nk_max = [&](int bq) { return window > 0 ? static_cast<size_t>(window) + bq : static_cast<size_t>(pos0) + n; };
    while (Bq > 32 && static_cast<size_t>(heads) * Bq * ((nk_max(Bq) + 7) & ~size_t(7)) > budget) Bq /= 2;
    const int nblocks = (n + Bq - 1) / Bq;
    const size_t nkp_max = (nk_max(Bq) + 7) & ~size_t(7);
    const size_t rows = static_cast<size_t>(G) * Bq;                                   // rows of one key/value head and block
    const size_t q16n = static_cast<size_t>(kvh) * nblocks * rows * hd;
    const size_t selems = static_cast<size_t>(kvh) * rows * nkp_max;
    const size_t need = q16n * 2 + selems * 4 + selems * 2 + static_cast<size_t>(kvh) * rows * 4 + static_cast<size_t>(kvh) * rows * hd * 4 + 64;
    if (need > c->attcap) {
        if (c->att) cudaFree(c->att);
        c->att = nullptr; c->attcap = 0;
        if (cudaMalloc(&c->att, need) != cudaSuccess) { cudaGetLastError(); return false; }
        c->attcap = need;
    }
    char* b0 = c->att;
    __half* q16 = reinterpret_cast<__half*>(b0);
    float* S = reinterpret_cast<float*>(b0 + q16n * 2);
    __half* P = reinterpret_cast<__half*>(b0 + q16n * 2 + selems * 4);
    float* rs = reinterpret_cast<float*>(b0 + q16n * 2 + selems * 4 + selems * 2);
    float* O = rs + static_cast<size_t>(kvh) * rows;
    cudaMemsetAsync(q16, 0, q16n * 2, s);
    k_att_q16<<<static_cast<int>(std::min<size_t>((static_cast<size_t>(n) * heads * hd + 255) / 256, 8192)), 256, 0, s>>>(q, q16, n, heads, G, hd, Bq, nblocks);
    const float zero = 0.f, one = 1.f;
    for (int b = 0; b < nblocks; ++b) {
        const int q0 = b * Bq;
        const int pfirst = pos0 + q0, plast = pos0 + std::min(n, q0 + Bq) - 1;
        const int khi = plast + 1;
        const int klo = window > 0 ? std::max(0, pfirst - window + 1) : 0;
        const int nk = khi - klo, nkp = (nk + 7) & ~7;
        // the keys sit in slots position % cap: one run, or two when they wrap around the end of the cache
        const int slot0 = klo % cap;
        const int l1 = std::min(nk, cap - slot0), l2 = nk - l1;
        const __half* qb = q16 + static_cast<size_t>(b) * rows * hd;
        const long long qstride = static_cast<long long>(nblocks) * rows * hd;
        for (int seg = 0; seg < (l2 > 0 ? 2 : 1); ++seg) {
            const int len = seg == 0 ? l1 : l2, sl = seg == 0 ? slot0 : 0, col = seg == 0 ? 0 : l1;
            if (cublasGemmStridedBatchedEx(c->h, CUBLAS_OP_T, CUBLAS_OP_N, len, static_cast<int>(rows), hd, &scale, kc + static_cast<size_t>(sl) * hd, CUDA_R_16F, hd, static_cast<long long>(cap) * hd, qb, CUDA_R_16F, hd,
                                           qstride, &zero, S + col, CUDA_R_32F, nkp, static_cast<long long>(rows) * nkp, kvh, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP) != CUBLAS_STATUS_SUCCESS) return false;
        }
        k_att_softmax<<<static_cast<unsigned>(kvh * rows), 256, 0, s>>>(S, P, rs, nk, nkp, Bq, static_cast<int>(rows), pfirst, klo, window);
        for (int seg = 0; seg < (l2 > 0 ? 2 : 1); ++seg) {
            const int len = seg == 0 ? l1 : l2, sl = seg == 0 ? slot0 : 0, col = seg == 0 ? 0 : l1;
            const float beta = seg == 0 ? 0.f : 1.f;
            if (cublasGemmStridedBatchedEx(c->h, CUBLAS_OP_N, CUBLAS_OP_N, hd, static_cast<int>(rows), len, &one, vc + static_cast<size_t>(sl) * hd, CUDA_R_16F, hd, static_cast<long long>(cap) * hd, P + col, CUDA_R_16F,
                                           nkp, static_cast<long long>(rows) * nkp, &beta, O, CUDA_R_32F, hd, static_cast<long long>(rows) * hd, kvh, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP) != CUBLAS_STATUS_SUCCESS) return false;
        }
        k_att_out<<<dim3(Bq, heads), 128, 0, s>>>(O, rs, out, n, heads, G, hd, Bq, b);
    }
    return true;
}

}  // namespace strata::gemma
