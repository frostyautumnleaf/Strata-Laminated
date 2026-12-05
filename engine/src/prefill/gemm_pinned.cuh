// src/prefill/gemm_pinned.cuh - STRATA_PF_PIN_GEMM=1 (off unless set): a token row's output from the dense prompt GEMMs
// does not depend on how many rows share the call.  cuBLAS picks its kernel, tiles and K split from the whole problem,
// T included; here one cublasLt algorithm is chosen per weight shape (type, N, K, ldx, ldy), at 512 rows and with the K
// reduction in one pass (split-K 1), and every width of that shape runs it.  A shape with no such algorithm keeps cuBLAS's
// own choice at every width (said once).  Ported from Basalt ed511041 and 789d6fac by Giveen (MIT, notices/BASALT-MIT.txt).
// The choice is per device: two different cards of a split may choose differently.
#pragma once

#include <cublasLt.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <mutex>
#include <tuple>
#include <utility>

namespace strata::prefill::pinned {

inline bool enabled() {
    static const bool on = [] { const char* v = std::getenv("STRATA_PF_PIN_GEMM"); return v != nullptr && v[0] == '1'; }();
    return on;
}

struct Plan {
    bool ok = false;
    size_t need_ws = 0;
    cublasLtHandle_t lt = nullptr;
    cublasLtMatmulDesc_t op = nullptr;
    cublasLtMatrixLayout_t a = nullptr;   // W
    cublasLtMatmulAlgo_t algo{};
    bool said_width = false;
    std::map<int64_t, std::pair<cublasLtMatrixLayout_t, cublasLtMatrixLayout_t>> xy;   // T -> (X, Y)
};

inline bool layouts(Plan& p, cudaDataType_t type, int64_t T, int64_t N, int64_t K, int64_t ldx, int64_t ldy,
                    std::pair<cublasLtMatrixLayout_t, cublasLtMatrixLayout_t>& out) {
    if (const auto it = p.xy.find(T); it != p.xy.end()) { out = it->second; return true; }
    cublasLtMatrixLayout_t x = nullptr, y = nullptr;
    if (cublasLtMatrixLayoutCreate(&x, type, (uint64_t) K, (uint64_t) T, ldx) != CUBLAS_STATUS_SUCCESS ||
        cublasLtMatrixLayoutCreate(&y, CUDA_R_32F, (uint64_t) N, (uint64_t) T, ldy) != CUBLAS_STATUS_SUCCESS)
        return false;
    out = p.xy.emplace(T, std::make_pair(x, y)).first->second;
    return true;
}

inline void choose(Plan& p, cublasLtHandle_t lt, cudaDataType_t type, int64_t N, int64_t K, int64_t ldx, int64_t ldy, size_t ws) {
    constexpr int64_t kPinT = 512;
    static const int64_t kProbe[] = {1, 7, 37, 64, 128, 300, 511, kPinT, 700, 1024, 2048, 4096};
    p.lt = lt;
    const cublasOperation_t ta = CUBLAS_OP_T, tb = CUBLAS_OP_N;
    if (cublasLtMatmulDescCreate(&p.op, CUBLAS_COMPUTE_32F, CUDA_R_32F) != CUBLAS_STATUS_SUCCESS ||
        cublasLtMatmulDescSetAttribute(p.op, CUBLASLT_MATMUL_DESC_TRANSA, &ta, sizeof ta) != CUBLAS_STATUS_SUCCESS ||
        cublasLtMatmulDescSetAttribute(p.op, CUBLASLT_MATMUL_DESC_TRANSB, &tb, sizeof tb) != CUBLAS_STATUS_SUCCESS ||
        cublasLtMatrixLayoutCreate(&p.a, type, (uint64_t) K, (uint64_t) N, K) != CUBLAS_STATUS_SUCCESS)
        return;
    std::pair<cublasLtMatrixLayout_t, cublasLtMatrixLayout_t> at;
    cublasLtMatmulPreference_t pref = nullptr;
    if (!layouts(p, type, kPinT, N, K, ldx, ldy, at) || cublasLtMatmulPreferenceCreate(&pref) != CUBLAS_STATUS_SUCCESS) return;
    cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws, sizeof ws);
    cublasLtMatmulHeuristicResult_t rs[16]{};
    int got = 0;
    bool found = false;
    if (cublasLtMatmulAlgoGetHeuristic(lt, p.op, p.a, at.first, at.second, at.second, pref, 16, rs, &got) == CUBLAS_STATUS_SUCCESS)
        for (int i = 0; i < got && !found; ++i) {
            int split = 0;
            size_t written = 0;
            if (rs[i].state == CUBLAS_STATUS_SUCCESS && rs[i].workspaceSize <= ws &&
                cublasLtMatmulAlgoConfigGetAttribute(&rs[i].algo, CUBLASLT_ALGO_CONFIG_SPLITK_NUM, &split, sizeof split,
                                                     &written) == CUBLAS_STATUS_SUCCESS && split == 1) {
                p.algo = rs[i].algo;
                p.need_ws = rs[i].workspaceSize;
                found = true;
            }
        }
    cublasLtMatmulPreferenceDestroy(pref);
    for (const int64_t t : kProbe) {   // valid at every width the prompt path produces
        if (!found) break;
        std::pair<cublasLtMatrixLayout_t, cublasLtMatrixLayout_t> xy;
        cublasLtMatmulHeuristicResult_t chk{};
        found = layouts(p, type, t, N, K, ldx, ldy, xy) &&
                cublasLtMatmulAlgoCheck(lt, p.op, p.a, xy.first, xy.second, xy.second, &p.algo, &chk) == CUBLAS_STATUS_SUCCESS;
    }
    p.ok = found;
}

/// Y[T, N] = X[T, K] . W[N, K]^T + beta Y through the shape's pinned algorithm.  false (nothing launched): the caller
/// runs its own cuBLAS call.
inline bool product(cudaDataType_t type, const void* X, const void* W, float* Y, int64_t T, int64_t N, int64_t K, int64_t ldx,
                    int64_t ldy, float beta, cudaStream_t stream, void* workspace, size_t ws_bytes) {
    static std::mutex mu;
    static std::map<std::tuple<int, int, int64_t, int64_t, int64_t, int64_t>, Plan> plans;
    static cublasLtHandle_t handles[64] = {};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return false;
    std::lock_guard<std::mutex> lock(mu);
    if (handles[dev] == nullptr && cublasLtCreate(&handles[dev]) != CUBLAS_STATUS_SUCCESS) return false;
    auto [it, made] = plans.try_emplace(std::make_tuple(dev, (int) type, N, K, ldx, ldy));
    Plan& p = it->second;
    if (made) {
        choose(p, handles[dev], type, N, K, ldx, ldy, ws_bytes);
        if (!p.ok)
            std::fprintf(stderr, "prefill gemm: STRATA_PF_PIN_GEMM: no one algorithm for a %lld x %lld product at every width: "
                                 "cuBLAS chooses (its bits may depend on the width)\n", (long long) N, (long long) K);
    }
    if (!p.ok || p.need_ws > ws_bytes) return false;
    std::pair<cublasLtMatrixLayout_t, cublasLtMatrixLayout_t> xy;
    cublasLtMatmulHeuristicResult_t chk{};
    if (!layouts(p, type, T, N, K, ldx, ldy, xy) ||
        cublasLtMatmulAlgoCheck(p.lt, p.op, p.a, xy.first, xy.second, xy.second, &p.algo, &chk) != CUBLAS_STATUS_SUCCESS) {
        if (!p.said_width) {
            p.said_width = true;
            std::fprintf(stderr, "prefill gemm: STRATA_PF_PIN_GEMM: the algorithm of a %lld x %lld product does not take %lld "
                                 "rows: cuBLAS chooses for that width\n", (long long) N, (long long) K, (long long) T);
        }
        return false;
    }
    const float alpha = 1.0f;
    return cublasLtMatmul(p.lt, p.op, &alpha, W, p.a, X, xy.first, &beta, Y, xy.second, Y, xy.second, &p.algo, workspace,
                          ws_bytes, stream) == CUBLAS_STATUS_SUCCESS;
}

}  // namespace strata::prefill::pinned
