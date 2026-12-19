#include "gemma_vision.hpp"

#include "gemma_gguf.hpp"
#include "gemma_kernels.cuh"
#include "gemma_gemm.hpp"
#include <cublas_v2.h>

#include <algorithm>
#include <mutex>
#include <condition_variable>
#include <thread>
#include <atomic>
#include <future>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cuda_runtime.h>
#include <map>

#define STB_IMAGE_IMPLEMENTATION
#define STBI_ONLY_JPEG
#define STBI_ONLY_PNG
#define STBI_ONLY_BMP
#define STBI_ONLY_GIF
#include "../../third_party/stb/stb_image.h"

namespace strata::gemma {

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { err = std::string("CUDA: ") + cudaGetErrorString(e_) + " at " #x; return false; } } while (0)

namespace {

__global__ void k_clamp(float* x, size_t n, float lo, float hi) {
    for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += static_cast<size_t>(gridDim.x) * blockDim.x) x[i] = fminf(fmaxf(x[i], lo), hi);
}
// 2-D rope of the tower: dims [0, hd/2) turn with the column, [hd/2, hd) with the row; inside each half the pair is (i, i + hd/4)
__global__ void k_vrope(float* x, int heads, int hd, const int* px, const int* py, const float* freqs) {
    const int t = blockIdx.x, h = blockIdx.y;
    float* v = x + (static_cast<size_t>(t) * heads + h) * hd;
    const int half = hd / 2, quarter = hd / 4;
    for (int i = threadIdx.x; i < quarter; i += blockDim.x) {
        for (int hf = 0; hf < 2; ++hf) {
            const float th = static_cast<float>(hf == 0 ? px[t] : py[t]) * freqs[i];
            const float sn = sinf(th), cs = cosf(th);
            float* b = v + hf * half;
            const float a0 = b[i], a1 = b[i + quarter];
            b[i] = a0 * cs - a1 * sn;
            b[i + quarter] = a0 * sn + a1 * cs;
        }
    }
}
// k, v [N][heads][hd] f32 -> half caches [heads][N][hd]
__global__ void k_tocache(const float* k, const float* v, int N, int heads, int hd, __half* kc, __half* vc) {
    const size_t total = static_cast<size_t>(N) * heads * hd;
    for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < total; i += static_cast<size_t>(gridDim.x) * blockDim.x) {
        const int d = static_cast<int>(i % hd);
        const int h = static_cast<int>((i / hd) % heads);
        const int t = static_cast<int>(i / (static_cast<size_t>(hd) * heads));
        const size_t o = (static_cast<size_t>(h) * N + t) * hd + d;
        kc[o] = __float2half(k[i]);
        vc[o] = __float2half(v[i]);
    }
}
__global__ void k_pool(const float* x, float* o, int groups, int dim, float scale) {
    const size_t total = static_cast<size_t>(groups) * dim;
    for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < total; i += static_cast<size_t>(gridDim.x) * blockDim.x) {
        const int g = static_cast<int>(i / dim), d = static_cast<int>(i % dim);
        float s = 0.f;
        for (int j = 0; j < 9; ++j) s += x[(static_cast<size_t>(g) * 9 + j) * dim + d];
        o[i] = s * scale;
    }
}

struct W { void* p = nullptr; int type = 0, N = 0, K = 0; };
struct Clip { float imin = -3.4e38f, imax = 3.4e38f, omin = -3.4e38f, omax = 3.4e38f; };
struct Block {
    W q, k, v, o, gate, up, down;
    Clip cq, ck, cv, co, cg, cu, cd;
    float *ln1 = nullptr, *ln2 = nullptr, *qn = nullptr, *kn = nullptr, *apn = nullptr, *fpn = nullptr;
};

float cubic(float x) {   // Catmull-Rom
    x = std::fabs(x);
    if (x < 1.f) return 1.5f * x * x * x - 2.5f * x * x + 1.f;
    if (x < 2.f) return -0.5f * x * x * x + 2.5f * x * x - 4.f * x + 2.f;
    return 0.f;
}
// attention on the tensor cores: q/k/v fp32 [N][E] -> fp16
__global__ void k_to_half3(const float* a, const float* b, const float* c, __half* ha, __half* hb, __half* hc, size_t n) {
    for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += static_cast<size_t>(gridDim.x) * blockDim.x) {
        ha[i] = __float2half(a[i]); hb[i] = __float2half(b[i]); hc[i] = __float2half(c[i]);
    }
}
// rows of S (fp32, length N): P = exp(S - max) as fp16 (largest entry 1), rs = the row sum
__global__ void k_softmax_rows(const float* __restrict__ S, __half* __restrict__ P, float* __restrict__ rs, int N) {
    const size_t row = blockIdx.x;
    const float* sr = S + row * N;
    __half* pr = P + row * N;
    float m = -INFINITY;
    for (int j = threadIdx.x; j < N; j += blockDim.x) m = fmaxf(m, sr[j]);
    __shared__ float red[32];
    for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = m;
    __syncthreads();
    float M = -INFINITY;
    for (int i = 0; i < static_cast<int>(blockDim.x) / 32; ++i) M = fmaxf(M, red[i]);
    __syncthreads();
    float sum = 0.f;
    for (int j = threadIdx.x; j < N; j += blockDim.x) { const float e = expf(sr[j] - M); sum += e; pr[j] = __float2half(e); }
    for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = sum;
    __syncthreads();
    if (threadIdx.x == 0) { float t = 0.f; for (int i = 0; i < static_cast<int>(blockDim.x) / 32; ++i) t += red[i]; rs[row] = t; }
}
// o[(i0 + i) * E + h * hd + d] /= rs[h * bq + i]
__global__ void k_div_rows(float* o, const float* rs, int bq, int heads, int hd, int E) {
    const int i = blockIdx.x, h = blockIdx.y;
    const float r = 1.f / rs[static_cast<size_t>(h) * bq + i];
    float* p = o + static_cast<size_t>(i) * E + h * hd;
    for (int d = threadIdx.x; d < hd; d += blockDim.x) p[d] *= r;
}

// separable bicubic resize with the filter widened when shrinking
void resize_rgb(const std::vector<uint8_t>& src, int sw, int sh, std::vector<uint8_t>& dst, int dw, int dh) {
    auto axis = [](int in, int out, std::vector<std::vector<std::pair<int, float>>>& taps) {
        taps.assign(static_cast<size_t>(out), {});
        const float scale = static_cast<float>(in) / out, f = std::max(scale, 1.f);
        for (int o = 0; o < out; ++o) {
            const float center = (o + 0.5f) * scale;
            const int lo = std::max(0, static_cast<int>(std::floor(center - 2.f * f + 0.5f))), hi = std::min(in, static_cast<int>(std::floor(center + 2.f * f + 0.5f)));
            float sum = 0.f;
            for (int i = lo; i < hi; ++i) { const float w = cubic((i + 0.5f - center) / f); if (w != 0.f) { taps[o].push_back({i, w}); sum += w; } }
            if (sum == 0.f) taps[o] = {{std::min(in - 1, static_cast<int>(center)), 1.f}}; else for (auto& t : taps[o]) t.second /= sum;
        }
    };
    std::vector<std::vector<std::pair<int, float>>> tx, ty;
    axis(sw, dw, tx);
    axis(sh, dh, ty);
    std::vector<float> mid(static_cast<size_t>(dw) * sh * 3);
    for (int y = 0; y < sh; ++y)
        for (int x = 0; x < dw; ++x)
            for (int c = 0; c < 3; ++c) {
                float s = 0.f;
                for (const auto& t : tx[x]) s += t.second * src[(static_cast<size_t>(y) * sw + t.first) * 3 + c];
                mid[(static_cast<size_t>(y) * dw + x) * 3 + c] = s;
            }
    dst.assign(static_cast<size_t>(dw) * dh * 3, 0);
    for (int y = 0; y < dh; ++y)
        for (int x = 0; x < dw; ++x)
            for (int c = 0; c < 3; ++c) {
                float s = 0.f;
                for (const auto& t : ty[y]) s += t.second * mid[(static_cast<size_t>(t.first) * dw + x) * 3 + c];
                dst[(static_cast<size_t>(y) * dw + x) * 3 + c] = static_cast<uint8_t>(std::min(255.f, std::max(0.f, std::nearbyint(s))));
            }
}

}  // namespace

struct VisionEncoder::Impl {
    std::unique_ptr<GgufFile> f;
    int device = 0, depth = 16, embd = 768, heads = 12, hd = 64, patch = 16, merge = 3, out_dim = 2560, ffn = 3072;
    int min_tokens = 70, max_tokens = 1120;
    float eps = 1e-6f;
    std::vector<void*> allocs;
    W patch_w, proj;
    std::vector<Block> blk;
    std::vector<float> pos_table;      // [2][table][embd]
    int table = 0;
    float* freqs = nullptr;
    std::vector<float> rows;           // encoded rows of the current prompt, row-major n_embd(LM) each
    // the pictures of the current prompt are encoded by worker threads while the prompt is being read
    std::vector<std::thread> workers;
    std::mutex mu;
    std::condition_variable cv;
    std::vector<char> pic_done;        // per picture
    std::vector<int> row_pic;          // per row: its picture
    double avg_ms = 0;                 // how long this card takes for a picture (last measure); 0: not known yet
    std::string werr;                  // first encoding error
    bool wfail = false;
    void join_workers() { for (auto& t : workers) if (t.joinable()) t.join(); workers.clear(); }
    cudaStream_t st = nullptr;

    bool up(const TensorInfo* t, W& w, std::string& err) {
        if (!t) { err = "mmproj tensor missing"; return false; }
        if (!type_supported(t->type)) { err = "mmproj tensor " + t->name + " has an unsupported type"; return false; }
        w.type = t->type; w.K = static_cast<int>(t->ne[0]); w.N = static_cast<int>(t->rows());
        if (t->type == T_BF16 && gemm_available()) {   // the tensor-core product wants half precision: convert once instead of on every picture
            std::vector<float> fl(t->elements());
            dequant_row(t->type, t->data, t->elements(), fl.data());
            std::vector<__half> hh(fl.size());
            for (size_t i = 0; i < fl.size(); ++i) hh[i] = __float2half(fl[i]);
            w.type = T_F16;
            CK(cudaMalloc(&w.p, hh.size() * 2));
            allocs.push_back(w.p);
            CK(cudaMemcpy(w.p, hh.data(), hh.size() * 2, cudaMemcpyHostToDevice));
            return true;
        }
        CK(cudaMalloc(&w.p, t->bytes));
        allocs.push_back(w.p);
        CK(cudaMemcpy(w.p, t->data, t->bytes, cudaMemcpyHostToDevice));
        return true;
    }
    bool upf(const std::string& name, float*& out, std::string& err) {
        const TensorInfo* t = f->tensor(name);
        if (!t) { err = "mmproj tensor " + name + " missing"; return false; }
        std::vector<float> h(t->elements());
        dequant_row(t->type, t->data, t->elements(), h.data());
        CK(cudaMalloc(&out, h.size() * 4));
        allocs.push_back(out);
        CK(cudaMemcpy(out, h.data(), h.size() * 4, cudaMemcpyHostToDevice));
        return true;
    }
    float scalar(const std::string& name, float dflt) {
        const TensorInfo* t = f->tensor(name);
        if (!t) return dflt;
        float v = dflt;
        dequant_row(t->type, t->data, 1, &v);
        return v;
    }
    Clip clip(const std::string& base) { Clip c; c.imin = scalar(base + ".input_min", c.imin); c.imax = scalar(base + ".input_max", c.imax); c.omin = scalar(base + ".output_min", c.omin); c.omax = scalar(base + ".output_max", c.omax); return c; }

    bool load(const std::string& path, std::string& err) {
        f = GgufFile::open(path, err);
        if (!f) return false;
        const std::string pt = f->str("clip.vision.projector_type", f->str("clip.projector_type"));
        if (pt != "gemma4v") { err = "the projector file is '" + pt + "', strata-gemma reads gemma4v"; return false; }
        depth = static_cast<int>(f->inum("clip.vision.block_count", 16));
        embd = static_cast<int>(f->inum("clip.vision.embedding_length", 768));
        heads = static_cast<int>(f->inum("clip.vision.attention.head_count", 12));
        hd = embd / heads;
        patch = static_cast<int>(f->inum("clip.vision.patch_size", 16));
        merge = static_cast<int>(f->inum("clip.vision.projector.scale_factor", 3));
        out_dim = static_cast<int>(f->inum("clip.vision.projection_dim", 2560));
        ffn = static_cast<int>(f->inum("clip.vision.feed_forward_length", 3072));
        eps = static_cast<float>(f->num("clip.vision.attention.layer_norm_epsilon", 1e-6));
        if (merge != 3 || hd != 64) { err = "unsupported tower geometry"; return false; }
        CK(cudaSetDevice(device));
        CK(cudaStreamCreate(&st));
        if (!up(f->tensor("v.patch_embd.weight"), patch_w, err) || !up(f->tensor("mm.input_projection.weight"), proj, err)) return false;
        const TensorInfo* pt2 = f->tensor("v.position_embd.weight");
        if (!pt2) { err = "v.position_embd.weight missing"; return false; }
        pos_table.resize(pt2->elements());
        dequant_row(pt2->type, pt2->data, pt2->elements(), pos_table.data());
        table = static_cast<int>(pt2->ne[1]);
        blk.resize(static_cast<size_t>(depth));
        for (int i = 0; i < depth; ++i) {
            const std::string p = "v.blk." + std::to_string(i) + ".";
            Block& b = blk[i];
            if (!up(f->tensor(p + "attn_q.weight"), b.q, err) || !up(f->tensor(p + "attn_k.weight"), b.k, err) || !up(f->tensor(p + "attn_v.weight"), b.v, err) || !up(f->tensor(p + "attn_out.weight"), b.o, err) ||
                !up(f->tensor(p + "ffn_gate.weight"), b.gate, err) || !up(f->tensor(p + "ffn_up.weight"), b.up, err) || !up(f->tensor(p + "ffn_down.weight"), b.down, err)) return false;
            if (!upf(p + "ln1.weight", b.ln1, err) || !upf(p + "ln2.weight", b.ln2, err) || !upf(p + "attn_q_norm.weight", b.qn, err) || !upf(p + "attn_k_norm.weight", b.kn, err) ||
                !upf(p + "attn_post_norm.weight", b.apn, err) || !upf(p + "ffn_post_norm.weight", b.fpn, err)) return false;
            b.cq = clip(p + "attn_q"); b.ck = clip(p + "attn_k"); b.cv = clip(p + "attn_v"); b.co = clip(p + "attn_out");
            b.cg = clip(p + "ffn_gate"); b.cu = clip(p + "ffn_up"); b.cd = clip(p + "ffn_down");
        }
        std::vector<float> fr(static_cast<size_t>(hd / 4));
        for (int i = 0; i < hd / 4; ++i) fr[i] = std::pow(100.f, -2.f * i / (hd / 2));
        CK(cudaMalloc(&freqs, fr.size() * 4));
        allocs.push_back(freqs);
        CK(cudaMemcpy(freqs, fr.data(), fr.size() * 4, cudaMemcpyHostToDevice));
        return true;
    }

    void target_size(int w, int h, int& tw, int& th) const {
        const int align = patch * merge;
        const double area = static_cast<double>(align) * align;
        const double min_px = min_tokens * area, max_px = std::max(min_tokens, max_tokens) * area;
        auto round_al = [&](double x) { return static_cast<int>(std::nearbyint(x / align)) * align; };
        int wb = round_al(w), hb = round_al(h);
        if (static_cast<double>(wb) * hb > max_px) {
            const double beta = std::sqrt(static_cast<double>(w) * h / max_px);
            wb = static_cast<int>(std::floor(w / beta / align)) * align;
            hb = static_cast<int>(std::floor(h / beta / align)) * align;
        } else if (static_cast<double>(wb) * hb < min_px) {
            const double beta = std::sqrt(min_px / (static_cast<double>(w) * h));
            wb = static_cast<int>(std::ceil(w * beta / align)) * align;
            hb = static_cast<int>(std::ceil(h * beta / align)) * align;
        }
        tw = std::max(wb, align); th = std::max(hb, align);
    }

    bool linear(const W& w, const Clip& c, const float* in, float* out, int n, float* scratch, std::string& err) {
        const ClipRef cr{c.imin, c.imax, c.omin, c.omax};
        if (launch_gemm(w.type, w.p, w.N, w.K, in, out, n, st, nullptr, &cr)) return true;   // the clamps are part of the tensor-core product
        const float* src = in;
        const bool cin = c.imin > -1e38f || c.imax < 1e38f;
        if (cin) {
            CK(cudaMemcpyAsync(scratch, in, static_cast<size_t>(n) * w.K * 4, cudaMemcpyDeviceToDevice, st));
            k_clamp<<<4096, 256, 0, st>>>(scratch, static_cast<size_t>(n) * w.K, c.imin, c.imax);
            src = scratch;
        }
        launch_mmvq(w.type, w.p, w.N, w.K, nullptr, src, out, n, st);
        if (c.omin > -1e38f || c.omax < 1e38f) k_clamp<<<4096, 256, 0, st>>>(out, static_cast<size_t>(n) * w.N, c.omin, c.omax);
        return true;
    }

    void release() {
        cudaSetDevice(device);
        for (void* a : allocs) cudaFree(a);
        allocs.clear();
        if (tc_buf) cudaFree(tc_buf);
        tc_buf = nullptr;
        if (st) cudaStreamDestroy(st);
        st = nullptr;
    }
    // scratch of the tensor-core attention, kept between pictures
    void* tc_buf = nullptr; size_t tc_cap = 0;
    // bidirectional attention of one picture (no mask, scale 1) with batched half-precision products and a fp32 softmax; false: use the scalar kernel
    bool attention_tc(const float* q, const float* k, const float* v, float* o, int N) {
        static const bool off = std::getenv("GEMMA_VIS_OLD") != nullptr;
        if (off || !gemm_available() || hd != 64) return false;
        cublasHandle_t h = static_cast<cublasHandle_t>(gemm_handle(st));
        if (!h) return false;
        const size_t E = static_cast<size_t>(embd), NE = static_cast<size_t>(N) * E;
        const size_t budget = size_t(64) << 20;                                          // score elements per chunk
        const int bq = static_cast<int>(std::max<size_t>(32, std::min<size_t>(N, budget / (static_cast<size_t>(heads) * N))));
        const size_t selems = static_cast<size_t>(heads) * bq * N;
        const size_t need = 3 * NE * 2 + selems * 4 + selems * 2 + static_cast<size_t>(heads) * bq * 4;
        if (need > tc_cap) {
            if (tc_buf) cudaFree(tc_buf);
            tc_buf = nullptr; tc_cap = 0;
            if (cudaMalloc(&tc_buf, need) != cudaSuccess) { cudaGetLastError(); return false; }
            tc_cap = need;
        }
        char* b = static_cast<char*>(tc_buf);
        __half *qh = reinterpret_cast<__half*>(b), *kh = qh + NE, *vh = kh + NE;
        float* S = reinterpret_cast<float*>(vh + NE);
        __half* P = reinterpret_cast<__half*>(S + selems);
        float* rs = reinterpret_cast<float*>(P + selems);
        k_to_half3<<<4096, 256, 0, st>>>(q, k, v, qh, kh, vh, NE);
        const float one = 1.f, zero = 0.f;
        for (int i0 = 0; i0 < N; i0 += bq) {
            const int nb = std::min(bq, N - i0);
            // S_h[i][j] = sum_d q[i0 + i][h*hd + d] * k[j][h*hd + d]   (column-major N x nb, ldc N)
            if (cublasGemmStridedBatchedEx(h, CUBLAS_OP_T, CUBLAS_OP_N, N, nb, hd, &one, kh, CUDA_R_16F, static_cast<int>(E), hd, qh + static_cast<size_t>(i0) * E, CUDA_R_16F, static_cast<int>(E), hd,
                                           &zero, S, CUDA_R_32F, N, static_cast<long long>(nb) * N, heads, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP) != CUBLAS_STATUS_SUCCESS) return false;
            k_softmax_rows<<<static_cast<unsigned>(heads) * nb, 256, 0, st>>>(S, P, rs, N);
            // O_h[i][d] = sum_j P[i][j] * v[j][h*hd + d]   (column-major hd x nb, ldc E)
            if (cublasGemmStridedBatchedEx(h, CUBLAS_OP_N, CUBLAS_OP_N, hd, nb, N, &one, vh, CUDA_R_16F, static_cast<int>(E), hd, P, CUDA_R_16F, N, static_cast<long long>(nb) * N, &zero,
                                           o + static_cast<size_t>(i0) * E, CUDA_R_32F, static_cast<int>(E), hd, heads, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP) != CUBLAS_STATUS_SUCCESS) return false;
            k_div_rows<<<dim3(nb, heads), 64, 0, st>>>(o + static_cast<size_t>(i0) * E, rs, nb, heads, hd, static_cast<int>(E));
        }
        return true;
    }

    // rgb: w x h (multiples of 48) -> rows [tokens x out_dim]
    bool encode(const uint8_t* rgb, int w, int h, std::vector<float>& out, std::string& err) {
        const int align = patch * merge;
        if (w % align || h % align || w <= 0 || h <= 0) { err = "picture size is not a multiple of " + std::to_string(align); return false; }
        const int gw = w / patch, gh = h / patch;
        const int N = gw * gh, E = embd, T = N / (merge * merge);
        if (gw > table || gh > table) { err = "picture larger than the position tables"; return false; }
        // host: patches in merge-group order, the positions and the patch coordinates
        std::vector<float> patches(static_cast<size_t>(N) * 3 * patch * patch), pos(static_cast<size_t>(N) * E);
        std::vector<int> px(static_cast<size_t>(N)), py(static_cast<size_t>(N));
        int row = 0;
        for (int by = 0; by < gh / merge; ++by)
            for (int bx = 0; bx < gw / merge; ++bx)
                for (int dy = 0; dy < merge; ++dy)
                    for (int dx = 0; dx < merge; ++dx, ++row) {
                        const int y0 = by * merge + dy, x0 = bx * merge + dx;
                        px[row] = x0; py[row] = y0;
                        float* d = &patches[static_cast<size_t>(row) * 3 * patch * patch];
                        for (int c = 0; c < 3; ++c)
                            for (int y = 0; y < patch; ++y)
                                for (int x = 0; x < patch; ++x) d[c * patch * patch + y * patch + x] = rgb[((static_cast<size_t>(y0) * patch + y) * w + static_cast<size_t>(x0) * patch + x) * 3 + c] / 255.f * 2.f - 1.f;
                        const float* ax = &pos_table[static_cast<size_t>(x0) * E];
                        const float* ay = &pos_table[(static_cast<size_t>(table) + y0) * E];
                        float* dp = &pos[static_cast<size_t>(row) * E];
                        for (int i = 0; i < E; ++i) dp[i] = ax[i] + ay[i];
                    }
        CK(cudaSetDevice(device));
        std::vector<void*> tmp;
        auto A = [&](size_t bytes) -> void* { void* p = nullptr; if (cudaMalloc(&p, bytes) != cudaSuccess) return nullptr; tmp.push_back(p); return p; };
        float *x = (float*)A(size_t(N) * E * 4), *xn = (float*)A(size_t(N) * E * 4), *q = (float*)A(size_t(N) * E * 4), *k = (float*)A(size_t(N) * E * 4), *v = (float*)A(size_t(N) * E * 4);
        float *o = (float*)A(size_t(N) * E * 4), *g = (float*)A(size_t(N) * ffn * 4), *u = (float*)A(size_t(N) * ffn * 4), *sc = (float*)A(size_t(N) * ffn * 4), *dp = (float*)A(size_t(N) * E * 4);
        __half *kc = (__half*)A(size_t(N) * E * 2), *vc = (__half*)A(size_t(N) * E * 2);
        float* part = (float*)A(size_t(N) * heads * (hd + 2) * 4);
        int *dpx = (int*)A(size_t(N) * 4), *dpy = (int*)A(size_t(N) * 4), *dpos = (int*)A(size_t(N) * 4);
        float* pooled = (float*)A(size_t(T) * E * 4);
        float* feat = (float*)A(size_t(T) * out_dim * 4);
        bool ok = x && xn && q && k && v && o && g && u && sc && dp && kc && vc && part && dpx && dpy && dpos && pooled && feat;
        if (!ok) { for (void* p : tmp) cudaFree(p); err = "out of memory for the picture tower"; return false; }
        auto done = [&](bool r) { cudaStreamSynchronize(st); for (void* p : tmp) cudaFree(p); return r; };
        cudaMemcpyAsync(dpx, px.data(), size_t(N) * 4, cudaMemcpyHostToDevice, st);
        cudaMemcpyAsync(dpy, py.data(), size_t(N) * 4, cudaMemcpyHostToDevice, st);
        std::vector<int> all(static_cast<size_t>(N), N - 1);
        cudaMemcpyAsync(dpos, all.data(), size_t(N) * 4, cudaMemcpyHostToDevice, st);
        cudaMemcpyAsync(xn, patches.data(), patches.size() * 4, cudaMemcpyHostToDevice, st);
        cudaMemcpyAsync(o, pos.data(), pos.size() * 4, cudaMemcpyHostToDevice, st);
        launch_mmvq(patch_w.type, patch_w.p, E, 3 * patch * patch, nullptr, xn, x, N, st);
        launch_add(x, o, size_t(N) * E, st);
        Clip none;
        for (int i = 0; i < depth; ++i) {
            Block& b = blk[i];
            launch_rms(x, b.ln1, nullptr, xn, N, E, eps, st);
            linear(b.q, b.cq, xn, q, N, sc, err); linear(b.k, b.ck, xn, k, N, sc, err); linear(b.v, b.cv, xn, v, N, sc, err);
            launch_rms(q, b.qn, nullptr, q, N * heads, hd, eps, st);
            launch_rms(k, b.kn, nullptr, k, N * heads, hd, eps, st);
            launch_rms(v, nullptr, nullptr, v, N * heads, hd, eps, st);
            k_vrope<<<dim3(N, heads), 32, 0, st>>>(q, heads, hd, dpx, dpy, freqs);
            k_vrope<<<dim3(N, heads), 32, 0, st>>>(k, heads, hd, dpx, dpy, freqs);
            if (!attention_tc(q, k, v, o, N)) {
                k_tocache<<<4096, 256, 0, st>>>(k, v, N, heads, hd, kc, vc);
                launch_attention(q, kc, vc, o, part, N, heads, heads, hd, N, 0, 1.0f, dpos, 1, st);
            }
            linear(b.o, b.co, o, dp, N, sc, err);
            launch_rms(dp, b.apn, x, x, N, E, eps, st);
            launch_rms(x, b.ln2, nullptr, xn, N, E, eps, st);
            linear(b.gate, b.cg, xn, g, N, sc, err); linear(b.up, b.cu, xn, u, N, sc, err);
            launch_geglu(g, u, g, size_t(N) * ffn, true, st);
            linear(b.down, b.cd, g, dp, N, sc, err);
            launch_rms(dp, b.fpn, x, x, N, E, eps, st);
        }
        k_pool<<<4096, 256, 0, st>>>(x, pooled, T, E, std::sqrt(static_cast<float>(E)) / 9.f);
        launch_rms(pooled, nullptr, nullptr, pooled, T, E, eps, st);
        launch_mmvq(proj.type, proj.p, out_dim, E, nullptr, pooled, feat, T, st);
        out.resize(static_cast<size_t>(T) * out_dim);
        cudaMemcpyAsync(out.data(), feat, out.size() * 4, cudaMemcpyDeviceToHost, st);
        const cudaError_t e = cudaStreamSynchronize(st);
        if (e != cudaSuccess) { err = std::string("CUDA: ") + cudaGetErrorString(e); return done(false); }
        return done(true);
    }

    bool decode(const std::string& path, std::vector<uint8_t>& rgb, int& w, int& h, std::string& err) {
        int n = 0;
        bool jpeg = false;
        if (FILE* fm = std::fopen(path.c_str(), "rb")) { unsigned char m[3] = {0, 0, 0}; jpeg = std::fread(m, 1, 3, fm) == 3 && m[0] == 0xFF && m[1] == 0xD8 && m[2] == 0xFF; std::fclose(fm); }
        if (jpeg) {   // a JPEG has no alpha channel: the decoder hands over RGB directly
            uint8_t* d3 = stbi_load(path.c_str(), &w, &h, &n, 3);
            if (!d3) { err = "cannot decode " + path; return false; }
            rgb.assign(d3, d3 + static_cast<size_t>(w) * h * 3);
            stbi_image_free(d3);
            return true;
        }
        uint8_t* d = stbi_load(path.c_str(), &w, &h, &n, 4);
        if (!d) { err = "cannot decode " + path; return false; }
        rgb.resize(static_cast<size_t>(w) * h * 3);
        for (size_t i = 0; i < static_cast<size_t>(w) * h; ++i) {   // transparent pixels become white
            const int a = d[4 * i + 3];
            for (int c = 0; c < 3; ++c) rgb[3 * i + c] = static_cast<uint8_t>((d[4 * i + c] * a + 255 * (255 - a) + 127) / 255);
        }
        stbi_image_free(d);
        return true;
    }
};

VisionEncoder::VisionEncoder() : p_(new Impl) {}
VisionEncoder::~VisionEncoder() {
    if (p_) p_->join_workers();
    if (p_) p_->release();
    for (auto& e : extra_) e->release();
}
int VisionEncoder::n_embd() const { return p_->out_dim; }

std::unique_ptr<VisionEncoder> VisionEncoder::create(const std::string& mmproj, int device, int min_tokens, int max_tokens, const std::vector<int>& helpers, std::string& err) {
    std::unique_ptr<VisionEncoder> v(new VisionEncoder());
    v->p_->device = device;
    if (min_tokens > 0) v->p_->min_tokens = min_tokens;
    if (max_tokens > 0) v->p_->max_tokens = max_tokens;
    if (!v->p_->load(mmproj, err)) return nullptr;
    for (const int d : helpers) {
        if (d == device) continue;
        auto h = std::make_unique<Impl>();
        h->device = d;
        if (min_tokens > 0) h->min_tokens = min_tokens;
        if (max_tokens > 0) h->max_tokens = max_tokens;
        std::string herr;
        if (!h->load(mmproj, herr)) { fprintf(stderr, "[vision] card %d cannot hold the picture tower (%s); it is left out\n", d, herr.c_str()); h->release(); continue; }
        v->extra_.push_back(std::move(h));
    }
    return v;
}
bool VisionEncoder::encode_rgb(const uint8_t* rgb, int w, int h, std::vector<float>& out, std::string& err) { return p_->encode(rgb, w, h, out, err); }
bool VisionEncoder::wait_row(int row, std::string& err) {
    Impl& s = *p_;
    std::unique_lock<std::mutex> lk(s.mu);
    const int k = row >= 0 && static_cast<size_t>(row) < s.row_pic.size() ? s.row_pic[row] : -1;
    if (k < 0) { err = "no such picture row"; return false; }
    s.cv.wait(lk, [&] { return s.pic_done[k] || s.wfail; });
    if (s.wfail) { err = s.werr; return false; }
    return true;
}
bool VisionEncoder::wait_all(std::string& err) {
    Impl& s = *p_;
    std::unique_lock<std::mutex> lk(s.mu);
    s.cv.wait(lk, [&] { return s.wfail || std::all_of(s.pic_done.begin(), s.pic_done.end(), [](char c) { return c != 0; }); });
    if (s.wfail) { err = s.werr; return false; }
    return true;
}
void VisionEncoder::copy_row(int row, float* dst) const { std::memcpy(dst, &p_->rows[static_cast<size_t>(row) * p_->out_dim], static_cast<size_t>(p_->out_dim) * 4); }

bool VisionEncoder::build_prompt(const std::vector<int>& ids, const std::vector<std::string>& files, int image_token, int begin_token, int end_token, PromptRows& out, std::string& err) {
    Impl& s = *p_;
    s.join_workers();   // the pictures of the last prompt, if their encoding was still going
    out.ids.clear(); out.counts.clear(); out.row_of.clear();
    const size_t pads = static_cast<size_t>(std::count(ids.begin(), ids.end(), image_token));
    if (pads > files.size()) { err = "more image placeholders than files"; return false; }
    // decoding and resizing run on the CPU, one thread per picture
    struct Prep { std::vector<uint8_t> small; int tw = 0, th = 0; std::string err; bool ok = false; double ms = 0; };
    std::vector<std::shared_future<Prep>> preps;
    preps.reserve(pads);
    for (size_t k = 0; k < pads; ++k) {
        const std::string path = files[k];
        Impl* sp = &s;
        preps.push_back(std::async(std::launch::async, [sp, path]() {
            Prep r;
            const auto t0 = std::chrono::steady_clock::now();
            std::vector<uint8_t> rgb;
            int w = 0, h = 0;
            if (!sp->decode(path, rgb, w, h, r.err)) return r;
            if (std::max(w, h) > 200 * std::min(w, h)) { r.err = "picture aspect ratio is too extreme"; return r; }
            sp->target_size(w, h, r.tw, r.th);
            if (r.tw != w || r.th != h) resize_rgb(rgb, w, h, r.small, r.tw, r.th); else r.small = std::move(rgb);
            r.ok = true;
            r.ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            return r;
        }).share());
    }
    // the size of every picture gives its number of rows, so the prompt can be laid out before any of them is encoded
    std::vector<int> counts(pads);
    for (size_t k = 0; k < pads; ++k) {
        const Prep& pr = preps[k].get();
        if (!pr.ok) { err = pr.err; for (auto& f : preps) f.wait(); return false; }
        counts[k] = (pr.tw / s.patch / s.merge) * (pr.th / s.patch / s.merge);
    }
    size_t total = 0;
    for (const int c : counts) total += static_cast<size_t>(c);
    {
        std::lock_guard<std::mutex> lk(s.mu);
        s.rows.assign(total * static_cast<size_t>(s.out_dim), 0.f);
        s.pic_done.assign(pads, 0);
        s.row_pic.assign(total, -1);
        s.wfail = false;
        s.werr.clear();
    }
    size_t next = 0, base = 0;
    for (size_t i = 0; i < ids.size(); ++i) {
        if (ids[i] != image_token) { out.ids.push_back(ids[i]); out.row_of.push_back(-1); continue; }
        const int n = counts[next];
        if (begin_token >= 0) { out.ids.push_back(begin_token); out.row_of.push_back(-1); }
        for (int r = 0; r < n; ++r) { out.ids.push_back(image_token); out.row_of.push_back(static_cast<int>(base) + r); s.row_pic[base + r] = static_cast<int>(next); }
        if (end_token >= 0) { out.ids.push_back(end_token); out.row_of.push_back(-1); }
        out.counts.push_back(n);
        base += static_cast<size_t>(n);
        ++next;
    }
    std::vector<size_t> row0(pads);
    { size_t b = 0; for (size_t k = 0; k < pads; ++k) { row0[k] = b; b += static_cast<size_t>(counts[k]); } }
    // the cards encode the pictures in order, each taking the next one when it is free: the helper cards if there are any (the card that reads the prompt
    // keeps its time for that), else this card
    static const bool trace = std::getenv("GEMMA_TRACE") != nullptr;
    std::vector<Impl*> cards;
    for (auto& e : extra_) cards.push_back(e.get());
    if (cards.empty()) cards.push_back(p_.get());
    // a card takes the next picture unless another card would finish it sooner (a card that is clocked down or busy is left out of the rest)
    struct Sched { std::mutex m; size_t next = 0; std::vector<double> busy_until; std::vector<char> alive; };
    auto sched = std::make_shared<Sched>();
    sched->busy_until.assign(cards.size(), 0.0);
    sched->alive.assign(cards.size(), 1);
    auto shared_preps = std::make_shared<std::vector<std::shared_future<Prep>>>(preps);
    auto shared_counts = std::make_shared<std::vector<int>>(counts);
    auto shared_row0 = std::make_shared<std::vector<size_t>>(row0);
    auto now_ms = [] { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count(); };
    for (size_t ci = 0; ci < cards.size(); ++ci) {
        Impl* card = cards[ci];
        s.workers.emplace_back([&s, card, ci, cards, sched, shared_preps, shared_counts, shared_row0, pads, now_ms]() {
            for (;;) {
                size_t k;
                {
                    std::lock_guard<std::mutex> lk(sched->m);
                    if (sched->next >= pads) return;
                    const double now = now_ms();
                    if (card->avg_ms > 0) {
                        const double mine = std::max(now, sched->busy_until[ci]) + card->avg_ms;
                        for (size_t o = 0; o < cards.size(); ++o)
                            if (o != ci && sched->alive[o] && cards[o]->avg_ms > 0 && std::max(now, sched->busy_until[o]) + cards[o]->avg_ms + 20.0 < mine) { sched->alive[ci] = 0; return; }   // another card is done with it sooner
                    }
                    k = sched->next++;
                    sched->busy_until[ci] = now + card->avg_ms;
                }
                {
                    std::lock_guard<std::mutex> lk(s.mu);
                    if (s.wfail) return;
                }
                const Prep& pr = (*shared_preps)[k].get();
                std::vector<float> feat;
                std::string e;
                const auto t0 = std::chrono::steady_clock::now();
                const bool ok = card->encode(pr.small.data(), pr.tw, pr.th, feat, e);
                const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
                { std::lock_guard<std::mutex> lk(sched->m); card->avg_ms = ms; sched->busy_until[ci] = now_ms(); }
                if (ok && static_cast<int>(feat.size() / s.out_dim) != (*shared_counts)[k]) { e = "the picture tower returned an unexpected number of rows"; }
                std::lock_guard<std::mutex> lk(s.mu);
                if (!ok || !e.empty()) { if (!s.wfail) { s.wfail = true; s.werr = e; } s.cv.notify_all(); return; }
                std::memcpy(&s.rows[(*shared_row0)[k] * s.out_dim], feat.data(), feat.size() * sizeof(float));
                s.pic_done[k] = 1;
                if (trace) fprintf(stderr, "[vision] picture %zu on card %d: %dx%d, decode+resize %.0f ms (own thread), encode %.0f ms\n", k + 1, card->device, pr.tw, pr.th, pr.ms, ms);
                s.cv.notify_all();
            }
        });
    }
    return true;
}

}  // namespace strata::gemma
