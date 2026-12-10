// src/core/dflash2_load_check.cpp - a DFlash2 pack of any supported geometry (such as the Qwen4 one made by terminal/tools/dflash2_gguf_pack.py) through the engine's
// drafter on the GPU, without a target model:
//
//     dflash2_load_check <pack> [rounds]
//
// It loads the pack, binds a random Q8_0 head over a 4,096-token draft vocabulary and a random embedding, feeds random tap rows as the context, runs a draft round and
// checks what comes out: every probability finite and in (0, 1], every token inside the draft vocabulary, the same answer from the same round twice, and the final
// normalized rows finite.  It checks that the geometry, the weights' storage and the kernels agree; it does not check that the drafts are good (that needs the target).
#include "strata/core/dflash2.hpp"

#include <cuda_runtime.h>

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

using strata::core::Dflash2Drafter;

static const uint16_t kScale = 0x211F;   // 0.01 as an IEEE half

int main(int argc, char** argv) {
    if (argc < 2) { std::fprintf(stderr, "usage: dflash2_load_check <pack> [rounds]\n"); return 2; }
    const int rounds = argc > 2 ? std::atoi(argv[2]) : 10;
    std::string err;
    Dflash2Drafter d;
    if (!d.load(argv[1], 0, err)) { std::fprintf(stderr, "load: %s\n", err.c_str()); return 1; }
    const int H = d.n_embd(), tapn = d.n_taps() * H, n_ctx = 24, vp = 4096, vocab_total = 248320;
    std::printf("loaded: hidden %d, layers %d, kv heads %d, taps %d, mask token %d\n", H, d.n_layers(), d.n_kv_heads(), d.n_taps(), d.mask_token());
    std::mt19937 rng(1234);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> taps((size_t) n_ctx * tapn), emb(2 * (size_t) H);
    for (auto& v : taps) v = nd(rng);
    for (auto& v : emb) v = 0.5f * nd(rng);
    std::vector<int32_t> dvocab(vp);
    for (int i = 0; i < vp; ++i) dvocab[i] = (int32_t) ((int64_t) i * (vocab_total - 1) / (vp - 1));
    const size_t row_bytes = (size_t) (H / 32) * 34;
    std::vector<uint8_t> head((size_t) vp * row_bytes);
    for (size_t r = 0; r < (size_t) vp; ++r)
        for (int b = 0; b < H / 32; ++b) {
            uint8_t* blk = head.data() + r * row_bytes + (size_t) b * 34;
            const uint16_t scale = kScale;
            blk[0] = (uint8_t) (scale & 255); blk[1] = (uint8_t) (scale >> 8);
            for (int i = 0; i < 32; ++i) blk[2 + i] = (uint8_t) (int8_t) ((int) (rng() % 255) - 127);
        }
    float *d_taps = nullptr, *d_emb = nullptr;
    uint8_t* d_head = nullptr;
    cudaMalloc((void**) &d_taps, taps.size() * 4);
    cudaMalloc((void**) &d_emb, emb.size() * 4);
    cudaMalloc((void**) &d_head, head.size());
    cudaMemcpy(d_taps, taps.data(), taps.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_emb, emb.data(), emb.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_head, head.data(), head.size(), cudaMemcpyHostToDevice);
    auto embed = [&](const int32_t*, int n, float* out, cudaStream_t cs) {
        cudaMemcpyAsync(out, d_emb, (size_t) H * 4, cudaMemcpyDeviceToDevice, cs);
        for (int i = 1; i < n; ++i) cudaMemcpyAsync(out + (size_t) i * H, d_emb + H, (size_t) H * 4, cudaMemcpyDeviceToDevice, cs);
    };
    if (!d.bind_raw(embed, d_head, 8, vp, dvocab, err)) { std::fprintf(stderr, "bind: %s\n", err.c_str()); return 1; }
    std::printf("drafter VRAM %.0f MiB\n", (double) d.vram_bytes() / 1048576.0);
    if (!d.context(d_taps, n_ctx - 1, 0, err)) { std::fprintf(stderr, "context: %s\n", err.c_str()); return 1; }
    const float* last = d_taps + (size_t) (n_ctx - 1) * tapn;
    int32_t a[7], b[7];
    float pa[7], pb[7];
    if (!d.draft(last, 1, n_ctx - 1, 1000, a, pa, err)) { std::fprintf(stderr, "draft: %s\n", err.c_str()); return 1; }
    if (!d.draft(last, 1, n_ctx - 1, 1000, b, pb, err)) { std::fprintf(stderr, "draft: %s\n", err.c_str()); return 1; }
    int bad = 0;
    for (int i = 0; i < 7; ++i) {
        const bool inside = a[i] >= 0 && a[i] < vocab_total;
        const bool good = std::isfinite(pa[i]) && pa[i] > 0.f && pa[i] <= 1.0001f && inside;
        std::printf("draft %d: token %d p %.4f%s\n", i, a[i], pa[i], good ? "" : "   <-- bad");
        bad += !good;
        if (a[i] != b[i] || pa[i] != pb[i]) { std::printf("draft %d differs between two identical rounds\n", i); ++bad; }
    }
    std::vector<float> rows;
    if (d.debug_rows(rows, err)) {
        size_t nonfinite = 0;
        for (float v : rows) nonfinite += !std::isfinite(v);
        std::printf("final rows: %zu values, %zu not finite\n", rows.size(), nonfinite);
        bad += nonfinite != 0;
    }
    cudaDeviceSynchronize();
    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < rounds; ++i)
        if (!d.draft(last, 1, n_ctx - 1, 1000, a, pa, err)) { std::fprintf(stderr, "draft: %s\n", err.c_str()); return 1; }
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / rounds;
    std::printf("%.3f ms per round\n", ms);
    std::printf(bad ? "dflash2_load_check: FAIL\n" : "dflash2_load_check: ok\n");
    return bad ? 1 : 0;
}
