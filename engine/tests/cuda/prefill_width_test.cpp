// tests/cuda/prefill_width_test.cpp - with STRATA_PF_PIN_GEMM=1 a token row's output from Gemm::bf16 / Gemm::f16 is the
// same bits at every width of the call.  After Basalt's test of the same name (Giveen, MIT).  Without the variable it
// only reports.  Exit 77: no CUDA device.
#include "strata/prefill/gemm.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

int main() {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
        std::printf("no CUDA device - skipped\n");
        return 77;
    }
    const char* env = std::getenv("STRATA_PF_PIN_GEMM");
    const bool pinned = env != nullptr && env[0] == '1';
    strata::prefill::Gemm gemm;
    std::string err;
    if (!gemm.init(nullptr, 1 << 20, err)) {
        std::fprintf(stderr, "prefill width: %s\n", err.c_str());
        return 1;
    }
    std::mt19937 rng(3);
    std::uniform_real_distribution<float> u(-1.f, 1.f);
    const struct { int N, K; } shapes[] = {{2048, 2048}, {640, 2048}, {512, 2048}, {2048, 512}, {256, 2048}};
    const int widest = 4096;
    int bad = 0;
    for (const bool bf16 : {true, false}) {
        for (const auto& s : shapes) {
            std::vector<uint16_t> w((size_t) s.K * s.N), x((size_t) s.K * widest);
            auto enc = [&](float v) -> uint16_t {
                uint32_t b;
                std::memcpy(&b, &v, 4);
                if (bf16) return (uint16_t) (b >> 16);
                const int e = (int) ((b >> 23) & 0xff) - 127 + 15;
                return e <= 0 ? 0 : (uint16_t) (((b >> 16) & 0x8000) | (e << 10) | ((b >> 13) & 0x3ff));
            };
            for (auto& v : w) v = enc(u(rng));
            for (auto& v : x) v = enc(u(rng));
            uint16_t *dw = nullptr, *dx = nullptr;
            float* dy = nullptr;
            if (cudaMalloc(&dw, w.size() * 2) || cudaMalloc(&dx, x.size() * 2) || cudaMalloc(&dy, (size_t) s.N * widest * 4)) return 1;
            cudaMemcpy(dw, w.data(), w.size() * 2, cudaMemcpyHostToDevice);
            cudaMemcpy(dx, x.data(), x.size() * 2, cudaMemcpyHostToDevice);
            auto run = [&](int T) {
                cudaMemset(dy, 0, (size_t) s.N * T * 4);
                if (bf16) gemm.bf16(dx, dw, dy, T, s.N, s.K);
                else gemm.f16(dx, dw, dy, T, s.N, s.K);
                std::vector<float> out((size_t) s.N * T);
                cudaMemcpy(out.data(), dy, out.size() * 4, cudaMemcpyDeviceToHost);
                return out;
            };
            const std::vector<float> ref = run(512);
            std::string differ;
            for (const int T : {2, 37, 64, 300, 511, 700, 1024, 3072, 4096}) {
                const std::vector<float> got = run(T);
                if (std::memcmp(got.data(), ref.data(), (size_t) s.N * std::min(T, 512) * 4) != 0) differ += " " + std::to_string(T);
            }
            std::printf("%s N=%d K=%d: %s%s\n", bf16 ? "BF16" : "FP16", s.N, s.K, differ.empty() ? "same bits at every width" : "differs at",
                        differ.c_str());
            bad += !differ.empty();
            cudaFree(dw);
            cudaFree(dx);
            cudaFree(dy);
        }
    }
    std::printf("prefill width (%s): %d of 10 shapes differ\n", pinned ? "STRATA_PF_PIN_GEMM=1" : "default", bad);
    return pinned && bad != 0;
}
