// tools/vision/own/par_rows.h - the picture preparation's row loops on a few threads (image_resize.cpp, image_prep.cpp).
//
// par_rows(n, work, fn) calls fn(begin, end) for disjoint ranges that together cover 0 .. n and returns when all are done.  `work` is the loop's size in
// elementary steps (pixels): below kParRowsMinWork it runs on the caller alone, so a small picture pays nothing.  Every range writes its own rows and reads
// only shared input, so the result is the one the single-threaded loop gives, bit for bit.  STRATA_VIT_PREP_THREADS (an integer, 1 = no threads) overrides the
// count, which is otherwise half the hardware threads, at most 8.
#pragma once

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <thread>
#include <vector>

namespace strata_vit {

constexpr int64_t kParRowsMinWork = 1 << 18;     // 262,144 pixels: a 512 x 512 picture is the smallest worth splitting

inline int par_rows_threads() {
    static const int n = [] {
        if (const char* e = std::getenv("STRATA_VIT_PREP_THREADS")) {
            const int v = std::atoi(e);
            if (v >= 1) return std::min(v, 64);
        }
        const unsigned hw = std::thread::hardware_concurrency();
        return (int) std::max(1u, std::min(8u, hw / 2));
    }();
    return n;
}

template <class Fn>
inline void par_rows(int n, int64_t work, Fn fn) {
    const int t = std::min(par_rows_threads(), n);
    if (t <= 1 || work < kParRowsMinWork) { fn(0, n); return; }
    std::vector<std::thread> pool;
    pool.reserve((size_t) t - 1);
    const int per = (n + t - 1) / t;
    for (int i = 1; i < t; ++i) {
        const int b = i * per, e = std::min(n, b + per);
        if (b < e) pool.emplace_back([=, &fn] { fn(b, e); });
    }
    fn(0, std::min(n, per));
    for (auto& th : pool) th.join();
}

}  // namespace strata_vit
