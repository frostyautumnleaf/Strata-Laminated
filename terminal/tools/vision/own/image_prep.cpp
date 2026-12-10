// tools/vision/own/image_prep.cpp - see image_prep.h
//
// smart_resize, resize_bicubic and resize_pad_ceil are in image_resize.cpp.
#include "image_prep.h"
#include "par_rows.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>

#define STBI_NO_STDIO
#define STB_IMAGE_STATIC            // private to this file
#define STB_IMAGE_IMPLEMENTATION
#include "stb_image.h"

namespace strata_vit {

bool image_decode(const uint8_t* data, size_t n, ImageU8& out, std::string& err) {
    int nx = 0, ny = 0, nc = 0;
    if (n == 0 || n > 0x7FFFFFFFu) { err = "the picture is empty or too large"; return false; }
    unsigned char* px = stbi_load_from_memory(data, (int) n, &nx, &ny, &nc, 3);
    if (!px) { err = std::string("cannot decode the picture: ") + stbi_failure_reason(); return false; }
    out.w = nx;
    out.h = ny;
    out.rgb.assign(px, px + (size_t) nx * ny * 3);
    stbi_image_free(px);
    return true;
}

bool image_load_file(const std::string& path, ImageU8& out, std::string& err) {
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) { err = "cannot open " + path; return false; }
    std::vector<uint8_t> buf;
    uint8_t tmp[1 << 16];
    size_t k;
    while ((k = std::fread(tmp, 1, sizeof tmp, f)) > 0) buf.insert(buf.end(), tmp, tmp + k);
    std::fclose(f);
    return image_decode(buf.data(), buf.size(), out, err);
}

Size2 prepared_size(int w, int h, const VitGeometry& g, int min_tokens, int max_tokens) {
    const int patch_area = g.patch * g.patch * g.merge * g.merge;
    const int min_px = (min_tokens > 0 ? min_tokens : g.min_tokens) * patch_area;
    const int max_px = (max_tokens > 0 ? max_tokens : g.max_tokens) * patch_area;
    return smart_resize(w, h, g.align(), min_px, max_px);
}

// (v / 255 - mean) / std per channel, planar CHW float32.  The 256 values of each channel are worked out once, with the same expression, so every float is the one
// the per-pixel formula gives; rows run on several threads.
static void normalise(const ImageU8& r, const VitGeometry& g, std::vector<float>& chw) {
    const size_t n = (size_t) r.w * r.h;
    chw.resize(3 * n);
    float lut[3][256];
    for (int c = 0; c < 3; ++c)
        for (int v = 0; v < 256; ++v) lut[c][v] = ((float) v / 255.0f - g.mean[c]) / g.stdv[c];
    par_rows(r.h, (int64_t) n, [&](int y0, int y1) {
        for (int y = y0; y < y1; ++y) {
            const uint8_t* px = &r.rgb[(size_t) y * r.w * 3];
            float* d0 = &chw[(size_t) y * r.w];
            float* d1 = d0 + n;
            float* d2 = d1 + n;
            for (int x = 0; x < r.w; ++x) {
                d0[x] = lut[0][px[3 * x]];
                d1[x] = lut[1][px[3 * x + 1]];
                d2[x] = lut[2][px[3 * x + 2]];
            }
        }
    });
}

bool prepare_frames(const ImageU8& a, const ImageU8* b, const VitGeometry& g, PreparedImage& out, std::string& err) {
    auto ok = [](const ImageU8& p) { return p.w > 0 && p.h > 0 && p.rgb.size() == (size_t) p.w * p.h * 3; };
    if (!ok(a) || (b && !ok(*b))) { err = "the picture is empty"; return false; }
    const Size2 t = smart_resize(a.w, a.h, g.align(), 0, 0);
    if (t.w <= 0 || t.h <= 0) { err = "the picture has no usable size"; return false; }
    ImageU8 ra, rb;
    resize_pad_ceil(a, ra, t);
    out.w = t.w;
    out.h = t.h;
    normalise(ra, g, out.chw);
    out.chw2.clear();
    if (b) {
        resize_pad_ceil(*b, rb, t);
        normalise(rb, g, out.chw2);
    }
    return true;
}

bool prepare_image(const ImageU8& src, const VitGeometry& g, int min_tokens, int max_tokens, PreparedImage& out, std::string& err, ImageU8* resized) {
    if (src.w <= 0 || src.h <= 0 || src.rgb.size() != (size_t) src.w * src.h * 3) { err = "the picture is empty"; return false; }
    const Size2 t = prepared_size(src.w, src.h, g, min_tokens, max_tokens);
    if (t.w <= 0 || t.h <= 0) { err = "the picture has no usable size"; return false; }
    ImageU8 r;
    resize_pad_ceil(src, r, t);
    out.w = t.w;
    out.h = t.h;
    normalise(r, g, out.chw);
    if (resized) *resized = std::move(r);
    return true;
}

}  // namespace strata_vit
