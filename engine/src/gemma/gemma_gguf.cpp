#include "gemma_gguf.hpp"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace strata::gemma {

static float h2f(uint16_t h) {
    const uint32_t s = (h >> 15) & 1, e = (h >> 10) & 31, m = h & 1023;
    float v;
    if (e == 0) v = std::ldexp(static_cast<float>(m), -24);
    else if (e == 31) v = m ? NAN : INFINITY;
    else v = std::ldexp(static_cast<float>(m | 1024), static_cast<int>(e) - 25);
    return s ? -v : v;
}
static float b2f(uint16_t b) { uint32_t u = static_cast<uint32_t>(b) << 16; float f; std::memcpy(&f, &u, 4); return f; }

uint64_t type_row_bytes(int type, uint64_t n) {
    switch (type) {
        case T_F32: return n * 4;
        case T_F16: case T_BF16: return n * 2;
        case T_Q4_0: return n / 32 * 18;
        case T_Q8_0: return n / 32 * 34;
        case T_Q4_K: return n / 256 * 144;
        case T_Q5_K: return n / 256 * 176;
        case T_Q6_K: return n / 256 * 210;
        default: return 0;
    }
}
const char* type_name(int type) {
    switch (type) {
        case T_F32: return "F32"; case T_F16: return "F16"; case T_BF16: return "BF16"; case T_Q4_0: return "Q4_0"; case T_Q8_0: return "Q8_0";
        case T_Q4_K: return "Q4_K"; case T_Q5_K: return "Q5_K"; case T_Q6_K: return "Q6_K"; default: return "?";
    }
}
bool type_supported(int type) { return type_row_bytes(type, 256) != 0; }
uint64_t TensorInfo::row_bytes() const { return type_row_bytes(type, ne[0]); }

namespace {
struct Rd {
    const uint8_t* p; const uint8_t* end; bool bad = false;
    template <class T> T get() { T v{}; if (p + sizeof(T) > end) { bad = true; return v; } std::memcpy(&v, p, sizeof(T)); p += sizeof(T); return v; }
    std::string str() { uint64_t n = get<uint64_t>(); if (bad || p + n > end) { bad = true; return {}; } std::string s(reinterpret_cast<const char*>(p), n); p += n; return s; }
};
}  // namespace

std::unique_ptr<GgufFile> GgufFile::open(const std::string& path, std::string& err) {
    const int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) { err = "cannot open " + path; return nullptr; }
    struct stat st{};
    fstat(fd, &st);
    void* m = mmap(nullptr, static_cast<size_t>(st.st_size), PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (m == MAP_FAILED) { err = "cannot map " + path; return nullptr; }
    std::unique_ptr<GgufFile> f(new GgufFile());
    f->path_ = path; f->size_ = static_cast<uint64_t>(st.st_size); f->map_ = m;
    madvise(m, f->size_, MADV_RANDOM);
    Rd r{static_cast<const uint8_t*>(m), static_cast<const uint8_t*>(m) + st.st_size};
    if (r.get<uint32_t>() != 0x46554747u) { err = "not a GGUF file"; return nullptr; }
    const uint32_t version = r.get<uint32_t>();
    if (version < 2 || version > 3) { err = "unsupported GGUF version"; return nullptr; }
    const uint64_t nt = r.get<uint64_t>(), nk = r.get<uint64_t>();
    // value reader: type codes of the GGUF spec
    struct V { static bool scalar(Rd& r, uint32_t t, double& out) {
        switch (t) {
            case 0: out = r.get<uint8_t>(); return true;   case 1: out = r.get<int8_t>(); return true;
            case 2: out = r.get<uint16_t>(); return true;  case 3: out = r.get<int16_t>(); return true;
            case 4: out = r.get<uint32_t>(); return true;  case 5: out = r.get<int32_t>(); return true;
            case 6: out = r.get<float>(); return true;     case 7: out = r.get<uint8_t>(); return true;
            case 10: out = static_cast<double>(r.get<uint64_t>()); return true; case 11: out = static_cast<double>(r.get<int64_t>()); return true;
            case 12: out = r.get<double>(); return true;
            default: return false;
        } } };
    for (uint64_t i = 0; i < nk && !r.bad; ++i) {
        const std::string key = r.str();
        const uint32_t t = r.get<uint32_t>();
        if (t == 8) { f->strs_[key] = r.str(); continue; }
        if (t == 9) {
            const uint32_t et = r.get<uint32_t>();
            const uint64_t n = r.get<uint64_t>();
            if (et == 8) { for (uint64_t k = 0; k < n && !r.bad; ++k) r.str(); continue; }
            std::vector<double> v;
            v.reserve(static_cast<size_t>(n));
            for (uint64_t k = 0; k < n && !r.bad; ++k) { double d = 0; if (!V::scalar(r, et, d)) { err = "bad array type in " + key; return nullptr; } v.push_back(d); }
            f->arrs_[key] = std::move(v);
            continue;
        }
        double d = 0;
        if (!V::scalar(r, t, d)) { err = "bad value type in " + key; return nullptr; }
        f->nums_[key] = d;
    }
    f->tensors_.resize(static_cast<size_t>(nt));
    for (uint64_t i = 0; i < nt && !r.bad; ++i) {
        TensorInfo& t = f->tensors_[static_cast<size_t>(i)];
        t.name = r.str();
        t.n_dims = static_cast<int>(r.get<uint32_t>());
        if (t.n_dims < 1 || t.n_dims > 4) { err = "bad tensor rank"; return nullptr; }
        for (int d = 0; d < t.n_dims; ++d) t.ne[d] = r.get<uint64_t>();
        t.type = static_cast<int>(r.get<uint32_t>());
        t.offset = r.get<uint64_t>();
    }
    if (r.bad) { err = "truncated GGUF header"; return nullptr; }
    uint64_t align = static_cast<uint64_t>(f->inum("general.alignment", 32));
    const uint64_t pos = static_cast<uint64_t>(r.p - static_cast<const uint8_t*>(m));
    const uint64_t base = (pos + align - 1) / align * align;
    for (size_t i = 0; i < f->tensors_.size(); ++i) {
        TensorInfo& t = f->tensors_[i];
        t.bytes = type_row_bytes(t.type, t.ne[0]) * t.rows();
        if (type_row_bytes(t.type, 256) == 0 && t.type != T_Q4_0) { /* unsupported type: left with bytes 0, the loader refuses it by name */ }
        t.data = static_cast<const uint8_t*>(m) + base + t.offset;
        if (base + t.offset + t.bytes > f->size_) { err = "tensor " + t.name + " runs past the end of the file"; return nullptr; }
        f->index_[t.name] = i;
    }
    return f;
}

GgufFile::~GgufFile() { if (map_) munmap(map_, static_cast<size_t>(size_)); }

double GgufFile::num(const std::string& key, double dflt) const { auto it = nums_.find(key); return it == nums_.end() ? dflt : it->second; }
std::string GgufFile::str(const std::string& key, const std::string& dflt) const { auto it = strs_.find(key); return it == strs_.end() ? dflt : it->second; }
const std::vector<double>* GgufFile::arr(const std::string& key) const { auto it = arrs_.find(key); return it == arrs_.end() ? nullptr : &it->second; }
const TensorInfo* GgufFile::tensor(const std::string& name) const { auto it = index_.find(name); return it == index_.end() ? nullptr : &tensors_[it->second]; }

static void k4_scale_min(int j, const uint8_t* q, uint8_t& d, uint8_t& m) {
    if (j < 4) { d = q[j] & 63; m = q[j + 4] & 63; }
    else { d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4); m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4); }
}

void dequant_row(int type, const uint8_t* s, uint64_t n, float* out) {
    switch (type) {
        case T_F32: std::memcpy(out, s, n * 4); return;
        case T_F16: for (uint64_t i = 0; i < n; ++i) { uint16_t h; std::memcpy(&h, s + 2 * i, 2); out[i] = h2f(h); } return;
        case T_BF16: for (uint64_t i = 0; i < n; ++i) { uint16_t h; std::memcpy(&h, s + 2 * i, 2); out[i] = b2f(h); } return;
        case T_Q8_0:
            for (uint64_t b = 0; b < n / 32; ++b) {
                uint16_t h; std::memcpy(&h, s + b * 34, 2);
                const float d = h2f(h);
                const int8_t* q = reinterpret_cast<const int8_t*>(s + b * 34 + 2);
                for (int i = 0; i < 32; ++i) out[b * 32 + i] = d * q[i];
            }
            return;
        case T_Q4_0:
            for (uint64_t b = 0; b < n / 32; ++b) {
                uint16_t h; std::memcpy(&h, s + b * 18, 2);
                const float d = h2f(h);
                const uint8_t* q = s + b * 18 + 2;
                for (int i = 0; i < 16; ++i) { out[b * 32 + i] = d * ((q[i] & 15) - 8); out[b * 32 + 16 + i] = d * ((q[i] >> 4) - 8); }
            }
            return;
        case T_Q4_K: case T_Q5_K:
            for (uint64_t b = 0; b < n / 256; ++b) {
                const bool k5 = type == T_Q5_K;
                const uint8_t* blk = s + b * (k5 ? 176 : 144);
                uint16_t h0, h1; std::memcpy(&h0, blk, 2); std::memcpy(&h1, blk + 2, 2);
                const float d = h2f(h0), dmin = h2f(h1);
                const uint8_t* sc = blk + 4;
                const uint8_t* qh = k5 ? blk + 16 : nullptr;
                const uint8_t* qs = blk + (k5 ? 48 : 16);
                for (int c = 0; c < 4; ++c) {
                    uint8_t d1, m1, d2, m2;
                    k4_scale_min(2 * c, sc, d1, m1); k4_scale_min(2 * c + 1, sc, d2, m2);
                    for (int l = 0; l < 32; ++l) {
                        int lo = qs[32 * c + l] & 15, hi = qs[32 * c + l] >> 4;
                        if (k5) { lo += ((qh[l] >> (2 * c)) & 1) << 4; hi += ((qh[l] >> (2 * c + 1)) & 1) << 4; }
                        out[b * 256 + 64 * c + l] = d * d1 * lo - dmin * m1;
                        out[b * 256 + 64 * c + 32 + l] = d * d2 * hi - dmin * m2;
                    }
                }
            }
            return;
        case T_Q6_K:
            for (uint64_t b = 0; b < n / 256; ++b) {
                const uint8_t* blk = s + b * 210;
                const uint8_t* ql = blk; const uint8_t* qh = blk + 128; const int8_t* sc = reinterpret_cast<const int8_t*>(blk + 192);
                uint16_t h; std::memcpy(&h, blk + 208, 2);
                const float d = h2f(h);
                float* y = out + b * 256;
                for (int hh = 0; hh < 2; ++hh) {
                    for (int l = 0; l < 32; ++l) {
                        const int is = l / 16;
                        const int q1 = ((ql[l] & 15) | (((qh[l] >> 0) & 3) << 4)) - 32;
                        const int q2 = ((ql[l + 32] & 15) | (((qh[l] >> 2) & 3) << 4)) - 32;
                        const int q3 = ((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
                        const int q4 = ((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
                        y[l] = d * sc[is] * q1; y[l + 32] = d * sc[is + 2] * q2; y[l + 64] = d * sc[is + 4] * q3; y[l + 96] = d * sc[is + 6] * q4;
                    }
                    y += 128; ql += 64; qh += 32; sc += 8;
                }
            }
            return;
        default: return;
    }
}

}  // namespace strata::gemma
