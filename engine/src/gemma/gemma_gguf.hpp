// src/gemma/gemma_gguf.hpp - a small GGUF reader for strata-gemma (Gemma 4 and Muse-Glimmer files).
//
// Reads the header, the key/value table (scalars, and arrays of numbers; arrays of strings are skipped) and the tensor table, and maps the file
// read-only.  The tokenizer is not read here: the chat template and the tokenizer live on the Python side (serve/gemma_dialect.py, tools/gemma_tokenizer.py).
#pragma once
#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <vector>

namespace strata::gemma {

enum GType : int { T_F32 = 0, T_F16 = 1, T_Q4_0 = 2, T_Q8_0 = 8, T_Q4_K = 12, T_Q5_K = 13, T_Q6_K = 14, T_BF16 = 30 };

struct TensorInfo {
    std::string name;
    int type = 0;
    uint64_t ne[4] = {1, 1, 1, 1};   // ne[0] is the contiguous (row) dimension
    int n_dims = 0;
    uint64_t offset = 0;             // from the start of the data section
    uint64_t bytes = 0;
    const uint8_t* data = nullptr;   // into the mapping
    uint64_t rows() const { return ne[1] * ne[2] * ne[3]; }
    uint64_t row_bytes() const;
    uint64_t elements() const { return ne[0] * ne[1] * ne[2] * ne[3]; }
};

uint64_t type_row_bytes(int type, uint64_t n);   // bytes of n elements of a row
const char* type_name(int type);
bool type_supported(int type);

class GgufFile {
public:
    static std::unique_ptr<GgufFile> open(const std::string& path, std::string& err);
    ~GgufFile();
    bool has(const std::string& key) const { return nums_.count(key) || strs_.count(key) || arrs_.count(key); }
    double num(const std::string& key, double dflt) const;
    long inum(const std::string& key, long dflt) const { return static_cast<long>(num(key, static_cast<double>(dflt))); }
    std::string str(const std::string& key, const std::string& dflt = "") const;
    const std::vector<double>* arr(const std::string& key) const;
    const TensorInfo* tensor(const std::string& name) const;
    const std::vector<TensorInfo>& tensors() const { return tensors_; }
    const std::string& path() const { return path_; }
    uint64_t file_size() const { return size_; }
private:
    GgufFile() = default;
    std::string path_;
    uint64_t size_ = 0;
    void* map_ = nullptr;
    std::map<std::string, double> nums_;
    std::map<std::string, std::string> strs_;
    std::map<std::string, std::vector<double>> arrs_;
    std::vector<TensorInfo> tensors_;
    std::map<std::string, size_t> index_;
};

// host dequantization of rows (embedding gathers): out has n floats
void dequant_row(int type, const uint8_t* src, uint64_t n, float* out);

}  // namespace strata::gemma
