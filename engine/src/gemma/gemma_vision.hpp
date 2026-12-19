// src/gemma/gemma_vision.hpp - the Gemma 4 picture tower (gemma4v: 16 blocks of 12 heads over 16x16 patches, 3x3 merge) on the GPU, and the host-side picture preparation.
#pragma once
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace strata::gemma {

// what the serve loop gets back for a prompt with pictures
struct PromptRows {
    std::vector<int> ids;      // the prompt with every placeholder expanded to <begin> + N x <image> + <end>
    std::vector<int> counts;   // rows (tokens) of each picture
    std::vector<int> row_of;   // per position of `ids`: the row of the picture it takes, or -1
};

class VisionEncoder {
public:
    // helpers: more cards that each hold a copy of the tower; the pictures of a prompt are encoded on all of them at once
    static std::unique_ptr<VisionEncoder> create(const std::string& mmproj, int device, int min_tokens, int max_tokens, const std::vector<int>& helpers, std::string& err);
    ~VisionEncoder();
    // decode the files, encode them, expand the placeholders of `ids`; the rows stay in this object until the next call
    bool build_prompt(const std::vector<int>& ids, const std::vector<std::string>& files, int image_token, int begin_token, int end_token, PromptRows& out, std::string& err);
    // build_prompt returns as soon as the pictures are decoded and their sizes are known; the cards go on encoding them while the caller reads the prompt.
    // wait_row blocks until the picture that owns `row` is encoded (false: encoding failed, err says why); wait_all until every picture is
    bool wait_row(int row, std::string& err);
    bool wait_all(std::string& err);
    void copy_row(int row, float* dst) const;
    // test hook: the features of an RGB picture (already a multiple of 48 on both sides), tokens x n_embd
    bool encode_rgb(const uint8_t* rgb, int w, int h, std::vector<float>& out, std::string& err);
    int n_embd() const;
private:
    VisionEncoder();
    struct Impl;
    std::unique_ptr<Impl> p_;
    std::vector<std::unique_ptr<Impl>> extra_;   // the towers on the helper cards
};

}  // namespace strata::gemma
