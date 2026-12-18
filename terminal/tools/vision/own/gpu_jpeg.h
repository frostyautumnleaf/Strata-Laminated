// tools/vision/own/gpu_jpeg.h - JPEG decoding on the GPU (NVIDIA nvJPEG), for the frames of a live video feed.
//
// The Huffman decoding (on the GPU: the GPU-hybrid backend, which spreads a picture with restart markers over many threads), the inverse DCT and the
// colour conversion all run on the device and the picture stays there: the tower builds its patch matrix from it (VitGpu::encode_device) and nothing of
// the frame touches the processor except the compressed bytes.  Built only with STRATA_VIT_NVJPEG (the CUDA reader, when nvJPEG is found); every other
// build, and any picture nvJPEG does not take, decodes with stb_image on the CPU as before.
#pragma once

#ifdef STRATA_VIT_NVJPEG

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>

namespace strata_vit {

struct GpuJpegImpl;

class GpuJpeg {
public:
    GpuJpeg();
    ~GpuJpeg();
    GpuJpeg(const GpuJpeg&) = delete;
    GpuJpeg& operator=(const GpuJpeg&) = delete;

    // False and `err` when nvJPEG cannot be used here (the reader then decodes on the CPU).
    bool init(std::string& err);
    // The size of the JPEG in `data` (header only).
    bool size(const uint8_t* data, size_t n, int& w, int& h, std::string& err);
    // Decode the JPEG to 8-bit interleaved RGB in the device buffer `d_rgb` (`pitch` bytes a row, at least w * 3); returns when the picture is complete.
    bool decode(const uint8_t* data, size_t n, uint8_t* d_rgb, size_t pitch, std::string& err);
    // "GPU Huffman decoding" or "CPU Huffman decoding": what the backend that took the pictures does (for the start-up line)
    const char* backend() const;

private:
    std::unique_ptr<GpuJpegImpl> impl_;
};

}  // namespace strata_vit

#endif
