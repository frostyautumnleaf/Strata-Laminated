// tools/vision/own/gpu_jpeg.cu - see gpu_jpeg.h
#ifdef STRATA_VIT_NVJPEG
#include "gpu_jpeg.h"

#include <cuda_runtime.h>
#include <nvjpeg.h>

namespace strata_vit {

namespace {
const char* nv_status(nvjpegStatus_t s) {
    switch (s) {
        case NVJPEG_STATUS_SUCCESS: return "success";
        case NVJPEG_STATUS_NOT_INITIALIZED: return "not initialized";
        case NVJPEG_STATUS_INVALID_PARAMETER: return "invalid parameter";
        case NVJPEG_STATUS_BAD_JPEG: return "bad JPEG";
        case NVJPEG_STATUS_JPEG_NOT_SUPPORTED: return "JPEG not supported";
        case NVJPEG_STATUS_ALLOCATOR_FAILURE: return "allocator failure";
        case NVJPEG_STATUS_EXECUTION_FAILED: return "execution failed";
        case NVJPEG_STATUS_ARCH_MISMATCH: return "architecture mismatch";
        case NVJPEG_STATUS_INTERNAL_ERROR: return "internal error";
        case NVJPEG_STATUS_IMPLEMENTATION_NOT_SUPPORTED: return "implementation not supported";
        default: return "unknown status";
    }
}
}  // namespace

struct GpuJpegImpl {
    nvjpegHandle_t handle = nullptr;
    nvjpegJpegDecoder_t decoder = nullptr;
    nvjpegJpegState_t dstate = nullptr;
    nvjpegBufferPinned_t pinned = nullptr;
    nvjpegBufferDevice_t dev = nullptr;
    nvjpegJpegStream_t stream = nullptr;
    nvjpegDecodeParams_t params = nullptr;
    const char* backend = "CPU Huffman decoding";

    ~GpuJpegImpl() {
        if (params) nvjpegDecodeParamsDestroy(params);
        if (stream) nvjpegJpegStreamDestroy(stream);
        if (dstate) nvjpegJpegStateDestroy(dstate);
        if (dev) nvjpegBufferDeviceDestroy(dev);
        if (pinned) nvjpegBufferPinnedDestroy(pinned);
        if (decoder) nvjpegDecoderDestroy(decoder);
        if (handle) nvjpegDestroy(handle);
    }
};

GpuJpeg::GpuJpeg() : impl_(new GpuJpegImpl()) {}
GpuJpeg::~GpuJpeg() = default;
const char* GpuJpeg::backend() const { return impl_->backend; }

#define NV(call, what)                                                                  \
    do {                                                                                \
        const nvjpegStatus_t s_ = (call);                                               \
        if (s_ != NVJPEG_STATUS_SUCCESS) { err = std::string(what) + ": " + nv_status(s_); return false; } \
    } while (0)

bool GpuJpeg::init(std::string& err) {
    GpuJpegImpl& m = *impl_;
    NV(nvjpegCreateEx(NVJPEG_BACKEND_DEFAULT, nullptr, nullptr, 0, &m.handle), "nvJPEG start");
    NV(nvjpegJpegStreamCreate(m.handle, &m.stream), "nvJPEG stream");
    NV(nvjpegDecodeParamsCreate(m.handle, &m.params), "nvJPEG parameters");
    NV(nvjpegDecodeParamsSetOutputFormat(m.params, NVJPEG_OUTPUT_RGBI), "nvJPEG output format");
    NV(nvjpegBufferPinnedCreate(m.handle, nullptr, &m.pinned), "nvJPEG pinned buffer");
    NV(nvjpegBufferDeviceCreate(m.handle, nullptr, &m.dev), "nvJPEG device buffer");
    // the backend that does the Huffman decoding on the GPU; the CPU one when this card or this nvJPEG has no such backend
    nvjpegStatus_t s = nvjpegDecoderCreate(m.handle, NVJPEG_BACKEND_GPU_HYBRID, &m.decoder);
    if (s == NVJPEG_STATUS_SUCCESS) {
        m.backend = "GPU Huffman decoding";
    } else {
        NV(nvjpegDecoderCreate(m.handle, NVJPEG_BACKEND_HYBRID, &m.decoder), "nvJPEG decoder");
    }
    NV(nvjpegDecoderStateCreate(m.handle, m.decoder, &m.dstate), "nvJPEG decoder state");
    NV(nvjpegStateAttachPinnedBuffer(m.dstate, m.pinned), "nvJPEG pinned buffer");
    NV(nvjpegStateAttachDeviceBuffer(m.dstate, m.dev), "nvJPEG device buffer");
    return true;
}

bool GpuJpeg::size(const uint8_t* data, size_t n, int& w, int& h, std::string& err) {
    GpuJpegImpl& m = *impl_;
    if (n < 4 || data[0] != 0xFF || data[1] != 0xD8) { err = "not a JPEG"; return false; }
    NV(nvjpegJpegStreamParse(m.handle, data, n, 0, 0, m.stream), "nvJPEG header");
    unsigned int uw = 0, uh = 0;
    NV(nvjpegJpegStreamGetFrameDimensions(m.stream, &uw, &uh), "nvJPEG size");
    w = (int) uw;
    h = (int) uh;
    return w > 0 && h > 0;
}

bool GpuJpeg::decode(const uint8_t* data, size_t n, uint8_t* d_rgb, size_t pitch, std::string& err) {
    GpuJpegImpl& m = *impl_;
    // `size` parsed this stream a moment ago; parse again so that decode stands alone
    NV(nvjpegJpegStreamParse(m.handle, data, n, 0, 0, m.stream), "nvJPEG header");
    int supported = 1;
    NV(nvjpegDecoderJpegSupported(m.decoder, m.stream, m.params, &supported), "nvJPEG check");
    if (supported != 0) { err = "nvJPEG does not take this JPEG"; return false; }
    nvjpegImage_t img;
    for (int i = 0; i < NVJPEG_MAX_COMPONENT; ++i) { img.channel[i] = nullptr; img.pitch[i] = 0; }
    img.channel[0] = d_rgb;
    img.pitch[0] = pitch;
    NV(nvjpegDecodeJpeg(m.handle, m.decoder, m.dstate, m.stream, &img, m.params, nullptr), "nvJPEG decode");
    const cudaError_t e = cudaStreamSynchronize(nullptr);
    if (e != cudaSuccess) { err = std::string("nvJPEG decode: ") + cudaGetErrorString(e); (void) cudaGetLastError(); return false; }
    return true;
}

}  // namespace strata_vit
#endif
