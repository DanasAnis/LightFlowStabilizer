#pragma once

#include "FrameWarper.h"
#include "MathUtils.h"

#include <opencv2/core.hpp>

#include <memory>
#include <string>

namespace lfstab {

// Native NVIDIA CUDA GPU warper using the CUDA Driver API loaded dynamically via dlopen("libcuda.so.1").
// Zero CUDA Toolkit runtime dependency on end-user systems!
// Supports BOTH:
//  1) Zero-Copy OpenFX CUDA Render (host VRAM device pointers + host cudaStream_t) -> <0.5 ms 4K!
//  2) Pinned Multi-Stream Full-Duplex Async CUDA for CPU-buffered hosts (Lightworks playback/export)!
class GpuWarperCuda {
public:
    GpuWarperCuda();
    ~GpuWarperCuda();

    GpuWarperCuda(const GpuWarperCuda&) = delete;
    GpuWarperCuda& operator=(const GpuWarperCuda&) = delete;

    // Lazy initialization for standalone CPU-buffer CUDA context (thread-safe).
    bool initStandalone();

    // Zero-copy warp directly on host-provided CUDA device pointers (used when host sets
    // kOfxImageEffectPropCudaEnabled == 1). Does NOT call synchronize when hostStream != nullptr.
    bool warpDeviceBuffers(const void* srcDevPtr, int srcW, int srcH, int srcRowBytes,
                           void* dstDevPtr, int dstW, int dstH, int dstRowBytes,
                           int bitDepth,
                           const cv::Matx33d& invH_px,
                           const WarpRenderOptions& opts,
                           bool clampNegRgb,
                           void* hostCudaStream);

    // Synchronize hostCudaStream and copy a host-provided CUDA device buffer (VRAM) to/from
    // CPU memory on the host's active CUDA context (used for visual overlays or CPU fallback
    // when kOfxImageEffectPropCudaEnabled == 1 so VRAM pointers are never dereferenced on CPU).
    bool downloadDeviceBuffer(const void* devPtr, int width, int height, int devRowBytes,
                              int bitDepth, cv::Mat& outHostMat, void* hostCudaStream);
    bool uploadDeviceBuffer(const cv::Mat& hostMat, void* devPtr, int width, int height,
                            int devRowBytes, int bitDepth, void* hostCudaStream);

    // High-throughput pinned-memory multi-stream warp for CPU-buffered hosts (Lightworks).
    bool warpHostBuffers(const cv::Mat& srcMat,
                         cv::Mat& dstMat,
                         int bitDepth,
                         const cv::Matx33d& invH_px,
                         const WarpRenderOptions& opts,
                         bool clampNegRgb);

    std::string deviceName() const;
    bool isAvailable() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

GpuWarperCuda& sharedCudaWarper();

} // namespace lfstab
