#pragma once

#include "FrameWarper.h"
#include "MathUtils.h"
#include "MotionTracker.h"
#include "PathSolver.h"

#include <memory>
#include <string>

namespace lfstab {

// Cross-vendor Vulkan 1.1+ Compute GPU warper (NVIDIA, AMD RADV, Intel ANV).
// Loaded dynamically via dlopen("libvulkan.so.1") so there is zero hard Vulkan link dependency.
// Skips software renderers (llvmpipe) automatically.
class GpuWarperVulkan {
public:
    GpuWarperVulkan();
    ~GpuWarperVulkan();

    GpuWarperVulkan(const GpuWarperVulkan&) = delete;
    GpuWarperVulkan& operator=(const GpuWarperVulkan&) = delete;

    // Lazy initialization (thread-safe). Returns true if a real hardware Vulkan GPU is ready.
    bool init();

    // Warp RGBA frame (32f, 16u, or 8u) on GPU using exact Lanczos-4, Bicubic, or Bilinear.
    // Returns true on success; returns false on any GPU error so caller falls back to CPU seamlessly.
    bool warpFrame(const cv::Mat& srcMat,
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

// Shared process-wide Vulkan warper singleton (avoids recreating Vulkan devices per clip/clone)
GpuWarperVulkan& sharedVulkanWarper();

} // namespace lfstab
