#pragma once

#include "MathUtils.h"
#include "MotionTracker.h"
#include "PathSolver.h"

#include <string>

namespace lfstab {

enum class AccelMode : int {
    AutoGpu     = 0, // Zero-Copy CUDA/OpenGL -> Pinned Async CUDA -> Vulkan GPU -> Fast Multi-Core CPU
    ForceCuda   = 1, // Prefer NVIDIA CUDA GPU (falls back to Vulkan / CPU if unavailable)
    ForceVulkan = 2, // Prefer Vulkan Compute GPU (NVIDIA / AMD / Intel)
    ForceCpu    = 3  // Fast Multi-Core SIMD CPU only
};

struct WarpRenderOptions {
    ResampleQuality quality{ResampleQuality::Lanczos4};
    EdgeFillMode edgeFill{EdgeFillMode::Black};
    AccelMode accelMode{AccelMode::AutoGpu};
    double splitWipe{1.0};    // 0.0..1.0 (left = stabilized, right = original)
    bool showOverlay{false};
    std::string hudText;
};

class FrameWarper {
public:
    // High-precision RGBA warp preserving 32-bit float HDR, 16-bit, or 8-bit quality.
    // Automatically uses Vulkan Compute GPU (NVIDIA/AMD/Intel) when beneficial, or
    // our fast multi-core SIMD LUT CPU warper, with bit-exact passthrough on identity.
    // Sets outBackendUsed (if non-null) to e.g. "Vulkan (<GPU>)" or "CPU (Multi-Core)".
    static void renderFrame(const ImageView& src,
                            const ImageView& dst,
                            const SolvedFrame& solved,
                            const WarpRenderOptions& opts,
                            std::string* outBackendUsed = nullptr);

    // Bit-exact passthrough copy handling matching or mismatched row orientation.
    static void copyExact(const ImageView& src, const ImageView& dst);
};

} // namespace lfstab
