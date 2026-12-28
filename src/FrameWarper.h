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

enum class OverlayMode : int {
    Off                 = 0, // Clean video output (default)
    MotionGuide         = 1, // Top-left live-warped Motion Guide with playful Cartoon Red Shark (default when Overlay enabled)
    MotionGuideMinimal  = 2, // Top-left live-warped Motion Guide with sleek Minimal Shark silhouette
    DiagnosticsHud      = 3, // Safe-crop frame guide, center crosshair & text telemetry banner
    Both                = 4  // Cartoon Shark Motion Guide + Diagnostics HUD
};

struct WarpRenderOptions {
    ResampleQuality quality{ResampleQuality::Lanczos4};
    EdgeFillMode edgeFill{EdgeFillMode::Black};
    AccelMode accelMode{AccelMode::AutoGpu};
    double splitWipe{1.0};    // 0.0..1.0 (left = stabilized, right = original)
    OverlayMode overlayMode{OverlayMode::Off};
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

    // Composite selected Motion Guide / Diagnostics HUD overlay onto an already-rendered host frame.
    static void drawOverlay(const ImageView& dst,
                            const SolvedFrame& solved,
                            const WarpRenderOptions& opts);
};

} // namespace lfstab
