#pragma once

#include "MathUtils.h"
#include "MotionTracker.h"

#include <map>
#include <vector>

namespace lfstab {

struct SolveSettings {
    StabilizeMode mode{StabilizeMode::Perspective};
    PathSolverType solver{PathSolverType::CinematicL1};
    ZoomMode zoomMode{ZoomMode::AutoFixed};
    bool cameraLock{false};
    double smooth{0.35};        // 0.0 .. 1.0
    double strength{1.0};       // 0.0 .. 1.0
    double croppingRatio{0.50};  // 0.0 (max crop 50%) .. 1.0 (min crop 0%)
    double manualZoomPct{0.0};   // 0.0 .. 50.0 extra user zoom %
    double rollingShutter{0.0};  // 0.0 (off) .. 1.0 (CMOS rolling shutter jello compensation)
    double aspectRatio{16.0 / 9.0};
};

struct SolvedFrame {
    int frame{0};
    // Normalized inverse warp mapping stabilized output coords -> raw input coords
    // Already includes auto-zoom + manual zoom: H_inv_norm = C_t^{-1} * diag(1/z, 1/z, 1)
    cv::Matx33d invWarpNorm{cv::Matx33d::eye()};
    // Pure correction inverse C_t^{-1} without zoom (useful for diagnostics)
    cv::Matx33d invCorrNorm{cv::Matx33d::eye()};
    double appliedZoom{1.0};
    double requiredZoom{1.0};
    double dampingAlpha{1.0};
    bool isCut{false};
};

struct SolvedTrajectory {
    std::map<int, SolvedFrame> frames;
    double maxAppliedZoom{1.0};
    double avgInlierRatio{1.0};
    int segmentCount{0};
    int totalFrames{0};
};

class PathSolver {
public:
    // Solve optimal smooth stabilization path & auto-zoom for all analyzed frames.
    static SolvedTrajectory solve(const std::map<int, FrameStepMotion>& steps,
                                  const SolveSettings& settings);

    // Compute maximum allowed auto-zoom from Cropping Ratio [0..1]
    static double maxZoomFromCroppingRatio(double croppingRatio);
};

} // namespace lfstab
