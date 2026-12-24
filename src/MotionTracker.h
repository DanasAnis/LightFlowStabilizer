#pragma once

#include "MathUtils.h"

#include <opencv2/core.hpp>

#include <cstdint>
#include <vector>

namespace lfstab {

struct FrameStepMotion {
    int frame{0};
    // Normalized centered step transforms mapping frame (t-1) -> frame (t):
    // Perspective: full 3x3 homography normalized with H(2,2)=1 (or det=1)
    cv::Matx33d H_persp{cv::Matx33d::eye()};
    // Similarity: dx, dy (normalized), dAngle (radians), dLogScale (ln(s))
    double simDx{0.0};
    double simDy{0.0};
    double simAngle{0.0};
    double simLogScale{0.0};
    // Translation: dx, dy (normalized)
    double transDx{0.0};
    double transDy{0.0};

    float inlierRatio{1.0f};
    uint16_t inlierCount{0};
    uint8_t flags{0}; // bit 0: scene cut, bit 1: persp fallback to sim

    static constexpr uint8_t kFlagCut = 1u << 0;
    static constexpr uint8_t kFlagPerspFallback = 1u << 1;

    cv::Matx33d stepMatrixForMode(StabilizeMode mode) const {
        if (flags & kFlagCut) return cv::Matx33d::eye();
        if (mode == StabilizeMode::Perspective && !(flags & kFlagPerspFallback)) {
            return H_persp;
        }
        if (mode == StabilizeMode::Translation) {
            return cv::Matx33d(
                1.0, 0.0, transDx,
                0.0, 1.0, transDy,
                0.0, 0.0, 1.0
            );
        }
        if (mode == StabilizeMode::TranslationHorizon) {
            // Pure 3-DOF rigid Euclidean motion: X/Y translation + Z-axis horizon roll ONLY
            // (scale locked strictly to 1.0, zero perspective/keystone warping!)
            const double c = std::cos(simAngle);
            const double sn = std::sin(simAngle);
            return cv::Matx33d(
                c, -sn, simDx,
                sn,  c, simDy,
                0.0, 0.0, 1.0
            );
        }
        // Similarity (4-DOF)
        const double s = std::exp(std::clamp(simLogScale, -0.35, 0.35));
        const double c = std::cos(simAngle) * s;
        const double sn = std::sin(simAngle) * s;
        return cv::Matx33d(
            c, -sn, simDx,
            sn,  c, simDy,
            0.0, 0.0, 1.0
        );
    }
};

struct AnalysisConfig {
    int proxyWidth{960};      // Fixed target width (640/960/1280) when proxyDivisor == 0
    int proxyDivisor{0};      // Relative scale divisor (1=Original, 2=1/2, 4=1/4, 8=1/8); 0 = fixed width
    int frameStep{1};         // 1 = every frame, 2 = 1/2 rate (every 2nd frame)
    uint8_t trackChoice{0};   // Exact Tracking dropdown choice index (0..7)
    double centerMask{0.0};   // 0.0..0.7 optional center exclusion fraction
    int gridCols{8};
    int gridRows{6};
    int maxFeaturesPerCell{12};

    int resolveProxyWidth(int srcWidth) const {
        if (srcWidth <= 0) return std::max(160, proxyWidth);
        if (proxyDivisor > 0) {
            return std::max(160, (srcWidth + proxyDivisor / 2) / proxyDivisor);
        }
        return std::max(160, std::min(proxyWidth, srcWidth));
    }
};

// Lightweight view over an OFX RGBA image buffer (8u, 16u, or 32f)
struct ImageView {
    cv::Mat mat;      // CV_8UC4, CV_16UC4, or CV_32FC4 (always positive stride)
    int width{0};
    int height{0};
    int bitDepth{8};  // 8, 16, or 32
    bool bottomUp{false};
    bool valid{false};
};

// Precomputed per-frame optical-flow payload built ONCE per frame so forward LK,
// backward LK, next-frame tracking, and keyframe anchor checks reuse the exact same
// image pyramid, Scharr derivatives, Shi-Tomasi features, and 32x18 MAD thumbnail.
struct PreparedFrameProxy {
    int frame{0};
    cv::Mat gray;                       // CLAHE-enhanced 8-bit luma proxy
    std::vector<cv::Mat> pyr;           // 5-level LK pyramid with precomputed derivatives
    std::vector<cv::Point2f> features;  // Bucketed Shi-Tomasi features (full-frame coverage)
    cv::Mat thumb32x18;                 // 32x18 thumbnail for instant scene-cut MAD
    uint64_t hash{0};
    bool valid{false};
};

class MotionTracker {
public:
    // Fast single-pass parallel downsample of 8u/16u/32f RGBA -> raw 8-bit canonical top-down luma
    // (without CLAHE, so the host decode thread can release clipGetImage immediately and offload
    // CLAHE + pyramid + feature detection to parallel worker threads).
    static cv::Mat buildRawLumaProxy(const ImageView& view, int targetWidth);

    // Convert any 8u/16u/32f RGBA frame into a CLAHE-enhanced 8-bit luma proxy
    // suitable for accurate optical flow across Rec.709, Log, and HDR footage.
    static cv::Mat buildLumaProxy(const ImageView& view, int targetWidth);

    // Prepare CLAHE + LK derivative pyramid + bucketed features + MAD thumbnail + hash ONCE per frame.
    // Set `alreadyEnhanced = true` if `lumaGray` already has CLAHE applied.
    static PreparedFrameProxy prepareFrameProxy(const cv::Mat& lumaGray,
                                                int frameIndex,
                                                const AnalysisConfig& cfg,
                                                bool alreadyEnhanced = false,
                                                bool runCellsSingleThreaded = false);

    // Fast 64-bit spatial content hash on a grayscale proxy (detects duplicate/static frames)
    static uint64_t computeProxyHash(const cv::Mat& gray);

    // High-speed motion estimation using prebuilt frame pyramids & features (zero redundant pyramid builds).
    static FrameStepMotion estimateStepPrepared(const PreparedFrameProxy& prev,
                                                const PreparedFrameProxy& curr,
                                                int frameIndex,
                                                const AnalysisConfig& cfg,
                                                const FrameStepMotion* prevStep = nullptr);

    // Estimate step motion mapping prevGray -> currGray in centered normalized coords.
    // Optional `prevStep` provides temporal continuity to prevent foreground-vs-background
    // RANSAC flip-flopping when a giant moving object (e.g. passing train) fills >65% of the frame.
    static FrameStepMotion estimateStep(const cv::Mat& prevGray,
                                        const cv::Mat& currGray,
                                        int frameIndex,
                                        const AnalysisConfig& cfg,
                                        const FrameStepMotion* prevStep = nullptr);
};

} // namespace lfstab
