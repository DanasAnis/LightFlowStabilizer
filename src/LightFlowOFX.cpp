#include "FrameWarper.h"
#include "GpuWarperCuda.h"
#include "GpuWarperGL.h"
#include "GpuWarperVulkan.h"
#include "MathUtils.h"
#include "MotionTracker.h"
#include "PathSolver.h"
#include "ProgressUI.h"
#include "TrajectoryCodec.h"

#include "ofxCore.h"
#include "ofxGPURender.h"
#include "ofxImageEffect.h"
#include "ofxMemory.h"
#include "ofxMessage.h"
#include "ofxMultiThread.h"
#include "ofxParam.h"
#include "ofxProgress.h"
#include "ofxProperty.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <deque>
#include <fstream>
#include <iomanip>
#include <map>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

namespace {

using namespace lfstab;

constexpr const char* kPluginName       = "LightFlow Stabilizer";
constexpr const char* kPluginShortName  = "LightFlow";
constexpr const char* kPluginLongName   = "LightFlow Optical Flow Stabilizer";
constexpr const char* kPluginGrouping   = "Stabilize";
constexpr const char* kPluginIdentifier = "com.lightflow.OpticalFlowStabilizer";
constexpr int kPluginVersionMajor       = 1;
constexpr int kPluginVersionMinor       = 1;

// Parameter internal names
constexpr const char* kParamAnalyzeBtn     = "analyzeBtn";
constexpr const char* kParamResetBtn       = "resetBtn";
constexpr const char* kParamStatus         = "statusMsg";
constexpr const char* kParamMode           = "mode";
constexpr const char* kParamCameraLock     = "cameraLock";
constexpr const char* kParamZoomMode       = "zoomMode";
constexpr const char* kParamCroppingRatio  = "croppingRatio";
constexpr const char* kParamSmooth         = "smooth";
constexpr const char* kParamStrength       = "strength";
constexpr const char* kParamPathSolver     = "pathSolver";
constexpr const char* kParamResampleQual   = "resampleQuality";
constexpr const char* kParamAccelMode      = "accelMode";
constexpr const char* kParamEngineStatus   = "engineStatus";
constexpr const char* kParamManualZoom     = "manualZoom";
constexpr const char* kParamRollingShutter = "rollingShutter";
constexpr const char* kParamEdgeFill       = "edgeFill";
constexpr const char* kParamTrackQuality   = "trackQuality";
constexpr const char* kParamSplitWipe      = "splitWipe";
constexpr const char* kParamOverlayMode    = "overlayMode";
constexpr const char* kParamMotionData     = "motionData";
constexpr const char* kParamAnalysisRev    = "analysisRevision";
constexpr const char* kParamGroupAdvanced  = "groupAdvanced";

// Host suites
static OfxHost*               gHost          = nullptr;
static OfxImageEffectSuiteV1* gEffectSuite   = nullptr;
static OfxPropertySuiteV1*    gPropSuite     = nullptr;
static OfxParameterSuiteV1*   gParamSuite    = nullptr;
static OfxMemorySuiteV1*      gMemorySuite    = nullptr;
static OfxProgressSuiteV2*    gProgressSuite2 = nullptr;
static OfxProgressSuiteV1*    gProgressSuite  = nullptr;
static OfxImageEffectOpenGLRenderSuiteV1* gOpenGLSuite = nullptr;

// Secondary process-level cache keyed by (firstFrameHash, frameStart, frameEnd)
// Guarantees export clone instances can still find analyzed trajectories even if a host
// restricts paramSetValue inside render().
struct SharedCacheKey {
    int fStart{0};
    int fEnd{0};
    uint64_t anchorHash{0};
    bool operator==(const SharedCacheKey& o) const {
        return fStart == o.fStart && fEnd == o.fEnd && anchorHash == o.anchorHash;
    }
};

struct SharedCacheKeyHash {
    size_t operator()(const SharedCacheKey& k) const {
        size_t h = std::hash<uint64_t>{}(k.anchorHash);
        h ^= std::hash<int>{}(k.fStart) + 0x9e3779b9 + (h << 6) + (h >> 2);
        h ^= std::hash<int>{}(k.fEnd)   + 0x9e3779b9 + (h << 6) + (h >> 2);
        return h;
    }
};

static std::mutex gSharedCacheMutex;
static std::unordered_map<SharedCacheKey, TrajectoryBlob, SharedCacheKeyHash> gSharedCache;
static uint64_t gSharedCacheGen = 0;

struct SolveCacheKey {
    uint64_t trajectoryVersion{0};
    int mode{0};
    int solver{0};
    int zoomMode{0};
    bool cameraLock{false};
    int smoothMilli{0};
    int strengthMilli{0};
    int cropMilli{0};
    int rollingShutterMilli{0};
    int aspectMilli{0};

    bool operator==(const SolveCacheKey& o) const {
        return trajectoryVersion == o.trajectoryVersion &&
               mode == o.mode &&
               solver == o.solver &&
               zoomMode == o.zoomMode &&
               cameraLock == o.cameraLock &&
               smoothMilli == o.smoothMilli &&
               strengthMilli == o.strengthMilli &&
               cropMilli == o.cropMilli &&
               rollingShutterMilli == o.rollingShutterMilli &&
               aspectMilli == o.aspectMilli;
    }
};

// Apply Manual Zoom (%) directly to a single solved frame in O(1) without re-solving the clip.
// Mathematically identical to PathSolver's manualZoom multiplication, but executes in ~100 ns
// so interactive slider drags never stall the render thread or trigger full-clip re-solves.
inline void applyManualZoomToFrame(SolvedFrame& sf, double manualZoomPct) {
    const double mZoom = 1.0 + std::max(0.0, manualZoomPct) / 100.0;
    if (mZoom <= 1.000001) return;
    const double invMZ = 1.0 / mZoom;
    sf.appliedZoom *= mZoom;
    const cv::Matx33d invZoomMat(
        invMZ, 0.0, 0.0,
        0.0, invMZ, 0.0,
        0.0, 0.0, 1.0
    );
    sf.invWarpNorm = normalizeH22(sf.invWarpNorm * invZoomMat);
}

struct PluginInstanceData {
    std::mutex mtx;

    // Analyzed motion data
    TrajectoryBlob blob;
    std::string lastDecodedPayload;
    int lastDecodedRev{-1};
    uint64_t trajectoryVersion{0};
    bool hasMotion{false};
    bool dirtyMotionParam{false};
    bool pendingRenderAnalysis{false};
    uint64_t checkedCacheGen{0};

    // Streaming fallback (if a host refuses random temporal clipGetImage)
    bool streamingMode{false};
    int lastStreamFrame{-999999};
    uint64_t lastStreamHash{0};
    cv::Mat lastStreamGray;

    // Cached solved trajectory (re-solved in <2ms only when parameters change)
    SolveCacheKey lastSolveKey{};
    bool hasSolved{false};
    SolvedTrajectory solved;

    // Last analyzed clip range / status / active acceleration engine readout
    int analyzedStart{0};
    int analyzedEnd{0};
    std::string statusText{"Not analyzed - Click Stabilize"};
    std::string lastBackend{};
    std::string engineText{"Auto (Ready)"};
    bool dirtyEngineParam{false};

    // Zero-copy OpenFX OpenGL GPU warper (bound to host GL context)
    GpuWarperGL glWarper;
};

// Wrap an OpenFX image handle into an ImageView without copying pixel memory
ImageView wrapOfxImage(OfxPropertySetHandle img) {
    ImageView view;
    if (!img || !gPropSuite) return view;

    void* ptr = nullptr;
    int bounds[4] = {0, 0, 0, 0};
    int rowBytes = 0;
    char* depthStr = nullptr;

    if (gPropSuite->propGetPointer(img, kOfxImagePropData, 0, &ptr) != kOfxStatOK || !ptr) {
        return view;
    }
    if (gPropSuite->propGetIntN(img, kOfxImagePropBounds, 4, bounds) != kOfxStatOK) {
        return view;
    }
    if (gPropSuite->propGetInt(img, kOfxImagePropRowBytes, 0, &rowBytes) != kOfxStatOK || rowBytes == 0) {
        return view;
    }
    gPropSuite->propGetString(img, kOfxImageEffectPropPixelDepth, 0, &depthStr);

    const int w = bounds[2] - bounds[0];
    const int h = bounds[3] - bounds[1];
    if (w <= 0 || h <= 0) return view;

    int bitDepth = 8;
    int cvType = CV_8UC4;
    if (depthStr && std::strcmp(depthStr, kOfxBitDepthFloat) == 0) {
        bitDepth = 32;
        cvType = CV_32FC4;
    } else if (depthStr && std::strcmp(depthStr, kOfxBitDepthShort) == 0) {
        bitDepth = 16;
        cvType = CV_16UC4;
    }

    uint8_t* base = static_cast<uint8_t*>(ptr);
    const size_t absStride = static_cast<size_t>(std::abs(rowBytes));
    bool bottomUp = false;
    if (rowBytes < 0) {
        bottomUp = true;
        base -= static_cast<ptrdiff_t>(h - 1) * static_cast<ptrdiff_t>(absStride);
    }

    view.mat = cv::Mat(h, w, cvType, base, absStride);
    view.width = w;
    view.height = h;
    view.bitDepth = bitDepth;
    view.bottomUp = bottomUp;
    view.valid = true;
    return view;
}

PluginInstanceData* getInstanceData(OfxImageEffectHandle instance) {
    if (!instance || !gEffectSuite || !gPropSuite) return nullptr;
    OfxPropertySetHandle effProps = nullptr;
    if (gEffectSuite->getPropertySet(instance, &effProps) != kOfxStatOK || !effProps) return nullptr;
    void* ptr = nullptr;
    gPropSuite->propGetPointer(effProps, kOfxPropInstanceData, 0, &ptr);
    return static_cast<PluginInstanceData*>(ptr);
}

int getIntParam(OfxParamSetHandle pSet, const char* name, double time, int defVal) {
    OfxParamHandle h = nullptr;
    if (gParamSuite->paramGetHandle(pSet, name, &h, nullptr) != kOfxStatOK || !h) return defVal;
    int v = defVal;
    if (gParamSuite->paramGetValueAtTime(h, time, &v) != kOfxStatOK) {
        gParamSuite->paramGetValue(h, &v);
    }
    return v;
}

double getDoubleParam(OfxParamSetHandle pSet, const char* name, double time, double defVal) {
    OfxParamHandle h = nullptr;
    if (gParamSuite->paramGetHandle(pSet, name, &h, nullptr) != kOfxStatOK || !h) return defVal;
    double v = defVal;
    if (gParamSuite->paramGetValueAtTime(h, time, &v) != kOfxStatOK) {
        gParamSuite->paramGetValue(h, &v);
    }
    return v;
}

std::string getStringParam(OfxParamSetHandle pSet, const char* name) {
    OfxParamHandle h = nullptr;
    if (gParamSuite->paramGetHandle(pSet, name, &h, nullptr) != kOfxStatOK || !h) return {};
    char* s = nullptr;
    if (gParamSuite->paramGetValue(h, &s) == kOfxStatOK && s) {
        return std::string(s);
    }
    return {};
}

// Scoped OpenFX parameter edit block (safely handles hosts without paramEditBegin/End)
struct ScopedParamEdit {
    OfxParamSetHandle pSet{nullptr};
    bool active{false};
    ScopedParamEdit(OfxParamSetHandle ps, const char* name) : pSet(ps) {
        if (pSet && gParamSuite && gParamSuite->paramEditBegin && gParamSuite->paramEditEnd) {
            active = (gParamSuite->paramEditBegin(pSet, name) == kOfxStatOK);
        }
    }
    ~ScopedParamEdit() {
        if (active && pSet && gParamSuite && gParamSuite->paramEditEnd) {
            gParamSuite->paramEditEnd(pSet);
        }
    }
};

void setStringParamSafe(OfxParamSetHandle pSet, const char* name, const std::string& val) {
    OfxParamHandle h = nullptr;
    if (gParamSuite->paramGetHandle(pSet, name, &h, nullptr) == kOfxStatOK && h) {
        gParamSuite->paramSetValue(h, val.c_str());
    }
}

int bumpRevisionParam(OfxParamSetHandle pSet) {
    OfxParamHandle h = nullptr;
    if (gParamSuite->paramGetHandle(pSet, kParamAnalysisRev, &h, nullptr) == kOfxStatOK && h) {
        int rev = 0;
        gParamSuite->paramGetValue(h, &rev);
        const int nextRev = rev + 1;
        gParamSuite->paramSetValue(h, nextRev);
        return nextRev;
    }
    return -1;
}

const char* trackModeLabel(uint8_t choice) {
    switch (choice) {
        case 0: return "1/1 size";
        case 1: return "1/2 size";
        case 2: return "1/4 size";
        // Backward-compatible labels for projects saved by v1.2.4 A/B builds
        case 4: return "1/1 size";
        case 5: return "1/2 size";
        case 6: return "1/4 size";
        case 7: return "1/8 size";
        default: return "1/2 size";
    }
}

AnalysisConfig makeAnalysisConfig(int choice) {
    const int c = std::clamp(choice, 0, 2);
    AnalysisConfig cfg;
    cfg.trackChoice = static_cast<uint8_t>(c);
    cfg.centerMask  = 0.0;
    cfg.proxyWidth  = 0;
    cfg.frameStep   = 1;
    switch (c) {
        case 0: cfg.proxyDivisor = 1; break; // 1/1 size
        case 1: cfg.proxyDivisor = 2; break; // 1/2 size (default)
        case 2: cfg.proxyDivisor = 4; break; // 1/4 size
        default: cfg.proxyDivisor = 2; break;
    }
    return cfg;
}

// Compute exact matrix square root X (X * X = H) for a near-identity 3x3 homography via
// Newton iteration starting from a clean similarity half-step (converges to <1e-13 in 4 steps).
cv::Matx33d homographySqrtSafe(const cv::Matx33d& H, const cv::Matx33d& fallbackHalf) {
    double detH = cv::determinant(H);
    if (!std::isfinite(detH) || detH <= 0.1) return fallbackHalf;
    cv::Matx33d X = fallbackHalf;
    for (int it = 0; it < 4; ++it) {
        double dX = cv::determinant(X);
        if (!std::isfinite(dX) || std::abs(dX) < 1e-6) return fallbackHalf;
        X = normalizeH22(0.5 * (X + H * X.inv()));
    }
    for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 3; ++c) {
            if (!std::isfinite(X(r, c))) return fallbackHalf;
        }
    }
    return X;
}

// Split a multi-frame step (prevF -> currF, df = 2) into df exact single-frame steps so
// PathSolver, Export Clones, and Camera Lock operate on a dense frame-accurate trajectory.
void splitStepIntoSingleFrames(const FrameStepMotion& step,
                               int prevF, int currF,
                               std::map<int, FrameStepMotion>& outSteps,
                               std::vector<int>& anchorWindowFrames) {
    const int df = currF - prevF;
    if (df <= 1) {
        outSteps[currF] = step;
        if ((step.flags & FrameStepMotion::kFlagCut) == 0) {
            anchorWindowFrames.push_back(currF);
        }
        return;
    }

    if ((step.flags & FrameStepMotion::kFlagCut) != 0) {
        for (int f = prevF + 1; f < currF; ++f) {
            FrameStepMotion hold;
            hold.frame = f;
            hold.inlierRatio = step.inlierRatio;
            hold.inlierCount = step.inlierCount;
            outSteps[f] = hold;
        }
        outSteps[currF] = step;
        return;
    }

    // Exact Similarity half-step S_half such that S_half * S_half == S_full:
    // (I + R(a/2)*s^(1/2)) * t_half = t_full
    const double invDf = 1.0 / static_cast<double>(df);
    const double halfAng = step.simAngle * invDf;
    const double halfLogS = step.simLogScale * invDf;
    double halfDx = step.simDx * invDf;
    double halfDy = step.simDy * invDf;
    if (df == 2) {
        const double sH = std::exp(std::clamp(halfLogS, -0.35, 0.35));
        const double m00 = 1.0 + sH * std::cos(halfAng);
        const double m01 = -sH * std::sin(halfAng);
        const double m10 =  sH * std::sin(halfAng);
        const double m11 = m00;
        const double det = m00 * m11 - m01 * m10;
        if (std::abs(det) > 1e-6) {
            halfDx = ( m11 * step.simDx - m01 * step.simDy) / det;
            halfDy = (-m10 * step.simDx + m00 * step.simDy) / det;
        }
    }

    FrameStepMotion sub = step;
    sub.simDx       = halfDx;
    sub.simDy       = halfDy;
    sub.simAngle    = halfAng;
    sub.simLogScale = halfLogS;
    sub.transDx     = step.transDx * invDf;
    sub.transDy     = step.transDy * invDf;

    const cv::Matx33d halfSimMat = sub.stepMatrixForMode(StabilizeMode::Similarity);
    if ((step.flags & FrameStepMotion::kFlagPerspFallback) == 0 && df == 2) {
        sub.H_persp = homographySqrtSafe(step.H_persp, halfSimMat);
    } else {
        sub.H_persp = halfSimMat;
    }

    for (int f = prevF + 1; f <= currF; ++f) {
        FrameStepMotion s = sub;
        s.frame = f;
        outSteps[f] = s;
        anchorWindowFrames.push_back(f);
    }
}

// Query source clip frame range defensively across Lightworks / OpenFX hosts
bool queryClipFrameRange(OfxImageClipHandle srcClip, double fallbackTime, int& outStart, int& outEnd) {
    double t0 = 0.0, t1 = 0.0;
    OfxPropertySetHandle cProps = nullptr;
    if (srcClip && gEffectSuite->clipGetPropertySet(srcClip, &cProps) == kOfxStatOK && cProps) {
        if (gPropSuite->propGetDouble(cProps, kOfxImageEffectPropFrameRange, 0, &t0) == kOfxStatOK &&
            gPropSuite->propGetDouble(cProps, kOfxImageEffectPropFrameRange, 1, &t1) == kOfxStatOK &&
            std::isfinite(t0) && std::isfinite(t1) && t1 > t0) {
            outStart = static_cast<int>(std::floor(t0));
            outEnd = static_cast<int>(std::ceil(t1));
            return true;
        }
        if (gPropSuite->propGetDouble(cProps, kOfxImageEffectPropUnmappedFrameRange, 0, &t0) == kOfxStatOK &&
            gPropSuite->propGetDouble(cProps, kOfxImageEffectPropUnmappedFrameRange, 1, &t1) == kOfxStatOK &&
            std::isfinite(t0) && std::isfinite(t1) && t1 > t0) {
            outStart = static_cast<int>(std::floor(t0));
            outEnd = static_cast<int>(std::ceil(t1));
            return true;
        }
    }

    int cur = static_cast<int>(std::llround(fallbackTime));
    outStart = std::max(0, cur - 150);
    outEnd = cur + 150;
    return false;
}

// Test whether clipGetImage supports fetching distinct frames at arbitrary times right now
enum class TemporalProbeResult {
    OkDistinct,
    OkSingleFrame,
    StaticSameFrame,
    Failed
};

TemporalProbeResult probeTemporalFetch(OfxImageClipHandle srcClip, int f0, int f1, int proxyW) {
    if (!srcClip) return TemporalProbeResult::Failed;

    OfxPropertySetHandle img0 = nullptr;
    if (gEffectSuite->clipGetImage(srcClip, static_cast<double>(f0), nullptr, &img0) != kOfxStatOK || !img0) {
        return TemporalProbeResult::Failed;
    }
    ImageView v0 = wrapOfxImage(img0);
    uint64_t h0 = 0;
    if (v0.valid) {
        cv::Mat g0 = MotionTracker::buildLumaProxy(v0, std::min(proxyW, 320));
        h0 = MotionTracker::computeProxyHash(g0);
    }
    gEffectSuite->clipReleaseImage(img0);
    if (!v0.valid) return TemporalProbeResult::Failed;

    if (f1 <= f0) return TemporalProbeResult::OkSingleFrame;

    // Probe a few frames forward (handles frozen first frame or 2-frame hold)
    const int probeF = std::min(f1, f0 + std::max(1, std::min(5, (f1 - f0))));
    OfxPropertySetHandle img1 = nullptr;
    if (gEffectSuite->clipGetImage(srcClip, static_cast<double>(probeF), nullptr, &img1) != kOfxStatOK || !img1) {
        return TemporalProbeResult::Failed;
    }
    ImageView v1 = wrapOfxImage(img1);
    uint64_t h1 = 0;
    if (v1.valid) {
        cv::Mat g1 = MotionTracker::buildLumaProxy(v1, std::min(proxyW, 320));
        h1 = MotionTracker::computeProxyHash(g1);
    }
    gEffectSuite->clipReleaseImage(img1);
    if (!v1.valid) return TemporalProbeResult::Failed;

    if (h0 != h1) {
        return TemporalProbeResult::OkDistinct;
    }
    // Check midpoint as well in case the clip starts with a static slate
    const int midF = f0 + (f1 - f0) / 2;
    if (midF != f0 && midF != probeF) {
        OfxPropertySetHandle imgM = nullptr;
        if (gEffectSuite->clipGetImage(srcClip, static_cast<double>(midF), nullptr, &imgM) == kOfxStatOK && imgM) {
            ImageView vM = wrapOfxImage(imgM);
            uint64_t hM = vM.valid ? MotionTracker::computeProxyHash(
                MotionTracker::buildLumaProxy(vM, std::min(proxyW, 320))) : h0;
            gEffectSuite->clipReleaseImage(imgM);
            if (hM != h0) return TemporalProbeResult::OkDistinct;
        }
    }
    return TemporalProbeResult::StaticSameFrame;
}

// Format concise active engine indicator for the read-only Engine UI field.
// Uses explicit UTF-8 escapes for ● (U+25CF, GPU active) and ○ (U+25CB, CPU active)
// so MSVC/Clang/GCC emit identical UTF-8 across Linux, Windows, and macOS.
std::string formatEngineIndicatorFromBackend(const std::string& backend) {
    if (backend.find("CUDA") != std::string::npos)   return "\xE2\x97\x8F GPU (CUDA)";
    if (backend.find("OpenGL") != std::string::npos) return "\xE2\x97\x8F GPU (OpenGL)";
    if (backend.find("Vulkan") != std::string::npos) return "\xE2\x97\x8F GPU (Vulkan)";
    if (backend.find("CPU") != std::string::npos)    return "\xE2\x97\x8B CPU (Multi-Core)";
    return "";
}

std::string resolveEngineIndicator(AccelMode accelMode, const std::string& lastBackend = "") {
    if (accelMode == AccelMode::ForceCpu) {
        return "\xE2\x97\x8B CPU (Multi-Core)";
    }
    if (accelMode == AccelMode::ForceCuda) {
        if (sharedCudaWarper().initStandalone()) return "\xE2\x97\x8F GPU (CUDA)";
        return "\xE2\x97\x8B CPU (No CUDA)";
    }
    if (accelMode == AccelMode::ForceVulkan) {
        if (sharedVulkanWarper().init()) return "\xE2\x97\x8F GPU (Vulkan)";
        return "\xE2\x97\x8B CPU (No Vulkan)";
    }
    // Auto mode: honor live zero-copy CUDA/OpenGL if already active, else probe CUDA -> Vulkan -> CPU
    // (never spins up Vulkan when CUDA is available, preserving multi-plugin GPU safety)
    if (!lastBackend.empty() && lastBackend != "Passthrough") {
        std::string fromLive = formatEngineIndicatorFromBackend(lastBackend);
        if (!fromLive.empty()) return fromLive;
    }
    if (sharedCudaWarper().initStandalone()) return "\xE2\x97\x8F GPU (CUDA)";
    if (sharedVulkanWarper().init())         return "\xE2\x97\x8F GPU (Vulkan)";
    return "\xE2\x97\x8B CPU (Multi-Core)";
}

std::string formatStatusSummary(const SolvedTrajectory& solved, uint8_t trackMode, bool streaming) {
    std::ostringstream oss;
    oss << trackModeLabel(trackMode) << " | ";
    if (streaming) oss << "Stream ";
    oss << solved.totalFrames << "f | Zoom +" << std::fixed << std::setprecision(1)
        << std::max(0.0, (solved.maxAppliedZoom - 1.0) * 100.0) << "% | Track "
        << static_cast<int>(std::round(solved.avgInlierRatio * 100.0)) << "%";
    if (solved.segmentCount > 1) {
        oss << " | " << solved.segmentCount << " shots";
    }
    return oss.str();
}

// Run full optical flow analysis across [fStart, fEnd] using a 3-stage pipelined architecture:
//  Stage 1 (Main Thread):  Host clipGetImage + fast parallel buildRawLumaProxy -> release immediately
//  Stage 2 (Worker Pool):  Parallel CLAHE + prebuilt LK derivative pyramids + bucketed features
//  Stage 3 (Tracker):      In-order bidirectional LK tracking (reusing pyramids) + anchor drift lock
bool runFullAnalysis(OfxImageEffectHandle instance,
                     PluginInstanceData* inst,
                     OfxImageClipHandle srcClip,
                     int fStart,
                     int fEnd,
                     const AnalysisConfig& cfg,
                     bool showProgress,
                     bool allowSetParams,
                     bool* outCancelled = nullptr) {
    if (outCancelled) *outCancelled = false;
    if (!srcClip || !inst) return false;
    if (fEnd < fStart) std::swap(fStart, fEnd);

    // Hard safety cap against corrupted infinite host frame ranges (e.g. INT_MAX)
    if (fEnd - fStart > 18000) {
        fEnd = fStart + 18000;
    }

    bool progV2Open = false;
    bool progV1Open = false;
    if (showProgress && gProgressSuite2) {
        progV2Open = (gProgressSuite2->progressStart(instance, "LightFlow: Analyzing optical flow...", "") == kOfxStatOK);
    } else if (showProgress && gProgressSuite) {
        progV1Open = (gProgressSuite->progressStart(instance, "LightFlow: Analyzing optical flow...") == kOfxStatOK);
    }

    // Always show our built-in native progress window alongside the host progress suite, since hosts
    // often lock their main UI during instanceChanged without displaying a progress bar.
    NativeProgressDialog nativeProgress;
    if (showProgress) {
        nativeProgress.start("LightFlow Stabilizer",
                             "Analyzing optical flow (preparing frames)...");
    }

    const auto tStart = std::chrono::steady_clock::now();
    TrajectoryBlob newBlob;
    PreparedFrameProxy firstProxy;
    uint64_t anchorHash = 0;
    int decodedCount = 0;
    bool userCancelled = false;

    // Fetch first valid frame on main thread
    int firstValidFrame = fStart;
    for (int f = fStart; f <= fEnd; ++f) {
        OfxPropertySetHandle img = nullptr;
        if (gEffectSuite->clipGetImage(srcClip, static_cast<double>(f), nullptr, &img) == kOfxStatOK && img) {
            ImageView v = wrapOfxImage(img);
            if (v.valid) {
                newBlob.aspectRatio = static_cast<double>(v.width) / static_cast<double>(std::max(1, v.height));
                newBlob.trackMode   = cfg.trackChoice;
                cv::Mat raw0 = MotionTracker::buildRawLumaProxy(v, cfg.resolveProxyWidth(v.width));
                gEffectSuite->clipReleaseImage(img);
                firstProxy = MotionTracker::prepareFrameProxy(raw0, f, cfg, false, false);
                anchorHash = firstProxy.hash;
                firstValidFrame = f;
                FrameStepMotion initStep;
                initStep.frame = f;
                newBlob.steps[f] = initStep;
                decodedCount = 1;
                break;
            }
            gEffectSuite->clipReleaseImage(img);
        }
    }

    if (decodedCount == 0 || !firstProxy.valid) {
        nativeProgress.finish();
        if (progV2Open) gProgressSuite2->progressEnd(instance);
        if (progV1Open) gProgressSuite->progressEnd(instance);
        return false;
    }

    const int span = std::max(1, fEnd - firstValidFrame);

    // 3-Stage Pipelined Multi-Threaded Analysis
    struct RawFrameItem {
        int seq{0};
        int frame{0};
        cv::Mat rawGray;
    };

    const unsigned int hwCores = std::max(2u, std::thread::hardware_concurrency());
    const int numPrepWorkers = std::clamp(static_cast<int>(hwCores / 2u), 2, 4);
    constexpr size_t kMaxRawQueueDepth = 16;

    std::mutex rawMtx;
    std::condition_variable rawCv;
    std::deque<RawFrameItem> rawQueue;
    bool decodeDone = false;

    std::mutex readyMtx;
    std::condition_variable readyCv;
    std::map<int, PreparedFrameProxy> readyMap;
    int activePrepWorkers = numPrepWorkers;

    std::atomic<bool> stopPipeline{false};
    int distinctFrames = 1;

    // Stage 2: Parallel frame-prep workers (CLAHE + LK derivative pyramid + bucketed features)
    std::vector<std::thread> prepWorkers;
    prepWorkers.reserve(static_cast<size_t>(numPrepWorkers));
    for (int wIdx = 0; wIdx < numPrepWorkers; ++wIdx) {
        prepWorkers.emplace_back([&]() {
            while (true) {
                RawFrameItem item;
                {
                    std::unique_lock<std::mutex> lk(rawMtx);
                    rawCv.wait(lk, [&]() {
                        return stopPipeline.load(std::memory_order_relaxed) ||
                               !rawQueue.empty() || decodeDone;
                    });
                    if (stopPipeline.load(std::memory_order_relaxed) ||
                        (rawQueue.empty() && decodeDone)) {
                        break;
                    }
                    item = std::move(rawQueue.front());
                    rawQueue.pop_front();
                }
                rawCv.notify_one();

                PreparedFrameProxy prepared = MotionTracker::prepareFrameProxy(
                    item.rawGray, item.frame, cfg, false, /*runCellsSingleThreaded=*/true);

                {
                    std::lock_guard<std::mutex> lk(readyMtx);
                    readyMap[item.seq] = std::move(prepared);
                }
                readyCv.notify_one();
            }

            {
                std::lock_guard<std::mutex> lk(readyMtx);
                --activePrepWorkers;
            }
            readyCv.notify_all();
        });
    }

    // Stage 3: Ordered tracker thread (reuses prebuilt pyramids & features, preserves exact
    // temporal prevStep continuity & periodic keyframe anchor drift elimination!)
    std::thread trackerThread([&]() {
        PreparedFrameProxy prevProxy = firstProxy;
        PreparedFrameProxy anchorProxy = firstProxy;
        std::vector<int> anchorWindowFrames;
        double accumDx = 0.0, accumDy = 0.0, accumAng = 0.0, accumLogS = 0.0;
        bool hasPrevStep = false;
        FrameStepMotion prevStep{};
        uint64_t prevHash = firstProxy.hash;
        int nextSeq = 1;

        while (true) {
            PreparedFrameProxy currProxy;
            {
                std::unique_lock<std::mutex> lk(readyMtx);
                readyCv.wait(lk, [&]() {
                    return stopPipeline.load(std::memory_order_relaxed) ||
                           readyMap.find(nextSeq) != readyMap.end() ||
                           (activePrepWorkers == 0 && readyMap.empty());
                });
                if (stopPipeline.load(std::memory_order_relaxed)) {
                    break;
                }
                auto it = readyMap.find(nextSeq);
                if (it == readyMap.end()) {
                    if (activePrepWorkers == 0) break;
                    continue;
                }
                currProxy = std::move(it->second);
                readyMap.erase(it);
            }
            ++nextSeq;

            if (!currProxy.valid) continue;
            if (currProxy.hash != prevHash) {
                ++distinctFrames;
            }
            prevHash = currProxy.hash;

            const int f = currProxy.frame;
            FrameStepMotion step = MotionTracker::estimateStepPrepared(
                prevProxy, currProxy, f, cfg, hasPrevStep ? &prevStep : nullptr);
            splitStepIntoSingleFrames(step, prevProxy.frame, f, newBlob.steps, anchorWindowFrames);
            // Store per-frame scaled prevStep for temporal continuity even when frameStep == 2
            prevStep = newBlob.steps[f];
            hasPrevStep = true;

            if ((step.flags & FrameStepMotion::kFlagCut) != 0) {
                anchorProxy = currProxy;
                anchorWindowFrames.clear();
                accumDx = accumDy = accumAng = accumLogS = 0.0;
            } else {
                accumDx   += step.simDx;
                accumDy   += step.simDy;
                accumAng  += step.simAngle;
                accumLogS += step.simLogScale;

                const double dispFromAnchor = std::hypot(accumDx, accumDy);
                if (dispFromAnchor > 0.10 || anchorWindowFrames.size() >= 48) {
                    anchorProxy = currProxy;
                    anchorWindowFrames.clear();
                    accumDx = accumDy = accumAng = accumLogS = 0.0;
                } else if (anchorWindowFrames.size() >= 24 && anchorProxy.valid) {
                    FrameStepMotion direct = MotionTracker::estimateStepPrepared(
                        anchorProxy, currProxy, f, cfg);
                    if ((direct.flags & FrameStepMotion::kFlagCut) == 0 &&
                        direct.inlierRatio >= 0.35f && direct.inlierCount >= 40) {
                        const double ddx = direct.simDx - accumDx;
                        const double ddy = direct.simDy - accumDy;
                        const double dang = direct.simAngle - accumAng;
                        const double dls = direct.simLogScale - accumLogS;
                        if (std::hypot(ddx, ddy) < 0.045 && std::abs(dang) < 0.04 && std::abs(dls) < 0.025) {
                            const double invN = 1.0 / static_cast<double>(anchorWindowFrames.size());
                            for (int wf : anchorWindowFrames) {
                                auto it = newBlob.steps.find(wf);
                                if (it == newBlob.steps.end()) continue;
                                it->second.simDx       += ddx * invN;
                                it->second.simDy       += ddy * invN;
                                it->second.simAngle    += dang * invN;
                                it->second.simLogScale += dls * invN;
                                it->second.transDx     += ddx * invN;
                                it->second.transDy     += ddy * invN;
                            }
                        }
                    }
                    anchorProxy = currProxy;
                    anchorWindowFrames.clear();
                    accumDx = accumDy = accumAng = accumLogS = 0.0;
                }
            }

            prevProxy = std::move(currProxy);
        }
    });

    // Stage 1: Main thread fetches frames from host and pushes raw luma proxies.
    // Supports cfg.frameStep == 2 (Fast 2x Step) to halve host clipGetImage() calls while
    // always capturing the exact final frame fEnd.
    // Throttle host progressSuite & nativeProgress updates to ~80ms (~12 Hz) so long clips
    // (6000+ frames) don't stall on thousands of synchronous Qt/GTK event-loop repaints!
    const int frameStep = std::max(1, cfg.frameStep);
    std::vector<int> sampleFrames;
    sampleFrames.reserve(static_cast<size_t>((span / frameStep) + 2));
    for (int f = firstValidFrame + frameStep; f <= fEnd; f += frameStep) {
        sampleFrames.push_back(f);
    }
    if (sampleFrames.empty() || sampleFrames.back() != fEnd) {
        sampleFrames.push_back(fEnd);
    }
    const int totalSamples = static_cast<int>(sampleFrames.size());

    int nextPushSeq = 1;
    auto lastUiUpdate = tStart - std::chrono::milliseconds(200);
    for (int sIdx = 0; sIdx < totalSamples; ++sIdx) {
        const int f = sampleFrames[static_cast<size_t>(sIdx)];
        const int doneFrames = f - firstValidFrame;
        const int doneSamples = sIdx + 1;
        const double frac = static_cast<double>(doneSamples) / static_cast<double>(std::max(1, totalSamples));
        const auto nowTp = std::chrono::steady_clock::now();
        const bool shouldUpdateUi =
            (sIdx == totalSamples - 1) ||
            (sIdx == 0) ||
            (std::chrono::duration_cast<std::chrono::milliseconds>(nowTp - lastUiUpdate).count() >= 80);

        if (shouldUpdateUi) {
            lastUiUpdate = nowTp;
            if (progV2Open) {
                if (gProgressSuite2->progressUpdate(instance, frac) != kOfxStatOK) {
                    userCancelled = true;
                    stopPipeline.store(true, std::memory_order_relaxed);
                    break;
                }
            } else if (progV1Open) {
                if (gProgressSuite->progressUpdate(instance, frac) != kOfxStatOK) {
                    userCancelled = true;
                    stopPipeline.store(true, std::memory_order_relaxed);
                    break;
                }
            }
            if (showProgress) {
                const double elapsedSec = std::chrono::duration<double>(nowTp - tStart).count();
                std::ostringstream lbl;
                lbl << (frameStep > 1 ? "Fast 2x: frame " : "Analyzing: frame ")
                    << doneFrames << " / " << span
                    << " (" << static_cast<int>(std::round(frac * 100.0)) << "%)";
                if (doneSamples >= 4 && elapsedSec > 0.2) {
                    const double liveFps = static_cast<double>(doneFrames) / elapsedSec;
                    lbl << "  |  " << static_cast<int>(std::round(liveFps)) << " fps";
                    double remSec = (elapsedSec / static_cast<double>(doneSamples)) *
                                    static_cast<double>(totalSamples - doneSamples);
                    if (remSec >= 1.0) {
                        lbl << "  |  " << static_cast<int>(std::ceil(remSec)) << "s left";
                    }
                }
                if (!nativeProgress.update(frac, lbl.str())) {
                    userCancelled = true;
                    stopPipeline.store(true, std::memory_order_relaxed);
                    break;
                }
            }
        }

        OfxPropertySetHandle img = nullptr;
        if (gEffectSuite->clipGetImage(srcClip, static_cast<double>(f), nullptr, &img) == kOfxStatOK && img) {
            ImageView v = wrapOfxImage(img);
            cv::Mat rawGray;
            if (v.valid) {
                rawGray = MotionTracker::buildRawLumaProxy(v, cfg.resolveProxyWidth(v.width));
            }
            gEffectSuite->clipReleaseImage(img);

            if (!rawGray.empty()) {
                ++decodedCount;
                {
                    std::unique_lock<std::mutex> lk(rawMtx);
                    rawCv.wait(lk, [&]() {
                        return stopPipeline.load(std::memory_order_relaxed) ||
                               rawQueue.size() < kMaxRawQueueDepth;
                    });
                    if (stopPipeline.load(std::memory_order_relaxed)) break;
                    rawQueue.push_back({nextPushSeq++, f, std::move(rawGray)});
                }
                rawCv.notify_one();
            }
        }
    }

    {
        std::lock_guard<std::mutex> lk(rawMtx);
        decodeDone = true;
    }
    rawCv.notify_all();
    readyCv.notify_all();

    for (auto& wt : prepWorkers) {
        if (wt.joinable()) wt.join();
    }
    if (trackerThread.joinable()) {
        trackerThread.join();
    }

    (void)distinctFrames;
    nativeProgress.finish();
    if (progV2Open) {
        gProgressSuite2->progressEnd(instance);
    }
    if (progV1Open) {
        gProgressSuite->progressEnd(instance);
    }

    if (outCancelled) *outCancelled = userCancelled;
    if (userCancelled || decodedCount <= 1) {
        return false;
    }

    const std::string encoded = TrajectoryCodec::encode(newBlob);

    {
        std::lock_guard<std::mutex> lk(inst->mtx);
        inst->blob = std::move(newBlob);
        inst->lastDecodedPayload = encoded;
        inst->trajectoryVersion++;
        inst->hasMotion = true;
        inst->hasSolved = false;
        inst->streamingMode = false;
        inst->analyzedStart = firstValidFrame;
        inst->analyzedEnd = fEnd;
        inst->dirtyMotionParam = !allowSetParams;
    }

    // Store in process-level shared cache for seamless Lightworks Export clone recovery
    if (anchorHash != 0) {
        std::lock_guard<std::mutex> lk(gSharedCacheMutex);
        if (gSharedCache.size() > 64) {
            gSharedCache.clear();
        }
        gSharedCache[{firstValidFrame, fEnd, anchorHash}] = inst->blob;
        ++gSharedCacheGen;
    }

    if (allowSetParams) {
        OfxParamSetHandle pSet = nullptr;
        if (gEffectSuite->getParamSet(instance, &pSet) == kOfxStatOK && pSet) {
            setStringParamSafe(pSet, kParamMotionData, encoded);
            const int newRev = bumpRevisionParam(pSet);
            if (newRev >= 0) {
                std::lock_guard<std::mutex> lk(inst->mtx);
                inst->lastDecodedRev = newRev;
            }
        }
    }

    return true;
}

SolveSettings readSolveSettings(OfxParamSetHandle pSet, double time, double aspectRatio) {
    SolveSettings s;
    s.mode          = static_cast<StabilizeMode>(std::clamp(getIntParam(pSet, kParamMode, time, 1), 0, 3));
    s.solver        = static_cast<PathSolverType>(std::clamp(getIntParam(pSet, kParamPathSolver, time, 0), 0, 1));
    s.zoomMode      = static_cast<ZoomMode>(std::clamp(getIntParam(pSet, kParamZoomMode, time, 0), 0, 2));
    s.cameraLock    = (getIntParam(pSet, kParamCameraLock, time, 0) != 0);
    s.smooth        = std::clamp(getDoubleParam(pSet, kParamSmooth, time, 0.35), 0.0, 1.0);
    s.strength      = std::clamp(getDoubleParam(pSet, kParamStrength, time, 1.0), 0.0, 1.0);
    s.croppingRatio = std::clamp(getDoubleParam(pSet, kParamCroppingRatio, time, 0.50), 0.0, 1.0);
    s.manualZoomPct  = std::clamp(getDoubleParam(pSet, kParamManualZoom, time, 0.0), 0.0, 50.0);
    s.rollingShutter = std::clamp(getDoubleParam(pSet, kParamRollingShutter, time, 0.0), 0.0, 1.0);
    s.aspectRatio    = (aspectRatio > 0.1 && aspectRatio < 10.0) ? aspectRatio : (16.0 / 9.0);
    return s;
}

SolveCacheKey makeSolveKey(uint64_t trajVer, const SolveSettings& s) {
    SolveCacheKey k;
    k.trajectoryVersion   = trajVer;
    k.mode                = static_cast<int>(s.mode);
    k.solver              = static_cast<int>(s.solver);
    k.zoomMode            = static_cast<int>(s.zoomMode);
    k.cameraLock          = s.cameraLock;
    k.smoothMilli         = static_cast<int>(std::llround(s.smooth * 1000.0));
    k.strengthMilli       = static_cast<int>(std::llround(s.strength * 1000.0));
    k.cropMilli           = static_cast<int>(std::llround(s.croppingRatio * 1000.0));
    k.rollingShutterMilli = static_cast<int>(std::llround(s.rollingShutter * 1000.0));
    k.aspectMilli         = static_cast<int>(std::llround(s.aspectRatio * 1000.0));
    return k;
}

// Resolve resampling filter directly from user selection:
// Choice 0 = Lanczos-4 (Default), Choice 1 = Bicubic, Choice 2 = Bilinear
ResampleQuality resolveEffectiveQuality(OfxParamSetHandle pSet, double time) {
    const int qChoice = std::clamp(getIntParam(pSet, kParamResampleQual, time, 0), 0, 2);
    if (qChoice == 1) return ResampleQuality::Bicubic;
    if (qChoice == 2) return ResampleQuality::Bilinear;
    return ResampleQuality::Lanczos4;
}

// ============================================================================
// OpenFX Actions
// ============================================================================

OfxStatus actionLoad() {
    if (!gHost) return kOfxStatErrMissingHostFeature;
    gEffectSuite = reinterpret_cast<OfxImageEffectSuiteV1*>(
        const_cast<void*>(gHost->fetchSuite(gHost->host, kOfxImageEffectSuite, 1)));
    gPropSuite = reinterpret_cast<OfxPropertySuiteV1*>(
        const_cast<void*>(gHost->fetchSuite(gHost->host, kOfxPropertySuite, 1)));
    gParamSuite = reinterpret_cast<OfxParameterSuiteV1*>(
        const_cast<void*>(gHost->fetchSuite(gHost->host, kOfxParameterSuite, 1)));
    gMemorySuite = reinterpret_cast<OfxMemorySuiteV1*>(
        const_cast<void*>(gHost->fetchSuite(gHost->host, kOfxMemorySuite, 1)));
    gProgressSuite2 = reinterpret_cast<OfxProgressSuiteV2*>(
        const_cast<void*>(gHost->fetchSuite(gHost->host, kOfxProgressSuite, 2)));
    gProgressSuite = reinterpret_cast<OfxProgressSuiteV1*>(
        const_cast<void*>(gHost->fetchSuite(gHost->host, kOfxProgressSuite, 1)));
#ifdef __linux__
    gOpenGLSuite = reinterpret_cast<OfxImageEffectOpenGLRenderSuiteV1*>(
        const_cast<void*>(gHost->fetchSuite(gHost->host, kOfxOpenGLRenderSuite, 1)));
#else
    gOpenGLSuite = nullptr;
#endif
    return (gEffectSuite && gPropSuite && gParamSuite) ? kOfxStatOK : kOfxStatErrMissingHostFeature;
}

OfxStatus actionDescribe(OfxImageEffectHandle effect) {
    OfxPropertySetHandle props = nullptr;
    gEffectSuite->getPropertySet(effect, &props);

    gPropSuite->propSetString(props, kOfxPropLabel, 0, kPluginName);
    gPropSuite->propSetString(props, kOfxPropShortLabel, 0, kPluginShortName);
    gPropSuite->propSetString(props, kOfxPropLongLabel, 0, kPluginLongName);
    gPropSuite->propSetString(props, kOfxPropPluginDescription, 0,
        "High-precision optical flow video stabilizer for OpenFX hosts on Linux. "
        "Supports Perspective, Similarity, and Translation stabilization with "
        "L1 cinematographic path optimization, exact Auto-Zoom, and 32-bit float Lanczos-4 warping.");
    gPropSuite->propSetString(props, kOfxImageEffectPluginPropGrouping, 0, kPluginGrouping);

    gPropSuite->propSetString(props, kOfxImageEffectPropSupportedContexts, 0, kOfxImageEffectContextFilter);

    // Support 32-bit float (Lightworks native high-precision), 16-bit, and 8-bit
    gPropSuite->propSetString(props, kOfxImageEffectPropSupportedPixelDepths, 0, kOfxBitDepthFloat);
    gPropSuite->propSetString(props, kOfxImageEffectPropSupportedPixelDepths, 1, kOfxBitDepthShort);
    gPropSuite->propSetString(props, kOfxImageEffectPropSupportedPixelDepths, 2, kOfxBitDepthByte);

    gPropSuite->propSetInt(props, kOfxImageEffectPluginPropSingleInstance, 0, 0);
    gPropSuite->propSetInt(props, kOfxImageEffectPluginPropHostFrameThreading, 0, 0);
    gPropSuite->propSetInt(props, kOfxImageEffectPropSupportsMultiResolution, 0, 0);
    gPropSuite->propSetInt(props, kOfxImageEffectPropSupportsMultipleClipPARs, 0, 0);
    gPropSuite->propSetInt(props, kOfxImageEffectPropSupportsTiles, 0, 0);
    gPropSuite->propSetInt(props, kOfxImageEffectPropTemporalClipAccess, 0, 1);
    gPropSuite->propSetString(props, kOfxImageEffectPluginRenderThreadSafety, 0,
                              kOfxImageEffectRenderInstanceSafe);

    // Advertise zero-copy CUDA GPU rendering (Linux & Win64) and OpenGL GPU rendering (Linux only)
    gPropSuite->propSetString(props, kOfxImageEffectPropCudaRenderSupported, 0, "true");
    gPropSuite->propSetString(props, kOfxImageEffectPropCudaStreamSupported, 0, "true");
#ifdef __linux__
    gPropSuite->propSetString(props, kOfxImageEffectPropOpenGLRenderSupported, 0, "true");
#else
    gPropSuite->propSetString(props, kOfxImageEffectPropOpenGLRenderSupported, 0, "false");
#endif

    return kOfxStatOK;
}

OfxStatus actionDescribeInContext(OfxImageEffectHandle effect, OfxPropertySetHandle /*inArgs*/) {
    OfxPropertySetHandle srcProps = nullptr, dstProps = nullptr;
    gEffectSuite->clipDefine(effect, kOfxImageEffectSimpleSourceClipName, &srcProps);
    gPropSuite->propSetString(srcProps, kOfxImageEffectPropSupportedComponents, 0, kOfxImageComponentRGBA);
    gPropSuite->propSetInt(srcProps, kOfxImageEffectPropTemporalClipAccess, 0, 1);
    gPropSuite->propSetInt(srcProps, kOfxImageEffectPropSupportsTiles, 0, 0);

    gEffectSuite->clipDefine(effect, kOfxImageEffectOutputClipName, &dstProps);
    gPropSuite->propSetString(dstProps, kOfxImageEffectPropSupportedComponents, 0, kOfxImageComponentRGBA);
    gPropSuite->propSetInt(dstProps, kOfxImageEffectPropSupportsTiles, 0, 0);

    OfxParamSetHandle pSet = nullptr;
    gEffectSuite->getParamSet(effect, &pSet);

    auto defineDouble = [&](const char* name, const char* label, const char* hint,
                            double defVal, double minVal, double maxVal,
                            double dispMin, double dispMax, bool animates,
                            const char* parentGroup = nullptr) {
        OfxPropertySetHandle p = nullptr;
        gParamSuite->paramDefine(pSet, kOfxParamTypeDouble, name, &p);
        gPropSuite->propSetString(p, kOfxPropLabel, 0, label);
        gPropSuite->propSetString(p, kOfxParamPropHint, 0, hint);
        gPropSuite->propSetDouble(p, kOfxParamPropDefault, 0, defVal);
        gPropSuite->propSetDouble(p, kOfxParamPropMin, 0, minVal);
        gPropSuite->propSetDouble(p, kOfxParamPropMax, 0, maxVal);
        gPropSuite->propSetDouble(p, kOfxParamPropDisplayMin, 0, dispMin);
        gPropSuite->propSetDouble(p, kOfxParamPropDisplayMax, 0, dispMax);
        gPropSuite->propSetInt(p, kOfxParamPropAnimates, 0, animates ? 1 : 0);
        if (parentGroup) {
            gPropSuite->propSetString(p, kOfxParamPropParent, 0, parentGroup);
        }
    };

    auto defineBool = [&](const char* name, const char* label, const char* hint, int defVal,
                          const char* parentGroup = nullptr) {
        OfxPropertySetHandle p = nullptr;
        gParamSuite->paramDefine(pSet, kOfxParamTypeBoolean, name, &p);
        gPropSuite->propSetString(p, kOfxPropLabel, 0, label);
        gPropSuite->propSetString(p, kOfxParamPropHint, 0, hint);
        gPropSuite->propSetInt(p, kOfxParamPropDefault, 0, defVal);
        gPropSuite->propSetInt(p, kOfxParamPropAnimates, 0, 0);
        if (parentGroup) {
            gPropSuite->propSetString(p, kOfxParamPropParent, 0, parentGroup);
        }
    };

    OfxPropertySetHandle p = nullptr;

    // 1. Compact Top Header: STABILIZE / Reset Analysis -> Status
    gParamSuite->paramDefine(pSet, kOfxParamTypePushButton, kParamAnalyzeBtn, &p);
    gPropSuite->propSetString(p, kOfxPropLabel, 0, "   STABILIZE   ");
    gPropSuite->propSetString(p, kOfxParamPropHint, 0,
        "Analyze clip optical flow and compute optimal stabilization path (replaces any previous analysis)");

    gParamSuite->paramDefine(pSet, kOfxParamTypePushButton, kParamResetBtn, &p);
    gPropSuite->propSetString(p, kOfxPropLabel, 0, "  Reset Analysis  ");
    gPropSuite->propSetString(p, kOfxParamPropHint, 0,
        "Clear stored motion data and return to bit-exact untouched passthrough without removing the effect");

    gParamSuite->paramDefine(pSet, kOfxParamTypeString, kParamStatus, &p);
    gPropSuite->propSetString(p, kOfxPropLabel, 0, "Status");
    gPropSuite->propSetString(p, kOfxParamPropHint, 0,
        "Self-explanatory summary: analyzed frames | Zoom +% applied | Track % confidence (and shot count if cuts detected)");
    gPropSuite->propSetString(p, kOfxParamPropDefault, 0, "Not analyzed - Click Stabilize");
    gPropSuite->propSetString(p, kOfxParamPropStringMode, 0, kOfxParamStringIsSingleLine);
    gPropSuite->propSetInt(p, kOfxParamPropEnabled, 0, 0);
    gPropSuite->propSetInt(p, kOfxParamPropAnimates, 0, 0);
    gPropSuite->propSetInt(p, kOfxParamPropPluginMayWrite, 0, 1);
    gPropSuite->propSetInt(p, kOfxParamPropEvaluateOnChange, 0, 1);

    // 2. Live Core Stabilization & Compare Controls (all adjust instantaneously without re-analyzing)
    gParamSuite->paramDefine(pSet, kOfxParamTypeChoice, kParamMode, &p);
    gPropSuite->propSetString(p, kOfxPropLabel, 0, "Mode");
    gPropSuite->propSetString(p, kOfxParamPropHint, 0,
        "Perspective (8-DOF), Similarity (4-DOF, default), Translation (X/Y), or Translation + Horizon (Rigid X/Y + Roll Lock)");
    gPropSuite->propSetString(p, kOfxParamPropChoiceOption, 0, "Perspective");
    gPropSuite->propSetString(p, kOfxParamPropChoiceOption, 1, "Similarity");
    gPropSuite->propSetString(p, kOfxParamPropChoiceOption, 2, "Translation");
    gPropSuite->propSetString(p, kOfxParamPropChoiceOption, 3, "Translation + Horizon");
    gPropSuite->propSetInt(p, kOfxParamPropDefault, 0, 1); // Similarity default
    gPropSuite->propSetInt(p, kOfxParamPropAnimates, 0, 0);

    defineBool(kParamCameraLock, "Camera Lock",
               "Lock camera to a stationary tripod-like view (centered on clip midpoint)", 0);

    gParamSuite->paramDefine(pSet, kOfxParamTypeChoice, kParamZoomMode, &p);
    gPropSuite->propSetString(p, kOfxPropLabel, 0, "Zoom");
    gPropSuite->propSetString(p, kOfxParamPropHint, 0,
        "Auto Fixed keeps constant minimal zoom across clip; Auto Dynamic relaxes to 1.0x during calm sections");
    gPropSuite->propSetString(p, kOfxParamPropChoiceOption, 0, "Auto Fixed");
    gPropSuite->propSetString(p, kOfxParamPropChoiceOption, 1, "Auto Dynamic");
    gPropSuite->propSetString(p, kOfxParamPropChoiceOption, 2, "Off");
    gPropSuite->propSetInt(p, kOfxParamPropDefault, 0, 0);
    gPropSuite->propSetInt(p, kOfxParamPropAnimates, 0, 0);

    defineDouble(kParamCroppingRatio, "Crop Ratio",
                 "Higher values preserve more original frame (less zoom); lower values allow stronger correction on big jolts",
                 0.50, 0.0, 1.0, 0.0, 1.0, false);

    defineDouble(kParamSmooth, "Smooth",
                 "Amount of camera path smoothing (0 = micro-jitter only, 0.35 = gimbal, 1.0 = ultra-smooth steadicam)",
                 0.35, 0.0, 1.0, 0.0, 1.0, false);

    defineDouble(kParamStrength, "Strength",
                 "Blend between raw handheld motion (0.0) and full stabilization (1.0)",
                 1.0, 0.0, 1.0, 0.0, 1.0, true);

    defineDouble(kParamSplitWipe, "Split Wipe",
                 "Drag left to compare Stabilized (left) vs Original (right)",
                 1.0, 0.0, 1.0, 0.0, 1.0, true);

    gParamSuite->paramDefine(pSet, kOfxParamTypeChoice, kParamOverlayMode, &p);
    gPropSuite->propSetString(p, kOfxPropLabel, 0, "Overlay");
    gPropSuite->propSetString(p, kOfxParamPropHint, 0,
        "Visual helper overlays: Off (clean output), Motion Guide (shaded cartoon shark + live frame), Motion Guide (Minimal, clean frame without shark), Diagnostics HUD, or Both");
    gPropSuite->propSetString(p, kOfxParamPropChoiceOption, 0, "Off");
    gPropSuite->propSetString(p, kOfxParamPropChoiceOption, 1, "Motion Guide");
    gPropSuite->propSetString(p, kOfxParamPropChoiceOption, 2, "Motion Guide (Minimal)");
    gPropSuite->propSetString(p, kOfxParamPropChoiceOption, 3, "Diagnostics HUD");
    gPropSuite->propSetString(p, kOfxParamPropChoiceOption, 4, "Both");
    gPropSuite->propSetInt(p, kOfxParamPropDefault, 0, 0);
    gPropSuite->propSetInt(p, kOfxParamPropAnimates, 0, 0);

    // 3. Collapsible Group: Advanced Settings (collapsed by default so main panel fits without scrolling)
    gParamSuite->paramDefine(pSet, kOfxParamTypeGroup, kParamGroupAdvanced, &p);
    gPropSuite->propSetString(p, kOfxPropLabel, 0, "Advanced Settings");
    gPropSuite->propSetInt(p, kOfxParamPropGroupOpen, 0, 0);

    gParamSuite->paramDefine(pSet, kOfxParamTypeChoice, kParamTrackQuality, &p);
    gPropSuite->propSetString(p, kOfxPropLabel, 0, "Tracking");
    gPropSuite->propSetString(p, kOfxParamPropHint, 0,
        "Analysis tracking resolution relative to source size (output is always full resolution): "
        "1/1 size (native), 1/2 size (default), or 1/4 size (fastest)");
    gPropSuite->propSetString(p, kOfxParamPropChoiceOption, 0, "1/1 size");
    gPropSuite->propSetString(p, kOfxParamPropChoiceOption, 1, "1/2 size");
    gPropSuite->propSetString(p, kOfxParamPropChoiceOption, 2, "1/4 size");
    gPropSuite->propSetInt(p, kOfxParamPropDefault, 0, 1); // 1/2 size default
    gPropSuite->propSetInt(p, kOfxParamPropAnimates, 0, 0);
    gPropSuite->propSetString(p, kOfxParamPropParent, 0, kParamGroupAdvanced);

    gParamSuite->paramDefine(pSet, kOfxParamTypeChoice, kParamPathSolver, &p);
    gPropSuite->propSetString(p, kOfxPropLabel, 0, "Path Solver");
    gPropSuite->propSetString(p, kOfxParamPropHint, 0,
        "Cinematic L1 produces tripod holds and linear dolly pans; Gaussian gives classic zero-phase low-pass smoothing");
    gPropSuite->propSetString(p, kOfxParamPropChoiceOption, 0, "Cinematic L1");
    gPropSuite->propSetString(p, kOfxParamPropChoiceOption, 1, "Gaussian");
    gPropSuite->propSetInt(p, kOfxParamPropDefault, 0, 0);
    gPropSuite->propSetInt(p, kOfxParamPropAnimates, 0, 0);
    gPropSuite->propSetString(p, kOfxParamPropParent, 0, kParamGroupAdvanced);

    gParamSuite->paramDefine(pSet, kOfxParamTypeChoice, kParamResampleQual, &p);
    gPropSuite->propSetString(p, kOfxPropLabel, 0, "Resampling");
    gPropSuite->propSetString(p, kOfxParamPropHint, 0,
        "Pixel resampling filter: Lanczos-4 (sharpest, default), Bicubic (balanced), or Bilinear (fastest on CPU)");
    gPropSuite->propSetString(p, kOfxParamPropChoiceOption, 0, "Lanczos-4");
    gPropSuite->propSetString(p, kOfxParamPropChoiceOption, 1, "Bicubic");
    gPropSuite->propSetString(p, kOfxParamPropChoiceOption, 2, "Bilinear");
    gPropSuite->propSetInt(p, kOfxParamPropDefault, 0, 0);
    gPropSuite->propSetInt(p, kOfxParamPropAnimates, 0, 0);
    gPropSuite->propSetString(p, kOfxParamPropParent, 0, kParamGroupAdvanced);

    gParamSuite->paramDefine(pSet, kOfxParamTypeChoice, kParamAccelMode, &p);
    gPropSuite->propSetString(p, kOfxPropLabel, 0, "Acceleration");
    gPropSuite->propSetString(p, kOfxParamPropHint, 0,
        "Auto uses CUDA/OpenGL/Vulkan GPU (NVIDIA, AMD, Intel) with fast multi-core CPU fallback");
    gPropSuite->propSetString(p, kOfxParamPropChoiceOption, 0, "Auto");
    gPropSuite->propSetString(p, kOfxParamPropChoiceOption, 1, "CUDA");
    gPropSuite->propSetString(p, kOfxParamPropChoiceOption, 2, "Vulkan");
    gPropSuite->propSetString(p, kOfxParamPropChoiceOption, 3, "CPU");
    gPropSuite->propSetInt(p, kOfxParamPropDefault, 0, 0);
    gPropSuite->propSetInt(p, kOfxParamPropAnimates, 0, 0);
    gPropSuite->propSetString(p, kOfxParamPropParent, 0, kParamGroupAdvanced);

    gParamSuite->paramDefine(pSet, kOfxParamTypeString, kParamEngineStatus, &p);
    gPropSuite->propSetString(p, kOfxPropLabel, 0, "Engine");
    gPropSuite->propSetString(p, kOfxParamPropHint, 0,
        "Active compute backend currently accelerating frame warping (GPU CUDA / OpenGL / Vulkan or CPU)");
    gPropSuite->propSetString(p, kOfxParamPropDefault, 0, "Auto (Ready)");
    gPropSuite->propSetString(p, kOfxParamPropStringMode, 0, kOfxParamStringIsSingleLine);
    gPropSuite->propSetInt(p, kOfxParamPropEnabled, 0, 0);
    gPropSuite->propSetInt(p, kOfxParamPropAnimates, 0, 0);
    gPropSuite->propSetInt(p, kOfxParamPropPersistant, 0, 0);
    gPropSuite->propSetInt(p, kOfxParamPropPluginMayWrite, 0, 1);
    gPropSuite->propSetInt(p, kOfxParamPropEvaluateOnChange, 0, 1);
    gPropSuite->propSetString(p, kOfxParamPropParent, 0, kParamGroupAdvanced);

    defineDouble(kParamManualZoom, "Manual Zoom",
                 "Optional additional zoom percentage on top of Auto-Zoom",
                 0.0, 0.0, 50.0, 0.0, 25.0, true, kParamGroupAdvanced);

    defineDouble(kParamRollingShutter, "Roll Shutter",
                 "Compensates CMOS sensor jello/skew wobble on mirrorless cameras & phones (0 = off, 0.35-0.65 typical)",
                 0.0, 0.0, 1.0, 0.0, 1.0, false, kParamGroupAdvanced);

    gParamSuite->paramDefine(pSet, kOfxParamTypeChoice, kParamEdgeFill, &p);
    gPropSuite->propSetString(p, kOfxPropLabel, 0, "Edge Fill");
    gPropSuite->propSetString(p, kOfxParamPropHint, 0,
        "How out-of-frame borders are filled when Zoom is Off");
    gPropSuite->propSetString(p, kOfxParamPropChoiceOption, 0, "Black");
    gPropSuite->propSetString(p, kOfxParamPropChoiceOption, 1, "Mirror");
    gPropSuite->propSetString(p, kOfxParamPropChoiceOption, 2, "Replicate");
    gPropSuite->propSetInt(p, kOfxParamPropDefault, 0, 0);
    gPropSuite->propSetInt(p, kOfxParamPropAnimates, 0, 0);
    gPropSuite->propSetString(p, kOfxParamPropParent, 0, kParamGroupAdvanced);

    // 4. Hidden persistent parameters (ensures Lightworks project save & Export clones preserve analysis!)
    gParamSuite->paramDefine(pSet, kOfxParamTypeString, kParamMotionData, &p);
    gPropSuite->propSetString(p, kOfxPropLabel, 0, "MotionData");
    gPropSuite->propSetString(p, kOfxParamPropDefault, 0, "");
    gPropSuite->propSetInt(p, kOfxParamPropSecret, 0, 1);
    gPropSuite->propSetInt(p, kOfxParamPropPersistant, 0, 1);
    gPropSuite->propSetInt(p, kOfxParamPropAnimates, 0, 0);
    gPropSuite->propSetInt(p, kOfxParamPropEvaluateOnChange, 0, 1);

    gParamSuite->paramDefine(pSet, kOfxParamTypeInteger, kParamAnalysisRev, &p);
    gPropSuite->propSetString(p, kOfxPropLabel, 0, "AnalysisRevision");
    gPropSuite->propSetInt(p, kOfxParamPropDefault, 0, 0);
    gPropSuite->propSetInt(p, kOfxParamPropSecret, 0, 1);
    gPropSuite->propSetInt(p, kOfxParamPropPersistant, 0, 1);
    gPropSuite->propSetInt(p, kOfxParamPropAnimates, 0, 0);
    gPropSuite->propSetInt(p, kOfxParamPropEvaluateOnChange, 0, 1);

    return kOfxStatOK;
}

OfxStatus actionCreateInstance(OfxImageEffectHandle instance) {
    OfxPropertySetHandle props = nullptr;
    gEffectSuite->getPropertySet(instance, &props);
    auto* data = new PluginInstanceData();
    gPropSuite->propSetPointer(props, kOfxPropInstanceData, 0, data);

    // Restore trajectory immediately if created from saved project or Lightworks Export clone!
    OfxParamSetHandle pSet = nullptr;
    if (gEffectSuite->getParamSet(instance, &pSet) == kOfxStatOK && pSet) {
        std::string payload = getStringParam(pSet, kParamMotionData);
        if (!payload.empty()) {
            TrajectoryBlob decoded;
            if (TrajectoryCodec::decode(payload, decoded)) {
                data->blob = std::move(decoded);
                data->lastDecodedPayload = std::move(payload);
                data->lastDecodedRev = getIntParam(pSet, kParamAnalysisRev, 0.0, 0);
                data->trajectoryVersion = 1;
                data->hasMotion = true;
            }
        }
    }
    return kOfxStatOK;
}

OfxStatus actionDestroyInstance(OfxImageEffectHandle instance) {
    PluginInstanceData* data = getInstanceData(instance);
    delete data;
    return kOfxStatOK;
}

OfxStatus actionSyncPrivateData(OfxImageEffectHandle instance) {
    PluginInstanceData* inst = getInstanceData(instance);
    if (!inst) return kOfxStatOK;

    std::string payloadToSave;
    std::string statusToSave;
    std::string engineToSave;
    bool shouldWriteMotion = false;
    bool shouldWriteEngine = false;
    {
        std::lock_guard<std::mutex> lk(inst->mtx);
        if (inst->dirtyMotionParam && inst->hasMotion && !inst->blob.steps.empty()) {
            payloadToSave = TrajectoryCodec::encode(inst->blob);
            inst->lastDecodedPayload = payloadToSave;
            statusToSave = inst->statusText;
            inst->dirtyMotionParam = false;
            shouldWriteMotion = true;
        }
        if (inst->dirtyEngineParam && !inst->engineText.empty()) {
            engineToSave = inst->engineText;
            inst->dirtyEngineParam = false;
            shouldWriteEngine = true;
        }
    }

    if (shouldWriteMotion || shouldWriteEngine) {
        OfxParamSetHandle pSet = nullptr;
        if (gEffectSuite->getParamSet(instance, &pSet) == kOfxStatOK && pSet) {
            if (shouldWriteMotion) {
                setStringParamSafe(pSet, kParamMotionData, payloadToSave);
                setStringParamSafe(pSet, kParamStatus, statusToSave);
            }
            if (shouldWriteEngine) {
                setStringParamSafe(pSet, kParamEngineStatus, engineToSave);
            }
        }
    }
    return kOfxStatOK;
}

OfxStatus actionGetRegionsOfInterest(OfxImageEffectHandle instance,
                                     OfxPropertySetHandle inArgs,
                                     OfxPropertySetHandle outArgs) {
    // Request full source frame RoD so warped edge pixels are always available
    double time = 0.0;
    gPropSuite->propGetDouble(inArgs, kOfxPropTime, 0, &time);

    OfxImageClipHandle srcClip = nullptr;
    if (gEffectSuite->clipGetHandle(instance, kOfxImageEffectSimpleSourceClipName, &srcClip, nullptr) == kOfxStatOK && srcClip) {
        OfxRectD rod{0.0, 0.0, 0.0, 0.0};
        if (gEffectSuite->clipGetRegionOfDefinition(srcClip, time, &rod) == kOfxStatOK &&
            rod.x2 > rod.x1 && rod.y2 > rod.y1) {
            gPropSuite->propSetDoubleN(outArgs, "OfxImageClipPropRoI_Source", 4, &rod.x1);
            return kOfxStatOK;
        }
    }
    return kOfxStatReplyDefault;
}

OfxStatus actionGetFramesNeeded(OfxImageEffectHandle /*instance*/,
                                OfxPropertySetHandle inArgs,
                                OfxPropertySetHandle outArgs) {
    // Normal playback only needs the current frame (analysis is precomputed and cached!)
    double time = 0.0;
    gPropSuite->propGetDouble(inArgs, kOfxPropTime, 0, &time);
    double range[2] = {time, time};
    gPropSuite->propSetDoubleN(outArgs, "OfxImageClipPropFrameRange_Source", 2, range);
    return kOfxStatOK;
}

OfxStatus actionInstanceChanged(OfxImageEffectHandle instance,
                                OfxPropertySetHandle inArgs,
                                OfxPropertySetHandle /*outArgs*/) {
    char* paramName = nullptr;
    gPropSuite->propGetString(inArgs, kOfxPropName, 0, &paramName);
    if (!paramName) return kOfxStatReplyDefault;

    char* changeReason = nullptr;
    if (gPropSuite->propGetString(inArgs, kOfxPropChangeReason, 0, &changeReason) == kOfxStatOK && changeReason) {
        if (std::strcmp(changeReason, kOfxChangePluginEdited) == 0 ||
            std::strcmp(changeReason, kOfxChangeTime) == 0) {
            return kOfxStatOK;
        }
    }

    PluginInstanceData* inst = getInstanceData(instance);
    if (!inst) return kOfxStatReplyDefault;

    OfxParamSetHandle pSet = nullptr;
    gEffectSuite->getParamSet(instance, &pSet);
    if (!pSet) return kOfxStatReplyDefault;

    double curTime = 0.0;
    gPropSuite->propGetDouble(inArgs, kOfxPropTime, 0, &curTime);

    if (std::strcmp(paramName, kParamAnalyzeBtn) == 0) {
        OfxImageClipHandle srcClip = nullptr;
        gEffectSuite->clipGetHandle(instance, kOfxImageEffectSimpleSourceClipName, &srcClip, nullptr);

        const int tqChoice = getIntParam(pSet, kParamTrackQuality, curTime, 1);
        AnalysisConfig cfg = makeAnalysisConfig(tqChoice);

        const AccelMode curAccel = static_cast<AccelMode>(
            std::clamp(getIntParam(pSet, kParamAccelMode, curTime, 0), 0, 3));
        std::string curLiveBackend;
        {
            std::lock_guard<std::mutex> lk(inst->mtx);
            curLiveBackend = inst->lastBackend;
        }
        const std::string engStr = resolveEngineIndicator(curAccel, curLiveBackend);
        {
            std::lock_guard<std::mutex> lk(inst->mtx);
            inst->engineText = engStr;
            inst->dirtyEngineParam = false;
        }

        int f0 = 0, f1 = 0;
        queryClipFrameRange(srcClip, curTime, f0, f1);

        // Probe if host permits temporal clipGetImage inside instanceChanged
        TemporalProbeResult probe = probeTemporalFetch(srcClip, f0, f1, 320);
        if (probe == TemporalProbeResult::OkDistinct) {
            bool cancelled = false;
            bool ok = runFullAnalysis(instance, inst, srcClip, f0, f1, cfg, true, true, &cancelled);
            if (cancelled) {
                {
                    std::lock_guard<std::mutex> lk(inst->mtx);
                    inst->statusText = "Analysis cancelled";
                }
                ScopedParamEdit edit(pSet, "Cancel Analysis");
                setStringParamSafe(pSet, kParamStatus, "Analysis cancelled");
                setStringParamSafe(pSet, kParamEngineStatus, engStr);
                return kOfxStatOK;
            }
            if (ok) {
                SolveSettings ss = readSolveSettings(pSet, curTime, inst->blob.aspectRatio);
                ss.manualZoomPct = 0.0;
                SolvedTrajectory solved = PathSolver::solve(inst->blob.steps, ss);
                std::string summary = formatStatusSummary(solved, inst->blob.trackMode, false);
                {
                    std::lock_guard<std::mutex> lk(inst->mtx);
                    inst->solved = std::move(solved);
                    inst->lastSolveKey = makeSolveKey(inst->trajectoryVersion, ss);
                    inst->hasSolved = true;
                    inst->statusText = summary;
                }
                ScopedParamEdit edit(pSet, "Stabilize");
                setStringParamSafe(pSet, kParamStatus, summary);
                setStringParamSafe(pSet, kParamEngineStatus, engStr);
                const int newRev = bumpRevisionParam(pSet);
                if (newRev >= 0) {
                    std::lock_guard<std::mutex> lk(inst->mtx);
                    inst->lastDecodedRev = newRev;
                }
                return kOfxStatOK;
            }
        }

        // Host either forbids clipGetImage in instanceChanged or returned identical frame:
        // Queue analysis for the immediate next render() action where clipGetImage is guaranteed!
        {
            std::lock_guard<std::mutex> lk(inst->mtx);
            inst->pendingRenderAnalysis = true;
            inst->statusText = "Analyzing on render...";
        }
        {
            ScopedParamEdit edit(pSet, "Stabilize");
            setStringParamSafe(pSet, kParamStatus, "Analyzing on render...");
            setStringParamSafe(pSet, kParamEngineStatus, engStr);
            bumpRevisionParam(pSet);
        }
        return kOfxStatOK;
    }

    if (std::strcmp(paramName, kParamResetBtn) == 0) {
        uint64_t curGen = 0;
        {
            std::lock_guard<std::mutex> gLk(gSharedCacheMutex);
            curGen = gSharedCacheGen;
        }
        {
            std::lock_guard<std::mutex> lk(inst->mtx);
            inst->blob.steps.clear();
            inst->lastDecodedPayload.clear();
            inst->lastDecodedRev = -1;
            inst->trajectoryVersion++;
            inst->hasMotion = false;
            inst->hasSolved = false;
            inst->dirtyMotionParam = false;
            inst->pendingRenderAnalysis = false;
            inst->checkedCacheGen = curGen;
            inst->streamingMode = false;
            inst->lastStreamFrame = -999999;
            inst->lastStreamGray.release();
            inst->statusText = "Not analyzed - Click Stabilize";
        }
        ScopedParamEdit edit(pSet, "Reset Analysis");
        setStringParamSafe(pSet, kParamMotionData, "");
        setStringParamSafe(pSet, kParamStatus, "Not analyzed - Click Stabilize");
        const int newRev = bumpRevisionParam(pSet);
        if (newRev >= 0) {
            std::lock_guard<std::mutex> lk(inst->mtx);
            inst->lastDecodedRev = newRev;
        }
        return kOfxStatOK;
    }

    if (std::strcmp(paramName, kParamAccelMode) == 0) {
        const AccelMode curAccel = static_cast<AccelMode>(
            std::clamp(getIntParam(pSet, kParamAccelMode, curTime, 0), 0, 3));
        const std::string engStr = resolveEngineIndicator(curAccel);
        {
            std::lock_guard<std::mutex> lk(inst->mtx);
            inst->engineText = engStr;
            inst->dirtyEngineParam = false;
        }
        ScopedParamEdit edit(pSet, "Acceleration");
        setStringParamSafe(pSet, kParamEngineStatus, engStr);
        return kOfxStatOK;
    }

    // Update the Status summary on discrete mode/zoom/solver switches only.
    // Continuous sliders (Manual Zoom, Smooth, Strength, Crop Ratio, Roll Shutter) are applied
    // lazily in actionRender without mutating host parameters mid-drag, preventing interactive
    // render cancellations / viewer flicker in Lightworks!
    if (std::strcmp(paramName, kParamMode) == 0 ||
        std::strcmp(paramName, kParamCameraLock) == 0 ||
        std::strcmp(paramName, kParamZoomMode) == 0 ||
        std::strcmp(paramName, kParamPathSolver) == 0) {
        bool hasM = false;
        double aspect = 16.0 / 9.0;
        {
            std::lock_guard<std::mutex> lk(inst->mtx);
            hasM = inst->hasMotion && !inst->blob.steps.empty();
            aspect = inst->blob.aspectRatio;
        }
        if (hasM) {
            SolveSettings ss = readSolveSettings(pSet, curTime, aspect);
            ss.manualZoomPct = 0.0;
            std::string summary;
            bool changed = false;
            {
                std::lock_guard<std::mutex> lk(inst->mtx);
                inst->solved = PathSolver::solve(inst->blob.steps, ss);
                inst->lastSolveKey = makeSolveKey(inst->trajectoryVersion, ss);
                inst->hasSolved = true;
                summary = formatStatusSummary(inst->solved, inst->blob.trackMode, inst->streamingMode);
                if (summary != inst->statusText) {
                    inst->statusText = summary;
                    changed = true;
                }
            }
            if (changed) {
                ScopedParamEdit edit(pSet, "Update Status");
                setStringParamSafe(pSet, kParamStatus, summary);
            }
        }
        return kOfxStatOK;
    }

    return kOfxStatReplyDefault;
}

OfxStatus actionRender(OfxImageEffectHandle instance,
                       OfxPropertySetHandle inArgs,
                       OfxPropertySetHandle /*outArgs*/) {
    double time = 0.0;
    gPropSuite->propGetDouble(inArgs, kOfxPropTime, 0, &time);
    const int frameIdx = static_cast<int>(std::llround(time));

    PluginInstanceData* inst = getInstanceData(instance);
    if (!inst) return kOfxStatErrBadHandle;

    OfxImageClipHandle srcClip = nullptr, dstClip = nullptr;
    gEffectSuite->clipGetHandle(instance, kOfxImageEffectSimpleSourceClipName, &srcClip, nullptr);
    gEffectSuite->clipGetHandle(instance, kOfxImageEffectOutputClipName, &dstClip, nullptr);
    if (!srcClip || !dstClip) return kOfxStatFailed;

    OfxParamSetHandle pSet = nullptr;
    gEffectSuite->getParamSet(instance, &pSet);
    if (!pSet) return kOfxStatFailed;

    // 1. Check if persistent motionData string param has updated data (e.g. Export clone / Undo / Project Load)
    // Fast-path via integer analysisRevision avoids copying/comparing ~100KB motionData on every render tick!
    {
        const int curRev = getIntParam(pSet, kParamAnalysisRev, time, 0);
        bool needCheckPayload = false;
        {
            std::lock_guard<std::mutex> lk(inst->mtx);
            needCheckPayload = (!inst->hasMotion || curRev != inst->lastDecodedRev);
        }
        if (needCheckPayload) {
            std::string payload = getStringParam(pSet, kParamMotionData);
            std::lock_guard<std::mutex> lk(inst->mtx);
            inst->lastDecodedRev = curRev;
            if (!payload.empty() && payload != inst->lastDecodedPayload) {
                TrajectoryBlob decoded;
                if (TrajectoryCodec::decode(payload, decoded)) {
                    inst->blob = std::move(decoded);
                    inst->lastDecodedPayload = std::move(payload);
                    inst->trajectoryVersion++;
                    inst->hasMotion = true;
                    inst->hasSolved = false;
                    inst->streamingMode = false;
                    inst->pendingRenderAnalysis = false;
                }
            }
        }
    }

    // 2. Check if host requested Zero-Copy OpenFX CUDA or OpenGL GPU Rendering before touching clipGetImage!
    //    CRITICAL: When cudaEnabled != 0 or openGLEnabled != 0, clipGetImage returns GPU VRAM pointers
    //    (or requires GL texture loading), NEVER CPU RAM pointers. We must NEVER fall through to the
    //    CPU-buffer path when either flag is set!
    int cudaEnabled = 0;
    int openGLEnabled = 0;
    gPropSuite->propGetInt(inArgs, kOfxImageEffectPropCudaEnabled, 0, &cudaEnabled);
    gPropSuite->propGetInt(inArgs, kOfxImageEffectPropOpenGLEnabled, 0, &openGLEnabled);

    // 3. If analysis was deferred from instanceChanged -> execute cleanly here inside CPU render()!
    bool doDeferredAnalysis = false;
    {
        std::lock_guard<std::mutex> lk(inst->mtx);
        if (inst->pendingRenderAnalysis) {
            if (cudaEnabled != 0 || openGLEnabled != 0) {
                // Keep pendingRenderAnalysis armed and ask the GPU host to retry on CPU for analysis.
                return (cudaEnabled != 0) ? kOfxStatGPURenderFailed : kOfxStatGLRenderFailed;
            }
            doDeferredAnalysis = true;
            inst->pendingRenderAnalysis = false;
        }
    }

    if (doDeferredAnalysis) {
        const int tqChoice = getIntParam(pSet, kParamTrackQuality, time, 1);
        AnalysisConfig cfg = makeAnalysisConfig(tqChoice);

        int f0 = 0, f1 = 0;
        queryClipFrameRange(srcClip, time, f0, f1);

        TemporalProbeResult probe = probeTemporalFetch(srcClip, f0, f1, 320);
        if (probe == TemporalProbeResult::OkDistinct) {
            runFullAnalysis(instance, inst, srcClip, f0, f1, cfg, true, false);
        } else {
            // Host does not allow random-access temporal clipGetImage even in render():
            // Fall back cleanly to sequential streaming capture mode!
            std::lock_guard<std::mutex> lk(inst->mtx);
            inst->streamingMode = true;
            inst->blob.steps.clear();
            inst->hasMotion = false;
            inst->hasSolved = false;
            inst->lastStreamFrame = -999999;
            inst->lastStreamGray.release();
            inst->statusText = "Streaming capture: play clip once";
        }
    }

    const AccelMode accelMode = static_cast<AccelMode>(
        std::clamp(getIntParam(pSet, kParamAccelMode, time, 0), 0, 3));
    const OverlayMode overlayMode = static_cast<OverlayMode>(
        std::clamp(getIntParam(pSet, kParamOverlayMode, time, 0), 0, 4));

    // Helper to resolve current frame transform cleanly (shared across CUDA / OpenGL / CPU paths)
    auto resolveFrame = [&](const SolveSettings& ss, SolvedFrame& outSolved, std::string& outHud) -> bool {
        SolveSettings baseSs = ss;
        baseSs.manualZoomPct = 0.0;
        std::lock_guard<std::mutex> lk(inst->mtx);
        if (inst->hasMotion && !inst->blob.steps.empty()) {
            SolveCacheKey key = makeSolveKey(inst->trajectoryVersion, baseSs);
            if (!inst->hasSolved || !(inst->lastSolveKey == key)) {
                inst->solved = PathSolver::solve(inst->blob.steps, baseSs);
                inst->lastSolveKey = key;
                inst->hasSolved = true;
                inst->statusText = formatStatusSummary(inst->solved, inst->blob.trackMode, inst->streamingMode);
            }
            outHud = inst->statusText;
            const auto& fMap = inst->solved.frames;
            if (!fMap.empty()) {
                auto it = fMap.find(frameIdx);
                if (it != fMap.end()) outSolved = it->second;
                else if (frameIdx < fMap.begin()->first) outSolved = fMap.begin()->second;
                else {
                    auto ub = fMap.upper_bound(frameIdx);
                    outSolved = (ub == fMap.end()) ? fMap.rbegin()->second : (--ub)->second;
                }
            }
            applyManualZoomToFrame(outSolved, ss.manualZoomPct);
            return true;
        }
        applyManualZoomToFrame(outSolved, ss.manualZoomPct);
        return false;
    };

    // Tier 1A: Zero-Copy OpenFX CUDA Render (host hands GPU VRAM pointers + optional cudaStream_t)
    // MUST handle ALL cudaEnabled != 0 calls and NEVER fall through to CPU buffer access!
    if (cudaEnabled != 0) {
        bool isStreaming = false;
        {
            std::lock_guard<std::mutex> lk(inst->mtx);
            isStreaming = inst->streamingMode;
        }
        if (isStreaming) {
            return kOfxStatGPURenderFailed;
        }

        OfxPropertySetHandle dstImg = nullptr;
        OfxPropertySetHandle srcImg = nullptr;
        if (gEffectSuite->clipGetImage(dstClip, time, nullptr, &dstImg) == kOfxStatOK && dstImg) {
            if (gEffectSuite->clipGetImage(srcClip, time, nullptr, &srcImg) == kOfxStatOK && srcImg) {
                void* srcPtr = nullptr;
                void* dstPtr = nullptr;
                int srcBounds[4] = {0}, dstBounds[4] = {0};
                int srcRowBytes = 0, dstRowBytes = 0;
                char* depthStr = nullptr;
                gPropSuite->propGetPointer(srcImg, kOfxImagePropData, 0, &srcPtr);
                gPropSuite->propGetPointer(dstImg, kOfxImagePropData, 0, &dstPtr);
                gPropSuite->propGetIntN(srcImg, kOfxImagePropBounds, 4, srcBounds);
                gPropSuite->propGetIntN(dstImg, kOfxImagePropBounds, 4, dstBounds);
                gPropSuite->propGetInt(srcImg, kOfxImagePropRowBytes, 0, &srcRowBytes);
                gPropSuite->propGetInt(dstImg, kOfxImagePropRowBytes, 0, &dstRowBytes);
                gPropSuite->propGetString(srcImg, kOfxImageEffectPropPixelDepth, 0, &depthStr);

                void* cudaStream = nullptr;
                gPropSuite->propGetPointer(inArgs, kOfxImageEffectPropCudaStream, 0, &cudaStream);

                const int srcW = srcBounds[2] - srcBounds[0];
                const int srcH = srcBounds[3] - srcBounds[1];
                const int dstW = dstBounds[2] - dstBounds[0];
                const int dstH = dstBounds[3] - dstBounds[1];
                int bitDepth = 8;
                if (depthStr && std::strcmp(depthStr, kOfxBitDepthFloat) == 0) bitDepth = 32;
                else if (depthStr && std::strcmp(depthStr, kOfxBitDepthShort) == 0) bitDepth = 16;

                if (srcPtr && dstPtr && srcW > 0 && srcH > 0 && dstW > 0 && dstH > 0 &&
                    srcRowBytes > 0 && dstRowBytes > 0) {
                    const double aspect = static_cast<double>(dstW) / static_cast<double>(std::max(1, dstH));
                    SolveSettings ss = readSolveSettings(pSet, time, aspect);
                    WarpRenderOptions warpOpts;
                    warpOpts.quality     = resolveEffectiveQuality(pSet, time);
                    warpOpts.accelMode   = accelMode;
                    warpOpts.overlayMode = overlayMode;
                    warpOpts.edgeFill  = (ss.zoomMode != ZoomMode::Off)
                                             ? EdgeFillMode::Replicate
                                             : static_cast<EdgeFillMode>(std::clamp(getIntParam(pSet, kParamEdgeFill, time, 0), 0, 2));
                    warpOpts.splitWipe = std::clamp(getDoubleParam(pSet, kParamSplitWipe, time, 1.0), 0.0, 1.0);

                    SolvedFrame solvedFrame;
                    std::string hudStr;
                    const bool hasMotion = resolveFrame(ss, solvedFrame, hudStr);

                    const bool needHudText = (overlayMode == OverlayMode::DiagnosticsHud ||
                                              overlayMode == OverlayMode::Both);
                    if (needHudText) {
                        if (!hasMotion) {
                            warpOpts.hudText = "Not analyzed - Click Stabilize";
                        } else {
                            std::ostringstream oss;
                            oss << hudStr << " | F:" << frameIdx
                                << " | Z:" << std::fixed << std::setprecision(1)
                                << ((solvedFrame.appliedZoom - 1.0) * 100.0) << "% | CUDA Zero-Copy";
                            if (solvedFrame.dampingAlpha < 0.99) {
                                oss << " [CropClamp " << static_cast<int>(std::round(solvedFrame.dampingAlpha * 100.0)) << "%]";
                            }
                            warpOpts.hudText = oss.str();
                        }
                    }

                    // If user explicitly forced CPU or Vulkan while host handed CUDA VRAM pointers,
                    // transfer safely via D2H -> FrameWarper -> H2D instead of dereferencing VRAM!
                    if (accelMode == AccelMode::ForceCpu || accelMode == AccelMode::ForceVulkan) {
                        cv::Mat hostSrc;
                        bool ok = sharedCudaWarper().downloadDeviceBuffer(
                            srcPtr, srcW, srcH, srcRowBytes, bitDepth, hostSrc, cudaStream);
                        std::string backendUsed;
                        if (ok) {
                            cv::Mat hostDst(dstH, dstW, hostSrc.type());
                            ImageView srcView{hostSrc, srcW, srcH, bitDepth, /*bottomUp=*/false, true};
                            ImageView dstView{hostDst, dstW, dstH, bitDepth, /*bottomUp=*/false, true};
                            if (!hasMotion && ss.manualZoomPct <= 0.001) {
                                FrameWarper::copyExact(srcView, dstView);
                                FrameWarper::drawOverlay(dstView, solvedFrame, warpOpts);
                                backendUsed = "Passthrough";
                            } else {
                                FrameWarper::renderFrame(srcView, dstView, solvedFrame, warpOpts, &backendUsed);
                            }
                            ok = sharedCudaWarper().uploadDeviceBuffer(
                                hostDst, dstPtr, dstW, dstH, dstRowBytes, bitDepth, cudaStream);
                        }
                        gEffectSuite->clipReleaseImage(srcImg);
                        gEffectSuite->clipReleaseImage(dstImg);
                        if (ok) {
                            if (!backendUsed.empty()) {
                                std::lock_guard<std::mutex> lk(inst->mtx);
                                inst->lastBackend = backendUsed;
                                std::string eng = formatEngineIndicatorFromBackend(backendUsed);
                                if (!eng.empty() && inst->engineText != eng) {
                                    inst->engineText = eng;
                                    inst->dirtyEngineParam = true;
                                }
                            }
                            return kOfxStatOK;
                        }
                        return kOfxStatGPURenderFailed;
                    }

                    // Standard Zero-Copy CUDA VRAM warp (positive rowBytes = row 0 is BOTTOM -> conjugate by FlipY)
                    const NormDims srcDims = NormDims::fromSize(srcW, srcH);
                    const NormDims dstDims = NormDims::fromSize(dstW, dstH);
                    const cv::Matx33d H_inv_px = normToPixelHomography(
                        flipYHomography(solvedFrame.invWarpNorm), srcDims, dstDims);

                    bool cuOk = sharedCudaWarper().warpDeviceBuffers(
                        srcPtr, srcW, srcH, srcRowBytes,
                        dstPtr, dstW, dstH, dstRowBytes,
                        bitDepth, H_inv_px, warpOpts, (bitDepth == 32), cudaStream);

                    // Composite visual overlays safely via D2H -> drawOverlay -> H2D on host CUDA stream
                    if (cuOk && overlayMode != OverlayMode::Off) {
                        cv::Mat hostDst;
                        if (sharedCudaWarper().downloadDeviceBuffer(
                                dstPtr, dstW, dstH, dstRowBytes, bitDepth, hostDst, cudaStream)) {
                            ImageView hostDstView{hostDst, dstW, dstH, bitDepth, /*bottomUp=*/false, true};
                            FrameWarper::drawOverlay(hostDstView, solvedFrame, warpOpts);
                            sharedCudaWarper().uploadDeviceBuffer(
                                hostDst, dstPtr, dstW, dstH, dstRowBytes, bitDepth, cudaStream);
                        }
                    }

                    gEffectSuite->clipReleaseImage(srcImg);
                    gEffectSuite->clipReleaseImage(dstImg);
                    if (cuOk) {
                        const std::string devName = sharedCudaWarper().deviceName();
                        std::lock_guard<std::mutex> lk(inst->mtx);
                        inst->lastBackend = devName.empty()
                                                ? "CUDA Zero-Copy"
                                                : ("CUDA Zero-Copy (" + devName + ")");
                        const std::string eng = "\xE2\x97\x8F GPU (CUDA)";
                        if (inst->engineText != eng) {
                            inst->engineText = eng;
                            inst->dirtyEngineParam = true;
                        }
                        return kOfxStatOK;
                    }
                    return kOfxStatGPURenderFailed;
                }
                gEffectSuite->clipReleaseImage(srcImg);
            }
            gEffectSuite->clipReleaseImage(dstImg);
        }
        return kOfxStatGPURenderFailed;
    }

    // Tier 1B: Zero-Copy OpenFX OpenGL Render (NVIDIA, AMD Mesa, Intel Mesa)
    // MUST handle ALL openGLEnabled != 0 calls and NEVER fall through to CPU buffer access!
    if (openGLEnabled != 0) {
        bool isStreaming = false;
        {
            std::lock_guard<std::mutex> lk(inst->mtx);
            isStreaming = inst->streamingMode;
        }
        if (overlayMode != OverlayMode::Off || gOpenGLSuite == nullptr ||
            accelMode == AccelMode::ForceCpu || isStreaming) {
            return kOfxStatGLRenderFailed;
        }

        OfxPropertySetHandle dstTex = nullptr;
        OfxPropertySetHandle srcTex = nullptr;
        if (gOpenGLSuite->clipLoadTexture(dstClip, time, nullptr, nullptr, &dstTex) == kOfxStatOK && dstTex) {
            if (gOpenGLSuite->clipLoadTexture(srcClip, time, nullptr, nullptr, &srcTex) == kOfxStatOK && srcTex) {
                int srcTexId = 0, srcTexTarget = 0;
                int srcBounds[4] = {0, 0, 0, 0};
                int dstBounds[4] = {0, 0, 0, 0};
                gPropSuite->propGetInt(srcTex, kOfxImageEffectPropOpenGLTextureIndex, 0, &srcTexId);
                gPropSuite->propGetInt(srcTex, kOfxImageEffectPropOpenGLTextureTarget, 0, &srcTexTarget);
                gPropSuite->propGetIntN(srcTex, kOfxImagePropBounds, 4, srcBounds);
                if (gPropSuite->propGetIntN(dstTex, kOfxImagePropBounds, 4, dstBounds) != kOfxStatOK ||
                    (dstBounds[2] - dstBounds[0]) <= 0 || (dstBounds[3] - dstBounds[1]) <= 0) {
                    std::memcpy(dstBounds, srcBounds, sizeof(dstBounds));
                }

                const int srcW = srcBounds[2] - srcBounds[0];
                const int srcH = srcBounds[3] - srcBounds[1];
                const int dstW = dstBounds[2] - dstBounds[0];
                const int dstH = dstBounds[3] - dstBounds[1];
                const double aspect = static_cast<double>(dstW) / static_cast<double>(std::max(1, dstH));

                SolveSettings ss = readSolveSettings(pSet, time, aspect);
                WarpRenderOptions warpOpts;
                warpOpts.quality     = resolveEffectiveQuality(pSet, time);
                warpOpts.accelMode   = accelMode;
                warpOpts.edgeFill    = (ss.zoomMode != ZoomMode::Off)
                                           ? EdgeFillMode::Replicate
                                           : static_cast<EdgeFillMode>(std::clamp(getIntParam(pSet, kParamEdgeFill, time, 0), 0, 2));
                warpOpts.splitWipe   = std::clamp(getDoubleParam(pSet, kParamSplitWipe, time, 1.0), 0.0, 1.0);
                warpOpts.overlayMode = overlayMode;

                SolvedFrame solvedFrame;
                std::string hudStr;
                resolveFrame(ss, solvedFrame, hudStr);

                bool glOk = inst->glWarper.renderTexture(
                    static_cast<uint32_t>(srcTexId),
                    static_cast<uint32_t>(srcTexTarget),
                    srcW, srcH, dstW, dstH, solvedFrame, warpOpts
                );

                gOpenGLSuite->clipFreeTexture(srcTex);
                gOpenGLSuite->clipFreeTexture(dstTex);

                if (glOk) {
                    std::lock_guard<std::mutex> lk(inst->mtx);
                    inst->lastBackend = "OpenGL GPU (" + inst->glWarper.rendererName() + ")";
                    const std::string eng = "\xE2\x97\x8F GPU (OpenGL)";
                    if (inst->engineText != eng) {
                        inst->engineText = eng;
                        inst->dirtyEngineParam = true;
                    }
                    return kOfxStatOK;
                }
                return kOfxStatGLRenderFailed;
            }
            gOpenGLSuite->clipFreeTexture(dstTex);
        }
        return kOfxStatGLRenderFailed;
    }

    // 4. Standard CPU-buffer path (accelerated by CUDA GPU -> Vulkan GPU -> Fast Multi-Core SIMD CPU)
    OfxPropertySetHandle dstImg = nullptr;
    if (gEffectSuite->clipGetImage(dstClip, time, nullptr, &dstImg) != kOfxStatOK || !dstImg) {
        return kOfxStatFailed;
    }
    OfxPropertySetHandle srcImg = nullptr;
    if (gEffectSuite->clipGetImage(srcClip, time, nullptr, &srcImg) != kOfxStatOK || !srcImg) {
        gEffectSuite->clipReleaseImage(dstImg);
        return kOfxStatFailed;
    }

    ImageView srcView = wrapOfxImage(srcImg);
    ImageView dstView = wrapOfxImage(dstImg);
    if (!srcView.valid || !dstView.valid) {
        gEffectSuite->clipReleaseImage(srcImg);
        gEffectSuite->clipReleaseImage(dstImg);
        return kOfxStatFailed;
    }

    const double aspect = static_cast<double>(srcView.width) / static_cast<double>(std::max(1, srcView.height));

    // 4. Safe process-level cache recovery for Export clones (ONLY when rendering f0 itself, using
    //    the already-fetched srcView — NEVER calls clipGetImage for another frame inside render(),
    //    guaranteeing zero deadlocks when chained with upstream OFX plugins like Kinema!).
    {
        bool needRecover = false;
        uint64_t lastCheckedGen = 0;
        {
            std::lock_guard<std::mutex> lk(inst->mtx);
            needRecover = (!inst->hasMotion && !inst->streamingMode);
            lastCheckedGen = inst->checkedCacheGen;
        }
        if (needRecover) {
            uint64_t curGen = 0;
            bool hasCacheEntries = false;
            {
                std::lock_guard<std::mutex> gLk(gSharedCacheMutex);
                curGen = gSharedCacheGen;
                hasCacheEntries = !gSharedCache.empty();
            }
            if (hasCacheEntries && curGen != lastCheckedGen) {
                int f0 = 0, f1 = 0;
                if (queryClipFrameRange(srcClip, time, f0, f1) && frameIdx == f0) {
                    bool hasRangeMatch = false;
                    {
                        std::lock_guard<std::mutex> gLk(gSharedCacheMutex);
                        for (const auto& kv : gSharedCache) {
                            if (kv.first.fStart == f0 && kv.first.fEnd == f1) {
                                hasRangeMatch = true;
                                break;
                            }
                        }
                    }
                    if (hasRangeMatch) {
                        const uint64_t h0 = MotionTracker::computeProxyHash(MotionTracker::buildLumaProxy(srcView, 960));
                        if (h0 != 0) {
                            std::lock_guard<std::mutex> gLk(gSharedCacheMutex);
                            auto it = gSharedCache.find({f0, f1, h0});
                            if (it != gSharedCache.end()) {
                                std::lock_guard<std::mutex> lk(inst->mtx);
                                inst->blob = it->second;
                                inst->trajectoryVersion++;
                                inst->hasMotion = true;
                                inst->hasSolved = false;
                            }
                        }
                    }
                    {
                        std::lock_guard<std::mutex> lk(inst->mtx);
                        inst->checkedCacheGen = curGen;
                    }
                }
            }
        }
    }

    // 5. Handle streaming fallback capture if active
    {
        bool isStreaming = false;
        {
            std::lock_guard<std::mutex> lk(inst->mtx);
            isStreaming = inst->streamingMode;
        }
        if (isStreaming) {
            AnalysisConfig cfg = makeAnalysisConfig(getIntParam(pSet, kParamTrackQuality, time, 1));

            cv::Mat currGray = MotionTracker::buildLumaProxy(srcView, cfg.resolveProxyWidth(srcView.width));
            uint64_t currHash = MotionTracker::computeProxyHash(currGray);

            std::lock_guard<std::mutex> lk(inst->mtx);
            if (inst->blob.steps.find(frameIdx) == inst->blob.steps.end()) {
                inst->blob.aspectRatio = aspect;
                inst->blob.trackMode   = cfg.trackChoice;
                if (frameIdx == inst->lastStreamFrame + 1 && !inst->lastStreamGray.empty()) {
                    const FrameStepMotion* prevPtr = nullptr;
                    auto pit = inst->blob.steps.find(inst->lastStreamFrame);
                    if (pit != inst->blob.steps.end()) prevPtr = &pit->second;
                    FrameStepMotion step = MotionTracker::estimateStep(
                        inst->lastStreamGray, currGray, frameIdx, cfg, prevPtr);
                    inst->blob.steps[frameIdx] = step;
                } else {
                    FrameStepMotion initStep;
                    initStep.frame = frameIdx;
                    inst->blob.steps[frameIdx] = initStep;
                }
                inst->trajectoryVersion++;
                inst->hasMotion = (inst->blob.steps.size() >= 2);
                inst->hasSolved = false;
                inst->dirtyMotionParam = true;
            }
            inst->lastStreamFrame = frameIdx;
            inst->lastStreamHash = currHash;
            inst->lastStreamGray = std::move(currGray);
        }
    }

    // 6. Read rendering parameters
    SolveSettings ss = readSolveSettings(pSet, time, aspect);
    WarpRenderOptions warpOpts;
    warpOpts.quality     = resolveEffectiveQuality(pSet, time);
    warpOpts.accelMode   = accelMode;
    // When Auto-Zoom guarantees full-frame containment, use Replicate for the outer Lanczos-4 filter taps
    // so black border zeros never bleed into the outermost 1-2 edge pixels.
    warpOpts.edgeFill    = (ss.zoomMode != ZoomMode::Off)
                               ? EdgeFillMode::Replicate
                               : static_cast<EdgeFillMode>(std::clamp(getIntParam(pSet, kParamEdgeFill, time, 0), 0, 2));
    warpOpts.splitWipe   = std::clamp(getDoubleParam(pSet, kParamSplitWipe, time, 1.0), 0.0, 1.0);
    warpOpts.overlayMode = overlayMode;

    // 7. If not analyzed yet: fast bit-exact passthrough (plus optional manual zoom if user explicitly set one)
    bool hasMotion = false;
    SolvedFrame solvedFrame;
    std::string hudSummary;

    {
        SolveSettings baseSs = ss;
        baseSs.manualZoomPct = 0.0;
        std::lock_guard<std::mutex> lk(inst->mtx);
        hasMotion = inst->hasMotion && !inst->blob.steps.empty();
        if (hasMotion) {
            SolveCacheKey key = makeSolveKey(inst->trajectoryVersion, baseSs);
            if (!inst->hasSolved || !(inst->lastSolveKey == key)) {
                inst->solved = PathSolver::solve(inst->blob.steps, baseSs);
                inst->lastSolveKey = key;
                inst->hasSolved = true;
                inst->statusText = formatStatusSummary(inst->solved, inst->blob.trackMode, inst->streamingMode);
            }
            hudSummary = inst->statusText;

            const auto& fMap = inst->solved.frames;
            if (!fMap.empty()) {
                auto it = fMap.find(frameIdx);
                if (it != fMap.end()) {
                    solvedFrame = it->second;
                } else if (frameIdx < fMap.begin()->first) {
                    solvedFrame = fMap.begin()->second;
                } else {
                    auto ub = fMap.upper_bound(frameIdx);
                    if (ub == fMap.end()) {
                        solvedFrame = fMap.rbegin()->second;
                    } else {
                        --ub;
                        solvedFrame = ub->second;
                    }
                }
            }
            applyManualZoomToFrame(solvedFrame, ss.manualZoomPct);
        }
    }

    if (!hasMotion) {
        if (ss.manualZoomPct > 0.001) {
            const double z = 1.0 + ss.manualZoomPct / 100.0;
            const double invZ = 1.0 / z;
            solvedFrame.appliedZoom = z;
            solvedFrame.invWarpNorm = cv::Matx33d(invZ, 0.0, 0.0, 0.0, invZ, 0.0, 0.0, 0.0, 1.0);
            warpOpts.hudText = "Not analyzed - Click Stabilize";
            FrameWarper::renderFrame(srcView, dstView, solvedFrame, warpOpts);
        } else {
            FrameWarper::copyExact(srcView, dstView);
            if (warpOpts.overlayMode != OverlayMode::Off) {
                warpOpts.hudText = "Not analyzed - Click Stabilize";
                FrameWarper::renderFrame(srcView, dstView, solvedFrame, warpOpts);
            }
        }
    } else {
        std::string backendUsed;
        const bool needHudText = (warpOpts.overlayMode == OverlayMode::DiagnosticsHud ||
                                  warpOpts.overlayMode == OverlayMode::Both);
        if (needHudText) {
            std::string prevBackend;
            {
                std::lock_guard<std::mutex> lk(inst->mtx);
                prevBackend = inst->lastBackend;
            }
            std::ostringstream oss;
            oss << hudSummary << " | F:" << frameIdx
                << " | Z:" << std::fixed << std::setprecision(1)
                << ((solvedFrame.appliedZoom - 1.0) * 100.0) << "%";
            if (!prevBackend.empty()) {
                oss << " | " << prevBackend;
            }
            if (solvedFrame.dampingAlpha < 0.99) {
                oss << " [CropClamp " << static_cast<int>(std::round(solvedFrame.dampingAlpha * 100.0)) << "%]";
            }
            warpOpts.hudText = oss.str();
        }
        FrameWarper::renderFrame(srcView, dstView, solvedFrame, warpOpts, &backendUsed);
        if (!backendUsed.empty()) {
            std::lock_guard<std::mutex> lk(inst->mtx);
            inst->lastBackend = backendUsed;
            std::string eng = formatEngineIndicatorFromBackend(backendUsed);
            if (!eng.empty() && inst->engineText != eng) {
                inst->engineText = eng;
                inst->dirtyEngineParam = true;
            }
        }
    }

    gEffectSuite->clipReleaseImage(srcImg);
    gEffectSuite->clipReleaseImage(dstImg);
    return kOfxStatOK;
}

OfxStatus actionBeginSequenceRender(OfxImageEffectHandle /*instance*/, OfxPropertySetHandle /*inArgs*/) {
    return kOfxStatOK;
}

OfxStatus actionEndSequenceRender(OfxImageEffectHandle /*instance*/, OfxPropertySetHandle /*inArgs*/) {
    return kOfxStatOK;
}

OfxStatus actionOpenGLContextAttached(OfxImageEffectHandle instance) {
    PluginInstanceData* inst = getInstanceData(instance);
    if (!inst) return kOfxStatReplyDefault;
    return inst->glWarper.initContext() ? kOfxStatOK : kOfxStatFailed;
}

OfxStatus actionOpenGLContextDetached(OfxImageEffectHandle instance) {
    PluginInstanceData* inst = getInstanceData(instance);
    if (!inst) return kOfxStatReplyDefault;
    inst->glWarper.releaseContext();
    return kOfxStatOK;
}

OfxStatus mainEntry(const char* action,
                    const void* handle,
                    OfxPropertySetHandle inArgs,
                    OfxPropertySetHandle outArgs) {
    try {
        auto effect = reinterpret_cast<OfxImageEffectHandle>(const_cast<void*>(handle));
        if (std::strcmp(action, kOfxActionLoad) == 0) return actionLoad();
        if (std::strcmp(action, kOfxActionUnload) == 0) return kOfxStatOK;
        if (std::strcmp(action, kOfxActionDescribe) == 0) return actionDescribe(effect);
        if (std::strcmp(action, kOfxImageEffectActionDescribeInContext) == 0) return actionDescribeInContext(effect, inArgs);
        if (std::strcmp(action, kOfxActionCreateInstance) == 0) return actionCreateInstance(effect);
        if (std::strcmp(action, kOfxActionDestroyInstance) == 0) return actionDestroyInstance(effect);
        if (std::strcmp(action, kOfxActionSyncPrivateData) == 0) return actionSyncPrivateData(effect);
        if (std::strcmp(action, kOfxActionInstanceChanged) == 0) return actionInstanceChanged(effect, inArgs, outArgs);
        if (std::strcmp(action, kOfxImageEffectActionGetRegionsOfInterest) == 0) return actionGetRegionsOfInterest(effect, inArgs, outArgs);
        if (std::strcmp(action, kOfxImageEffectActionGetFramesNeeded) == 0) return actionGetFramesNeeded(effect, inArgs, outArgs);
        if (std::strcmp(action, kOfxImageEffectActionBeginSequenceRender) == 0) return actionBeginSequenceRender(effect, inArgs);
        if (std::strcmp(action, kOfxImageEffectActionEndSequenceRender) == 0) return actionEndSequenceRender(effect, inArgs);
        if (std::strcmp(action, kOfxActionOpenGLContextAttached) == 0) return actionOpenGLContextAttached(effect);
        if (std::strcmp(action, kOfxActionOpenGLContextDetached) == 0) return actionOpenGLContextDetached(effect);
        if (std::strcmp(action, kOfxImageEffectActionRender) == 0) return actionRender(effect, inArgs, outArgs);
        return kOfxStatReplyDefault;
    } catch (...) {
        return kOfxStatFailed;
    }
}

void setHost(OfxHost* hostStruct) {
    gHost = hostStruct;
}

OfxPlugin gPluginStruct = {
    kOfxImageEffectPluginApi,
    1,
    kPluginIdentifier,
    kPluginVersionMajor,
    kPluginVersionMinor,
    setHost,
    mainEntry
};

} // namespace

extern "C" {

OfxExport int OfxGetNumberOfPlugins(void) {
    return 1;
}

OfxExport OfxPlugin* OfxGetPlugin(int nth) {
    return (nth == 0) ? &gPluginStruct : nullptr;
}

} // extern "C"
