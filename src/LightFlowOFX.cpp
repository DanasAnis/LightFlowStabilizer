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
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <map>
#include <mutex>
#include <sstream>
#include <string>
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
constexpr const char* kParamManualZoom     = "manualZoom";
constexpr const char* kParamRollingShutter = "rollingShutter";
constexpr const char* kParamEdgeFill       = "edgeFill";
constexpr const char* kParamTrackQuality   = "trackQuality";
constexpr const char* kParamCenterMask     = "centerMask";
constexpr const char* kParamSplitWipe      = "splitWipe";
constexpr const char* kParamShowOverlay    = "showOverlay";
constexpr const char* kParamMotionData     = "motionData";
constexpr const char* kParamAnalysisRev    = "analysisRevision";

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

    // Last analyzed clip range / status
    int analyzedStart{0};
    int analyzedEnd{0};
    std::string statusText{"Not analyzed - Click Stabilize"};
    std::string lastBackend{"CPU"};

    // Sequence render state (used by Auto Quality to pick Fast Bilinear during interactive
    // playback/scrubbing and Highest Quality Lanczos-4 during Export/final renders!)
    bool inSequenceRender{false};
    bool sequenceInteractive{true};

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

int proxyWidthFromChoice(int choice) {
    if (choice == 1) return 1280; // High
    if (choice == 2) return 640;  // Fast
    return 960;                   // Standard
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

std::string formatStatusSummary(const SolvedTrajectory& solved, StabilizeMode mode, bool streaming) {
    const char* modeName = (mode == StabilizeMode::Perspective)        ? "Perspective"
                         : (mode == StabilizeMode::Similarity)         ? "Similarity"
                         : (mode == StabilizeMode::TranslationHorizon) ? "Trans+Horizon"
                                                                       : "Translation";
    std::ostringstream oss;
    oss << (streaming ? "Streamed " : "Analyzed ")
        << solved.totalFrames << "f | " << modeName
        << " | Zoom +" << std::fixed << std::setprecision(1)
        << std::max(0.0, (solved.maxAppliedZoom - 1.0) * 100.0) << "%"
        << " | Track " << static_cast<int>(std::round(solved.avgInlierRatio * 100.0)) << "%";
    if (solved.segmentCount > 1) {
        oss << " | " << solved.segmentCount << " shots";
    }
    return oss.str();
}

// Run full optical flow analysis across [fStart, fEnd]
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

    // Always show our built-in native progress window (Linux kdialog/zenity/yad or Windows Win32
    // background UI thread) alongside the host progress suite, since hosts like Lightworks and
    // Resolve often lock their main UI during instanceChanged without displaying a progress bar.
    NativeProgressDialog nativeProgress;
    if (showProgress) {
        nativeProgress.start("LightFlow Stabilizer",
                             "Analyzing optical flow (preparing frames)...");
    }

    const auto tStart = std::chrono::steady_clock::now();
    TrajectoryBlob newBlob;
    cv::Mat prevGray;
    uint64_t anchorHash = 0;
    int decodedCount = 0;
    int distinctFrames = 0;
    uint64_t prevHash = 0;
    bool userCancelled = false;

    // Fetch first valid frame
    int firstValidFrame = fStart;
    for (int f = fStart; f <= fEnd; ++f) {
        OfxPropertySetHandle img = nullptr;
        if (gEffectSuite->clipGetImage(srcClip, static_cast<double>(f), nullptr, &img) == kOfxStatOK && img) {
            ImageView v = wrapOfxImage(img);
            if (v.valid) {
                newBlob.aspectRatio = static_cast<double>(v.width) / static_cast<double>(std::max(1, v.height));
                prevGray = MotionTracker::buildLumaProxy(v, cfg.proxyWidth);
                anchorHash = MotionTracker::computeProxyHash(prevGray);
                prevHash = anchorHash;
                firstValidFrame = f;
                FrameStepMotion initStep;
                initStep.frame = f;
                newBlob.steps[f] = initStep;
                decodedCount = 1;
                distinctFrames = 1;
                gEffectSuite->clipReleaseImage(img);
                break;
            }
            gEffectSuite->clipReleaseImage(img);
        }
    }

    if (decodedCount == 0) {
        nativeProgress.finish();
        if (progV2Open) gProgressSuite2->progressEnd(instance);
        if (progV1Open) gProgressSuite->progressEnd(instance);
        return false;
    }

    const int span = std::max(1, fEnd - firstValidFrame);

    // Periodic Keyframe Anchor Drift Elimination:
    // Eliminates tiny cumulative sub-pixel optical-flow drift on long tripod/slow shots
    // without changing the compact TrajectoryCodec storage format.
    cv::Mat anchorGray = prevGray.clone();
    std::vector<int> anchorWindowFrames;
    double accumDx = 0.0, accumDy = 0.0, accumAng = 0.0, accumLogS = 0.0;
    bool hasPrevStep = false;
    FrameStepMotion prevStep{};

    for (int f = firstValidFrame + 1; f <= fEnd; ++f) {
        const int doneFrames = f - firstValidFrame;
        const double frac = static_cast<double>(doneFrames) / static_cast<double>(span);

        if (progV2Open) {
            if (gProgressSuite2->progressUpdate(instance, frac) != kOfxStatOK) {
                userCancelled = true;
                break;
            }
        } else if (progV1Open) {
            if (gProgressSuite->progressUpdate(instance, frac) != kOfxStatOK) {
                userCancelled = true;
                break;
            }
        }
        if (showProgress) {
            const double elapsedSec = std::chrono::duration<double>(
                std::chrono::steady_clock::now() - tStart).count();
            std::ostringstream lbl;
            lbl << "Analyzing optical flow: frame " << doneFrames << " / " << span
                << " (" << static_cast<int>(std::round(frac * 100.0)) << "%)";
            if (doneFrames >= 4 && elapsedSec > 0.2) {
                double remSec = (elapsedSec / static_cast<double>(doneFrames)) * static_cast<double>(span - doneFrames);
                if (remSec >= 1.0) {
                    lbl << " " << static_cast<int>(std::ceil(remSec)) << "s left";
                }
            }
            if (!nativeProgress.update(frac, lbl.str())) {
                userCancelled = true;
                break;
            }
        }

        OfxPropertySetHandle img = nullptr;
        if (gEffectSuite->clipGetImage(srcClip, static_cast<double>(f), nullptr, &img) == kOfxStatOK && img) {
            ImageView v = wrapOfxImage(img);
            if (v.valid) {
                cv::Mat currGray = MotionTracker::buildLumaProxy(v, cfg.proxyWidth);
                uint64_t currHash = MotionTracker::computeProxyHash(currGray);
                if (currHash != prevHash) {
                    ++distinctFrames;
                }
                prevHash = currHash;

                FrameStepMotion step = MotionTracker::estimateStep(
                    prevGray, currGray, f, cfg, hasPrevStep ? &prevStep : nullptr);
                newBlob.steps[f] = step;
                prevStep = step;
                hasPrevStep = true;

                if ((step.flags & FrameStepMotion::kFlagCut) != 0) {
                    anchorGray = currGray.clone();
                    anchorWindowFrames.clear();
                    accumDx = accumDy = accumAng = accumLogS = 0.0;
                } else {
                    anchorWindowFrames.push_back(f);
                    accumDx   += step.simDx;
                    accumDy   += step.simDy;
                    accumAng  += step.simAngle;
                    accumLogS += step.simLogScale;

                    const double dispFromAnchor = std::hypot(accumDx, accumDy);
                    if (dispFromAnchor > 0.10 || anchorWindowFrames.size() >= 45) {
                        anchorGray = currGray.clone();
                        anchorWindowFrames.clear();
                        accumDx = accumDy = accumAng = accumLogS = 0.0;
                    } else if (anchorWindowFrames.size() >= 15 && !anchorGray.empty()) {
                        FrameStepMotion direct = MotionTracker::estimateStep(anchorGray, currGray, f, cfg);
                        if ((direct.flags & FrameStepMotion::kFlagCut) == 0 &&
                            direct.inlierRatio >= 0.35f && direct.inlierCount >= 40) {
                            const double ddx = direct.simDx - accumDx;
                            const double ddy = direct.simDy - accumDy;
                            const double dang = direct.simAngle - accumAng;
                            const double dls = direct.simLogScale - accumLogS;
                            // Only apply when residual is genuine sub-pixel drift (not an outlier jump)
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
                        anchorGray = currGray.clone();
                        anchorWindowFrames.clear();
                        accumDx = accumDy = accumAng = accumLogS = 0.0;
                    }
                }

                prevGray = std::move(currGray);
                ++decodedCount;
            }
            gEffectSuite->clipReleaseImage(img);
        }
    }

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
    s.mode          = static_cast<StabilizeMode>(std::clamp(getIntParam(pSet, kParamMode, time, 0), 0, 3));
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

// Resolve effective resampling quality from user selection + OpenFX 1.4 interactive/export state.
// Choice 0 = Auto (Fast Bilinear during interactive editing/playback, Lanczos-4 on Export)
// Choice 1 = Lanczos-4 (Always Highest Quality)
// Choice 2 = Bicubic (Always Balanced)
// Choice 3 = Bilinear (Always Fastest)
ResampleQuality resolveEffectiveQuality(OfxImageEffectHandle instance,
                                        PluginInstanceData* inst,
                                        OfxPropertySetHandle inArgs,
                                        OfxParamSetHandle pSet,
                                        double time,
                                        bool* outIsAutoPreview = nullptr) {
    if (outIsAutoPreview) *outIsAutoPreview = false;
    const int qChoice = std::clamp(getIntParam(pSet, kParamResampleQual, time, 0), 0, 3);
    if (qChoice == 1) return ResampleQuality::Lanczos4;
    if (qChoice == 2) return ResampleQuality::Bicubic;
    if (qChoice == 3) return ResampleQuality::Bilinear;

    // Auto mode (0): detect Interactive Preview vs Export / Final Render
    int draftQuality = 0;
    if (inArgs && gPropSuite->propGetInt(inArgs, kOfxImageEffectPropRenderQualityDraft, 0, &draftQuality) == kOfxStatOK &&
        draftQuality != 0) {
        if (outIsAutoPreview) *outIsAutoPreview = true;
        return ResampleQuality::Bilinear;
    }

    int interactiveStatus = 0;
    if (inArgs && gPropSuite->propGetInt(inArgs, kOfxImageEffectPropInteractiveRenderStatus, 0, &interactiveStatus) == kOfxStatOK &&
        interactiveStatus != 0) {
        if (outIsAutoPreview) *outIsAutoPreview = true;
        return ResampleQuality::Bilinear;
    }

    double renderScale[2] = {1.0, 1.0};
    if (inArgs && gPropSuite->propGetDoubleN(inArgs, kOfxImageEffectPropRenderScale, 2, renderScale) == kOfxStatOK) {
        if (renderScale[0] < 0.99 || renderScale[1] < 0.99) {
            if (outIsAutoPreview) *outIsAutoPreview = true;
            return ResampleQuality::Bilinear;
        }
    }

    bool inSeq = false;
    bool seqInter = true;
    if (inst) {
        std::lock_guard<std::mutex> lk(inst->mtx);
        inSeq = inst->inSequenceRender;
        seqInter = inst->sequenceInteractive;
    }
    if (inSeq) {
        if (!seqInter) {
            // Non-interactive sequence render = Export -> ALWAYS highest quality Lanczos-4!
            return ResampleQuality::Lanczos4;
        }
        if (outIsAutoPreview) *outIsAutoPreview = true;
        return ResampleQuality::Bilinear;
    }

    // Check effect instance interactive flag (hosts mark export clones with IsInteractive = 0)
    OfxPropertySetHandle effProps = nullptr;
    if (instance && gEffectSuite->getPropertySet(instance, &effProps) == kOfxStatOK && effProps) {
        int instInter = 0;
        if (gPropSuite->propGetInt(effProps, kOfxPropIsInteractive, 0, &instInter) == kOfxStatOK) {
            if (instInter != 0) {
                if (outIsAutoPreview) *outIsAutoPreview = true;
                return ResampleQuality::Bilinear;
            }
            return ResampleQuality::Lanczos4;
        }
    }

    // Safe default if host does not report any interactive/export state: full Lanczos-4 quality!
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
                            double dispMin, double dispMax, bool animates) {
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
    };

    auto defineBool = [&](const char* name, const char* label, const char* hint, int defVal) {
        OfxPropertySetHandle p = nullptr;
        gParamSuite->paramDefine(pSet, kOfxParamTypeBoolean, name, &p);
        gPropSuite->propSetString(p, kOfxPropLabel, 0, label);
        gPropSuite->propSetString(p, kOfxParamPropHint, 0, hint);
        gPropSuite->propSetInt(p, kOfxParamPropDefault, 0, defVal);
        gPropSuite->propSetInt(p, kOfxParamPropAnimates, 0, 0);
    };

    OfxPropertySetHandle p = nullptr;

    // 1. Stabilize / Reset buttons
    gParamSuite->paramDefine(pSet, kOfxParamTypePushButton, kParamAnalyzeBtn, &p);
    gPropSuite->propSetString(p, kOfxPropLabel, 0, "Stabilize");
    gPropSuite->propSetString(p, kOfxParamPropHint, 0,
        "Analyze clip optical flow and compute optimal stabilization path");

    gParamSuite->paramDefine(pSet, kOfxParamTypePushButton, kParamResetBtn, &p);
    gPropSuite->propSetString(p, kOfxPropLabel, 0, "Reset Analysis");
    gPropSuite->propSetString(p, kOfxParamPropHint, 0,
        "Clear analyzed motion data and pass original video through untouched");

    gParamSuite->paramDefine(pSet, kOfxParamTypeString, kParamStatus, &p);
    gPropSuite->propSetString(p, kOfxPropLabel, 0, "Status");
    gPropSuite->propSetString(p, kOfxParamPropDefault, 0, "Not analyzed - Click Stabilize");
    gPropSuite->propSetString(p, kOfxParamPropStringMode, 0, kOfxParamStringIsSingleLine);
    gPropSuite->propSetInt(p, kOfxParamPropEnabled, 0, 0);
    gPropSuite->propSetInt(p, kOfxParamPropAnimates, 0, 0);
    // Keep EvaluateOnChange = 0 so status text updates never abort/invalidate interactive renders;
    // Stabilize and Reset explicitly trigger viewer redraws via kParamAnalysisRev.
    gPropSuite->propSetInt(p, kOfxParamPropEvaluateOnChange, 0, 0);

    // 2. Core Stabilization Controls
    gParamSuite->paramDefine(pSet, kOfxParamTypeChoice, kParamMode, &p);
    gPropSuite->propSetString(p, kOfxPropLabel, 0, "Mode");
    gPropSuite->propSetString(p, kOfxParamPropHint, 0,
        "Perspective (8-DOF), Similarity (4-DOF), Translation (X/Y), or Translation + Horizon (Rigid X/Y + Roll Lock, no zoom/perspective wobble)");
    gPropSuite->propSetString(p, kOfxParamPropChoiceOption, 0, "Perspective");
    gPropSuite->propSetString(p, kOfxParamPropChoiceOption, 1, "Similarity");
    gPropSuite->propSetString(p, kOfxParamPropChoiceOption, 2, "Translation");
    gPropSuite->propSetString(p, kOfxParamPropChoiceOption, 3, "Translation + Horizon");
    gPropSuite->propSetInt(p, kOfxParamPropDefault, 0, 0);
    gPropSuite->propSetInt(p, kOfxParamPropAnimates, 0, 0);

    defineBool(kParamCameraLock, "Camera Lock",
               "Lock camera to a stationary tripod-like view (centered on clip midpoint)", 0);

    gParamSuite->paramDefine(pSet, kOfxParamTypeChoice, kParamZoomMode, &p);
    gPropSuite->propSetString(p, kOfxPropLabel, 0, "Zoom");
    gPropSuite->propSetString(p, kOfxParamPropHint, 0,
        "Auto Fixed keeps constant minimal zoom across clip; Auto Dynamic relaxes to 1.0x during calm sections");
    gPropSuite->propSetString(p, kOfxParamPropChoiceOption, 0, "Auto (Fixed Clip)");
    gPropSuite->propSetString(p, kOfxParamPropChoiceOption, 1, "Auto (Dynamic)");
    gPropSuite->propSetString(p, kOfxParamPropChoiceOption, 2, "Off (Manual Only)");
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

    // 3. Quality, Algorithm & Tracking Controls
    gParamSuite->paramDefine(pSet, kOfxParamTypeChoice, kParamPathSolver, &p);
    gPropSuite->propSetString(p, kOfxPropLabel, 0, "Path Solver");
    gPropSuite->propSetString(p, kOfxParamPropHint, 0,
        "Cinematic L1 produces tripod holds and linear dolly pans; Zero-Phase Gaussian gives classic low-pass smoothing");
    gPropSuite->propSetString(p, kOfxParamPropChoiceOption, 0, "Cinematic L1 (Optimal Path)");
    gPropSuite->propSetString(p, kOfxParamPropChoiceOption, 1, "Zero-Phase Gaussian");
    gPropSuite->propSetInt(p, kOfxParamPropDefault, 0, 0);
    gPropSuite->propSetInt(p, kOfxParamPropAnimates, 0, 0);

    gParamSuite->paramDefine(pSet, kOfxParamTypeChoice, kParamResampleQual, &p);
    gPropSuite->propSetString(p, kOfxPropLabel, 0, "Resampling Quality");
    gPropSuite->propSetString(p, kOfxParamPropHint, 0,
        "Auto uses ultra-fast Bilinear during timeline playback/editing and automatically switches to full Lanczos-4 on Export");
    gPropSuite->propSetString(p, kOfxParamPropChoiceOption, 0, "Auto (Fast Preview / Lanczos-4 Export)");
    gPropSuite->propSetString(p, kOfxParamPropChoiceOption, 1, "Lanczos-4 (Always Highest Quality)");
    gPropSuite->propSetString(p, kOfxParamPropChoiceOption, 2, "Bicubic (Always Balanced)");
    gPropSuite->propSetString(p, kOfxParamPropChoiceOption, 3, "Bilinear (Always Fastest)");
    gPropSuite->propSetInt(p, kOfxParamPropDefault, 0, 0);
    gPropSuite->propSetInt(p, kOfxParamPropAnimates, 0, 0);

    gParamSuite->paramDefine(pSet, kOfxParamTypeChoice, kParamAccelMode, &p);
    gPropSuite->propSetString(p, kOfxPropLabel, 0, "GPU / Acceleration");
    gPropSuite->propSetString(p, kOfxParamPropHint, 0,
        "Auto uses CUDA/OpenGL/Vulkan GPU (NVIDIA, AMD, Intel) with fast multi-core CPU fallback");
    gPropSuite->propSetString(p, kOfxParamPropChoiceOption, 0, "Auto (CUDA / OpenGL / Vulkan)");
    gPropSuite->propSetString(p, kOfxParamPropChoiceOption, 1, "CUDA GPU (NVIDIA)");
    gPropSuite->propSetString(p, kOfxParamPropChoiceOption, 2, "Vulkan GPU (NVIDIA / AMD / Intel)");
    gPropSuite->propSetString(p, kOfxParamPropChoiceOption, 3, "CPU (Fast Multi-Core)");
    gPropSuite->propSetInt(p, kOfxParamPropDefault, 0, 0);
    gPropSuite->propSetInt(p, kOfxParamPropAnimates, 0, 0);

    defineDouble(kParamManualZoom, "Manual Zoom",
                 "Optional additional zoom percentage on top of Auto-Zoom",
                 0.0, 0.0, 50.0, 0.0, 25.0, true);

    defineDouble(kParamRollingShutter, "Roll Shutter",
                 "Compensates CMOS sensor jello/skew wobble on mirrorless cameras & phones (0 = off, 0.35-0.65 typical)",
                 0.0, 0.0, 1.0, 0.0, 1.0, false);

    gParamSuite->paramDefine(pSet, kOfxParamTypeChoice, kParamEdgeFill, &p);
    gPropSuite->propSetString(p, kOfxPropLabel, 0, "Edge Fill (Zoom Off)");
    gPropSuite->propSetString(p, kOfxParamPropHint, 0,
        "How out-of-frame borders are filled when Auto-Zoom is turned Off");
    gPropSuite->propSetString(p, kOfxParamPropChoiceOption, 0, "Black");
    gPropSuite->propSetString(p, kOfxParamPropChoiceOption, 1, "Mirror (Reflect)");
    gPropSuite->propSetString(p, kOfxParamPropChoiceOption, 2, "Replicate");
    gPropSuite->propSetInt(p, kOfxParamPropDefault, 0, 0);
    gPropSuite->propSetInt(p, kOfxParamPropAnimates, 0, 0);

    gParamSuite->paramDefine(pSet, kOfxParamTypeChoice, kParamTrackQuality, &p);
    gPropSuite->propSetString(p, kOfxPropLabel, 0, "Tracking Accuracy");
    gPropSuite->propSetString(p, kOfxParamPropHint, 0,
        "Analysis proxy resolution (only affects optical flow tracking, output is always full original resolution)");
    gPropSuite->propSetString(p, kOfxParamPropChoiceOption, 0, "Standard (960px)");
    gPropSuite->propSetString(p, kOfxParamPropChoiceOption, 1, "High (1280px)");
    gPropSuite->propSetString(p, kOfxParamPropChoiceOption, 2, "Fast (640px)");
    gPropSuite->propSetInt(p, kOfxParamPropDefault, 0, 0);
    gPropSuite->propSetInt(p, kOfxParamPropAnimates, 0, 0);

    defineDouble(kParamCenterMask, "Center Mask",
                 "Exclude central fraction of frame from tracking (helpful for large moving foreground subjects)",
                 0.0, 0.0, 0.7, 0.0, 0.7, false);

    defineDouble(kParamSplitWipe, "Split Wipe",
                 "Drag left to compare Stabilized (left) vs Original (right)",
                 1.0, 0.0, 1.0, 0.0, 1.0, true);

    defineBool(kParamShowOverlay, "Show Diagnostics Overlay",
               "Display safe crop guide, crosshair, and zoom/tracking readout", 0);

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
    bool shouldWrite = false;
    {
        std::lock_guard<std::mutex> lk(inst->mtx);
        if (inst->dirtyMotionParam && inst->hasMotion && !inst->blob.steps.empty()) {
            payloadToSave = TrajectoryCodec::encode(inst->blob);
            inst->lastDecodedPayload = payloadToSave;
            statusToSave = inst->statusText;
            inst->dirtyMotionParam = false;
            shouldWrite = true;
        }
    }

    if (shouldWrite) {
        OfxParamSetHandle pSet = nullptr;
        if (gEffectSuite->getParamSet(instance, &pSet) == kOfxStatOK && pSet) {
            setStringParamSafe(pSet, kParamMotionData, payloadToSave);
            setStringParamSafe(pSet, kParamStatus, statusToSave);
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

        AnalysisConfig cfg;
        cfg.proxyWidth = proxyWidthFromChoice(getIntParam(pSet, kParamTrackQuality, curTime, 0));
        cfg.centerMask = getDoubleParam(pSet, kParamCenterMask, curTime, 0.0);

        int f0 = 0, f1 = 0;
        queryClipFrameRange(srcClip, curTime, f0, f1);

        // Probe if host permits temporal clipGetImage inside instanceChanged
        TemporalProbeResult probe = probeTemporalFetch(srcClip, f0, f1, cfg.proxyWidth);
        if (probe == TemporalProbeResult::OkDistinct) {
            bool cancelled = false;
            bool ok = runFullAnalysis(instance, inst, srcClip, f0, f1, cfg, true, true, &cancelled);
            if (cancelled) {
                {
                    std::lock_guard<std::mutex> lk(inst->mtx);
                    inst->statusText = "Analysis cancelled";
                }
                setStringParamSafe(pSet, kParamStatus, "Analysis cancelled");
                return kOfxStatOK;
            }
            if (ok) {
                SolveSettings ss = readSolveSettings(pSet, curTime, inst->blob.aspectRatio);
                ss.manualZoomPct = 0.0;
                SolvedTrajectory solved = PathSolver::solve(inst->blob.steps, ss);
                std::string summary = formatStatusSummary(solved, ss.mode, false);
                {
                    std::lock_guard<std::mutex> lk(inst->mtx);
                    inst->solved = std::move(solved);
                    inst->lastSolveKey = makeSolveKey(inst->trajectoryVersion, ss);
                    inst->hasSolved = true;
                    inst->statusText = summary;
                }
                setStringParamSafe(pSet, kParamStatus, summary);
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
        setStringParamSafe(pSet, kParamStatus, "Analyzing on render...");
        bumpRevisionParam(pSet);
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
        setStringParamSafe(pSet, kParamMotionData, "");
        setStringParamSafe(pSet, kParamStatus, "Not analyzed - Click Stabilize");
        bumpRevisionParam(pSet);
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
                summary = formatStatusSummary(inst->solved, ss.mode, inst->streamingMode);
                if (summary != inst->statusText) {
                    inst->statusText = summary;
                    changed = true;
                }
            }
            if (changed) {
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

    // 2. If analysis was deferred from instanceChanged -> execute cleanly here inside render()!
    bool doDeferredAnalysis = false;
    {
        std::lock_guard<std::mutex> lk(inst->mtx);
        doDeferredAnalysis = inst->pendingRenderAnalysis;
        inst->pendingRenderAnalysis = false;
    }

    if (doDeferredAnalysis) {
        AnalysisConfig cfg;
        cfg.proxyWidth = proxyWidthFromChoice(getIntParam(pSet, kParamTrackQuality, time, 0));
        cfg.centerMask = getDoubleParam(pSet, kParamCenterMask, time, 0.0);

        int f0 = 0, f1 = 0;
        queryClipFrameRange(srcClip, time, f0, f1);

        TemporalProbeResult probe = probeTemporalFetch(srcClip, f0, f1, cfg.proxyWidth);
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

    // 3. Check if host requested Zero-Copy OpenFX CUDA or OpenGL GPU Rendering!
    int cudaEnabled = 0;
    int openGLEnabled = 0;
    gPropSuite->propGetInt(inArgs, kOfxImageEffectPropCudaEnabled, 0, &cudaEnabled);
    gPropSuite->propGetInt(inArgs, kOfxImageEffectPropOpenGLEnabled, 0, &openGLEnabled);
    const AccelMode accelMode = static_cast<AccelMode>(
        std::clamp(getIntParam(pSet, kParamAccelMode, time, 0), 0, 3));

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
                inst->statusText = formatStatusSummary(inst->solved, baseSs.mode, inst->streamingMode);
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

    // Tier 1A: Zero-Copy OpenFX CUDA Render (host hands VRAM pointers + optional cudaStream_t)
    if (cudaEnabled != 0 && accelMode != AccelMode::ForceCpu && accelMode != AccelMode::ForceVulkan) {
        bool canUseCuda = false;
        {
            std::lock_guard<std::mutex> lk(inst->mtx);
            canUseCuda = !inst->streamingMode;
        }
        if (canUseCuda) {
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
                        warpOpts.quality   = resolveEffectiveQuality(instance, inst, inArgs, pSet, time);
                        warpOpts.accelMode = accelMode;
                        warpOpts.edgeFill  = (ss.zoomMode != ZoomMode::Off)
                                                 ? EdgeFillMode::Replicate
                                                 : static_cast<EdgeFillMode>(std::clamp(getIntParam(pSet, kParamEdgeFill, time, 0), 0, 2));
                        warpOpts.splitWipe = std::clamp(getDoubleParam(pSet, kParamSplitWipe, time, 1.0), 0.0, 1.0);

                        SolvedFrame solvedFrame;
                        std::string hudStr;
                        resolveFrame(ss, solvedFrame, hudStr);

                        // Positive rowBytes in OpenFX means row 0 = BOTTOM -> conjugate by FlipY
                        const NormDims srcDims = NormDims::fromSize(srcW, srcH);
                        const NormDims dstDims = NormDims::fromSize(dstW, dstH);
                        const cv::Matx33d H_inv_px = normToPixelHomography(
                            flipYHomography(solvedFrame.invWarpNorm), srcDims, dstDims);

                        bool cuOk = sharedCudaWarper().warpDeviceBuffers(
                            srcPtr, srcW, srcH, srcRowBytes,
                            dstPtr, dstW, dstH, dstRowBytes,
                            bitDepth, H_inv_px, warpOpts, (bitDepth == 32), cudaStream);

                        gEffectSuite->clipReleaseImage(srcImg);
                        gEffectSuite->clipReleaseImage(dstImg);
                        if (cuOk) {
                            std::lock_guard<std::mutex> lk(inst->mtx);
                            inst->lastBackend = "CUDA Zero-Copy (" + sharedCudaWarper().deviceName() + ")";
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
    }

    // Tier 1B: Zero-Copy OpenFX OpenGL Render (NVIDIA, AMD Mesa, Intel Mesa)
    if (openGLEnabled != 0 && gOpenGLSuite != nullptr && accelMode != AccelMode::ForceCpu) {
        bool canUseGL = false;
        {
            std::lock_guard<std::mutex> lk(inst->mtx);
            canUseGL = !inst->streamingMode;
        }
        if (canUseGL) {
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
                    warpOpts.quality     = resolveEffectiveQuality(instance, inst, inArgs, pSet, time);
                    warpOpts.accelMode   = accelMode;
                    warpOpts.edgeFill    = (ss.zoomMode != ZoomMode::Off)
                                               ? EdgeFillMode::Replicate
                                               : static_cast<EdgeFillMode>(std::clamp(getIntParam(pSet, kParamEdgeFill, time, 0), 0, 2));
                    warpOpts.splitWipe   = std::clamp(getDoubleParam(pSet, kParamSplitWipe, time, 1.0), 0.0, 1.0);
                    warpOpts.showOverlay = (getIntParam(pSet, kParamShowOverlay, time, 0) != 0);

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
                        return kOfxStatOK;
                    }
                    return kOfxStatGLRenderFailed;
                }
                gOpenGLSuite->clipFreeTexture(dstTex);
            }
            return kOfxStatGLRenderFailed;
        }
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
            AnalysisConfig cfg;
            cfg.proxyWidth = proxyWidthFromChoice(getIntParam(pSet, kParamTrackQuality, time, 0));
            cfg.centerMask = getDoubleParam(pSet, kParamCenterMask, time, 0.0);

            cv::Mat currGray = MotionTracker::buildLumaProxy(srcView, cfg.proxyWidth);
            uint64_t currHash = MotionTracker::computeProxyHash(currGray);

            std::lock_guard<std::mutex> lk(inst->mtx);
            if (inst->blob.steps.find(frameIdx) == inst->blob.steps.end()) {
                inst->blob.aspectRatio = aspect;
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
    bool isAutoPreview = false;
    WarpRenderOptions warpOpts;
    warpOpts.quality     = resolveEffectiveQuality(instance, inst, inArgs, pSet, time, &isAutoPreview);
    warpOpts.accelMode   = accelMode;
    // When Auto-Zoom guarantees full-frame containment, use Replicate for the outer Lanczos-4 filter taps
    // so black border zeros never bleed into the outermost 1-2 edge pixels.
    warpOpts.edgeFill    = (ss.zoomMode != ZoomMode::Off)
                               ? EdgeFillMode::Replicate
                               : static_cast<EdgeFillMode>(std::clamp(getIntParam(pSet, kParamEdgeFill, time, 0), 0, 2));
    warpOpts.splitWipe   = std::clamp(getDoubleParam(pSet, kParamSplitWipe, time, 1.0), 0.0, 1.0);
    warpOpts.showOverlay = (getIntParam(pSet, kParamShowOverlay, time, 0) != 0);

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
                inst->statusText = formatStatusSummary(inst->solved, baseSs.mode, inst->streamingMode);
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
            if (warpOpts.showOverlay) {
                warpOpts.hudText = "Not analyzed - Click Stabilize";
                FrameWarper::renderFrame(srcView, dstView, solvedFrame, warpOpts);
            }
        }
    } else {
        std::string backendUsed;
        if (warpOpts.showOverlay) {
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
            if (isAutoPreview) {
                oss << " [Preview]";
            } else if (getIntParam(pSet, kParamResampleQual, time, 0) == 0) {
                oss << " [Export HQ]";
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
        }
    }

    gEffectSuite->clipReleaseImage(srcImg);
    gEffectSuite->clipReleaseImage(dstImg);
    return kOfxStatOK;
}

OfxStatus actionBeginSequenceRender(OfxImageEffectHandle instance, OfxPropertySetHandle inArgs) {
    PluginInstanceData* inst = getInstanceData(instance);
    if (!inst) return kOfxStatReplyDefault;
    int interactive = 1;
    if (inArgs) {
        gPropSuite->propGetInt(inArgs, kOfxPropIsInteractive, 0, &interactive);
    }
    std::lock_guard<std::mutex> lk(inst->mtx);
    inst->inSequenceRender = true;
    inst->sequenceInteractive = (interactive != 0);
    return kOfxStatOK;
}

OfxStatus actionEndSequenceRender(OfxImageEffectHandle instance, OfxPropertySetHandle /*inArgs*/) {
    PluginInstanceData* inst = getInstanceData(instance);
    if (!inst) return kOfxStatReplyDefault;
    std::lock_guard<std::mutex> lk(inst->mtx);
    inst->inSequenceRender = false;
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
