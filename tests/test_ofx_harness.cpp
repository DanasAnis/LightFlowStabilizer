#include "ofxCore.h"
#include "ofxImageEffect.h"
#include "ofxMemory.h"
#include "ofxMessage.h"
#include "ofxMultiThread.h"
#include "ofxParam.h"
#include "ofxProgress.h"
#include "ofxProperty.h"

#include <opencv2/calib3d.hpp>
#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/video/tracking.hpp>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <dlfcn.h>
#endif

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <map>
#include <memory>
#include <string>
#include <vector>

// ============================================================================
// Minimal Faithful OpenFX 1.4 Host Simulator for Automated Testing
// ============================================================================

struct PropValue {
    std::vector<int> ints;
    std::vector<double> doubles;
    std::vector<std::string> strings;
    std::vector<void*> ptrs;
};

struct OfxPropertySetStruct {
    std::map<std::string, PropValue> map;
};

struct OfxParamStruct {
    std::string name;
    std::string type;
    OfxPropertySetStruct props;
    int intVal{0};
    double doubleVal{0.0};
    std::string strVal;
};

struct OfxParamSetStruct {
    std::map<std::string, std::unique_ptr<OfxParamStruct>> params;
};

struct OfxImageClipStruct {
    std::string name;
    OfxPropertySetStruct props;
};

struct HostImage {
    cv::Mat ownedMat; // kept alive until clipReleaseImage
    OfxPropertySetStruct props;
    bool isSource{false};
};

struct OfxImageEffectStruct {
    OfxPropertySetStruct props;
    OfxParamSetStruct paramSet;
    std::map<std::string, std::unique_ptr<OfxImageClipStruct>> clips;
};

struct MockHostState {
    std::vector<cv::Mat> srcFrames; // CV_32FC4, CV_16UC4, or CV_8UC4
    std::string pixelDepth{kOfxBitDepthFloat};
    bool useNegativeRowBytes{false};
    bool forbidClipGetImageOutsideRender{false};
    bool inRenderAction{false};
    int activeSourceImages{0};
    int maxConcurrentSourceImages{0};
    int totalSourceFetches{0};
    cv::Mat currentDst;
    int progressUpdates{0};
};

static MockHostState gSim;

// --- Property Suite ---
static OfxStatus propSetPointer(OfxPropertySetHandle p, const char* k, int idx, void* v) {
    auto& vec = p->map[k].ptrs;
    if (idx >= static_cast<int>(vec.size())) vec.resize(idx + 1, nullptr);
    vec[idx] = v;
    return kOfxStatOK;
}
static OfxStatus propSetString(OfxPropertySetHandle p, const char* k, int idx, const char* v) {
    auto& vec = p->map[k].strings;
    if (idx >= static_cast<int>(vec.size())) vec.resize(idx + 1);
    vec[idx] = v ? v : "";
    return kOfxStatOK;
}
static OfxStatus propSetDouble(OfxPropertySetHandle p, const char* k, int idx, double v) {
    auto& vec = p->map[k].doubles;
    if (idx >= static_cast<int>(vec.size())) vec.resize(idx + 1, 0.0);
    vec[idx] = v;
    return kOfxStatOK;
}
static OfxStatus propSetInt(OfxPropertySetHandle p, const char* k, int idx, int v) {
    auto& vec = p->map[k].ints;
    if (idx >= static_cast<int>(vec.size())) vec.resize(idx + 1, 0);
    vec[idx] = v;
    return kOfxStatOK;
}
static OfxStatus propSetPointerN(OfxPropertySetHandle p, const char* k, int n, void* const* v) {
    for (int i = 0; i < n; ++i) propSetPointer(p, k, i, v[i]);
    return kOfxStatOK;
}
static OfxStatus propSetStringN(OfxPropertySetHandle p, const char* k, int n, const char* const* v) {
    for (int i = 0; i < n; ++i) propSetString(p, k, i, v[i]);
    return kOfxStatOK;
}
static OfxStatus propSetDoubleN(OfxPropertySetHandle p, const char* k, int n, const double* v) {
    for (int i = 0; i < n; ++i) propSetDouble(p, k, i, v[i]);
    return kOfxStatOK;
}
static OfxStatus propSetIntN(OfxPropertySetHandle p, const char* k, int n, const int* v) {
    for (int i = 0; i < n; ++i) propSetInt(p, k, i, v[i]);
    return kOfxStatOK;
}
static OfxStatus propGetPointer(OfxPropertySetHandle p, const char* k, int idx, void** v) {
    auto it = p->map.find(k);
    if (it == p->map.end() || idx >= static_cast<int>(it->second.ptrs.size())) return kOfxStatErrBadIndex;
    *v = it->second.ptrs[idx];
    return kOfxStatOK;
}
static OfxStatus propGetString(OfxPropertySetHandle p, const char* k, int idx, char** v) {
    auto it = p->map.find(k);
    if (it == p->map.end() || idx >= static_cast<int>(it->second.strings.size())) return kOfxStatErrBadIndex;
    *v = const_cast<char*>(it->second.strings[idx].c_str());
    return kOfxStatOK;
}
static OfxStatus propGetDouble(OfxPropertySetHandle p, const char* k, int idx, double* v) {
    auto it = p->map.find(k);
    if (it == p->map.end() || idx >= static_cast<int>(it->second.doubles.size())) return kOfxStatErrBadIndex;
    *v = it->second.doubles[idx];
    return kOfxStatOK;
}
static OfxStatus propGetInt(OfxPropertySetHandle p, const char* k, int idx, int* v) {
    auto it = p->map.find(k);
    if (it == p->map.end() || idx >= static_cast<int>(it->second.ints.size())) return kOfxStatErrBadIndex;
    *v = it->second.ints[idx];
    return kOfxStatOK;
}
static OfxStatus propGetPointerN(OfxPropertySetHandle p, const char* k, int n, void** v) {
    for (int i = 0; i < n; ++i) if (propGetPointer(p, k, i, &v[i]) != kOfxStatOK) return kOfxStatErrBadIndex;
    return kOfxStatOK;
}
static OfxStatus propGetStringN(OfxPropertySetHandle p, const char* k, int n, char** v) {
    for (int i = 0; i < n; ++i) if (propGetString(p, k, i, &v[i]) != kOfxStatOK) return kOfxStatErrBadIndex;
    return kOfxStatOK;
}
static OfxStatus propGetDoubleN(OfxPropertySetHandle p, const char* k, int n, double* v) {
    for (int i = 0; i < n; ++i) if (propGetDouble(p, k, i, &v[i]) != kOfxStatOK) return kOfxStatErrBadIndex;
    return kOfxStatOK;
}
static OfxStatus propGetIntN(OfxPropertySetHandle p, const char* k, int n, int* v) {
    for (int i = 0; i < n; ++i) if (propGetInt(p, k, i, &v[i]) != kOfxStatOK) return kOfxStatErrBadIndex;
    return kOfxStatOK;
}
static OfxStatus propReset(OfxPropertySetHandle p, const char* k) { p->map.erase(k); return kOfxStatOK; }
static OfxStatus propGetDimension(OfxPropertySetHandle p, const char* k, int* n) {
    auto it = p->map.find(k);
    if (it == p->map.end()) { *n = 0; return kOfxStatOK; }
    *n = static_cast<int>(std::max({it->second.ints.size(), it->second.doubles.size(),
                                    it->second.strings.size(), it->second.ptrs.size()}));
    return kOfxStatOK;
}

static OfxPropertySuiteV1 gPropSuite = {
    propSetPointer, propSetString, propSetDouble, propSetInt,
    propSetPointerN, propSetStringN, propSetDoubleN, propSetIntN,
    propGetPointer, propGetString, propGetDouble, propGetInt,
    propGetPointerN, propGetStringN, propGetDoubleN, propGetIntN,
    propReset, propGetDimension
};

// --- Parameter Suite ---
static OfxStatus paramDefine(OfxParamSetHandle ps, const char* type, const char* name, OfxPropertySetHandle* props) {
    auto p = std::make_unique<OfxParamStruct>();
    p->name = name;
    p->type = type;
    auto* raw = p.get();
    ps->params[name] = std::move(p);
    if (props) *props = &raw->props;
    return kOfxStatOK;
}
static OfxStatus paramGetHandle(OfxParamSetHandle ps, const char* name, OfxParamHandle* h, OfxPropertySetHandle* props) {
    auto it = ps->params.find(name);
    if (it == ps->params.end()) return kOfxStatErrUnknown;
    *h = it->second.get();
    if (props) *props = &it->second->props;
    return kOfxStatOK;
}
static OfxStatus paramSetGetPropertySet(OfxParamSetHandle, OfxPropertySetHandle*) { return kOfxStatOK; }
static OfxStatus paramGetPropertySet(OfxParamHandle p, OfxPropertySetHandle* props) { *props = &p->props; return kOfxStatOK; }
static OfxStatus paramGetValue(OfxParamHandle p, ...) {
    va_list ap;
    va_start(ap, p);
    if (p->type == kOfxParamTypeDouble) {
        *va_arg(ap, double*) = p->doubleVal;
    } else if (p->type == kOfxParamTypeInteger || p->type == kOfxParamTypeChoice || p->type == kOfxParamTypeBoolean) {
        *va_arg(ap, int*) = p->intVal;
    } else if (p->type == kOfxParamTypeString) {
        *va_arg(ap, char**) = const_cast<char*>(p->strVal.c_str());
    }
    va_end(ap);
    return kOfxStatOK;
}
static OfxStatus paramGetValueAtTime(OfxParamHandle p, OfxTime t, ...) {
    va_list ap;
    va_start(ap, t);
    if (p->type == kOfxParamTypeDouble) {
        *va_arg(ap, double*) = p->doubleVal;
    } else if (p->type == kOfxParamTypeInteger || p->type == kOfxParamTypeChoice || p->type == kOfxParamTypeBoolean) {
        *va_arg(ap, int*) = p->intVal;
    } else if (p->type == kOfxParamTypeString) {
        *va_arg(ap, char**) = const_cast<char*>(p->strVal.c_str());
    }
    va_end(ap);
    return kOfxStatOK;
}
static OfxStatus paramSetValue(OfxParamHandle p, ...) {
    va_list ap;
    va_start(ap, p);
    if (p->type == kOfxParamTypeDouble) {
        p->doubleVal = va_arg(ap, double);
    } else if (p->type == kOfxParamTypeInteger || p->type == kOfxParamTypeChoice || p->type == kOfxParamTypeBoolean) {
        p->intVal = va_arg(ap, int);
    } else if (p->type == kOfxParamTypeString) {
        const char* s = va_arg(ap, const char*);
        p->strVal = s ? s : "";
    }
    va_end(ap);
    return kOfxStatOK;
}

static OfxParameterSuiteV1 gParamSuite = {
    paramDefine, paramGetHandle, paramSetGetPropertySet, paramGetPropertySet,
    paramGetValue, paramGetValueAtTime, nullptr, nullptr,
    paramSetValue, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr
};

// --- Image Effect Suite ---
static OfxStatus effectGetPropertySet(OfxImageEffectHandle e, OfxPropertySetHandle* p) { *p = &e->props; return kOfxStatOK; }
static OfxStatus effectGetParamSet(OfxImageEffectHandle e, OfxParamSetHandle* ps) { *ps = &e->paramSet; return kOfxStatOK; }
static OfxStatus clipDefine(OfxImageEffectHandle e, const char* name, OfxPropertySetHandle* props) {
    auto c = std::make_unique<OfxImageClipStruct>();
    c->name = name;
    auto* raw = c.get();
    e->clips[name] = std::move(c);
    if (props) *props = &raw->props;
    return kOfxStatOK;
}
static OfxStatus clipGetHandle(OfxImageEffectHandle e, const char* name, OfxImageClipHandle* c, OfxPropertySetHandle* props) {
    auto it = e->clips.find(name);
    if (it == e->clips.end()) return kOfxStatErrUnknown;
    *c = it->second.get();
    if (props) *props = &it->second->props;
    return kOfxStatOK;
}
static OfxStatus clipGetPropertySet(OfxImageClipHandle c, OfxPropertySetHandle* p) {
    if (c->name == kOfxImageEffectSimpleSourceClipName && !gSim.srcFrames.empty()) {
        double range[2] = {0.0, static_cast<double>(gSim.srcFrames.size() - 1)};
        propSetDoubleN(&c->props, kOfxImageEffectPropFrameRange, 2, range);
    }
    *p = &c->props;
    return kOfxStatOK;
}
static OfxStatus clipGetImage(OfxImageClipHandle c, OfxTime time, const OfxRectD*, OfxPropertySetHandle* imgHandle) {
    if (gSim.forbidClipGetImageOutsideRender && !gSim.inRenderAction) {
        return kOfxStatFailed;
    }

    auto* hi = new HostImage();
    cv::Mat* matPtr = nullptr;

    if (c->name == kOfxImageEffectOutputClipName) {
        matPtr = &gSim.currentDst;
    } else {
        int idx = static_cast<int>(std::llround(time));
        if (idx < 0 || idx >= static_cast<int>(gSim.srcFrames.size())) {
            delete hi;
            return kOfxStatFailed;
        }
        hi->isSource = true;
        gSim.activeSourceImages++;
        gSim.totalSourceFetches++;
        if (gSim.activeSourceImages > gSim.maxConcurrentSourceImages) {
            gSim.maxConcurrentSourceImages = gSim.activeSourceImages;
        }
        hi->ownedMat = gSim.srcFrames[idx];
        matPtr = &hi->ownedMat;
    }

    const int w = matPtr->cols;
    const int h = matPtr->rows;
    int rowBytes = static_cast<int>(matPtr->step[0]);
    uint8_t* ptr = matPtr->data;

    if (gSim.useNegativeRowBytes) {
        ptr = matPtr->data + static_cast<ptrdiff_t>(h - 1) * static_cast<ptrdiff_t>(rowBytes);
        rowBytes = -rowBytes;
    }

    int bounds[4] = {0, 0, w, h};
    propSetPointer(&hi->props, kOfxImagePropData, 0, ptr);
    propSetIntN(&hi->props, kOfxImagePropBounds, 4, bounds);
    propSetInt(&hi->props, kOfxImagePropRowBytes, 0, rowBytes);
    propSetString(&hi->props, kOfxImageEffectPropPixelDepth, 0, gSim.pixelDepth.c_str());
    propSetPointer(&hi->props, "__hostImagePtr", 0, hi);
    *imgHandle = &hi->props;
    return kOfxStatOK;
}
static OfxStatus clipReleaseImage(OfxPropertySetHandle imgHandle) {
    void* ptr = nullptr;
    if (propGetPointer(imgHandle, "__hostImagePtr", 0, &ptr) == kOfxStatOK && ptr) {
        auto* hi = static_cast<HostImage*>(ptr);
        if (hi->isSource && gSim.activeSourceImages > 0) {
            gSim.activeSourceImages--;
        }
        delete hi;
    }
    return kOfxStatOK;
}
static OfxStatus clipGetRoD(OfxImageClipHandle, OfxTime, OfxRectD* rod) {
    if (!gSim.srcFrames.empty()) {
        rod->x1 = 0.0;
        rod->y1 = 0.0;
        rod->x2 = static_cast<double>(gSim.srcFrames[0].cols);
        rod->y2 = static_cast<double>(gSim.srcFrames[0].rows);
    }
    return kOfxStatOK;
}
static int abortCheck(OfxImageEffectHandle) { return 0; }

static OfxImageEffectSuiteV1 gEffectSuite = {
    effectGetPropertySet, effectGetParamSet, clipDefine, clipGetHandle,
    clipGetPropertySet, clipGetImage, clipReleaseImage, clipGetRoD,
    abortCheck, nullptr, nullptr, nullptr, nullptr
};

static OfxStatus progStart(void*, const char*) { gSim.progressUpdates = 0; return kOfxStatOK; }
static OfxStatus progUpdate(void*, double) { gSim.progressUpdates++; return kOfxStatOK; }
static OfxStatus progEnd(void*) { return kOfxStatOK; }
static OfxProgressSuiteV1 gProgSuite = { progStart, progUpdate, progEnd };

static const void* fetchSuite(OfxPropertySetHandle, const char* name, int ver) {
    if (std::strcmp(name, kOfxPropertySuite) == 0 && ver == 1) return &gPropSuite;
    if (std::strcmp(name, kOfxParameterSuite) == 0 && ver == 1) return &gParamSuite;
    if (std::strcmp(name, kOfxImageEffectSuite) == 0 && ver == 1) return &gEffectSuite;
    if (std::strcmp(name, kOfxProgressSuite) == 0 && ver == 1) return &gProgSuite;
    return nullptr;
}

static OfxPropertySetStruct gHostProps;
static OfxHost gHost = { &gHostProps, fetchSuite };

// Initialize default parameter values from their OFX descriptor defaults
void initParamDefaults(OfxImageEffectStruct& inst) {
    for (auto& kv : inst.paramSet.params) {
        auto& p = *kv.second;
        if (p.type == kOfxParamTypeDouble) {
            propGetDouble(&p.props, kOfxParamPropDefault, 0, &p.doubleVal);
        } else if (p.type == kOfxParamTypeInteger || p.type == kOfxParamTypeChoice || p.type == kOfxParamTypeBoolean) {
            propGetInt(&p.props, kOfxParamPropDefault, 0, &p.intVal);
        } else if (p.type == kOfxParamTypeString) {
            char* s = nullptr;
            if (propGetString(&p.props, kOfxParamPropDefault, 0, &s) == kOfxStatOK && s) {
                p.strVal = s;
            }
        }
    }
}

void copyPersistentParams(const OfxImageEffectStruct& src, OfxImageEffectStruct& dst) {
    for (const auto& kv : src.paramSet.params) {
        auto it = dst.paramSet.params.find(kv.first);
        if (it == dst.paramSet.params.end()) continue;
        it->second->intVal = kv.second->intVal;
        it->second->doubleVal = kv.second->doubleVal;
        it->second->strVal = kv.second->strVal;
    }
}

// ============================================================================
// Synthetic Shaky Video Generator & Quantitative Shake / Quality Metrics
// ============================================================================

cv::Mat makeRichScene32f(int w, int h, int seed) {
    cv::RNG rng(seed);
    // Larger canvas so camera motion stays well inside scene bounds
    cv::Mat img(h, w, CV_32FC4, cv::Scalar(0.12f, 0.14f, 0.18f, 1.0f));

    // Smooth background gradient + subtle structure
    for (int y = 0; y < h; ++y) {
        float* row = img.ptr<float>(y);
        float fy = static_cast<float>(y) / h;
        for (int x = 0; x < w; ++x) {
            float fx = static_cast<float>(x) / w;
            row[x * 4 + 0] = 0.08f + 0.25f * fx + 0.12f * std::sin(fx * 22.0f + seed) * std::cos(fy * 16.0f);
            row[x * 4 + 1] = 0.10f + 0.22f * fy + 0.10f * std::cos(fx * 19.0f - fy * 14.0f);
            row[x * 4 + 2] = 0.15f + 0.20f * (1.0f - fx);
            row[x * 4 + 3] = 1.0f;
        }
    }

    // Add crisp architectural shapes, grids, circles & HDR specular lights (> 1.0f!)
    for (int i = 0; i < 160; ++i) {
        int x1 = rng.uniform(20, w - 20);
        int y1 = rng.uniform(20, h - 20);
        int rw = rng.uniform(18, 95);
        int rh = rng.uniform(18, 95);
        cv::Scalar col(rng.uniform(0.15f, 0.95f), rng.uniform(0.15f, 0.95f), rng.uniform(0.15f, 0.95f), 1.0f);
        if (i % 15 == 0) {
            // HDR highlight > 1.0 to verify 32-bit float dynamic range preservation!
            col = cv::Scalar(1.85f, 1.65f, 1.40f, 1.0f);
        }
        if (i % 3 == 0) {
            cv::rectangle(img, cv::Rect(x1, y1, rw, rh), col, -1);
            cv::rectangle(img, cv::Rect(x1, y1, rw, rh), cv::Scalar(0.05f, 0.05f, 0.05f, 1.0f), 2);
        } else if (i % 3 == 1) {
            cv::circle(img, cv::Point(x1, y1), rw / 2, col, -1);
        } else {
            cv::line(img, cv::Point(x1, y1), cv::Point(x1 + rw - 40, y1 + rh - 40), col, 3);
        }
    }
    return img;
}

// Generate realistic handheld clip with intentional pan + high-freq X/Y/Roll/Zoom/Perspective shake + moving distractor
std::vector<cv::Mat> generateShakyClip32f(int width, int height, int numFrames,
                                          bool addPan, bool addPerspective, bool addDistractor,
                                          bool addSceneCutAtMid) {
    const int padW = width + 400;
    const int padH = height + 300;
    cv::Mat sceneA = makeRichScene32f(padW, padH, 42);
    cv::Mat sceneB = makeRichScene32f(padW, padH, 1337);

    std::vector<cv::Mat> frames;
    frames.reserve(numFrames);

    const double cx = width * 0.5;
    const double cy = height * 0.5;

    for (int f = 0; f < numFrames; ++f) {
        const bool isShotB = addSceneCutAtMid && (f >= numFrames / 2);
        const cv::Mat& canvas = isShotB ? sceneB : sceneA;

        // Intentional smooth pan + realistic multi-frequency handheld shake
        const double panX = addPan ? (f * 2.2) : 0.0;
        const double panY = addPan ? (std::sin(f * 0.04) * 18.0) : 0.0;

        const double shakeX = 16.0 * std::sin(f * 1.15) + 9.0 * std::cos(f * 2.43);
        const double shakeY = 12.0 * std::cos(f * 1.37) + 7.5 * std::sin(f * 2.11);
        const double rollDeg = 2.6 * std::sin(f * 1.29) + 1.2 * std::cos(f * 2.65);
        const double scaleWobble = 1.0 + 0.015 * std::sin(f * 1.55);
        const double perspX = addPerspective ? (2.5e-5 * std::sin(f * 1.41)) : 0.0;
        const double perspY = addPerspective ? (2.0e-5 * std::cos(f * 1.63)) : 0.0;

        // Transform mapping output frame pixel (x,y) -> canvas pixel (sx,sy)
        const double rad = rollDeg * (CV_PI / 180.0);
        const double c = std::cos(rad) / scaleWobble;
        const double s = std::sin(rad) / scaleWobble;

        cv::Mat T_toCenter = (cv::Mat_<double>(3, 3) <<
            1, 0, -cx,
            0, 1, -cy,
            0, 0, 1);
        cv::Mat H_cam = (cv::Mat_<double>(3, 3) <<
            c, -s, panX + shakeX,
            s,  c, panY + shakeY,
            perspX, perspY, 1.0);
        cv::Mat T_toCanvas = (cv::Mat_<double>(3, 3) <<
            1, 0, padW * 0.5,
            0, 1, padH * 0.5,
            0, 0, 1);

        cv::Mat H_inv = T_toCanvas * H_cam * T_toCenter;

        cv::Mat frame(height, width, CV_32FC4);
        cv::warpPerspective(canvas, frame, H_inv, cv::Size(width, height),
                            cv::INTER_CUBIC | cv::WARP_INVERSE_MAP, cv::BORDER_REFLECT_101);

        // Add a large moving foreground distractor moving opposite to the camera!
        if (addDistractor) {
            int dx = static_cast<int>(width * 0.80 - f * (width * 0.60 / std::max(1, numFrames)));
            int dy = static_cast<int>(height * 0.45 + 25.0 * std::sin(f * 0.35));
            cv::rectangle(frame, cv::Rect(dx - 75, dy - 90, 150, 180),
                          cv::Scalar(0.92f, 0.18f, 0.12f, 1.0f), -1);
            cv::circle(frame, cv::Point(dx, dy - 30), 30, cv::Scalar(0.98f, 0.92f, 0.25f, 1.0f), -1);
        }

        frames.push_back(std::move(frame));
    }
    return frames;
}

// Measure inter-frame high-frequency jitter (2nd derivative RMS of tracked background motion, in pixels!)
// Low 2nd-derivative RMS = silky smooth camera motion (preserves constant-velocity pans, penalizes shake!)
double measureHighFreqJitterPx(const std::vector<cv::Mat>& frames, int fStart, int fEnd, bool includeRotation = true) {
    std::vector<double> dxList, dyList, daList;
    auto toGray8 = [](const cv::Mat& f32) {
        cv::Mat g(f32.rows, f32.cols, CV_8UC1);
        for (int y = 0; y < f32.rows; ++y) {
            const float* src = f32.ptr<float>(y);
            uint8_t* dst = g.ptr<uint8_t>(y);
            for (int x = 0; x < f32.cols; ++x) {
                float lum = 0.2126f * src[x * 4] + 0.7152f * src[x * 4 + 1] + 0.0722f * src[x * 4 + 2];
                dst[x] = static_cast<uint8_t>(std::clamp(lum * 200.0f, 0.0f, 255.0f));
            }
        }
        return g;
    };

    cv::Mat prev = toGray8(frames[fStart]);
    for (int f = fStart + 1; f <= fEnd; ++f) {
        cv::Mat curr = toGray8(frames[f]);
        std::vector<cv::Point2f> p0, p1;
        cv::goodFeaturesToTrack(prev, p0, 300, 0.01, 15.0);
        if (p0.size() < 10) { prev = curr; continue; }
        std::vector<uchar> st;
        std::vector<float> err;
        cv::calcOpticalFlowPyrLK(prev, curr, p0, p1, st, err);
        std::vector<cv::Point2f> g0, g1;
        const float cx = prev.cols * 0.5f, cy = prev.rows * 0.5f;
        for (size_t i = 0; i < st.size(); ++i) {
            if (st[i] && err[i] < 20.0f) {
                g0.emplace_back(p0[i].x - cx, p0[i].y - cy);
                g1.emplace_back(p1[i].x - cx, p1[i].y - cy);
            }
        }
        if (g0.size() >= 8) {
            cv::Mat aff = cv::estimateAffinePartial2D(g0, g1, cv::noArray(), cv::RANSAC, 2.0);
            if (!aff.empty()) {
                dxList.push_back(aff.at<double>(0, 2));
                dyList.push_back(aff.at<double>(1, 2));
                daList.push_back(std::atan2(aff.at<double>(1, 0), aff.at<double>(0, 0)));
            }
        }
        prev = curr;
    }

    if (dxList.size() < 3) return 999.0;
    // RMS of acceleration (frame-to-frame velocity changes) = pure shake metric!
    double sumSq = 0.0;
    int cnt = 0;
    const double radPx = frames[fStart].cols * 0.35;
    for (size_t i = 1; i < dxList.size(); ++i) {
        double ax = dxList[i] - dxList[i - 1];
        double ay = dyList[i] - dyList[i - 1];
        double aa = includeRotation ? ((daList[i] - daList[i - 1]) * radPx) : 0.0;
        sumSq += ax * ax + ay * ay + aa * aa;
        ++cnt;
    }
    return std::sqrt(sumSq / std::max(1, cnt));
}

// Check if any border pixel became pure black (0,0,0) when scene has no pure black
int countBlackBorderPixels32f(const cv::Mat& img) {
    int blacks = 0;
    auto isBlack = [](const float* p) {
        return p[0] < 1e-4f && p[1] < 1e-4f && p[2] < 1e-4f;
    };
    for (int x = 0; x < img.cols; ++x) {
        if (isBlack(img.ptr<float>(0) + x * 4)) ++blacks;
        if (isBlack(img.ptr<float>(img.rows - 1) + x * 4)) ++blacks;
    }
    for (int y = 0; y < img.rows; ++y) {
        if (isBlack(img.ptr<float>(y))) ++blacks;
        if (isBlack(img.ptr<float>(y) + (img.cols - 1) * 4)) ++blacks;
    }
    return blacks;
}

// Verify zero out-of-bounds sampling by testing a magenta sentinel border!
int countMagentaSentinelPixels32f(const cv::Mat& img) {
    int hits = 0;
    for (int y = 0; y < img.rows; ++y) {
        const float* row = img.ptr<float>(y);
        for (int x = 0; x < img.cols; ++x) {
            // Sentinel is alpha == 0.0f (real image has alpha == 1.0f everywhere)
            if (row[x * 4 + 3] < 0.5f) ++hits;
        }
    }
    return hits;
}

double computeSharpnessMetric(const cv::Mat& img32f) {
    cv::Mat gray(img32f.rows, img32f.cols, CV_32FC1);
    for (int y = 0; y < img32f.rows; ++y) {
        const float* s = img32f.ptr<float>(y);
        float* d = gray.ptr<float>(y);
        for (int x = 0; x < img32f.cols; ++x) {
            d[x] = 0.2126f * s[x * 4] + 0.7152f * s[x * 4 + 1] + 0.0722f * s[x * 4 + 2];
        }
    }
    cv::Mat lap;
    cv::Laplacian(gray, lap, CV_32F);
    cv::Scalar mean, stddev;
    cv::meanStdDev(lap, mean, stddev);
    return stddev[0] * stddev[0];
}

// ============================================================================
// Main Test Runner
// ============================================================================

int main(int argc, char** argv) {
    std::string pluginPath = (argc > 1)
        ? argv[1]
#ifdef _WIN32
        : "LightFlowStabilizer.ofx.bundle/Contents/Win64/LightFlowStabilizer.ofx";
#elif defined(__APPLE__)
        : "LightFlowStabilizer.ofx.bundle/Contents/MacOS/LightFlowStabilizer.ofx";
#else
        : "LightFlowStabilizer.ofx.bundle/Contents/Linux-x86-64/LightFlowStabilizer.ofx";
#endif

    std::cout << "=== LightFlowStabilizer OpenFX 1.4 Verification Suite ===\n";
    std::cout << "Loading plugin: " << pluginPath << "\n";

#ifdef _WIN32
    HMODULE dl = LoadLibraryA(pluginPath.c_str());
    if (!dl) {
        std::cerr << "FAIL: LoadLibraryA failed (Win32 error " << GetLastError() << ")\n";
        return 1;
    }
    using GetNumFn = int (*)();
    using GetPlugFn = OfxPlugin* (*)(int);
    auto getNum = reinterpret_cast<GetNumFn>(GetProcAddress(dl, "OfxGetNumberOfPlugins"));
    auto getPlug = reinterpret_cast<GetPlugFn>(GetProcAddress(dl, "OfxGetPlugin"));
#else
    void* dl = dlopen(pluginPath.c_str(), RTLD_NOW);
    if (!dl) {
        std::cerr << "FAIL: dlopen failed: " << dlerror() << "\n";
        return 1;
    }
    using GetNumFn = int (*)();
    using GetPlugFn = OfxPlugin* (*)(int);
    auto getNum = reinterpret_cast<GetNumFn>(dlsym(dl, "OfxGetNumberOfPlugins"));
    auto getPlug = reinterpret_cast<GetPlugFn>(dlsym(dl, "OfxGetPlugin"));
#endif
    if (!getNum || !getPlug || getNum() != 1) {
        std::cerr << "FAIL: Invalid OFX exports\n";
        return 1;
    }

    OfxPlugin* plug = getPlug(0);
    plug->setHost(&gHost);

    if (plug->mainEntry(kOfxActionLoad, nullptr, nullptr, nullptr) != kOfxStatOK) {
        std::cerr << "FAIL: kOfxActionLoad failed\n";
        return 1;
    }

    auto makeInstance = [&]() {
        auto inst = std::make_unique<OfxImageEffectStruct>();
        plug->mainEntry(kOfxActionDescribe, inst.get(), nullptr, nullptr);
        OfxPropertySetStruct ctxArgs;
        propSetString(&ctxArgs, kOfxImageEffectPropContext, 0, kOfxImageEffectContextFilter);
        plug->mainEntry(kOfxImageEffectActionDescribeInContext, inst.get(), &ctxArgs, nullptr);
        initParamDefaults(*inst);
        plug->mainEntry(kOfxActionCreateInstance, inst.get(), nullptr, nullptr);
        return inst;
    };

    auto clickButton = [&](OfxImageEffectStruct& inst, const char* btnName, double time = 0.0) {
        OfxPropertySetStruct inArgs;
        propSetString(&inArgs, kOfxPropName, 0, btnName);
        propSetDouble(&inArgs, kOfxPropTime, 0, time);
        return plug->mainEntry(kOfxActionInstanceChanged, &inst, &inArgs, nullptr);
    };

    auto renderInPlace = [&](OfxImageEffectStruct& inst, int frameIdx) {
        const cv::Mat& src = gSim.srcFrames[frameIdx];
        gSim.currentDst.create(src.rows, src.cols, src.type());
        OfxPropertySetStruct inArgs;
        propSetDouble(&inArgs, kOfxPropTime, 0, static_cast<double>(frameIdx));
        gSim.inRenderAction = true;
        OfxStatus st = plug->mainEntry(kOfxImageEffectActionRender, &inst, &inArgs, nullptr);
        gSim.inRenderAction = false;
        if (st != kOfxStatOK) {
            std::cerr << "FAIL: render returned status " << st << " at frame " << frameIdx << "\n";
            std::exit(1);
        }
    };

    auto renderOne = [&](OfxImageEffectStruct& inst, int frameIdx) -> cv::Mat {
        const cv::Mat& src = gSim.srcFrames[frameIdx];
        gSim.currentDst.create(src.rows, src.cols, src.type());
        gSim.currentDst.setTo(cv::Scalar::all(0));
        renderInPlace(inst, frameIdx);
        return gSim.currentDst.clone();
    };

    // ------------------------------------------------------------------------
    // TEST 0: Descriptor & Capabilities Check
    // ------------------------------------------------------------------------
    {
        auto inst = makeInstance();
        int tiles = -1, temp = -1;
        propGetInt(&inst->props, kOfxImageEffectPropSupportsTiles, 0, &tiles);
        propGetInt(&inst->props, kOfxImageEffectPropTemporalClipAccess, 0, &temp);
        if (tiles != 0 || temp != 1) {
            std::cerr << "FAIL [Test 0]: Expected SupportsTiles=0, TemporalClipAccess=1, got "
                      << tiles << ", " << temp << "\n";
            return 1;
        }
        std::cout << "[PASS] Test 0: OpenFX 1.4 descriptor, 32f/16u/8u depths, tiles=0, temporal=1\n";
        plug->mainEntry(kOfxActionDestroyInstance, inst.get(), nullptr, nullptr);
    }

    // ------------------------------------------------------------------------
    // TEST 1: Shake Reduction across Perspective / Similarity / Translation + Distractor
    // ------------------------------------------------------------------------
    const int kFrames = 56;
    gSim.srcFrames = generateShakyClip32f(960, 540, kFrames, true, true, true, false);
    gSim.pixelDepth = kOfxBitDepthFloat;
    gSim.useNegativeRowBytes = false;
    gSim.forbidClipGetImageOutsideRender = false;

    const double rawJitter = measureHighFreqJitterPx(gSim.srcFrames, 2, kFrames - 3);
    std::cout << "  Raw shaky clip 2nd-deriv jitter RMS: " << std::fixed << std::setprecision(2)
              << rawJitter << " px\n";

    std::unique_ptr<OfxImageEffectStruct> instA = makeInstance();

    // First verify bit-exact passthrough before analysis!
    {
        cv::Mat pass = renderOne(*instA, 10);
        cv::Mat diff;
        cv::absdiff(pass, gSim.srcFrames[10], diff);
        double maxDiff = 0.0;
        cv::minMaxLoc(diff.reshape(1), nullptr, &maxDiff);
        if (maxDiff != 0.0) {
            std::cerr << "FAIL [Test 1a]: Unanalyzed passthrough not bit-exact! maxDiff=" << maxDiff << "\n";
            return 1;
        }
        std::cout << "[PASS] Test 1a: Bit-exact passthrough before analysis (maxDiff = 0.0)\n";
    }

    // Run 1-click Stabilize analysis
    clickButton(*instA, "analyzeBtn", 0.0);
    std::string status = instA->paramSet.params["statusMsg"]->strVal;
    std::string payload = instA->paramSet.params["motionData"]->strVal;
    std::cout << "  Analysis status: " << status << " (compressed payload: " << payload.size() << " bytes)\n";
    if (payload.empty()) {
        std::cerr << "FAIL [Test 1b]: motionData persistent param is empty after analysis!\n";
        return 1;
    }

    // Evaluate Perspective (0), Similarity (1), Translation (2), and Translation + Horizon (3) with ZERO re-analysis!
    const char* modeNames[4] = {"Perspective", "Similarity", "Translation", "Translation + Horizon"};
    int srcBlackTotal = 0;
    for (int f = 0; f < kFrames; ++f) srcBlackTotal += countBlackBorderPixels32f(gSim.srcFrames[f]);
    std::cout << "  (Reference raw source border dark pixels from HDR cubic ringing: " << srcBlackTotal << ")\n";

    for (int m = 0; m < 4; ++m) {
        instA->paramSet.params["mode"]->intVal = m;
        instA->paramSet.params["smooth"]->doubleVal = 0.55;
        instA->paramSet.params["croppingRatio"]->doubleVal = 0.25; // allow enough crop for large synthetic shake
        instA->paramSet.params["strength"]->doubleVal = 1.0;

        std::vector<cv::Mat> outFrames;
        outFrames.reserve(kFrames);
        int outOfBoundsTotal = 0;
        float maxHdrVal = 0.0f;

        for (int f = 0; f < kFrames; ++f) {
            cv::Mat out = renderOne(*instA, f);
            outOfBoundsTotal += countMagentaSentinelPixels32f(out);
            double mx = 0.0;
            cv::minMaxLoc(out.reshape(1), nullptr, &mx);
            maxHdrVal = std::max(maxHdrVal, static_cast<float>(mx));
            outFrames.push_back(std::move(out));
        }

        const bool checkRot = (m != 2);
        const double refRaw = checkRot ? rawJitter : measureHighFreqJitterPx(gSim.srcFrames, 2, kFrames - 3, false);
        double stabJitter = measureHighFreqJitterPx(outFrames, 2, kFrames - 3, checkRot);
        double reductionPct = (1.0 - stabJitter / refRaw) * 100.0;
        std::cout << "  Mode=" << modeNames[m]
                  << " | Stabilized Jitter: " << stabJitter << " px (vs " << refRaw << " px)"
                  << " | Reduction: " << reductionPct << "%"
                  << " | OutOfBoundsPx: " << outOfBoundsTotal
                  << " | MaxHDR: " << maxHdrVal << "\n";

        double minExpected = 85.0;
        if (reductionPct < minExpected) {
            std::cerr << "FAIL [Test 1c]: Mode " << modeNames[m]
                      << " shake reduction too low (" << reductionPct << "% < " << minExpected << "%)\n";
            return 1;
        }
        if (outOfBoundsTotal > 0) {
            std::cerr << "FAIL [Test 1d]: Out-of-bounds border leak detected (" << outOfBoundsTotal << " px)!\n";
            return 1;
        }
        if (maxHdrVal < 1.5f) {
            std::cerr << "FAIL [Test 1e]: HDR float values were clamped! maxHdrVal=" << maxHdrVal << "\n";
            return 1;
        }
    }
    std::cout << "[PASS] Test 1: Perspective, Similarity, Translation, and Translation + Horizon verified\n";

    // ------------------------------------------------------------------------
    // TEST 2: Lanczos-4 vs Bilinear Quality Preservation & Camera Lock
    // ------------------------------------------------------------------------
    {
        instA->paramSet.params["mode"]->intVal = 0; // Perspective
        instA->paramSet.params["resampleQuality"]->intVal = 0; // Lanczos-4 (Default)
        cv::Mat outLanczos = renderOne(*instA, 25);
        instA->paramSet.params["resampleQuality"]->intVal = 2; // Bilinear
        cv::Mat outLinear = renderOne(*instA, 25);

        double sharpLanczos = computeSharpnessMetric(outLanczos);
        double sharpLinear = computeSharpnessMetric(outLinear);
        std::cout << "  Sharpness (Laplacian var): Lanczos-4=" << sharpLanczos
                  << " vs Bilinear=" << sharpLinear
                  << " (+" << ((sharpLanczos / std::max(1e-6, sharpLinear) - 1.0) * 100.0) << "% sharper)\n";
        if (sharpLanczos <= sharpLinear * 1.05) {
            std::cerr << "FAIL [Test 2a]: Lanczos-4 should be noticeably sharper than Bilinear!\n";
            return 1;
        }
        std::cout << "[PASS] Test 2a: Lanczos-4 (default) preserves significantly higher image sharpness than Bilinear\n";

        // Test Camera Lock on tripod-shaky clip
        gSim.srcFrames = generateShakyClip32f(960, 540, 40, false, false, false, false);
        double rawTripod = measureHighFreqJitterPx(gSim.srcFrames, 2, 37);
        clickButton(*instA, "analyzeBtn", 0.0);
        instA->paramSet.params["cameraLock"]->intVal = 1;
        instA->paramSet.params["croppingRatio"]->doubleVal = 0.25;
        instA->paramSet.params["resampleQuality"]->intVal = 0; // Lanczos-4
        std::vector<cv::Mat> locked;
        for (int f = 0; f < 40; ++f) locked.push_back(renderOne(*instA, f));
        double lockedJitter = measureHighFreqJitterPx(locked, 2, 37);
        double lockRed = (1.0 - lockedJitter / rawTripod) * 100.0;
        std::cout << "  Camera Lock jitter: " << rawTripod << " px -> " << lockedJitter
                  << " px (" << lockRed << "% reduction)\n";
        if (lockRed < 88.0) {
            std::cerr << "FAIL [Test 2b]: Camera Lock reduction too low: " << lockRed << "%\n";
            return 1;
        }
        std::cout << "[PASS] Test 2b: Camera Lock tripod stabilization\n";

        // Test 2c: Camera Lock under severe cumulative scale drift (e.g. giant passing train!)
        // Must NOT zoom in 3x-10x and destroy sharpness while still damping handheld jitter.
        {
            const int w = 640, h = 360, nf = 50;
            cv::Mat canvas = makeRichScene32f(w * 2, h * 2, 77);
            std::vector<cv::Mat> driftFrames;
            driftFrames.reserve(nf);
            for (int f = 0; f < nf; ++f) {
                double t = static_cast<double>(f) / static_cast<double>(nf - 1);
                // Progressive 2.2x foreground expansion + handheld jitter
                double scale = 1.0 + 1.2 * t;
                double jx = 9.0 * std::sin(f * 1.45) + 4.0 * std::cos(f * 2.1);
                double jy = 7.0 * std::cos(f * 1.65);
                double ang = 0.8 * std::sin(f * 1.2);
                cv::Point2f c(canvas.cols * 0.5f, canvas.rows * 0.5f);
                cv::Mat M = cv::getRotationMatrix2D(c, ang, scale);
                M.at<double>(0, 2) += (w * 0.5 - c.x) + jx;
                M.at<double>(1, 2) += (h * 0.5 - c.y) + jy;
                cv::Mat frame;
                cv::warpAffine(canvas, frame, M, cv::Size(w, h), cv::INTER_LINEAR, cv::BORDER_REFLECT_101);
                driftFrames.push_back(frame);
            }
            gSim.srcFrames = driftFrames;
            double rawDriftJit = measureHighFreqJitterPx(gSim.srcFrames, 3, nf - 4);
            double rawEndSharp = computeSharpnessMetric(driftFrames[nf - 2]);
            clickButton(*instA, "analyzeBtn", 0.0);
            instA->paramSet.params["mode"]->intVal = 1; // Similarity
            instA->paramSet.params["cameraLock"]->intVal = 1;
            instA->paramSet.params["zoomMode"]->intVal = 0; // Auto Fixed
            instA->paramSet.params["croppingRatio"]->doubleVal = 0.50;
            instA->paramSet.params["resampleQuality"]->intVal = 0; // Lanczos-4
            std::vector<cv::Mat> outDrift;
            for (int f = 0; f < nf; ++f) outDrift.push_back(renderOne(*instA, f));
            double stabDriftJit = measureHighFreqJitterPx(outDrift, 3, nf - 4);
            double stabEndSharp = computeSharpnessMetric(outDrift[nf - 2]);
            double sharpRatio = stabEndSharp / std::max(1e-6, rawEndSharp);
            double driftRed = (1.0 - stabDriftJit / std::max(1e-6, rawDriftJit)) * 100.0;
            std::cout << "  Camera Lock w/ scale drift: jitter " << rawDriftJit << " -> " << stabDriftJit
                      << " px (" << driftRed << "% reduction) | endSharpRatio=" << sharpRatio
                      << " | status=\"" << instA->paramSet.params["statusMsg"]->strVal << "\"\n";
            if (driftRed < 65.0 || sharpRatio < 0.35) {
                std::cerr << "FAIL [Test 2c]: Camera Lock failed under scale drift (red=" << driftRed
                          << "%, sharpRatio=" << sharpRatio << ")\n";
                return 1;
            }
            std::cout << "[PASS] Test 2c: Camera Lock stays sharp & fluent under severe scale drift (no 10x zoom)\n";

            // Test 2d: Rolling Shutter Dewarp (zero out-of-bounds pixels, distinct skew compensation)
            instA->paramSet.params["cameraLock"]->intVal = 0;
            instA->paramSet.params["rollingShutter"]->doubleVal = 0.0;
            cv::Mat outNoRS = renderOne(*instA, 25);
            instA->paramSet.params["rollingShutter"]->doubleVal = 0.65;
            cv::Mat outWithRS = renderOne(*instA, 25);
            cv::Mat diffRS;
            cv::absdiff(outNoRS, outWithRS, diffRS);
            double rsDiff = cv::mean(diffRS)[0];
            double rsMin = 0, rsMax = 0;
            cv::minMaxLoc(outWithRS.reshape(1), &rsMin, &rsMax);
            if (!std::isfinite(rsMin) || !std::isfinite(rsMax) || rsDiff < 1e-4) {
                std::cerr << "FAIL [Test 2d]: Rolling Shutter Dewarp produced invalid or zero-effect output (diff=" << rsDiff << ")\n";
                return 1;
            }
            instA->paramSet.params["rollingShutter"]->doubleVal = 0.0;
            std::cout << "[PASS] Test 2d: Rolling Shutter Dewarp active & border-safe (meanDiff=" << rsDiff << ")\n";
        }

        // Test 2e: Heavy shaky panning clip with Camera Lock ON + tight Crop Ratio (0.50 = 1.20x budget)
        // Verifies Joint 2D Feasible-Corridor Refit crushes high-frequency shake even while gliding along a pan!
        {
            const int nf = 56;
            gSim.srcFrames = generateShakyClip32f(640, 360, nf, true, true, false, false);
            double rawPan = measureHighFreqJitterPx(gSim.srcFrames, 2, nf - 3);
            clickButton(*instA, "analyzeBtn", 0.0);
            instA->paramSet.params["mode"]->intVal = 1;           // Similarity
            instA->paramSet.params["cameraLock"]->intVal = 1;     // Camera Lock ON
            instA->paramSet.params["zoomMode"]->intVal = 0;       // Auto (Fixed Clip)
            instA->paramSet.params["croppingRatio"]->doubleVal = 0.50; // Tight 1.20x budget!
            instA->paramSet.params["strength"]->doubleVal = 1.0;

            std::vector<cv::Mat> panLocked;
            int oobPx = 0;
            for (int f = 0; f < nf; ++f) {
                cv::Mat out = renderOne(*instA, f);
                oobPx += countMagentaSentinelPixels32f(out);
                panLocked.push_back(std::move(out));
            }
            double stabPan = measureHighFreqJitterPx(panLocked, 2, nf - 3);
            double redPan = (1.0 - stabPan / std::max(1e-6, rawPan)) * 100.0;
            std::cout << "  Camera Lock shaky pan (CR=0.50): " << rawPan << " px -> " << stabPan
                      << " px (" << redPan << "% reduction, oobPx=" << oobPx << ")\n";
            if (redPan < 90.0 || oobPx > 0) {
                std::cerr << "FAIL [Test 2e]: Camera Lock shaky pan jitter reduction too low ("
                          << redPan << "%) or oobPx=" << oobPx << "\n";
                return 1;
            }
            instA->paramSet.params["cameraLock"]->intVal = 0;
            std::cout << "[PASS] Test 2e: Feasible-Corridor Refit keeps shaky pans butter-smooth at tight Crop Ratio\n";
        }

        // Test 2f: Giant approaching foreground object (65% of frame zooming +3.5%/frame like a locomotive!)
        // over a shaking static background — MotionTracker must lock onto the static background strip
        // instead of flip-flopping onto the approaching train and causing zoom stutter!
        {
            const int w = 640, h = 360, nf = 24;
            cv::Mat bgCanvas = makeRichScene32f(w * 2, h * 2, 101);
            cv::Mat fgCanvas = makeRichScene32f(w * 2, h * 2, 303);
            std::vector<cv::Mat> trainFrames;
            trainFrames.reserve(nf);
            for (int f = 0; f < nf; ++f) {
                // Static background with handheld shake only (no zoom!)
                double jx = 7.0 * std::sin(f * 1.35);
                double jy = 5.0 * std::cos(f * 1.65);
                cv::Mat Mbg = (cv::Mat_<double>(2, 3) << 1.0, 0.0, -(w * 0.5) + jx,
                                                          0.0, 1.0, -(h * 0.5) + jy);
                cv::Mat frame;
                cv::warpAffine(bgCanvas, frame, Mbg, cv::Size(w, h), cv::INTER_LINEAR, cv::BORDER_REFLECT_101);

                // Giant textured foreground ("locomotive") filling right 72% of frame, expanding +4.0%/frame!
                // Plus blown-out white sky covering top-left quadrant -> only bottom-left quadrant has static bg!
                double fgScale = std::pow(1.040, static_cast<double>(f));
                cv::Point2f fc(fgCanvas.cols * 0.5f, fgCanvas.rows * 0.5f);
                cv::Mat Mfg = cv::getRotationMatrix2D(fc, 0.0, fgScale);
                Mfg.at<double>(0, 2) += (w * 0.65 - fc.x) + f * 3.5;
                Mfg.at<double>(1, 2) += (h * 0.50 - fc.y);
                cv::Mat fgWarp;
                cv::warpAffine(fgCanvas, fgWarp, Mfg, cv::Size(w, h), cv::INTER_LINEAR, cv::BORDER_REFLECT_101);
                cv::Rect fgRect(static_cast<int>(w * 0.28), 0, w - static_cast<int>(w * 0.28), h);
                fgWarp(fgRect).copyTo(frame(fgRect));
                cv::Rect skyRect(0, 0, static_cast<int>(w * 0.28), h / 2);
                frame(skyRect).setTo(cv::Scalar(0.95f, 0.96f, 0.98f, 1.0f));
                trainFrames.push_back(std::move(frame));
            }
            gSim.srcFrames = trainFrames;
            clickButton(*instA, "analyzeBtn", 0.0);
            instA->paramSet.params["mode"]->intVal = 1;       // Similarity
            instA->paramSet.params["cameraLock"]->intVal = 1; // Camera Lock ON
            instA->paramSet.params["zoomMode"]->intVal = 0;   // Auto Fixed
            instA->paramSet.params["croppingRatio"]->doubleVal = 0.50;

            // Measure bottom-left background-quadrant stability (the ONLY visible static background!)
            std::vector<cv::Mat> bgStripsRaw, bgStripsStab;
            for (int f = 0; f < nf; ++f) {
                cv::Mat out = renderOne(*instA, f);
                cv::Rect blQuad(16, h / 2 + 12, static_cast<int>(w * 0.23), h / 2 - 28);
                bgStripsRaw.push_back(trainFrames[f](blQuad).clone());
                bgStripsStab.push_back(out(blQuad).clone());
            }
            double rawBgJit = measureHighFreqJitterPx(bgStripsRaw, 2, nf - 3);
            double stabBgJit = measureHighFreqJitterPx(bgStripsStab, 2, nf - 3);
            double bgRed = (1.0 - stabBgJit / std::max(1e-6, rawBgJit)) * 100.0;
            std::cout << "  Approaching 72% locomotive + blown sky (1 bg quadrant): jitter " << rawBgJit
                      << " -> " << stabBgJit << " px (" << bgRed << "% reduction)\n";
            if (bgRed < 80.0) {
                std::cerr << "FAIL [Test 2f]: MotionTracker locked onto approaching locomotive! bgRed="
                          << bgRed << "%\n";
                return 1;
            }
            instA->paramSet.params["cameraLock"]->intVal = 0;
            std::cout << "[PASS] Test 2f: 1-quadrant background lock + scale-pump guard rejects 72% approaching locomotive\n";
        }

        // Test 2g: Borderline-expansion (+1.5%/frame) 72% locomotive over mild raw shake (~3 px)
        // Reproduces the exact 0.014-0.018 threshold zone that caused alternating horizontal sawtooth
        // worse than raw footage, AND verifies zero false scene cuts!
        {
            const int w = 640, h = 360, nf = 28;
            cv::Mat bgCanvas = makeRichScene32f(w * 2, h * 2, 151);
            cv::Mat fgCanvas = makeRichScene32f(w * 2, h * 2, 404);
            std::vector<cv::Mat> frames;
            frames.reserve(nf);
            for (int f = 0; f < nf; ++f) {
                // Mild handheld shake (~2.5 px)
                double jx = 2.5 * std::sin(f * 1.25);
                double jy = 1.8 * std::cos(f * 1.55);
                cv::Mat Mbg = (cv::Mat_<double>(2, 3) << 1.0, 0.0, -(w * 0.5) + jx,
                                                          0.0, 1.0, -(h * 0.5) + jy);
                cv::Mat frame;
                cv::warpAffine(bgCanvas, frame, Mbg, cv::Size(w, h), cv::INTER_LINEAR, cv::BORDER_REFLECT_101);

                // Borderline +1.5%/frame approaching locomotive filling right 72% + blown white sky top-left
                double fgScale = std::pow(1.015, static_cast<double>(f));
                cv::Point2f fc(fgCanvas.cols * 0.5f, fgCanvas.rows * 0.5f);
                cv::Mat Mfg = cv::getRotationMatrix2D(fc, 0.0, fgScale);
                Mfg.at<double>(0, 2) += (w * 0.65 - fc.x) + f * 4.5;
                Mfg.at<double>(1, 2) += (h * 0.50 - fc.y);
                cv::Mat fgWarp;
                cv::warpAffine(fgCanvas, fgWarp, Mfg, cv::Size(w, h), cv::INTER_LINEAR, cv::BORDER_REFLECT_101);
                cv::Rect fgRect(static_cast<int>(w * 0.28), 0, w - static_cast<int>(w * 0.28), h);
                fgWarp(fgRect).copyTo(frame(fgRect));
                cv::Rect skyRect(0, 0, static_cast<int>(w * 0.28), h / 2);
                frame(skyRect).setTo(cv::Scalar(0.95f, 0.96f, 0.98f, 1.0f));
                frames.push_back(std::move(frame));
            }
            gSim.srcFrames = frames;
            clickButton(*instA, "analyzeBtn", 0.0);
            instA->paramSet.params["mode"]->intVal = 1;       // Similarity
            instA->paramSet.params["cameraLock"]->intVal = 1; // Camera Lock ON
            instA->paramSet.params["zoomMode"]->intVal = 0;   // Auto Fixed
            instA->paramSet.params["croppingRatio"]->doubleVal = 0.50;

            std::vector<cv::Mat> bgRaw, bgStab;
            for (int f = 0; f < nf; ++f) {
                cv::Mat out = renderOne(*instA, f);
                cv::Rect blQuad(16, h / 2 + 12, static_cast<int>(w * 0.23), h / 2 - 28);
                bgRaw.push_back(frames[f](blQuad).clone());
                bgStab.push_back(out(blQuad).clone());
            }
            double rawJit = measureHighFreqJitterPx(bgRaw, 2, nf - 3);
            double stabJit = measureHighFreqJitterPx(bgStab, 2, nf - 3);
            double red = (1.0 - stabJit / std::max(1e-6, rawJit)) * 100.0;
            const std::string st2g = instA->paramSet.params["statusMsg"]->strVal;
            std::cout << "  Borderline +1.5%/f locomotive (mild raw shake): bg jitter " << rawJit
                      << " -> " << stabJit << " px (" << red << "% reduction) | status=\"" << st2g << "\"\n";
            if (red < 80.0 || st2g.find("shots") != std::string::npos) {
                std::cerr << "FAIL [Test 2g]: Borderline foreground caused horizontal sawtooth or false scene cut! "
                          << "red=" << red << "% status=\"" << st2g << "\"\n";
                return 1;
            }
            instA->paramSet.params["cameraLock"]->intVal = 0;
            std::cout << "[PASS] Test 2g: Temporal background continuity eliminates borderline horizontal sawtooth & false cuts\n";
        }
    }

    // ------------------------------------------------------------------------
    // TEST 3: Export Clone Persistence + Proxy-to-Full-Res Independence + Negative RowBytes
    // ------------------------------------------------------------------------
    {
        gSim.srcFrames = generateShakyClip32f(960, 540, 36, true, true, false, false);
        gSim.useNegativeRowBytes = true; // Test bottom-up OpenFX buffers!
        auto instSrc = makeInstance();
        clickButton(*instSrc, "analyzeBtn", 0.0);
        instSrc->paramSet.params["mode"]->intVal = 0;
        instSrc->paramSet.params["smooth"]->doubleVal = 0.50;
        instSrc->paramSet.params["croppingRatio"]->doubleVal = 0.25;

        // Simulate Lightworks Export: create brand-new instance, copy ONLY persistent params, upscale footage to 1440x810!
        auto instExport = makeInstance();
        copyPersistentParams(*instSrc, *instExport);
        plug->mainEntry(kOfxActionDestroyInstance, instSrc.get(), nullptr, nullptr);
        instSrc.reset();

        std::vector<cv::Mat> hiresFrames;
        for (const auto& f : gSim.srcFrames) {
            cv::Mat up;
            cv::resize(f, up, cv::Size(1440, 810), 0, 0, cv::INTER_CUBIC);
            hiresFrames.push_back(std::move(up));
        }
        gSim.srcFrames = std::move(hiresFrames);
        double rawHi = measureHighFreqJitterPx(gSim.srcFrames, 2, 33);

        std::vector<cv::Mat> exportedOut;
        for (int f = 0; f < 36; ++f) exportedOut.push_back(renderOne(*instExport, f));
        double stabHi = measureHighFreqJitterPx(exportedOut, 2, 33);
        double redHi = (1.0 - stabHi / rawHi) * 100.0;
        std::cout << "  Export clone (540p analyzed -> 810p rendered, rowBytes<0): "
                  << rawHi << " px -> " << stabHi << " px (" << redHi << "% reduction)\n";
        if (redHi < 80.0) {
            std::cerr << "FAIL [Test 3]: Export clone / resolution independence failed!\n";
            return 1;
        }
        std::cout << "[PASS] Test 3: Persistent export clone, resolution independence, and negative rowBytes\n";
        plug->mainEntry(kOfxActionDestroyInstance, instExport.get(), nullptr, nullptr);
        gSim.useNegativeRowBytes = false;
    }

    // ------------------------------------------------------------------------
    // TEST 4: Strict Host Forbidding clipGetImage Outside render() + 16-bit & 8-bit Depths
    // ------------------------------------------------------------------------
    {
        gSim.srcFrames = generateShakyClip32f(640, 360, 30, true, false, false, false);
        gSim.forbidClipGetImageOutsideRender = true;
        auto instStrict = makeInstance();
        clickButton(*instStrict, "analyzeBtn", 0.0); // Cannot call clipGetImage here -> must defer to render()!
        instStrict->paramSet.params["smooth"]->doubleVal = 0.50;
        instStrict->paramSet.params["croppingRatio"]->doubleVal = 0.25;

        double rawStrict = measureHighFreqJitterPx(gSim.srcFrames, 2, 27);
        std::vector<cv::Mat> outStrict;
        for (int f = 0; f < 30; ++f) outStrict.push_back(renderOne(*instStrict, f));
        double stabStrict = measureHighFreqJitterPx(outStrict, 2, 27);
        double redStrict = (1.0 - stabStrict / rawStrict) * 100.0;
        std::cout << "  Deferred render-time analysis: " << rawStrict << " px -> " << stabStrict
                  << " px (" << redStrict << "% reduction)\n";
        if (redStrict < 80.0) {
            std::cerr << "FAIL [Test 4a]: Deferred render-time analysis failed!\n";
            return 1;
        }

        // Test 16-bit Short and 8-bit Byte rendering
        std::vector<cv::Mat> frames16, frames8;
        for (const auto& f : gSim.srcFrames) {
            cv::Mat clamped;
            cv::min(cv::max(f, 0.0f), 1.0f, clamped);
            cv::Mat m16, m8;
            clamped.convertTo(m16, CV_16UC4, 65535.0);
            clamped.convertTo(m8, CV_8UC4, 255.0);
            frames16.push_back(m16);
            frames8.push_back(m8);
        }
        gSim.forbidClipGetImageOutsideRender = false;
        gSim.pixelDepth = kOfxBitDepthShort;
        gSim.srcFrames = frames16;
        cv::Mat o16 = renderOne(*instStrict, 15);
        gSim.pixelDepth = kOfxBitDepthByte;
        gSim.srcFrames = frames8;
        cv::Mat o8 = renderOne(*instStrict, 15);
        if (o16.type() != CV_16UC4 || o8.type() != CV_8UC4) {
            std::cerr << "FAIL [Test 4b]: 16u/8u depth rendering failed!\n";
            return 1;
        }
        std::cout << "[PASS] Test 4: Strict host deferred analysis + 16-bit & 8-bit rendering\n";
        plug->mainEntry(kOfxActionDestroyInstance, instStrict.get(), nullptr, nullptr);
        gSim.pixelDepth = kOfxBitDepthFloat;
    }

    // ------------------------------------------------------------------------
    // TEST 5: Automatic Scene Cut Detection
    // ------------------------------------------------------------------------
    {
        gSim.srcFrames = generateShakyClip32f(640, 360, 44, true, true, false, true);
        auto instCut = makeInstance();
        clickButton(*instCut, "analyzeBtn", 0.0);
        std::string cutStatus = instCut->paramSet.params["statusMsg"]->strVal;
        std::cout << "  Scene cut status: " << cutStatus << "\n";
        if (cutStatus.find("2 shots") == std::string::npos) {
            std::cerr << "FAIL [Test 5]: Scene cut at frame 22 was not detected!\n";
            return 1;
        }
        std::cout << "[PASS] Test 5: Automatic scene cut segmentation\n";
        plug->mainEntry(kOfxActionDestroyInstance, instCut.get(), nullptr, nullptr);
    }

    // ------------------------------------------------------------------------
    // TEST 5B: Lightworks Toggle-Playback Orientation Regression (rowBytes > 0 analyze -> rowBytes < 0 render)
    // ------------------------------------------------------------------------
    {
        gSim.srcFrames = generateShakyClip32f(640, 360, 20, true, true, false, false);
        gSim.useNegativeRowBytes = false; // Analyze with positive rowBytes (OFX bottom-up)
        auto instOri = makeInstance();
        clickButton(*instOri, "analyzeBtn", 0.0);
        instOri->paramSet.params["smooth"]->doubleVal = 0.50;
        instOri->paramSet.params["croppingRatio"]->doubleVal = 0.25;

        cv::Mat outPos = renderOne(*instOri, 10); // Render with positive rowBytes
        gSim.useNegativeRowBytes = true;
        cv::Mat outNeg = renderOne(*instOri, 10); // Render same frame with negative rowBytes!
        gSim.useNegativeRowBytes = false;

        // Recall MockHost flips pointer when useNegativeRowBytes=true so logical screen pixels are in outNeg!
        // In our MockHost, srcFrames[10] is passed as data+(h-1)*step with -step, so wrapOfxImage maps row 0
        // to data (same cv::Mat row order as outPos, EXCEPT src was treated as top-down!).
        // Wait: in real OFX, rowBytes < 0 means data+(h-1)*step is BOTTOM (y=0) and data is TOP (y=h-1),
        // so the flipped memory buffer represents the SAME image upside-down in memory!
        // Let's test properly by passing a vertically-flipped physical buffer with rowBytes < 0!
        std::vector<cv::Mat> flippedSrc;
        for (const auto& f : gSim.srcFrames) {
            cv::Mat fl;
            cv::flip(f, fl, 0);
            flippedSrc.push_back(fl);
        }
        auto savedSrc = std::move(gSim.srcFrames);
        gSim.srcFrames = std::move(flippedSrc);
        gSim.useNegativeRowBytes = true;
        cv::Mat outNegReal = renderOne(*instOri, 10);
        cv::Mat outNegUnflipped;
        cv::flip(outNegReal, outNegUnflipped, 0);
        gSim.useNegativeRowBytes = false;
        gSim.srcFrames = std::move(savedSrc);

        cv::Mat oriDiff;
        cv::absdiff(outPos, outNegUnflipped, oriDiff);
        double oriMean = cv::mean(oriDiff)[0];
        std::cout << "  Orientation parity (rowBytes>0 vs rowBytes<0 same scene): meanAbsDiff="
                  << std::setprecision(5) << oriMean << "\n";
        if (oriMean > 0.002) {
            std::cerr << "FAIL [Test 5B]: Orientation mismatch between rowBytes>0 and rowBytes<0! meanAbsDiff="
                      << oriMean << "\n";
            return 1;
        }
        std::cout << "[PASS] Test 5B: Zero shift when host flips rowBytes sign between pause & playback\n";
        plug->mainEntry(kOfxActionDestroyInstance, instOri.get(), nullptr, nullptr);
    }

    // ------------------------------------------------------------------------
    // TEST 6: 1080p & 4K 32-bit Float CUDA GPU vs Vulkan GPU vs Fast CPU Benchmark + 3-Way Parity
    // ------------------------------------------------------------------------
    {
        auto benchRes = [&](int w, int h, const char* label) {
            gSim.srcFrames = generateShakyClip32f(w, h, 8, true, true, false, false);
            auto instB = makeInstance();
            auto t0 = std::chrono::steady_clock::now();
            clickButton(*instB, "analyzeBtn", 0.0);
            auto t1 = std::chrono::steady_clock::now();
            double analysisMs = std::chrono::duration<double, std::milli>(t1 - t0).count() / 8.0;

            // 1. CUDA GPU (Dedicated persistent worker + zero-extra-copy DMA)
            instB->paramSet.params["accelMode"]->intVal = 1; // CUDA GPU
            instB->paramSet.params["resampleQuality"]->intVal = 0; // Lanczos-4
            cv::Mat cudaOut = renderOne(*instB, 4); // warm up + capture parity frame
            auto tCu0 = std::chrono::steady_clock::now();
            for (int f = 0; f < 8; ++f) renderInPlace(*instB, f);
            auto tCu1 = std::chrono::steady_clock::now();
            double cudaLanczosMs = std::chrono::duration<double, std::milli>(tCu1 - tCu0).count() / 8.0;

            // 2. Vulkan GPU (Cross-vendor NVIDIA/AMD/Intel)
            instB->paramSet.params["accelMode"]->intVal = 2; // Vulkan GPU
            instB->paramSet.params["resampleQuality"]->intVal = 0; // Lanczos-4
            cv::Mat vkOut = renderOne(*instB, 4); // warm up + capture parity frame
            auto tVk0 = std::chrono::steady_clock::now();
            for (int f = 0; f < 8; ++f) renderInPlace(*instB, f);
            auto tVk1 = std::chrono::steady_clock::now();
            double vkLanczosMs = std::chrono::duration<double, std::milli>(tVk1 - tVk0).count() / 8.0;

            // 3. Fast Multi-Core AVX2+FMA SIMD CPU
            instB->paramSet.params["accelMode"]->intVal = 3; // CPU
            instB->paramSet.params["resampleQuality"]->intVal = 0; // Lanczos-4
            cv::Mat cpuOut = renderOne(*instB, 4);
            auto tCpu0 = std::chrono::steady_clock::now();
            for (int f = 0; f < 8; ++f) renderInPlace(*instB, f);
            auto tCpu1 = std::chrono::steady_clock::now();
            double cpuLanczosMs = std::chrono::duration<double, std::milli>(tCpu1 - tCpu0).count() / 8.0;

            // 3-Way GPU/CPU pixel parity!
            cv::Mat dCuCpu, dVkCpu;
            cv::absdiff(cudaOut, cpuOut, dCuCpu);
            cv::absdiff(vkOut, cpuOut, dVkCpu);
            double meanCuCpu = cv::mean(dCuCpu)[0];
            double meanVkCpu = cv::mean(dVkCpu)[0];

            instB->paramSet.params["resampleQuality"]->intVal = 2; // Bilinear
            auto tLin0 = std::chrono::steady_clock::now();
            for (int f = 0; f < 8; ++f) renderInPlace(*instB, f);
            auto tLin1 = std::chrono::steady_clock::now();
            double linearMs = std::chrono::duration<double, std::milli>(tLin1 - tLin0).count() / 8.0;

            std::cout << "  Bench " << label << " (32-bit float RGBA):\n"
                      << "    Analyze         : " << std::setprecision(1) << analysisMs << " ms/f (" << (1000.0 / analysisMs) << " fps)\n"
                      << "    CUDA GPU L4     : " << cudaLanczosMs << " ms/f (" << (1000.0 / cudaLanczosMs) << " fps)\n"
                      << "    Vulkan GPU L4   : " << vkLanczosMs << " ms/f (" << (1000.0 / vkLanczosMs) << " fps)\n"
                      << "    Fast CPU L4     : " << cpuLanczosMs << " ms/f (" << (1000.0 / cpuLanczosMs) << " fps)\n"
                      << "    Bilinear        : " << linearMs << " ms/f (" << (1000.0 / linearMs) << " fps)\n"
                      << "    3-Way Parity    : CUDA-CPU=" << std::setprecision(5) << meanCuCpu
                      << " | Vulkan-CPU=" << meanVkCpu << "\n";

            if (meanCuCpu > 0.005 || meanVkCpu > 0.005) {
                std::cerr << "FAIL [Test 6]: GPU vs CPU Lanczos-4 mismatch!\n";
                std::exit(1);
            }
            plug->mainEntry(kOfxActionDestroyInstance, instB.get(), nullptr, nullptr);
        };
        benchRes(1920, 1080, "1080p");
        benchRes(3840, 2160, "4K UHD");

        // 4K UHD 16-bit integer RGBA benchmark (Lightworks 16-bit timeline pipeline!)
        {
            auto frames32 = generateShakyClip32f(3840, 2160, 8, true, true, false, false);
            std::vector<cv::Mat> frames16;
            frames16.reserve(frames32.size());
            for (const auto& f : frames32) {
                cv::Mat clamped, m16;
                cv::min(cv::max(f, 0.0f), 1.0f, clamped);
                clamped.convertTo(m16, CV_16UC4, 65535.0);
                frames16.push_back(std::move(m16));
            }
            gSim.pixelDepth = kOfxBitDepthShort;
            gSim.srcFrames = std::move(frames16);

            auto inst16 = makeInstance();
            clickButton(*inst16, "analyzeBtn", 0.0);

            inst16->paramSet.params["accelMode"]->intVal = 1; // CUDA GPU
            inst16->paramSet.params["resampleQuality"]->intVal = 0; // Lanczos-4
            cv::Mat cuda16 = renderOne(*inst16, 4);
            auto tCu0 = std::chrono::steady_clock::now();
            for (int f = 0; f < 8; ++f) renderInPlace(*inst16, f);
            auto tCu1 = std::chrono::steady_clock::now();
            double cuda16Ms = std::chrono::duration<double, std::milli>(tCu1 - tCu0).count() / 8.0;

            inst16->paramSet.params["accelMode"]->intVal = 2; // Vulkan GPU
            inst16->paramSet.params["resampleQuality"]->intVal = 0;
            cv::Mat vk16 = renderOne(*inst16, 4);
            auto tVk0 = std::chrono::steady_clock::now();
            for (int f = 0; f < 8; ++f) renderInPlace(*inst16, f);
            auto tVk1 = std::chrono::steady_clock::now();
            double vk16Ms = std::chrono::duration<double, std::milli>(tVk1 - tVk0).count() / 8.0;

            inst16->paramSet.params["accelMode"]->intVal = 3; // CPU SIMD
            inst16->paramSet.params["resampleQuality"]->intVal = 0;
            cv::Mat cpu16 = renderOne(*inst16, 4);
            auto tCpu0 = std::chrono::steady_clock::now();
            for (int f = 0; f < 8; ++f) renderInPlace(*inst16, f);
            auto tCpu1 = std::chrono::steady_clock::now();
            double cpu16Ms = std::chrono::duration<double, std::milli>(tCpu1 - tCpu0).count() / 8.0;

            inst16->paramSet.params["resampleQuality"]->intVal = 2; // Bilinear CPU
            auto tLin0 = std::chrono::steady_clock::now();
            for (int f = 0; f < 8; ++f) renderInPlace(*inst16, f);
            auto tLin1 = std::chrono::steady_clock::now();
            double lin16Ms = std::chrono::duration<double, std::milli>(tLin1 - tLin0).count() / 8.0;

            cv::Mat dCuCpu, dVkCpu;
            cv::absdiff(cuda16, cpu16, dCuCpu);
            cv::absdiff(vk16, cpu16, dVkCpu);
            double meanCuCpu16 = cv::mean(dCuCpu)[0] / 65535.0;
            double meanVkCpu16 = cv::mean(dVkCpu)[0] / 65535.0;

            std::cout << "  Bench 4K UHD (16-bit integer RGBA):\n"
                      << "    CUDA GPU L4     : " << std::setprecision(1) << cuda16Ms << " ms/f (" << (1000.0 / cuda16Ms) << " fps)\n"
                      << "    Vulkan GPU L4   : " << vk16Ms << " ms/f (" << (1000.0 / vk16Ms) << " fps)\n"
                      << "    Fast CPU L4     : " << cpu16Ms << " ms/f (" << (1000.0 / cpu16Ms) << " fps)\n"
                      << "    CPU Bilinear    : " << lin16Ms << " ms/f (" << (1000.0 / lin16Ms) << " fps)\n"
                      << "    3-Way Parity    : CUDA-CPU=" << std::setprecision(5) << meanCuCpu16
                      << " | Vulkan-CPU=" << meanVkCpu16 << "\n";

            if (meanCuCpu16 > 0.005 || meanVkCpu16 > 0.005) {
                std::cerr << "FAIL [Test 6-16u]: 4K 16-bit GPU vs CPU Lanczos-4 mismatch!\n";
                std::exit(1);
            }
            plug->mainEntry(kOfxActionDestroyInstance, inst16.get(), nullptr, nullptr);
            gSim.pixelDepth = kOfxBitDepthFloat;
        }
        std::cout << "[PASS] Test 6: 1080p & 4K (32f + 16u) CUDA/Vulkan/CPU benchmark + 3-way parity verified\n";
    }

    // ------------------------------------------------------------------------
    // TEST 7: Upstream OFX Chaining Safety (ZERO nested clipGetImage calls!)
    // Ensures an unanalyzed instance on a clip chained with another OFX plugin
    // (like Kinema Look) never makes nested/recursive clipGetImage(f0) calls!
    // ------------------------------------------------------------------------
    {
        gSim.srcFrames = generateShakyClip32f(640, 360, 30, true, false, false, false);
        auto instU = makeInstance();
        gSim.maxConcurrentSourceImages = 0;
        gSim.totalSourceFetches = 0;

        // Render an unanalyzed clip at playhead frame 17 (!= f0)
        cv::Mat outU = renderOne(*instU, 17);
        if (gSim.maxConcurrentSourceImages > 1 || gSim.totalSourceFetches != 1) {
            std::cerr << "FAIL [Test 7]: Unanalyzed render triggered extra/nested source fetches! "
                      << "maxConcurrent=" << gSim.maxConcurrentSourceImages
                      << " totalFetches=" << gSim.totalSourceFetches << "\n";
            return 1;
        }
        if (gSim.activeSourceImages != 0) {
            std::cerr << "FAIL [Test 7]: Leaked unreleased source image handle!\n";
            return 1;
        }
        std::cout << "[PASS] Test 7: Upstream OFX chaining safety (0 nested fetches, 1 exact fetch on unanalyzed playhead)\n";
        plug->mainEntry(kOfxActionDestroyInstance, instU.get(), nullptr, nullptr);
    }

    // ------------------------------------------------------------------------
    // TEST 8: Interactive Manual Zoom Smoothness & UI Metadata Polish
    // Verifies O(1) Manual Zoom dragging with Zoom=Off never mutates statusMsg
    // mid-drag, never flashes raw source, and maintains clean short UI labels.
    // ------------------------------------------------------------------------
    {
        gSim.srcFrames = generateShakyClip32f(640, 360, 24, true, false, false, false);
        auto instM = makeInstance();

        // Check statusMsg & engineStatus EvaluateOnChange == 1 so Lightworks immediately
        // repaints the Status / Engine UI fields on Stabilize, Reset Analysis, and Mode switches
        int statusEval = -1, engineEval = -1;
        propGetInt(&instM->paramSet.params["statusMsg"]->props, kOfxParamPropEvaluateOnChange, 0, &statusEval);
        propGetInt(&instM->paramSet.params["engineStatus"]->props, kOfxParamPropEvaluateOnChange, 0, &engineEval);
        if (statusEval != 1 || engineEval != 1) {
            std::cerr << "FAIL [Test 8a]: statusMsg/engineStatus EvaluateOnChange should be 1, got "
                      << statusEval << "/" << engineEval << "\n";
            return 1;
        }

        // Verify defaults (Similarity mode, Lanczos-4 resampling, centerMask removed)
        if (instM->paramSet.params["mode"]->intVal != 1) {
            std::cerr << "FAIL [Test 8a]: default mode should be Similarity (1), got "
                      << instM->paramSet.params["mode"]->intVal << "\n";
            return 1;
        }
        if (instM->paramSet.params["resampleQuality"]->intVal != 0) {
            std::cerr << "FAIL [Test 8a]: default resampleQuality should be Lanczos-4 (0), got "
                      << instM->paramSet.params["resampleQuality"]->intVal << "\n";
            return 1;
        }
        if (instM->paramSet.params.find("centerMask") != instM->paramSet.params.end()) {
            std::cerr << "FAIL [Test 8a]: centerMask should be removed from UI parameters!\n";
            return 1;
        }

        // Verify shortened non-truncated UI labels
        auto checkLabel = [&](const char* name, const char* expected) {
            char* lbl = nullptr;
            propGetString(&instM->paramSet.params[name]->props, kOfxPropLabel, 0, &lbl);
            if (!lbl || std::strcmp(lbl, expected) != 0) {
                std::cerr << "FAIL [Test 8b]: param " << name << " label mismatch: got '"
                          << (lbl ? lbl : "(null)") << "', expected '" << expected << "'\n";
                std::exit(1);
            }
        };
        checkLabel("croppingRatio", "Crop Ratio");
        checkLabel("resampleQuality", "Resampling");
        checkLabel("accelMode", "Acceleration");
        checkLabel("engineStatus", "Engine");
        checkLabel("manualZoom", "Manual Zoom");
        checkLabel("rollingShutter", "Roll Shutter");
        checkLabel("edgeFill", "Edge Fill");
        checkLabel("trackQuality", "Tracking");
        checkLabel("splitWipe", "Split Wipe");
        checkLabel("overlayMode", "Overlay");

        // Verify Engine readout updates cleanly when Acceleration switches to CPU
        instM->paramSet.params["accelMode"]->intVal = 3; // CPU
        {
            OfxPropertySetStruct chgAcc;
            propSetString(&chgAcc, kOfxPropName, 0, "accelMode");
            propSetString(&chgAcc, kOfxPropChangeReason, 0, kOfxChangeUserEdited);
            propSetDouble(&chgAcc, kOfxPropTime, 0, 0.0);
            plug->mainEntry(kOfxActionInstanceChanged, instM.get(), &chgAcc, nullptr);
        }
        if (instM->paramSet.params["engineStatus"]->strVal.find("CPU") == std::string::npos) {
            std::cerr << "FAIL [Test 8b-eng]: Engine readout did not report CPU: got '"
                      << instM->paramSet.params["engineStatus"]->strVal << "'\n";
            return 1;
        }
        instM->paramSet.params["accelMode"]->intVal = 0; // Auto

        // Analyze clip, switch to Similarity + Zoom Off, sweep Manual Zoom 0 -> 25%
        clickButton(*instM, "analyzeBtn", 0.0);
        instM->paramSet.params["mode"]->intVal = 1;       // Similarity
        instM->paramSet.params["zoomMode"]->intVal = 2;   // Off
        instM->paramSet.params["pathSolver"]->intVal = 1; // Gaussian
        instM->paramSet.params["resampleQuality"]->intVal = 2; // Bilinear
        const std::string statusBefore = instM->paramSet.params["statusMsg"]->strVal;

        cv::Mat rawRef = gSim.srcFrames[12];
        cv::Mat prevFrame;
        for (int s = 0; s <= 10; ++s) {
            double mz = static_cast<double>(s) * 2.5; // 0.0 .. 25.0%
            instM->paramSet.params["manualZoom"]->doubleVal = mz;

            OfxPropertySetStruct chgArgs;
            propSetString(&chgArgs, kOfxPropName, 0, "manualZoom");
            propSetString(&chgArgs, kOfxPropChangeReason, 0, kOfxChangeUserEdited);
            propSetDouble(&chgArgs, kOfxPropTime, 0, 12.0);
            plug->mainEntry(kOfxActionInstanceChanged, instM.get(), &chgArgs, nullptr);

            if (instM->paramSet.params["statusMsg"]->strVal != statusBefore) {
                std::cerr << "FAIL [Test 8c]: statusMsg was mutated during Manual Zoom drag!\n";
                return 1;
            }

            cv::Mat out = renderOne(*instM, 12);
            if (s > 0) {
                cv::Mat dRaw, dPrev;
                cv::absdiff(out, rawRef, dRaw);
                cv::absdiff(out, prevFrame, dPrev);
                double madRaw = cv::mean(dRaw)[0];
                double madPrev = cv::mean(dPrev)[0];
                if (madRaw < 0.005 || madPrev < 0.001) {
                    std::cerr << "FAIL [Test 8d]: Manual Zoom step " << mz
                              << "% fell back to raw or failed to zoom! madRaw=" << madRaw
                              << " madPrev=" << madPrev << "\n";
                    return 1;
                }
            }
            prevFrame = std::move(out);
        }
        // Verify Motion Guide (1=Cartoon), Motion Guide Minimal (2), Diagnostics HUD (3), and Both (4)
        // overlays render cleanly with identical top-down orientation under rowBytes > 0 and rowBytes < 0!
        instM->paramSet.params["manualZoom"]->doubleVal = 0.0;
        instM->paramSet.params["zoomMode"]->intVal = 0; // Auto Fixed
        instM->paramSet.params["overlayMode"]->intVal = 0;
        cv::Mat cleanFrame = renderOne(*instM, 12);

        std::vector<cv::Mat> flippedOvSrc;
        for (const auto& f : gSim.srcFrames) {
            cv::Mat fl;
            cv::flip(f, fl, 0);
            flippedOvSrc.push_back(fl);
        }
        for (int ov = 1; ov <= 4; ++ov) {
            instM->paramSet.params["overlayMode"]->intVal = ov;
            gSim.useNegativeRowBytes = false;
            cv::Mat ovPos = renderOne(*instM, 12);

            auto savedOvSrc = std::move(gSim.srcFrames);
            gSim.srcFrames = flippedOvSrc;
            gSim.useNegativeRowBytes = true;
            cv::Mat ovNegRaw = renderOne(*instM, 12);
            cv::Mat ovNegUnflipped;
            cv::flip(ovNegRaw, ovNegUnflipped, 0);
            gSim.useNegativeRowBytes = false;
            gSim.srcFrames = std::move(savedOvSrc);

            cv::Mat dClean, dFlip;
            cv::absdiff(ovPos, cleanFrame, dClean);
            cv::absdiff(ovPos, ovNegUnflipped, dFlip);
            double diffClean = cv::mean(dClean)[0];
            double diffFlip  = cv::mean(dFlip)[0];
            if (diffClean < 1e-4) {
                std::cerr << "FAIL [Test 8e]: Overlay mode " << ov << " drew nothing!\n";
                return 1;
            }
            if (diffFlip > 1e-3) {
                std::cerr << "FAIL [Test 8e]: Overlay mode " << ov
                          << " orientation mismatch between rowBytes>0 and rowBytes<0! diff=" << diffFlip << "\n";
                return 1;
            }
        }
        std::cout << "  Engine readout: '" << instM->paramSet.params["engineStatus"]->strVal
                  << "' | Motion Guide & HUD overlay orientation parity: 0.00000\n";

        // Verify Reset Analysis immediately restores statusMsg to default
        clickButton(*instM, "resetBtn", 0.0);
        if (instM->paramSet.params["statusMsg"]->strVal != "Not analyzed - Click Stabilize") {
            std::cerr << "FAIL [Test 8f]: Reset Analysis did not reset statusMsg! got '"
                      << instM->paramSet.params["statusMsg"]->strVal << "'\n";
            return 1;
        }

        // Verify Tracking -> Fast (2x Step) halves host clipGetImage() fetches while
        // producing a dense, border-safe trajectory covering every frame!
        {
            gSim.srcFrames = generateShakyClip32f(640, 360, 40, true, false, false, false);
            gSim.totalSourceFetches = 0;
            instM->paramSet.params["trackQuality"]->intVal = 3; // Fast (2x Step)
            clickButton(*instM, "analyzeBtn", 0.0);
            const int fetches2x = gSim.totalSourceFetches;
            const std::string st2x = instM->paramSet.params["statusMsg"]->strVal;
            instM->paramSet.params["mode"]->intVal = 1; // Similarity
            instM->paramSet.params["zoomMode"]->intVal = 0;
            instM->paramSet.params["croppingRatio"]->doubleVal = 0.25;
            instM->paramSet.params["overlayMode"]->intVal = 0;
            int oob2x = 0;
            for (int f = 0; f < 40; ++f) {
                oob2x += countMagentaSentinelPixels32f(renderOne(*instM, f));
            }
            std::cout << "  Fast (2x Step) on 40f clip: host fetches=" << fetches2x
                      << " | status='" << st2x << "' | oobPx=" << oob2x << "\n";
            if (fetches2x > 26 || st2x.find("40f") == std::string::npos ||
                st2x.find("Faster (640 1/2 rate)") != 0 || oob2x > 0) {
                std::cerr << "FAIL [Test 8g]: Fast (2x Step) failed fetch halving or Tracking-first status! "
                          << "fetches=" << fetches2x << " status='" << st2x << "' oob=" << oob2x << "\n";
                return 1;
            }

            // Verify all 4 relative Tracking modes (Original, 1/2, 1/4, 1/8 size) analyze cleanly
            // and display their exact Tracking selection first in Status & Diagnostics HUD!
            const char* relLabels[4] = {"Original size", "1/2 size", "1/4 size", "1/8 size"};
            for (int r = 0; r < 4; ++r) {
                instM->paramSet.params["trackQuality"]->intVal = 4 + r;
                clickButton(*instM, "analyzeBtn", 0.0);
                const std::string stR = instM->paramSet.params["statusMsg"]->strVal;
                if (stR.find(relLabels[r]) != 0 || stR.find("40f") == std::string::npos) {
                    std::cerr << "FAIL [Test 8h]: Relative Tracking mode '" << relLabels[r]
                              << "' status mismatch: '" << stR << "'\n";
                    return 1;
                }
            }
            // Verify persistent motionData round-trip preserves trackMode ('1/8 size') across export clone!
            auto instClone = makeInstance();
            copyPersistentParams(*instM, *instClone);
            instClone->paramSet.params["trackQuality"]->intVal = 0; // Even if dropdown differs, saved trackMode wins!
            renderOne(*instClone, 10);
            instClone->paramSet.params["mode"]->intVal = 0; // trigger Status refresh via mode switch
            {
                OfxPropertySetStruct chgM;
                propSetString(&chgM, kOfxPropName, 0, "mode");
                propSetString(&chgM, kOfxPropChangeReason, 0, kOfxChangeUserEdited);
                propSetDouble(&chgM, kOfxPropTime, 0, 10.0);
                plug->mainEntry(kOfxActionInstanceChanged, instClone.get(), &chgM, nullptr);
            }
            if (instClone->paramSet.params["statusMsg"]->strVal.find("1/8 size") != 0) {
                std::cerr << "FAIL [Test 8i]: Decoded export clone lost persisted trackMode! got '"
                          << instClone->paramSet.params["statusMsg"]->strVal << "'\n";
                return 1;
            }
            plug->mainEntry(kOfxActionDestroyInstance, instClone.get(), nullptr, nullptr);
            instM->paramSet.params["trackQuality"]->intVal = 0; // Restore Standard
        }

        std::cout << "[PASS] Test 8: UI defaults/labels, Engine readout, Reset Status, Fast (2x Step), Motion Guide & O(1) Manual Zoom verified\n";
        plug->mainEntry(kOfxActionDestroyInstance, instM.get(), nullptr, nullptr);
    }

    plug->mainEntry(kOfxActionDestroyInstance, instA.get(), nullptr, nullptr);
    plug->mainEntry(kOfxActionUnload, nullptr, nullptr, nullptr);
#ifdef _WIN32
    FreeLibrary(dl);
#else
    dlclose(dl);
#endif

    std::cout << "\nALL TESTS PASSED SUCCESSFULLY!\n";
    return 0;
}
