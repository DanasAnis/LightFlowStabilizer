#include "FrameWarper.h"
#include "GpuWarperCuda.h"
#include "GpuWarperVulkan.h"

#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

namespace lfstab {

namespace {

constexpr int kLutSteps = 256;
constexpr double kPi = 3.14159265358979323846;

struct FilterTables {
    std::array<std::array<float, 8>, kLutSteps> lanczos4{};
    std::array<std::array<float, 4>, kLutSteps> bicubic{};

    FilterTables() {
        for (int s = 0; s < kLutSteps; ++s) {
            const double frac = static_cast<double>(s) / static_cast<double>(kLutSteps);

            // Normalized 8-tap Lanczos-4 kernel
            double lSum = 0.0;
            double lw[8];
            for (int i = 0; i < 8; ++i) {
                double x = std::abs(static_cast<double>(i - 3) - frac);
                if (x < 1e-7) {
                    lw[i] = 1.0;
                } else if (x >= 4.0) {
                    lw[i] = 0.0;
                } else {
                    double pix = kPi * x;
                    lw[i] = (std::sin(pix) / pix) * (std::sin(pix * 0.25) / (pix * 0.25));
                }
                lSum += lw[i];
            }
            for (int i = 0; i < 8; ++i) {
                lanczos4[s][i] = static_cast<float>(lw[i] / lSum);
            }

            // Normalized 4-tap Catmull-Rom / OpenCV Bicubic (a = -0.75)
            double cSum = 0.0;
            double cw[4];
            for (int i = 0; i < 4; ++i) {
                double x = std::abs(static_cast<double>(i - 1) - frac);
                if (x < 1.0) {
                    cw[i] = (1.25 * x - 2.25) * x * x + 1.0;
                } else if (x < 2.0) {
                    cw[i] = ((-0.75 * x + 3.75) * x - 6.0) * x + 3.0;
                } else {
                    cw[i] = 0.0;
                }
                cSum += cw[i];
            }
            for (int i = 0; i < 4; ++i) {
                bicubic[s][i] = static_cast<float>(cw[i] / cSum);
            }
        }
    }
};

const FilterTables& getFilterTables() {
    static const FilterTables tables;
    return tables;
}

inline int reflectCoord(int p, int len) {
    if (len <= 1) return 0;
    int period = 2 * (len - 1);
    p = std::abs(p) % period;
    return (p >= len) ? (period - p) : p;
}

inline bool detectNegativeRgb32f(const cv::Mat& srcRgba32f) {
    const int stepY = std::max(1, srcRgba32f.rows / 32);
    const int stepX = std::max(1, srcRgba32f.cols / 32);
    for (int y = 0; y < srcRgba32f.rows; y += stepY) {
        const float* row = srcRgba32f.ptr<float>(y);
        for (int x = 0; x < srcRgba32f.cols; x += stepX) {
            const int i = x * 4;
            if (row[i] < -1e-4f || row[i + 1] < -1e-4f || row[i + 2] < -1e-4f) {
                return true;
            }
        }
    }
    return false;
}

#if defined(_MSC_VER)
#define LFSTAB_RESTRICT __restrict
#elif defined(__GNUC__) || defined(__clang__)
#define LFSTAB_RESTRICT __restrict__
#else
#define LFSTAB_RESTRICT
#endif

// Portable runtime SIMD dispatch (Kinema Studio pattern):
// Builds both universal SSE2 baseline and AVX2+FMA clones on GCC x86_64 so prebuilt
// Linux binaries run safely on older CPUs while unlocking full AVX2+FMA on modern chips.
#if defined(__GNUC__) && !defined(__clang__) && defined(__x86_64__)
#define LFSTAB_TARGET_CLONES __attribute__((target_clones("default", "avx2,fma")))
#else
#define LFSTAB_TARGET_CLONES
#endif

// Ultra-fast AVX2+FMA row kernel for 32-bit float RGBA Bilinear warping
LFSTAB_TARGET_CLONES
static void warpBilinear32fRows(const float* LFSTAB_RESTRICT srcBase,
                                size_t srcRowFloats,
                                int srcW, int srcH,
                                cv::Mat& dst,
                                int yStart, int yEnd,
                                int dstW,
                                bool isPureAffine,
                                float fh00, float fh01, float fh02,
                                float fh10, float fh11, float fh12,
                                float fh20, float fh21, float fh22,
                                EdgeFillMode edgeFill) {
    const unsigned uMaxX = static_cast<unsigned>(std::max(0, srcW - 1));
    const unsigned uMaxY = static_cast<unsigned>(std::max(0, srcH - 1));

    for (int y = yStart; y < yEnd; ++y) {
        float* LFSTAB_RESTRICT dstRow = dst.ptr<float>(y);
        const float fyRow = static_cast<float>(y);
        const float rowBaseX = fh01 * fyRow + fh02;
        const float rowBaseY = fh11 * fyRow + fh12;
        const float rowBaseW = fh21 * fyRow + fh22;

        for (int x = 0; x < dstW; ++x) {
            const float fxPos = static_cast<float>(x);
            float sx, sy;
            if (isPureAffine) {
                sx = fh00 * fxPos + rowBaseX;
                sy = fh10 * fxPos + rowBaseY;
            } else {
                const float sw = fh20 * fxPos + rowBaseW;
                const float invW = 1.0f / (sw > 1e-6f ? sw : 1e-6f);
                sx = (fh00 * fxPos + rowBaseX) * invW;
                sy = (fh10 * fxPos + rowBaseY) * invW;
            }

            const int tx = static_cast<int>(sx);
            const int ty = static_cast<int>(sy);
            const int ix = tx - (sx < static_cast<float>(tx) ? 1 : 0);
            const int iy = ty - (sy < static_cast<float>(ty) ? 1 : 0);
            const float fx = sx - static_cast<float>(ix);
            const float fy = sy - static_cast<float>(iy);
            const float ifx = 1.0f - fx;
            const float ify = 1.0f - fy;
            const float w00 = ifx * ify;
            const float w10 = fx  * ify;
            const float w01 = ifx * fy;
            const float w11 = fx  * fy;

            const int dOff = x * 4;
            if (static_cast<unsigned>(ix) < uMaxX && static_cast<unsigned>(iy) < uMaxY) {
                const float* LFSTAB_RESTRICT r0 = srcBase + static_cast<size_t>(iy) * srcRowFloats + static_cast<size_t>(ix) * 4;
                const float* LFSTAB_RESTRICT r1 = r0 + srcRowFloats;
                dstRow[dOff + 0] = r0[0] * w00 + r0[4] * w10 + r1[0] * w01 + r1[4] * w11;
                dstRow[dOff + 1] = r0[1] * w00 + r0[5] * w10 + r1[1] * w01 + r1[5] * w11;
                dstRow[dOff + 2] = r0[2] * w00 + r0[6] * w10 + r1[2] * w01 + r1[6] * w11;
                const float a    = r0[3] * w00 + r0[7] * w10 + r1[3] * w01 + r1[7] * w11;
                dstRow[dOff + 3] = (a < 0.0f) ? 0.0f : ((a > 1.0f) ? 1.0f : a);
            } else {
                auto sampleBorder = [&](int px, int py, float out[4]) {
                    if (px < 0 || px >= srcW || py < 0 || py >= srcH) {
                        if (edgeFill == EdgeFillMode::Black) {
                            out[0] = 0.0f; out[1] = 0.0f; out[2] = 0.0f; out[3] = 1.0f;
                            return;
                        }
                        if (edgeFill == EdgeFillMode::Reflect) {
                            px = reflectCoord(px, srcW);
                            py = reflectCoord(py, srcH);
                        } else {
                            px = std::clamp(px, 0, srcW - 1);
                            py = std::clamp(py, 0, srcH - 1);
                        }
                    }
                    const float* p = srcBase + static_cast<size_t>(py) * srcRowFloats + static_cast<size_t>(px) * 4;
                    out[0] = p[0]; out[1] = p[1]; out[2] = p[2]; out[3] = p[3];
                };
                float c00[4], c10[4], c01[4], c11[4];
                sampleBorder(ix,     iy,     c00);
                sampleBorder(ix + 1, iy,     c10);
                sampleBorder(ix,     iy + 1, c01);
                sampleBorder(ix + 1, iy + 1, c11);
                dstRow[dOff + 0] = c00[0] * w00 + c10[0] * w10 + c01[0] * w01 + c11[0] * w11;
                dstRow[dOff + 1] = c00[1] * w00 + c10[1] * w10 + c01[1] * w01 + c11[1] * w11;
                dstRow[dOff + 2] = c00[2] * w00 + c10[2] * w10 + c01[2] * w01 + c11[2] * w11;
                const float a    = c00[3] * w00 + c10[3] * w10 + c01[3] * w01 + c11[3] * w11;
                dstRow[dOff + 3] = (a < 0.0f) ? 0.0f : ((a > 1.0f) ? 1.0f : a);
            }
        }
    }
}

void fastWarpBilinear32fCpu(const cv::Mat& src,
                            cv::Mat& dst,
                            const cv::Matx33d& H_inv_px,
                            EdgeFillMode edgeFill) {
    const bool isPureAffine =
        std::abs(H_inv_px(2, 0)) < 1e-10 &&
        std::abs(H_inv_px(2, 1)) < 1e-10 &&
        std::abs(H_inv_px(2, 2) - 1.0) < 1e-10;
    const float fh00 = static_cast<float>(H_inv_px(0, 0)), fh01 = static_cast<float>(H_inv_px(0, 1)), fh02 = static_cast<float>(H_inv_px(0, 2));
    const float fh10 = static_cast<float>(H_inv_px(1, 0)), fh11 = static_cast<float>(H_inv_px(1, 1)), fh12 = static_cast<float>(H_inv_px(1, 2));
    const float fh20 = static_cast<float>(H_inv_px(2, 0)), fh21 = static_cast<float>(H_inv_px(2, 1)), fh22 = static_cast<float>(H_inv_px(2, 2));
    const float* const srcBase = src.ptr<float>(0);
    const size_t srcRowFloats = src.step[0] / sizeof(float);

    cv::parallel_for_(cv::Range(0, dst.rows), [&](const cv::Range& range) {
        warpBilinear32fRows(srcBase, srcRowFloats, src.cols, src.rows, dst,
                            range.start, range.end, dst.cols, isPureAffine,
                            fh00, fh01, fh02, fh10, fh11, fh12, fh20, fh21, fh22, edgeFill);
    });
}

// AVX2+FMA specialized 8-tap Lanczos-4 row kernel for 32-bit float RGBA
LFSTAB_TARGET_CLONES
static void warpLanczos4_32fRows(const float* LFSTAB_RESTRICT srcBase,
                                 size_t srcRowFloats,
                                 int srcW, int srcH,
                                 cv::Mat& dst,
                                 int yStart, int yEnd,
                                 int dstW,
                                 bool isPureAffine,
                                 float fh00, float fh01, float fh02,
                                 float fh10, float fh11, float fh12,
                                 float fh20, float fh21, float fh22,
                                 EdgeFillMode edgeFill,
                                 bool clampNegRgb,
                                 const FilterTables* LFSTAB_RESTRICT tbl) {
    const unsigned uSafeW = (srcW > 7) ? static_cast<unsigned>(srcW - 7) : 0u;
    const unsigned uSafeH = (srcH > 7) ? static_cast<unsigned>(srcH - 7) : 0u;

    for (int y = yStart; y < yEnd; ++y) {
        float* LFSTAB_RESTRICT dstRow = dst.ptr<float>(y);
        const float fyRow = static_cast<float>(y);
        const float rowBaseX = fh01 * fyRow + fh02;
        const float rowBaseY = fh11 * fyRow + fh12;
        const float rowBaseW = fh21 * fyRow + fh22;

        for (int x = 0; x < dstW; ++x) {
            const float fxPos = static_cast<float>(x);
            float sx, sy;
            if (isPureAffine) {
                sx = fh00 * fxPos + rowBaseX;
                sy = fh10 * fxPos + rowBaseY;
            } else {
                const float sw = fh20 * fxPos + rowBaseW;
                const float invW = 1.0f / (sw > 1e-6f ? sw : 1e-6f);
                sx = (fh00 * fxPos + rowBaseX) * invW;
                sy = (fh10 * fxPos + rowBaseY) * invW;
            }

            const int tx = static_cast<int>(sx);
            const int ty = static_cast<int>(sy);
            const int ix = tx - (sx < static_cast<float>(tx) ? 1 : 0);
            const int iy = ty - (sy < static_cast<float>(ty) ? 1 : 0);

            int qx = static_cast<int>((sx - static_cast<float>(ix)) * static_cast<float>(kLutSteps) + 0.5f);
            int qy = static_cast<int>((sy - static_cast<float>(iy)) * static_cast<float>(kLutSteps) + 0.5f);
            qx = (qx < 0) ? 0 : ((qx >= kLutSteps) ? (kLutSteps - 1) : qx);
            qy = (qy < 0) ? 0 : ((qy >= kLutSteps) ? (kLutSteps - 1) : qy);

            const float* LFSTAB_RESTRICT wx = tbl->lanczos4[qx].data();
            const float* LFSTAB_RESTRICT wy = tbl->lanczos4[qy].data();

            float r = 0.0f, g = 0.0f, b = 0.0f, a = 0.0f;

            if (static_cast<unsigned>(ix - 3) < uSafeW && static_cast<unsigned>(iy - 3) < uSafeH) {
                const float* LFSTAB_RESTRICT sRow =
                    srcBase + static_cast<size_t>(iy - 3) * srcRowFloats + static_cast<size_t>(ix - 3) * 4;
                for (int j = 0; j < 8; ++j) {
                    float rr = 0.0f, gg = 0.0f, bb = 0.0f, aa = 0.0f;
                    for (int i = 0; i < 8; ++i) {
                        const float wxi = wx[i];
                        const int off = i * 4;
                        rr += sRow[off + 0] * wxi;
                        gg += sRow[off + 1] * wxi;
                        bb += sRow[off + 2] * wxi;
                        aa += sRow[off + 3] * wxi;
                    }
                    const float wyj = wy[j];
                    r += rr * wyj;
                    g += gg * wyj;
                    b += bb * wyj;
                    a += aa * wyj;
                    sRow += srcRowFloats;
                }
            } else {
                for (int j = 0; j < 8; ++j) {
                    int syi = iy - 3 + j;
                    const bool yOut = (syi < 0 || syi >= srcH);
                    if (yOut) {
                        if (edgeFill == EdgeFillMode::Reflect) syi = reflectCoord(syi, srcH);
                        else if (edgeFill == EdgeFillMode::Replicate) syi = std::clamp(syi, 0, srcH - 1);
                    }
                    const float* sRow = (yOut && edgeFill == EdgeFillMode::Black)
                                            ? nullptr
                                            : (srcBase + static_cast<size_t>(syi) * srcRowFloats);
                    float rr = 0.0f, gg = 0.0f, bb = 0.0f, aa = 0.0f;
                    for (int i = 0; i < 8; ++i) {
                        int sxi = ix - 3 + i;
                        const bool xOut = (sxi < 0 || sxi >= srcW);
                        const float wxi = wx[i];
                        if ((xOut || yOut) && edgeFill == EdgeFillMode::Black) {
                            aa += wxi;
                        } else {
                            if (xOut) {
                                if (edgeFill == EdgeFillMode::Reflect) sxi = reflectCoord(sxi, srcW);
                                else sxi = std::clamp(sxi, 0, srcW - 1);
                            }
                            const int off = sxi * 4;
                            rr += sRow[off + 0] * wxi;
                            gg += sRow[off + 1] * wxi;
                            bb += sRow[off + 2] * wxi;
                            aa += sRow[off + 3] * wxi;
                        }
                    }
                    const float wyj = wy[j];
                    r += rr * wyj;
                    g += gg * wyj;
                    b += bb * wyj;
                    a += aa * wyj;
                }
            }

            if (clampNegRgb) {
                if (r < 0.0f) r = 0.0f;
                if (g < 0.0f) g = 0.0f;
                if (b < 0.0f) b = 0.0f;
            }
            const int dOff = x * 4;
            dstRow[dOff + 0] = r;
            dstRow[dOff + 1] = g;
            dstRow[dOff + 2] = b;
            dstRow[dOff + 3] = (a < 0.0f) ? 0.0f : ((a > 1.0f) ? 1.0f : a);
        }
    }
}

// AVX2+FMA specialized 4-tap Bicubic row kernel for 32-bit float RGBA
LFSTAB_TARGET_CLONES
static void warpBicubic32fRows(const float* LFSTAB_RESTRICT srcBase,
                               size_t srcRowFloats,
                               int srcW, int srcH,
                               cv::Mat& dst,
                               int yStart, int yEnd,
                               int dstW,
                               bool isPureAffine,
                               float fh00, float fh01, float fh02,
                               float fh10, float fh11, float fh12,
                               float fh20, float fh21, float fh22,
                               EdgeFillMode edgeFill,
                               bool clampNegRgb,
                               const FilterTables* LFSTAB_RESTRICT tbl) {
    const unsigned uSafeW = (srcW > 3) ? static_cast<unsigned>(srcW - 3) : 0u;
    const unsigned uSafeH = (srcH > 3) ? static_cast<unsigned>(srcH - 3) : 0u;

    for (int y = yStart; y < yEnd; ++y) {
        float* LFSTAB_RESTRICT dstRow = dst.ptr<float>(y);
        const float fyRow = static_cast<float>(y);
        const float rowBaseX = fh01 * fyRow + fh02;
        const float rowBaseY = fh11 * fyRow + fh12;
        const float rowBaseW = fh21 * fyRow + fh22;

        for (int x = 0; x < dstW; ++x) {
            const float fxPos = static_cast<float>(x);
            float sx, sy;
            if (isPureAffine) {
                sx = fh00 * fxPos + rowBaseX;
                sy = fh10 * fxPos + rowBaseY;
            } else {
                const float sw = fh20 * fxPos + rowBaseW;
                const float invW = 1.0f / (sw > 1e-6f ? sw : 1e-6f);
                sx = (fh00 * fxPos + rowBaseX) * invW;
                sy = (fh10 * fxPos + rowBaseY) * invW;
            }

            const int tx = static_cast<int>(sx);
            const int ty = static_cast<int>(sy);
            const int ix = tx - (sx < static_cast<float>(tx) ? 1 : 0);
            const int iy = ty - (sy < static_cast<float>(ty) ? 1 : 0);

            int qx = static_cast<int>((sx - static_cast<float>(ix)) * static_cast<float>(kLutSteps) + 0.5f);
            int qy = static_cast<int>((sy - static_cast<float>(iy)) * static_cast<float>(kLutSteps) + 0.5f);
            qx = (qx < 0) ? 0 : ((qx >= kLutSteps) ? (kLutSteps - 1) : qx);
            qy = (qy < 0) ? 0 : ((qy >= kLutSteps) ? (kLutSteps - 1) : qy);

            const float* LFSTAB_RESTRICT wx = tbl->bicubic[qx].data();
            const float* LFSTAB_RESTRICT wy = tbl->bicubic[qy].data();

            float r = 0.0f, g = 0.0f, b = 0.0f, a = 0.0f;

            if (static_cast<unsigned>(ix - 1) < uSafeW && static_cast<unsigned>(iy - 1) < uSafeH) {
                const float* LFSTAB_RESTRICT sRow =
                    srcBase + static_cast<size_t>(iy - 1) * srcRowFloats + static_cast<size_t>(ix - 1) * 4;
                for (int j = 0; j < 4; ++j) {
                    float rr = 0.0f, gg = 0.0f, bb = 0.0f, aa = 0.0f;
                    for (int i = 0; i < 4; ++i) {
                        const float wxi = wx[i];
                        const int off = i * 4;
                        rr += sRow[off + 0] * wxi;
                        gg += sRow[off + 1] * wxi;
                        bb += sRow[off + 2] * wxi;
                        aa += sRow[off + 3] * wxi;
                    }
                    const float wyj = wy[j];
                    r += rr * wyj;
                    g += gg * wyj;
                    b += bb * wyj;
                    a += aa * wyj;
                    sRow += srcRowFloats;
                }
            } else {
                for (int j = 0; j < 4; ++j) {
                    int syi = iy - 1 + j;
                    const bool yOut = (syi < 0 || syi >= srcH);
                    if (yOut) {
                        if (edgeFill == EdgeFillMode::Reflect) syi = reflectCoord(syi, srcH);
                        else if (edgeFill == EdgeFillMode::Replicate) syi = std::clamp(syi, 0, srcH - 1);
                    }
                    const float* sRow = (yOut && edgeFill == EdgeFillMode::Black)
                                            ? nullptr
                                            : (srcBase + static_cast<size_t>(syi) * srcRowFloats);
                    float rr = 0.0f, gg = 0.0f, bb = 0.0f, aa = 0.0f;
                    for (int i = 0; i < 4; ++i) {
                        int sxi = ix - 1 + i;
                        const bool xOut = (sxi < 0 || sxi >= srcW);
                        const float wxi = wx[i];
                        if ((xOut || yOut) && edgeFill == EdgeFillMode::Black) {
                            aa += wxi;
                        } else {
                            if (xOut) {
                                if (edgeFill == EdgeFillMode::Reflect) sxi = reflectCoord(sxi, srcW);
                                else sxi = std::clamp(sxi, 0, srcW - 1);
                            }
                            const int off = sxi * 4;
                            rr += sRow[off + 0] * wxi;
                            gg += sRow[off + 1] * wxi;
                            bb += sRow[off + 2] * wxi;
                            aa += sRow[off + 3] * wxi;
                        }
                    }
                    const float wyj = wy[j];
                    r += rr * wyj;
                    g += gg * wyj;
                    b += bb * wyj;
                    a += aa * wyj;
                }
            }

            if (clampNegRgb) {
                if (r < 0.0f) r = 0.0f;
                if (g < 0.0f) g = 0.0f;
                if (b < 0.0f) b = 0.0f;
            }
            const int dOff = x * 4;
            dstRow[dOff + 0] = r;
            dstRow[dOff + 1] = g;
            dstRow[dOff + 2] = b;
            dstRow[dOff + 3] = (a < 0.0f) ? 0.0f : ((a > 1.0f) ? 1.0f : a);
        }
    }
}

void fastWarp32fCpu(const cv::Mat& src,
                    cv::Mat& dst,
                    const cv::Matx33d& H_inv_px,
                    ResampleQuality quality,
                    EdgeFillMode edgeFill,
                    bool clampNegRgb) {
    const auto& tbl = getFilterTables();
    const bool isPureAffine =
        std::abs(H_inv_px(2, 0)) < 1e-10 &&
        std::abs(H_inv_px(2, 1)) < 1e-10 &&
        std::abs(H_inv_px(2, 2) - 1.0) < 1e-10;
    const float fh00 = static_cast<float>(H_inv_px(0, 0)), fh01 = static_cast<float>(H_inv_px(0, 1)), fh02 = static_cast<float>(H_inv_px(0, 2));
    const float fh10 = static_cast<float>(H_inv_px(1, 0)), fh11 = static_cast<float>(H_inv_px(1, 1)), fh12 = static_cast<float>(H_inv_px(1, 2));
    const float fh20 = static_cast<float>(H_inv_px(2, 0)), fh21 = static_cast<float>(H_inv_px(2, 1)), fh22 = static_cast<float>(H_inv_px(2, 2));
    const float* const srcBase = src.ptr<float>(0);
    const size_t srcRowFloats = src.step[0] / sizeof(float);
    const bool isLanczos = (quality == ResampleQuality::Lanczos4);

    cv::parallel_for_(cv::Range(0, dst.rows), [&](const cv::Range& range) {
        if (isLanczos) {
            warpLanczos4_32fRows(srcBase, srcRowFloats, src.cols, src.rows, dst,
                                 range.start, range.end, dst.cols, isPureAffine,
                                 fh00, fh01, fh02, fh10, fh11, fh12, fh20, fh21, fh22,
                                 edgeFill, clampNegRgb, &tbl);
        } else {
            warpBicubic32fRows(srcBase, srcRowFloats, src.cols, src.rows, dst,
                               range.start, range.end, dst.cols, isPureAffine,
                               fh00, fh01, fh02, fh10, fh11, fh12, fh20, fh21, fh22,
                               edgeFill, clampNegRgb, &tbl);
        }
    });
}

// Fast AVX2+FMA direct 16-bit integer (CV_16UC4) warpers for Lightworks 16-bit CPU/macOS playback!
// Eliminates OpenCV's slow scalar 16-bit Lanczos-4 path with zero intermediate float buffers.
LFSTAB_TARGET_CLONES
static void warpBilinear16uRows(const uint16_t* LFSTAB_RESTRICT srcBase,
                                size_t srcRowU16,
                                int srcW, int srcH,
                                cv::Mat& dst,
                                int yStart, int yEnd,
                                int dstW,
                                bool isPureAffine,
                                float fh00, float fh01, float fh02,
                                float fh10, float fh11, float fh12,
                                float fh20, float fh21, float fh22,
                                EdgeFillMode edgeFill) {
    const unsigned uMaxX = static_cast<unsigned>(std::max(0, srcW - 1));
    const unsigned uMaxY = static_cast<unsigned>(std::max(0, srcH - 1));

    for (int y = yStart; y < yEnd; ++y) {
        uint16_t* LFSTAB_RESTRICT dstRow = dst.ptr<uint16_t>(y);
        const float fyRow = static_cast<float>(y);
        const float rowBaseX = fh01 * fyRow + fh02;
        const float rowBaseY = fh11 * fyRow + fh12;
        const float rowBaseW = fh21 * fyRow + fh22;

        for (int x = 0; x < dstW; ++x) {
            const float fxPos = static_cast<float>(x);
            float sx, sy;
            if (isPureAffine) {
                sx = fh00 * fxPos + rowBaseX;
                sy = fh10 * fxPos + rowBaseY;
            } else {
                const float sw = fh20 * fxPos + rowBaseW;
                const float invW = 1.0f / (sw > 1e-6f ? sw : 1e-6f);
                sx = (fh00 * fxPos + rowBaseX) * invW;
                sy = (fh10 * fxPos + rowBaseY) * invW;
            }

            const int tx = static_cast<int>(sx);
            const int ty = static_cast<int>(sy);
            const int ix = tx - (sx < static_cast<float>(tx) ? 1 : 0);
            const int iy = ty - (sy < static_cast<float>(ty) ? 1 : 0);
            const float fx = sx - static_cast<float>(ix);
            const float fy = sy - static_cast<float>(iy);
            const float ifx = 1.0f - fx;
            const float ify = 1.0f - fy;
            const float w00 = ifx * ify;
            const float w10 = fx  * ify;
            const float w01 = ifx * fy;
            const float w11 = fx  * fy;

            float r, g, b, a;
            if (static_cast<unsigned>(ix) < uMaxX && static_cast<unsigned>(iy) < uMaxY) {
                const uint16_t* LFSTAB_RESTRICT r0 = srcBase + static_cast<size_t>(iy) * srcRowU16 + static_cast<size_t>(ix) * 4;
                const uint16_t* LFSTAB_RESTRICT r1 = r0 + srcRowU16;
                r = r0[0] * w00 + r0[4] * w10 + r1[0] * w01 + r1[4] * w11;
                g = r0[1] * w00 + r0[5] * w10 + r1[1] * w01 + r1[5] * w11;
                b = r0[2] * w00 + r0[6] * w10 + r1[2] * w01 + r1[6] * w11;
                a = r0[3] * w00 + r0[7] * w10 + r1[3] * w01 + r1[7] * w11;
            } else {
                auto sampleBorder = [&](int px, int py, float out[4]) {
                    if (px < 0 || px >= srcW || py < 0 || py >= srcH) {
                        if (edgeFill == EdgeFillMode::Black) {
                            out[0] = 0.0f; out[1] = 0.0f; out[2] = 0.0f; out[3] = 65535.0f;
                            return;
                        }
                        if (edgeFill == EdgeFillMode::Reflect) {
                            px = reflectCoord(px, srcW);
                            py = reflectCoord(py, srcH);
                        } else {
                            px = std::clamp(px, 0, srcW - 1);
                            py = std::clamp(py, 0, srcH - 1);
                        }
                    }
                    const uint16_t* p = srcBase + static_cast<size_t>(py) * srcRowU16 + static_cast<size_t>(px) * 4;
                    out[0] = static_cast<float>(p[0]);
                    out[1] = static_cast<float>(p[1]);
                    out[2] = static_cast<float>(p[2]);
                    out[3] = static_cast<float>(p[3]);
                };
                float c00[4], c10[4], c01[4], c11[4];
                sampleBorder(ix,     iy,     c00);
                sampleBorder(ix + 1, iy,     c10);
                sampleBorder(ix,     iy + 1, c01);
                sampleBorder(ix + 1, iy + 1, c11);
                r = c00[0] * w00 + c10[0] * w10 + c01[0] * w01 + c11[0] * w11;
                g = c00[1] * w00 + c10[1] * w10 + c01[1] * w01 + c11[1] * w11;
                b = c00[2] * w00 + c10[2] * w10 + c01[2] * w01 + c11[2] * w11;
                a = c00[3] * w00 + c10[3] * w10 + c01[3] * w01 + c11[3] * w11;
            }
            const int dOff = x * 4;
            dstRow[dOff + 0] = static_cast<uint16_t>((r < 0.0f ? 0.0f : (r > 65535.0f ? 65535.0f : r)) + 0.5f);
            dstRow[dOff + 1] = static_cast<uint16_t>((g < 0.0f ? 0.0f : (g > 65535.0f ? 65535.0f : g)) + 0.5f);
            dstRow[dOff + 2] = static_cast<uint16_t>((b < 0.0f ? 0.0f : (b > 65535.0f ? 65535.0f : b)) + 0.5f);
            dstRow[dOff + 3] = static_cast<uint16_t>((a < 0.0f ? 0.0f : (a > 65535.0f ? 65535.0f : a)) + 0.5f);
        }
    }
}

LFSTAB_TARGET_CLONES
static void warpLanczos4_16uRows(const uint16_t* LFSTAB_RESTRICT srcBase,
                                 size_t srcRowU16,
                                 int srcW, int srcH,
                                 cv::Mat& dst,
                                 int yStart, int yEnd,
                                 int dstW,
                                 bool isPureAffine,
                                 float fh00, float fh01, float fh02,
                                 float fh10, float fh11, float fh12,
                                 float fh20, float fh21, float fh22,
                                 EdgeFillMode edgeFill,
                                 const FilterTables* LFSTAB_RESTRICT tbl) {
    const unsigned uSafeW = (srcW > 7) ? static_cast<unsigned>(srcW - 7) : 0u;
    const unsigned uSafeH = (srcH > 7) ? static_cast<unsigned>(srcH - 7) : 0u;

    for (int y = yStart; y < yEnd; ++y) {
        uint16_t* LFSTAB_RESTRICT dstRow = dst.ptr<uint16_t>(y);
        const float fyRow = static_cast<float>(y);
        const float rowBaseX = fh01 * fyRow + fh02;
        const float rowBaseY = fh11 * fyRow + fh12;
        const float rowBaseW = fh21 * fyRow + fh22;

        for (int x = 0; x < dstW; ++x) {
            const float fxPos = static_cast<float>(x);
            float sx, sy;
            if (isPureAffine) {
                sx = fh00 * fxPos + rowBaseX;
                sy = fh10 * fxPos + rowBaseY;
            } else {
                const float sw = fh20 * fxPos + rowBaseW;
                const float invW = 1.0f / (sw > 1e-6f ? sw : 1e-6f);
                sx = (fh00 * fxPos + rowBaseX) * invW;
                sy = (fh10 * fxPos + rowBaseY) * invW;
            }

            const int tx = static_cast<int>(sx);
            const int ty = static_cast<int>(sy);
            const int ix = tx - (sx < static_cast<float>(tx) ? 1 : 0);
            const int iy = ty - (sy < static_cast<float>(ty) ? 1 : 0);

            int qx = static_cast<int>((sx - static_cast<float>(ix)) * static_cast<float>(kLutSteps) + 0.5f);
            int qy = static_cast<int>((sy - static_cast<float>(iy)) * static_cast<float>(kLutSteps) + 0.5f);
            qx = (qx < 0) ? 0 : ((qx >= kLutSteps) ? (kLutSteps - 1) : qx);
            qy = (qy < 0) ? 0 : ((qy >= kLutSteps) ? (kLutSteps - 1) : qy);

            const float* LFSTAB_RESTRICT wx = tbl->lanczos4[qx].data();
            const float* LFSTAB_RESTRICT wy = tbl->lanczos4[qy].data();

            float r = 0.0f, g = 0.0f, b = 0.0f, a = 0.0f;

            if (static_cast<unsigned>(ix - 3) < uSafeW && static_cast<unsigned>(iy - 3) < uSafeH) {
                const uint16_t* LFSTAB_RESTRICT sRow =
                    srcBase + static_cast<size_t>(iy - 3) * srcRowU16 + static_cast<size_t>(ix - 3) * 4;
                for (int j = 0; j < 8; ++j) {
                    float rr = 0.0f, gg = 0.0f, bb = 0.0f, aa = 0.0f;
                    for (int i = 0; i < 8; ++i) {
                        const float wxi = wx[i];
                        const int off = i * 4;
                        rr += static_cast<float>(sRow[off + 0]) * wxi;
                        gg += static_cast<float>(sRow[off + 1]) * wxi;
                        bb += static_cast<float>(sRow[off + 2]) * wxi;
                        aa += static_cast<float>(sRow[off + 3]) * wxi;
                    }
                    const float wyj = wy[j];
                    r += rr * wyj;
                    g += gg * wyj;
                    b += bb * wyj;
                    a += aa * wyj;
                    sRow += srcRowU16;
                }
            } else {
                for (int j = 0; j < 8; ++j) {
                    int syi = iy - 3 + j;
                    const bool yOut = (syi < 0 || syi >= srcH);
                    if (yOut) {
                        if (edgeFill == EdgeFillMode::Reflect) syi = reflectCoord(syi, srcH);
                        else if (edgeFill == EdgeFillMode::Replicate) syi = std::clamp(syi, 0, srcH - 1);
                    }
                    const uint16_t* sRow = (yOut && edgeFill == EdgeFillMode::Black)
                                               ? nullptr
                                               : (srcBase + static_cast<size_t>(syi) * srcRowU16);
                    float rr = 0.0f, gg = 0.0f, bb = 0.0f, aa = 0.0f;
                    for (int i = 0; i < 8; ++i) {
                        int sxi = ix - 3 + i;
                        const bool xOut = (sxi < 0 || sxi >= srcW);
                        const float wxi = wx[i];
                        if ((xOut || yOut) && edgeFill == EdgeFillMode::Black) {
                            aa += 65535.0f * wxi;
                        } else {
                            if (xOut) {
                                if (edgeFill == EdgeFillMode::Reflect) sxi = reflectCoord(sxi, srcW);
                                else sxi = std::clamp(sxi, 0, srcW - 1);
                            }
                            const int off = sxi * 4;
                            rr += static_cast<float>(sRow[off + 0]) * wxi;
                            gg += static_cast<float>(sRow[off + 1]) * wxi;
                            bb += static_cast<float>(sRow[off + 2]) * wxi;
                            aa += static_cast<float>(sRow[off + 3]) * wxi;
                        }
                    }
                    const float wyj = wy[j];
                    r += rr * wyj;
                    g += gg * wyj;
                    b += bb * wyj;
                    a += aa * wyj;
                }
            }

            const int dOff = x * 4;
            dstRow[dOff + 0] = static_cast<uint16_t>((r < 0.0f ? 0.0f : (r > 65535.0f ? 65535.0f : r)) + 0.5f);
            dstRow[dOff + 1] = static_cast<uint16_t>((g < 0.0f ? 0.0f : (g > 65535.0f ? 65535.0f : g)) + 0.5f);
            dstRow[dOff + 2] = static_cast<uint16_t>((b < 0.0f ? 0.0f : (b > 65535.0f ? 65535.0f : b)) + 0.5f);
            dstRow[dOff + 3] = static_cast<uint16_t>((a < 0.0f ? 0.0f : (a > 65535.0f ? 65535.0f : a)) + 0.5f);
        }
    }
}

LFSTAB_TARGET_CLONES
static void warpBicubic16uRows(const uint16_t* LFSTAB_RESTRICT srcBase,
                               size_t srcRowU16,
                               int srcW, int srcH,
                               cv::Mat& dst,
                               int yStart, int yEnd,
                               int dstW,
                               bool isPureAffine,
                               float fh00, float fh01, float fh02,
                               float fh10, float fh11, float fh12,
                               float fh20, float fh21, float fh22,
                               EdgeFillMode edgeFill,
                               const FilterTables* LFSTAB_RESTRICT tbl) {
    const unsigned uSafeW = (srcW > 3) ? static_cast<unsigned>(srcW - 3) : 0u;
    const unsigned uSafeH = (srcH > 3) ? static_cast<unsigned>(srcH - 3) : 0u;

    for (int y = yStart; y < yEnd; ++y) {
        uint16_t* LFSTAB_RESTRICT dstRow = dst.ptr<uint16_t>(y);
        const float fyRow = static_cast<float>(y);
        const float rowBaseX = fh01 * fyRow + fh02;
        const float rowBaseY = fh11 * fyRow + fh12;
        const float rowBaseW = fh21 * fyRow + fh22;

        for (int x = 0; x < dstW; ++x) {
            const float fxPos = static_cast<float>(x);
            float sx, sy;
            if (isPureAffine) {
                sx = fh00 * fxPos + rowBaseX;
                sy = fh10 * fxPos + rowBaseY;
            } else {
                const float sw = fh20 * fxPos + rowBaseW;
                const float invW = 1.0f / (sw > 1e-6f ? sw : 1e-6f);
                sx = (fh00 * fxPos + rowBaseX) * invW;
                sy = (fh10 * fxPos + rowBaseY) * invW;
            }

            const int tx = static_cast<int>(sx);
            const int ty = static_cast<int>(sy);
            const int ix = tx - (sx < static_cast<float>(tx) ? 1 : 0);
            const int iy = ty - (sy < static_cast<float>(ty) ? 1 : 0);

            int qx = static_cast<int>((sx - static_cast<float>(ix)) * static_cast<float>(kLutSteps) + 0.5f);
            int qy = static_cast<int>((sy - static_cast<float>(iy)) * static_cast<float>(kLutSteps) + 0.5f);
            qx = (qx < 0) ? 0 : ((qx >= kLutSteps) ? (kLutSteps - 1) : qx);
            qy = (qy < 0) ? 0 : ((qy >= kLutSteps) ? (kLutSteps - 1) : qy);

            const float* LFSTAB_RESTRICT wx = tbl->bicubic[qx].data();
            const float* LFSTAB_RESTRICT wy = tbl->bicubic[qy].data();

            float r = 0.0f, g = 0.0f, b = 0.0f, a = 0.0f;

            if (static_cast<unsigned>(ix - 1) < uSafeW && static_cast<unsigned>(iy - 1) < uSafeH) {
                const uint16_t* LFSTAB_RESTRICT sRow =
                    srcBase + static_cast<size_t>(iy - 1) * srcRowU16 + static_cast<size_t>(ix - 1) * 4;
                for (int j = 0; j < 4; ++j) {
                    float rr = 0.0f, gg = 0.0f, bb = 0.0f, aa = 0.0f;
                    for (int i = 0; i < 4; ++i) {
                        const float wxi = wx[i];
                        const int off = i * 4;
                        rr += static_cast<float>(sRow[off + 0]) * wxi;
                        gg += static_cast<float>(sRow[off + 1]) * wxi;
                        bb += static_cast<float>(sRow[off + 2]) * wxi;
                        aa += static_cast<float>(sRow[off + 3]) * wxi;
                    }
                    const float wyj = wy[j];
                    r += rr * wyj;
                    g += gg * wyj;
                    b += bb * wyj;
                    a += aa * wyj;
                    sRow += srcRowU16;
                }
            } else {
                for (int j = 0; j < 4; ++j) {
                    int syi = iy - 1 + j;
                    const bool yOut = (syi < 0 || syi >= srcH);
                    if (yOut) {
                        if (edgeFill == EdgeFillMode::Reflect) syi = reflectCoord(syi, srcH);
                        else if (edgeFill == EdgeFillMode::Replicate) syi = std::clamp(syi, 0, srcH - 1);
                    }
                    const uint16_t* sRow = (yOut && edgeFill == EdgeFillMode::Black)
                                               ? nullptr
                                               : (srcBase + static_cast<size_t>(syi) * srcRowU16);
                    float rr = 0.0f, gg = 0.0f, bb = 0.0f, aa = 0.0f;
                    for (int i = 0; i < 4; ++i) {
                        int sxi = ix - 1 + i;
                        const bool xOut = (sxi < 0 || sxi >= srcW);
                        const float wxi = wx[i];
                        if ((xOut || yOut) && edgeFill == EdgeFillMode::Black) {
                            aa += 65535.0f * wxi;
                        } else {
                            if (xOut) {
                                if (edgeFill == EdgeFillMode::Reflect) sxi = reflectCoord(sxi, srcW);
                                else sxi = std::clamp(sxi, 0, srcW - 1);
                            }
                            const int off = sxi * 4;
                            rr += static_cast<float>(sRow[off + 0]) * wxi;
                            gg += static_cast<float>(sRow[off + 1]) * wxi;
                            bb += static_cast<float>(sRow[off + 2]) * wxi;
                            aa += static_cast<float>(sRow[off + 3]) * wxi;
                        }
                    }
                    const float wyj = wy[j];
                    r += rr * wyj;
                    g += gg * wyj;
                    b += bb * wyj;
                    a += aa * wyj;
                }
            }

            const int dOff = x * 4;
            dstRow[dOff + 0] = static_cast<uint16_t>((r < 0.0f ? 0.0f : (r > 65535.0f ? 65535.0f : r)) + 0.5f);
            dstRow[dOff + 1] = static_cast<uint16_t>((g < 0.0f ? 0.0f : (g > 65535.0f ? 65535.0f : g)) + 0.5f);
            dstRow[dOff + 2] = static_cast<uint16_t>((b < 0.0f ? 0.0f : (b > 65535.0f ? 65535.0f : b)) + 0.5f);
            dstRow[dOff + 3] = static_cast<uint16_t>((a < 0.0f ? 0.0f : (a > 65535.0f ? 65535.0f : a)) + 0.5f);
        }
    }
}

void fastWarp16uCpu(const cv::Mat& src,
                    cv::Mat& dst,
                    const cv::Matx33d& H_inv_px,
                    ResampleQuality quality,
                    EdgeFillMode edgeFill) {
    const auto& tbl = getFilterTables();
    const bool isPureAffine =
        std::abs(H_inv_px(2, 0)) < 1e-10 &&
        std::abs(H_inv_px(2, 1)) < 1e-10 &&
        std::abs(H_inv_px(2, 2) - 1.0) < 1e-10;
    const float fh00 = static_cast<float>(H_inv_px(0, 0)), fh01 = static_cast<float>(H_inv_px(0, 1)), fh02 = static_cast<float>(H_inv_px(0, 2));
    const float fh10 = static_cast<float>(H_inv_px(1, 0)), fh11 = static_cast<float>(H_inv_px(1, 1)), fh12 = static_cast<float>(H_inv_px(1, 2));
    const float fh20 = static_cast<float>(H_inv_px(2, 0)), fh21 = static_cast<float>(H_inv_px(2, 1)), fh22 = static_cast<float>(H_inv_px(2, 2));
    const uint16_t* const srcBase = src.ptr<uint16_t>(0);
    const size_t srcRowU16 = src.step[0] / sizeof(uint16_t);

    cv::parallel_for_(cv::Range(0, dst.rows), [&](const cv::Range& range) {
        if (quality == ResampleQuality::Bilinear) {
            warpBilinear16uRows(srcBase, srcRowU16, src.cols, src.rows, dst,
                                range.start, range.end, dst.cols, isPureAffine,
                                fh00, fh01, fh02, fh10, fh11, fh12, fh20, fh21, fh22, edgeFill);
        } else if (quality == ResampleQuality::Lanczos4) {
            warpLanczos4_16uRows(srcBase, srcRowU16, src.cols, src.rows, dst,
                                 range.start, range.end, dst.cols, isPureAffine,
                                 fh00, fh01, fh02, fh10, fh11, fh12, fh20, fh21, fh22, edgeFill, &tbl);
        } else {
            warpBicubic16uRows(srcBase, srcRowU16, src.cols, src.rows, dst,
                               range.start, range.end, dst.cols, isPureAffine,
                               fh00, fh01, fh02, fh10, fh11, fh12, fh20, fh21, fh22, edgeFill, &tbl);
        }
    });
}

int mapInterpolation(ResampleQuality q) {
    switch (q) {
        case ResampleQuality::Lanczos4: return cv::INTER_LANCZOS4;
        case ResampleQuality::Bicubic:  return cv::INTER_CUBIC;
        case ResampleQuality::Bilinear: return cv::INTER_LINEAR;
    }
    return cv::INTER_LANCZOS4;
}

int mapBorderMode(EdgeFillMode e) {
    switch (e) {
        case EdgeFillMode::Black:     return cv::BORDER_CONSTANT;
        case EdgeFillMode::Reflect:   return cv::BORDER_REFLECT_101;
        case EdgeFillMode::Replicate: return cv::BORDER_REPLICATE;
    }
    return cv::BORDER_CONSTANT;
}

cv::Scalar makeColor(int bitDepth, double r, double g, double b, double a) {
    if (bitDepth == 32) return cv::Scalar(r, g, b, a);
    if (bitDepth == 16) return cv::Scalar(r * 65535.0, g * 65535.0, b * 65535.0, a * 65535.0);
    return cv::Scalar(r * 255.0, g * 255.0, b * 255.0, a * 255.0);
}

// Alpha-composite a top-down 8-bit RGBA overlay patch onto an OpenFX ImageView (8u, 16u, or 32f),
// automatically handling both OFX bottom-up (rowBytes > 0) and top-down (rowBytes < 0) layouts.
void compositeOverlayPatch(const ImageView& dst, const cv::Mat& patchRgba, int topLeftX, int topLeftY) {
    if (patchRgba.empty() || patchRgba.type() != CV_8UC4) return;
    const int w = dst.width;
    const int h = dst.height;
    const int pw = patchRgba.cols;
    const int ph = patchRgba.rows;
    const bool dstRow0IsBottom = !dst.bottomUp;

    const int x0 = std::max(0, topLeftX);
    const int y0 = std::max(0, topLeftY);
    const int x1 = std::min(w, topLeftX + pw);
    const int y1 = std::min(h, topLeftY + ph);
    if (x0 >= x1 || y0 >= y1) return;

    cv::Mat dstMat = dst.mat;
    for (int sy = y0; sy < y1; ++sy) {
        const int py = sy - topLeftY;
        const int dstRowY = dstRow0IsBottom ? (h - 1 - sy) : sy;
        const uint8_t* pRow = patchRgba.ptr<uint8_t>(py);

        if (dst.bitDepth == 32) {
            float* dRow = dstMat.ptr<float>(dstRowY);
            for (int sx = x0; sx < x1; ++sx) {
                const int px = sx - topLeftX;
                const uint8_t a8 = pRow[px * 4 + 3];
                if (a8 == 0) continue;
                const float a = static_cast<float>(a8) * (1.0f / 255.0f);
                const float invA = 1.0f - a;
                float* d = dRow + sx * 4;
                d[0] = d[0] * invA + (static_cast<float>(pRow[px * 4 + 0]) * (1.0f / 255.0f)) * a;
                d[1] = d[1] * invA + (static_cast<float>(pRow[px * 4 + 1]) * (1.0f / 255.0f)) * a;
                d[2] = d[2] * invA + (static_cast<float>(pRow[px * 4 + 2]) * (1.0f / 255.0f)) * a;
                d[3] = std::max(d[3], a);
            }
        } else if (dst.bitDepth == 16) {
            uint16_t* dRow = dstMat.ptr<uint16_t>(dstRowY);
            for (int sx = x0; sx < x1; ++sx) {
                const int px = sx - topLeftX;
                const uint8_t a8 = pRow[px * 4 + 3];
                if (a8 == 0) continue;
                const float a = static_cast<float>(a8) * (1.0f / 255.0f);
                const float invA = 1.0f - a;
                uint16_t* d = dRow + sx * 4;
                for (int c = 0; c < 3; ++c) {
                    float srcVal = static_cast<float>(pRow[px * 4 + c]) * 257.0f;
                    float outVal = static_cast<float>(d[c]) * invA + srcVal * a;
                    d[c] = static_cast<uint16_t>(std::clamp(outVal + 0.5f, 0.0f, 65535.0f));
                }
                const uint16_t a16 = static_cast<uint16_t>(a8) * 257u;
                if (a16 > d[3]) d[3] = a16;
            }
        } else {
            uint8_t* dRow = dstMat.ptr<uint8_t>(dstRowY);
            for (int sx = x0; sx < x1; ++sx) {
                const int px = sx - topLeftX;
                const uint8_t a8 = pRow[px * 4 + 3];
                if (a8 == 0) continue;
                const uint32_t a = a8;
                const uint32_t invA = 255u - a;
                uint8_t* d = dRow + sx * 4;
                d[0] = static_cast<uint8_t>((d[0] * invA + pRow[px * 4 + 0] * a + 127u) / 255u);
                d[1] = static_cast<uint8_t>((d[1] * invA + pRow[px * 4 + 1] * a + 127u) / 255u);
                d[2] = static_cast<uint8_t>((d[2] * invA + pRow[px * 4 + 2] * a + 127u) / 255u);
                if (a8 > d[3]) d[3] = a8;
            }
        }
    }
}

// Evaluate a smooth Catmull-Rom curve through control points into screen-space integer vertices
template <typename MapFn>
std::vector<cv::Point> sampleSmoothCurve(const std::vector<std::pair<double, double>>& ctrl,
                                         bool closed,
                                         int stepsPerSeg,
                                         double scale,
                                         MapFn&& mapPt) {
    std::vector<cv::Point> out;
    const int n = static_cast<int>(ctrl.size());
    if (n < 2) return out;
    const int segs = closed ? n : (n - 1);
    out.reserve(static_cast<size_t>(segs * stepsPerSeg + 1));

    auto getP = [&](int idx) -> std::pair<double, double> {
        if (closed) {
            int k = ((idx % n) + n) % n;
            return ctrl[static_cast<size_t>(k)];
        }
        return ctrl[static_cast<size_t>(std::clamp(idx, 0, n - 1))];
    };

    for (int i = 0; i < segs; ++i) {
        const auto p0 = getP(i - 1);
        const auto p1 = getP(i);
        const auto p2 = getP(i + 1);
        const auto p3 = getP(i + 2);
        for (int s = 0; s < stepsPerSeg; ++s) {
            const double t = static_cast<double>(s) / static_cast<double>(stepsPerSeg);
            const double t2 = t * t;
            const double t3 = t2 * t;
            const double x = 0.5 * ((2.0 * p1.first) +
                                    (-p0.first + p2.first) * t +
                                    (2.0 * p0.first - 5.0 * p1.first + 4.0 * p2.first - p3.first) * t2 +
                                    (-p0.first + 3.0 * p1.first - 3.0 * p2.first + p3.first) * t3);
            const double y = 0.5 * ((2.0 * p1.second) +
                                    (-p0.second + p2.second) * t +
                                    (2.0 * p0.second - 5.0 * p1.second + 4.0 * p2.second - p3.second) * t2 +
                                    (-p0.second + 3.0 * p1.second - 3.0 * p2.second + p3.second) * t3);
            out.push_back(mapPt(x * scale, y * scale));
        }
    }
    if (!closed) {
        out.push_back(mapPt(ctrl.back().first * scale, ctrl.back().second * scale));
    }
    return out;
}

// Draw top-left Motion Guide badge: semi-transparent dark rounded card containing a static home
// reference frame and a live-warped shark emblem + miniature frame driven by the exact
// stabilizer transform, making pan/tilt/roll/zoom/perspective corrections visually intuitive.
// Returns the bottom Y screen coordinate (top-down) of the badge so stacked HUD banners never overlap.
int drawMotionGuide(const ImageView& dst, const SolvedFrame& solved, bool cartoonStyle) {
    const int w = dst.width;
    const int h = dst.height;
    const int bx = std::max(14, w / 48);
    const int by = std::max(14, h / 32);
    const int badgeH = std::clamp(static_cast<int>(std::round(h * 0.165)), 76, 280);
    const int badgeW = std::clamp(static_cast<int>(std::round(badgeH * 1.58)), 120, std::max(120, w - 2 * bx));
    if (bx + badgeW > w || by + badgeH > h) return by;

    cv::Mat patch(badgeH, badgeW, CV_8UC4, cv::Scalar(0, 0, 0, 0));

    // 1. Anti-aliased rounded semi-transparent dark slate card + crisp border
    const float rad = static_cast<float>(std::max(8, badgeH / 10));
    const float halfW = 0.5f * static_cast<float>(badgeW);
    const float halfH = 0.5f * static_cast<float>(badgeH);
    const float innerW = halfW - rad - 1.0f;
    const float innerH = halfH - rad - 1.0f;
    const float borderW = std::max(1.2f, static_cast<float>(badgeH) / 96.0f);

    for (int y = 0; y < badgeH; ++y) {
        uint8_t* row = patch.ptr<uint8_t>(y);
        const float dy = std::abs(static_cast<float>(y) + 0.5f - halfH) - innerH;
        const float qy = std::max(dy, 0.0f);
        for (int x = 0; x < badgeW; ++x) {
            const float dx = std::abs(static_cast<float>(x) + 0.5f - halfW) - innerW;
            const float qx = std::max(dx, 0.0f);
            const float sdf = std::hypot(qx, qy) + std::min(std::max(dx, dy), 0.0f) - rad;
            const float cov = std::clamp(0.5f - sdf, 0.0f, 1.0f);
            if (cov <= 0.001f) continue;

            // Subtle crisp border along the outer rim
            const float borderAmt = std::clamp(1.0f - std::abs(sdf + borderW * 0.5f) / (borderW * 0.75f), 0.0f, 1.0f);
            const float bgR = 14.0f, bgG = 18.0f, bgB = 26.0f, bgA = 184.0f; // ~72% opacity dark card
            const float brR = 165.0f, brG = 195.0f, brB = 225.0f, brA = 115.0f;

            const float r = bgR * (1.0f - borderAmt * 0.65f) + brR * (borderAmt * 0.65f);
            const float g = bgG * (1.0f - borderAmt * 0.65f) + brG * (borderAmt * 0.65f);
            const float b = bgB * (1.0f - borderAmt * 0.65f) + brB * (borderAmt * 0.65f);
            const float a = std::max(bgA, brA * borderAmt) * cov;

            row[x * 4 + 0] = static_cast<uint8_t>(std::clamp(r, 0.0f, 255.0f));
            row[x * 4 + 1] = static_cast<uint8_t>(std::clamp(g, 0.0f, 255.0f));
            row[x * 4 + 2] = static_cast<uint8_t>(std::clamp(b, 0.0f, 255.0f));
            row[x * 4 + 3] = static_cast<uint8_t>(std::clamp(a, 0.0f, 255.0f));
        }
    }

    // 2. Compute forward stabilization transform (source -> stabilized output) in canonical top-down space
    cv::Matx33d H_fwd = cv::Matx33d::eye();
    double det = cv::determinant(solved.invWarpNorm);
    if (std::isfinite(det) && std::abs(det) > 1e-10) {
        H_fwd = normalizeH22(solved.invWarpNorm.inv());
    }

    const double rollRad = std::atan2(H_fwd(1, 0), H_fwd(0, 0));
    const double rollDeg = rollRad * (180.0 / kPi);
    const double zoomPct = std::max(0.0, (solved.appliedZoom - 1.0) * 100.0);

    // Draw area inside badge (upper 78% for motion viewport, lower 22% for compact telemetry)
    const int footH = std::max(16, badgeH / 5);
    const int stageH = badgeH - footH;
    const double cx = 0.5 * static_cast<double>(badgeW);
    const double cy = 0.52 * static_cast<double>(stageH);
    const double refHalfW = static_cast<double>(badgeW) * 0.34;
    const double aspect = static_cast<double>(w) / static_cast<double>(std::max(1, h));
    const double refHalfH = std::min(static_cast<double>(stageH) * 0.36, refHalfW / std::max(0.5, aspect));
    const double sScale = refHalfW; // normalized [-1..1] maps to [-refHalfW..+refHalfW]

    const int thinLine = std::max(1, badgeH / 110);
    const int medLine  = std::max(1, badgeH / 70);

    // Static reference home frame + subtle crosshair (unstabilized neutral anchor)
    const cv::Scalar refCol(145, 168, 194, 105);
    const int rx0 = static_cast<int>(std::round(cx - refHalfW));
    const int ry0 = static_cast<int>(std::round(cy - refHalfH));
    const int rx1 = static_cast<int>(std::round(cx + refHalfW));
    const int ry1 = static_cast<int>(std::round(cy + refHalfH));
    cv::rectangle(patch, cv::Point(rx0, ry0), cv::Point(rx1, ry1), refCol, thinLine, cv::LINE_AA);
    const int crossArm = std::max(4, static_cast<int>(std::round(refHalfH * 0.22)));
    cv::line(patch, cv::Point(static_cast<int>(cx) - crossArm, static_cast<int>(cy)),
             cv::Point(static_cast<int>(cx) + crossArm, static_cast<int>(cy)), refCol, thinLine, cv::LINE_AA);
    cv::line(patch, cv::Point(static_cast<int>(cx), static_cast<int>(cy) - crossArm),
             cv::Point(static_cast<int>(cx), static_cast<int>(cy) + crossArm), refCol, thinLine, cv::LINE_AA);

    // Helper: map a point in canonical normalized source coords through the live stabilizer transform
    // into the badge stage (magnifies subtle translation slightly so gentle handheld shake is legible)
    const double txDisplayGain = 1.65;
    cv::Matx33d H_vis = H_fwd;
    H_vis(0, 2) = std::clamp(H_fwd(0, 2) * txDisplayGain, -0.45, 0.45);
    H_vis(1, 2) = std::clamp(H_fwd(1, 2) * txDisplayGain, -0.35, 0.35);

    auto mapPt = [&](double nx, double ny) -> cv::Point {
        double wx = H_vis(0, 0) * nx + H_vis(0, 1) * ny + H_vis(0, 2);
        double wy = H_vis(1, 0) * nx + H_vis(1, 1) * ny + H_vis(1, 2);
        double wz = H_vis(2, 0) * nx + H_vis(2, 1) * ny + H_vis(2, 2);
        if (!std::isfinite(wz) || std::abs(wz) < 0.25) wz = (wz < 0.0) ? -0.25 : 0.25;
        double ox = cx + (wx / wz) * sScale;
        double oy = cy + (wy / wz) * sScale;
        return cv::Point(
            static_cast<int>(std::round(std::clamp(ox, 4.0, static_cast<double>(badgeW - 5)))),
            static_cast<int>(std::round(std::clamp(oy, 4.0, static_cast<double>(stageH - 3))))
        );
    };

    const bool heavyClamp = (solved.dampingAlpha < 0.65);
    const bool clamped    = (solved.dampingAlpha < 0.99);
    // Live warped viewport frame carries the stabilization health indicator (green -> amber -> orange),
    // while Lucy the shark wears a gentle Lightworks coral-red so the two never conflict.
    const cv::Scalar accentCol = heavyClamp ? cv::Scalar(255, 118, 56, 240)
                               : clamped    ? cv::Scalar(255, 198, 42, 240)
                                            : cv::Scalar(64, 232, 152, 240);
    const cv::Scalar sharkFill = cv::Scalar(220, 82, 82, 232);
    const cv::Scalar sharkEdge = cv::Scalar(255, 164, 156, 238);

    // 3. Live warped miniature frame outline (shows pan, tilt, roll, zoom & perspective keystone!)
    const double normHalfH = refHalfH / std::max(1.0, sScale);
    std::vector<cv::Point> liveFrame = {
        mapPt(-1.0, -normHalfH),
        mapPt( 1.0, -normHalfH),
        mapPt( 1.0,  normHalfH),
        mapPt(-1.0,  normHalfH)
    };
    cv::polylines(patch, liveFrame, true, accentCol, medLine, cv::LINE_AA);

    // 4. Live warped shark emblem (Playful Cartoon Red Shark or Minimal Coral-Red Silhouette)
    const double sharkScale = std::min(0.88, normHalfH / 0.46);
    if (cartoonStyle) {
        // Original playful cartoon red shark facing left in an energetic upward-curved swim pose:
        // glossy cherry-red body, subtle top highlight, darker rear shading, swept pectoral fin,
        // cheerful smiling toothy mouth, expressive glossy eye with highlight dot, and curved gills.
        const cv::Scalar inkCol(20, 12, 16, 248);
        const cv::Scalar bodyRed(230, 38, 38, 242);
        const cv::Scalar shadeRed(178, 24, 28, 238);
        const cv::Scalar hiCoral(255, 118, 108, 175);
        const cv::Scalar mouthDark(28, 10, 14, 248);
        const cv::Scalar toothWhite(248, 250, 255, 248);
        const int inkW = std::max(1, static_cast<int>(std::round(static_cast<double>(badgeH) / 72.0)));

        // Helper: fill + ink-outline a closed polygon
        auto drawPoly = [&](const std::vector<cv::Point>& pts, const cv::Scalar& fill, bool outline) {
            if (pts.size() < 3) return;
            const cv::Point* arr = pts.data();
            int n = static_cast<int>(pts.size());
            cv::fillPoly(patch, &arr, &n, 1, fill, cv::LINE_AA);
            if (outline) {
                cv::polylines(patch, pts, true, inkCol, inkW, cv::LINE_AA);
            }
        };

        // Main body + dorsal + small 2nd dorsal + forked tail (facing left, +x right, +y down)
        const std::vector<std::pair<double, double>> bodyPts = {
            {-0.76,  0.04}, // nose tip (snout)
            {-0.56, -0.10}, // forehead slope
            {-0.26, -0.18}, // dorsal leading base
            {-0.06, -0.34}, // dorsal leading curve
            { 0.06, -0.45}, // tall swept dorsal tip
            { 0.04, -0.25}, // dorsal trailing curve
            { 0.08, -0.16}, // mid-back dip
            { 0.24, -0.14}, // 2nd small dorsal front
            { 0.34, -0.24}, // 2nd small dorsal tip
            { 0.35, -0.12}, // rear back dip
            { 0.49, -0.11}, // tail peduncle top
            { 0.65, -0.29}, // upper tail leading curve
            { 0.78, -0.42}, // upper tail fluke tip
            { 0.69, -0.16}, // upper tail trailing curve
            { 0.64, -0.02}, // tail fork notch
            { 0.72,  0.14}, // lower tail fluke tip
            { 0.56,  0.09}, // lower tail base
            { 0.44,  0.07}, // tail peduncle bottom
            { 0.25,  0.16}, // rear belly
            { 0.00,  0.27}, // mid belly
            {-0.24,  0.37}, // plump lower chin
            {-0.46,  0.37}, // rounded chin front
            {-0.55,  0.29}, // lower lip corner
            {-0.64,  0.18}  // snout underside
        };
        auto bodyCurve = sampleSmoothCurve(bodyPts, true, 4, sharkScale, mapPt);
        drawPoly(bodyCurve, bodyRed, false);

        // Subtle deeper crimson shading across the rear tail & back third for 2.5D volume
        const std::vector<std::pair<double, double>> tailShadePts = {
            { 0.24, -0.13},
            { 0.34, -0.22},
            { 0.35, -0.11},
            { 0.49, -0.10},
            { 0.76, -0.39},
            { 0.63, -0.02},
            { 0.70,  0.12},
            { 0.44,  0.06},
            { 0.24,  0.15},
            { 0.14,  0.02}
        };
        auto shadeCurve = sampleSmoothCurve(tailShadePts, true, 3, sharkScale, mapPt);
        drawPoly(shadeCurve, shadeRed, false);

        // Soft glossy highlight ribbon along snout top and dorsal leading edge
        const std::vector<std::pair<double, double>> snoutHiPts = {
            {-0.71,  0.03},
            {-0.52, -0.08},
            {-0.26, -0.14},
            {-0.06, -0.27},
            { 0.03, -0.40},
            {-0.08, -0.17},
            {-0.28, -0.08},
            {-0.54,  0.02}
        };
        auto hiCurve = sampleSmoothCurve(snoutHiPts, true, 3, sharkScale, mapPt);
        // Alpha-blend highlight gently onto patch so it feels glossy rather than flat
        {
            cv::Mat hiLayer(badgeH, badgeW, CV_8UC4, cv::Scalar(0, 0, 0, 0));
            const cv::Point* arr = hiCurve.data();
            int n = static_cast<int>(hiCurve.size());
            cv::fillPoly(hiLayer, &arr, &n, 1, hiCoral, cv::LINE_AA);
            for (int y = 0; y < stageH; ++y) {
                uint8_t* dstR = patch.ptr<uint8_t>(y);
                const uint8_t* hiR = hiLayer.ptr<uint8_t>(y);
                for (int x = 0; x < badgeW; ++x) {
                    const uint8_t ha = hiR[x * 4 + 3];
                    if (ha == 0 || dstR[x * 4 + 3] < 200) continue;
                    const float a = (static_cast<float>(ha) / 255.0f) * 0.45f;
                    dstR[x * 4 + 0] = static_cast<uint8_t>(dstR[x * 4 + 0] * (1.0f - a) + hiR[x * 4 + 0] * a);
                    dstR[x * 4 + 1] = static_cast<uint8_t>(dstR[x * 4 + 1] * (1.0f - a) + hiR[x * 4 + 1] * a);
                    dstR[x * 4 + 2] = static_cast<uint8_t>(dstR[x * 4 + 2] * (1.0f - a) + hiR[x * 4 + 2] * a);
                }
            }
        }

        // Crisp dark cartoon ink outline around the whole shark body
        cv::polylines(patch, bodyCurve, true, inkCol, inkW, cv::LINE_AA);

        // Foreground swept pectoral fin overlapping the lower side
        const std::vector<std::pair<double, double>> pecPts = {
            { 0.14,  0.14},
            { 0.29,  0.19},
            { 0.48,  0.30}, // swept tip
            { 0.30,  0.30},
            { 0.10,  0.23}
        };
        auto pecCurve = sampleSmoothCurve(pecPts, true, 3, sharkScale, mapPt);
        drawPoly(pecCurve, bodyRed, true);

        // Cheerful smiling open mouth crescent
        const std::vector<std::pair<double, double>> mouthPts = {
            {-0.63,  0.18}, // snout mouth corner
            {-0.42,  0.19}, // upper smile curve
            {-0.14,  0.11}, // wide grin corner
            {-0.22,  0.25}, // lower cheek curve
            {-0.40,  0.31}, // bottom grin arc
            {-0.55,  0.27}  // front lower lip
        };
        auto mouthCurve = sampleSmoothCurve(mouthPts, true, 4, sharkScale, mapPt);
        drawPoly(mouthCurve, mouthDark, false);

        // Crisp cute white cartoon teeth along upper and lower jaw
        auto drawTooth = [&](double ax, double ay, double bx, double by, double tipX, double tipY) {
            std::vector<cv::Point> tri = {
                mapPt(ax * sharkScale, ay * sharkScale),
                mapPt(bx * sharkScale, by * sharkScale),
                mapPt(tipX * sharkScale, tipY * sharkScale)
            };
            const cv::Point* arr = tri.data();
            int n = 3;
            cv::fillPoly(patch, &arr, &n, 1, toothWhite, cv::LINE_AA);
        };
        // 5 upper teeth
        drawTooth(-0.58, 0.18, -0.50, 0.19, -0.53, 0.24);
        drawTooth(-0.49, 0.19, -0.40, 0.18, -0.44, 0.25);
        drawTooth(-0.39, 0.18, -0.30, 0.16, -0.34, 0.24);
        drawTooth(-0.29, 0.16, -0.21, 0.14, -0.25, 0.21);
        drawTooth(-0.21, 0.14, -0.15, 0.12, -0.18, 0.18);
        // 4 lower teeth
        drawTooth(-0.52, 0.28, -0.44, 0.30, -0.48, 0.24);
        drawTooth(-0.43, 0.30, -0.35, 0.30, -0.39, 0.24);
        drawTooth(-0.34, 0.30, -0.26, 0.27, -0.30, 0.22);
        drawTooth(-0.26, 0.27, -0.19, 0.22, -0.23, 0.19);
        // Re-stroke mouth rim cleanly over tooth roots
        cv::polylines(patch, mouthCurve, true, inkCol, std::max(1, thinLine), cv::LINE_AA);

        // Expressive glossy eye + white specular sparkle dot
        cv::Point eyePt = mapPt(-0.26 * sharkScale, -0.01 * sharkScale);
        const int eyeRad = std::max(2, static_cast<int>(std::round(static_cast<double>(badgeH) / 28.0)));
        cv::circle(patch, eyePt, eyeRad, inkCol, cv::FILLED, cv::LINE_AA);
        cv::Point hiDot = mapPt(-0.28 * sharkScale, -0.03 * sharkScale);
        const int hiRad = std::max(1, eyeRad / 3);
        cv::circle(patch, hiDot, hiRad, toothWhite, cv::FILLED, cv::LINE_AA);

        // Three delicate curved gill slits behind the cheek
        const cv::Scalar gillCol(64, 14, 18, 220);
        for (int g = 0; g < 3; ++g) {
            const double gx = 0.01 + g * 0.052;
            const std::vector<std::pair<double, double>> gPts = {
                {gx - 0.015, -0.05 + g * 0.006},
                {gx + 0.015,  0.03 + g * 0.005},
                {gx - 0.012,  0.11 - g * 0.008}
            };
            auto gCurve = sampleSmoothCurve(gPts, false, 4, sharkScale, mapPt);
            cv::polylines(patch, gCurve, false, gillCol, std::max(1, thinLine), cv::LINE_AA);
        }
    } else {
        // Sleek minimal geometric coral-red shark silhouette
        static const std::array<std::pair<double, double>, 20> kSharkPoly = {{
            { 0.72, -0.02}, // snout tip
            { 0.54, -0.13}, // forehead
            { 0.30, -0.18}, // upper back
            { 0.12, -0.20}, // dorsal front base
            {-0.08, -0.44}, // dorsal fin peak
            {-0.10, -0.19}, // dorsal rear notch
            {-0.34, -0.13}, // rear back
            {-0.52, -0.06}, // tail peduncle top
            {-0.74, -0.32}, // upper tail fin tip
            {-0.63, -0.02}, // tail fork
            {-0.69,  0.24}, // lower tail fin tip
            {-0.50,  0.08}, // tail peduncle bottom
            {-0.27,  0.12}, // rear belly
            {-0.21,  0.20}, // pelvic fin tip
            {-0.13,  0.13}, // mid belly
            { 0.02,  0.15}, // pectoral rear base
            {-0.07,  0.33}, // pectoral fin tip
            { 0.19,  0.15}, // pectoral front base
            { 0.46,  0.11}, // lower jaw
            { 0.62,  0.04}  // mouth curve
        }};

        std::vector<cv::Point> sharkPts;
        sharkPts.reserve(kSharkPoly.size());
        for (const auto& pt : kSharkPoly) {
            sharkPts.push_back(mapPt(pt.first * sharkScale, pt.second * sharkScale));
        }
        const cv::Point* ptsArr = sharkPts.data();
        int nPts = static_cast<int>(sharkPts.size());
        cv::fillPoly(patch, &ptsArr, &nPts, 1, sharkFill, cv::LINE_AA);
        cv::polylines(patch, sharkPts, true, sharkEdge, thinLine, cv::LINE_AA);

        cv::Point eyePt = mapPt(0.50 * sharkScale, -0.04 * sharkScale);
        const int eyeRad = std::max(1, badgeH / 64);
        cv::circle(patch, eyePt, eyeRad, cv::Scalar(20, 18, 24, 245), cv::FILLED, cv::LINE_AA);
    }

    // 5. Compact telemetry footer: Zoom % and Roll angle (with crisp vector degree symbol)
    char footBuf[64];
    std::snprintf(footBuf, sizeof(footBuf), "Z %+.1f%%   R %+.1f", zoomPct, rollDeg);
    const double fScale = std::clamp(static_cast<double>(badgeH) / 305.0, 0.30, 0.85);
    const int fThick = std::max(1, static_cast<int>(std::round(fScale * 1.9)));
    int baseLine = 0;
    cv::Size tSz = cv::getTextSize(footBuf, cv::FONT_HERSHEY_SIMPLEX, fScale, fThick, &baseLine);
    const int degRad = std::max(1, static_cast<int>(std::round(fScale * 3.5)));
    const int totalW = tSz.width + degRad * 3;
    const int tx = std::max(6, (badgeW - totalW) / 2);
    const int ty = badgeH - std::max(5, (footH - tSz.height) / 2) - 1;
    cv::putText(patch, footBuf, cv::Point(tx, ty), cv::FONT_HERSHEY_SIMPLEX, fScale,
                cv::Scalar(228, 238, 248, 235), fThick, cv::LINE_AA);
    // Tiny vector degree circle right after the roll angle
    cv::circle(patch, cv::Point(tx + tSz.width + degRad + 2, ty - tSz.height + degRad + 1),
               degRad, cv::Scalar(228, 238, 248, 235), std::max(1, thinLine), cv::LINE_AA);

    compositeOverlayPatch(dst, patch, bx, by);
    return by + badgeH;
}

void drawDiagnostics(const ImageView& dst, const SolvedFrame& solved, const std::string& hudText, int topOffsetY = 0) {
    cv::Mat canvas = dst.mat;
    const int w = dst.width;
    const int h = dst.height;
    const cv::Scalar green = makeColor(dst.bitDepth, 0.15, 0.95, 0.35, 1.0);
    const cv::Scalar amber = makeColor(dst.bitDepth, 1.0, 0.78, 0.15, 1.0);
    const cv::Scalar darkBg = makeColor(dst.bitDepth, 0.05, 0.05, 0.07, 1.0);
    const cv::Scalar white = makeColor(dst.bitDepth, 0.95, 0.97, 1.0, 1.0);

    const double z = std::max(1.0, solved.appliedZoom);
    if (z > 1.001) {
        int mx = static_cast<int>(std::round(w * 0.5 * (1.0 - 1.0 / z)));
        int my = static_cast<int>(std::round(h * 0.5 * (1.0 - 1.0 / z)));
        cv::Rect box(mx, my, std::max(1, w - 2 * mx), std::max(1, h - 2 * my));
        cv::rectangle(canvas, box, (solved.dampingAlpha < 0.99) ? amber : green, std::max(1, w / 960));
    }

    const int cx = w / 2;
    const int cy = h / 2;
    const int arm = std::max(8, w / 80);
    const int thick = std::max(1, w / 960);
    cv::line(canvas, cv::Point(cx - arm, cy), cv::Point(cx + arm, cy), green, thick);
    cv::line(canvas, cv::Point(cx, cy - arm), cv::Point(cx, cy + arm), green, thick);

    // HUD text banner:
    // In OpenFX, y=0 is the BOTTOM scanline and y=h-1 is the TOP scanline.
    // - When rowBytes > 0 (dst.bottomUp == false), cv::Mat row 0 is the BOTTOM of the image
    //   (inverted vs OpenCV's top-down cv::putText), so we flip vertically and place at h - by - bh.
    // - When rowBytes < 0 (dst.bottomUp == true), wrapOfxImage rebased the pointer to y=h-1 (TOP),
    //   so cv::Mat is already top-down and needs no flip.
    if (!hudText.empty()) {
        double fontScale = std::max(0.45, static_cast<double>(w) / 1920.0 * 0.75);
        int textThick = std::max(1, static_cast<int>(std::round(fontScale * 2.0)));
        int baseline = 0;
        cv::Size tSize = cv::getTextSize(hudText, cv::FONT_HERSHEY_SIMPLEX, fontScale, textThick, &baseline);

        int pad = std::max(8, w / 160);
        int bx = std::max(14, w / 48);
        int by = (topOffsetY > 0) ? (topOffsetY + pad) : std::max(14, h / 32);
        int bw = std::min(w - 2 * bx, tSize.width + pad * 2);
        int bh = std::min(h - by - pad, tSize.height + baseline + pad * 2);

        if (bw > 10 && bh > 10 && by + bh <= h) {
            cv::Mat banner(bh, bw, canvas.type(), darkBg);
            cv::putText(banner, hudText,
                        cv::Point(pad, tSize.height + pad),
                        cv::FONT_HERSHEY_SIMPLEX, fontScale, white, textThick, cv::LINE_AA);
            const bool matRow0IsBottom = !dst.bottomUp;
            if (matRow0IsBottom) {
                cv::flip(banner, banner, 0);
                cv::Rect dstRect(bx, h - by - bh, bw, bh);
                banner.copyTo(canvas(dstRect));
            } else {
                cv::Rect dstRect(bx, by, bw, bh);
                banner.copyTo(canvas(dstRect));
            }
        }
    }
}

void drawSelectedOverlay(const ImageView& dst, const SolvedFrame& solved, const WarpRenderOptions& opts) {
    if (opts.overlayMode == OverlayMode::Off) return;
    int badgeBottomY = 0;
    if (opts.overlayMode == OverlayMode::MotionGuide || opts.overlayMode == OverlayMode::Both) {
        badgeBottomY = drawMotionGuide(dst, solved, /*cartoonStyle=*/true);
    } else if (opts.overlayMode == OverlayMode::MotionGuideMinimal) {
        badgeBottomY = drawMotionGuide(dst, solved, /*cartoonStyle=*/false);
    }
    if (opts.overlayMode == OverlayMode::DiagnosticsHud || opts.overlayMode == OverlayMode::Both) {
        drawDiagnostics(dst, solved, opts.hudText, badgeBottomY);
    }
}

} // namespace

void FrameWarper::copyExact(const ImageView& src, const ImageView& dst) {
    if (!src.valid || !dst.valid || src.width <= 0 || src.height <= 0 || dst.width <= 0 || dst.height <= 0) {
        return;
    }
    if (src.mat.type() != dst.mat.type()) {
        return;
    }
    if (src.width == dst.width && src.height == dst.height) {
        if (src.bottomUp == dst.bottomUp) {
            src.mat.copyTo(dst.mat);
        } else {
            cv::flip(src.mat, dst.mat, 0);
        }
    } else {
        cv::Mat srcInput = src.mat;
        cv::Mat flipped;
        if (src.bottomUp != dst.bottomUp) {
            cv::flip(src.mat, flipped, 0);
            srcInput = flipped;
        }
        cv::resize(srcInput, dst.mat, cv::Size(dst.width, dst.height), 0, 0, cv::INTER_LINEAR);
    }
}

void FrameWarper::renderFrame(const ImageView& src,
                              const ImageView& dst,
                              const SolvedFrame& solved,
                              const WarpRenderOptions& opts,
                              std::string* outBackendUsed) {
    if (!src.valid || !dst.valid || src.width <= 0 || src.height <= 0 || dst.width <= 0 || dst.height <= 0) {
        return;
    }

    const NormDims srcDims = NormDims::fromSize(src.width, src.height);
    const NormDims dstDims = NormDims::fromSize(dst.width, dst.height);

    // MotionTracker always records transforms in canonical top-down (+y down) space.
    // When dst.bottomUp == false (standard OFX rowBytes > 0), cv::Mat row 0 is the BOTTOM
    // of the screen, so conjugate invWarpNorm by FlipY to guarantee identical orientation
    // regardless of whether the host sends rowBytes > 0 or rowBytes < 0!
    const bool dstRow0IsBottom = !dst.bottomUp;
    const cv::Matx33d H_norm_oriented = dstRow0IsBottom
                                            ? flipYHomography(solved.invWarpNorm)
                                            : solved.invWarpNorm;
    const cv::Matx33d H_inv_px = normToPixelHomography(H_norm_oriented, srcDims, dstDims);

    // Bit-exact passthrough if sizes match and transform is identity (zero generational loss!)
    if (src.width == dst.width && src.height == dst.height && isNearlyIdentity(H_inv_px)) {
        copyExact(src, dst);
        if (outBackendUsed) *outBackendUsed = "Passthrough";
        if (opts.overlayMode != OverlayMode::Off) {
            drawSelectedOverlay(dst, solved, opts);
        }
        return;
    }

    cv::Mat srcInput = src.mat;
    cv::Mat flippedTmp;
    if (src.bottomUp != dst.bottomUp) {
        cv::flip(src.mat, flippedTmp, 0);
        srcInput = flippedTmp;
    }

    const bool clampNegRgb = (dst.bitDepth == 32) ? !detectNegativeRgb32f(srcInput) : false;
    const bool isHdOrLarger = (dst.width * dst.height >= 1280 * 720);

    bool usedGpu = false;
    cv::Mat dstMutable = dst.mat;

    // Tier 2A: Native NVIDIA CUDA Persistent-Worker Direct-DMA GPU (libcuda.so.1, zero CUDA Toolkit needed!)
    // Lanczos-4/Bicubic run ~13.6 ms @ 4K 16-bit (74 fps) and ~21.5 ms @ 4K 32f (47 fps);
    // Bilinear stays on zero-PCIe AVX2+FMA CPU which hits 103 fps @ 4K 32f and 419 fps @ 1080p!
    const bool tryCuda =
        (opts.accelMode == AccelMode::ForceCuda) ||
        (opts.accelMode == AccelMode::AutoGpu &&
         opts.quality != ResampleQuality::Bilinear &&
         isHdOrLarger);

    if (tryCuda) {
        auto& cu = sharedCudaWarper();
        if (cu.warpHostBuffers(srcInput, dstMutable, dst.bitDepth, H_inv_px, opts, clampNegRgb)) {
            usedGpu = true;
            if (outBackendUsed) {
                *outBackendUsed = "CUDA GPU (" + cu.deviceName() + ")";
            }
        }
    }

    // Tier 2B: Cross-Vendor Vulkan Compute GPU (NVIDIA, AMD RADV, Intel ANV)
    // Note: Do NOT fall through from ForceCuda into Vulkan (avoids creating an extra Vulkan device
    // alongside WebGPU/Dawn plugins on NVIDIA); ForceCuda falls back cleanly to fast SIMD CPU instead.
    const bool tryVulkan =
        !usedGpu &&
        ((opts.accelMode == AccelMode::ForceVulkan) ||
         (opts.accelMode == AccelMode::AutoGpu &&
          opts.quality != ResampleQuality::Bilinear &&
          isHdOrLarger));

    if (tryVulkan) {
        auto& vk = sharedVulkanWarper();
        if (vk.warpFrame(srcInput, dstMutable, dst.bitDepth, H_inv_px, opts, clampNegRgb)) {
            usedGpu = true;
            if (outBackendUsed) {
                *outBackendUsed = "Vulkan GPU (" + vk.deviceName() + ")";
            }
        }
    }

    // Tier 3: Fast Multi-Core SIMD CPU Warper (32f Bilinear/Lanczos4/Bicubic) or OpenCV SIMD (16u/8u)
    if (!usedGpu) {
        if (outBackendUsed) {
            *outBackendUsed = (opts.quality == ResampleQuality::Bilinear)
                                  ? "Fast CPU Bilinear"
                                  : "CPU (Multi-Core SIMD)";
        }

        if (dst.bitDepth == 32 && opts.quality == ResampleQuality::Bilinear) {
            fastWarpBilinear32fCpu(srcInput, dstMutable, H_inv_px, opts.edgeFill);
        } else if (dst.bitDepth == 32 &&
            (opts.quality == ResampleQuality::Lanczos4 || opts.quality == ResampleQuality::Bicubic)) {
            fastWarp32fCpu(srcInput, dstMutable, H_inv_px, opts.quality, opts.edgeFill, clampNegRgb);
        } else if (dst.bitDepth == 16) {
            fastWarp16uCpu(srcInput, dstMutable, H_inv_px, opts.quality, opts.edgeFill);
        } else {
            const int interp = mapInterpolation(opts.quality);
            const int border = mapBorderMode(opts.edgeFill);
            const cv::Scalar borderVal = makeColor(dst.bitDepth, 0.0, 0.0, 0.0, 1.0);

            cv::Mat Hmat(3, 3, CV_64FC1);
            for (int r = 0; r < 3; ++r) {
                for (int c = 0; c < 3; ++c) {
                    Hmat.at<double>(r, c) = H_inv_px(r, c);
                }
            }

            const bool isPureAffine =
                std::abs(H_inv_px(2, 0)) < 1e-10 &&
                std::abs(H_inv_px(2, 1)) < 1e-10 &&
                std::abs(H_inv_px(2, 2) - 1.0) < 1e-10;

            if (isPureAffine) {
                cv::Mat M23 = Hmat(cv::Rect(0, 0, 3, 2));
                cv::warpAffine(srcInput, dstMutable, M23, cv::Size(dst.width, dst.height),
                               interp | cv::WARP_INVERSE_MAP, border, borderVal);
            } else {
                cv::warpPerspective(srcInput, dstMutable, Hmat, cv::Size(dst.width, dst.height),
                                    interp | cv::WARP_INVERSE_MAP, border, borderVal);
            }
        }

        // Split comparison wipe (Left = Stabilized, Right = Original)
        // Note: CUDA & Vulkan paths already handle splitWipe directly inside the GPU kernel!
        const double wipe = std::clamp(opts.splitWipe, 0.0, 1.0);
        if (wipe < 0.999) {
            const int splitX = std::clamp(static_cast<int>(std::round(wipe * dst.width)), 0, dst.width);
            if (splitX < dst.width) {
                cv::Mat origScaled = srcInput;
                cv::Mat resizedOrig;
                if (src.width != dst.width || src.height != dst.height) {
                    cv::resize(srcInput, resizedOrig, cv::Size(dst.width, dst.height), 0, 0, cv::INTER_LINEAR);
                    origScaled = resizedOrig;
                }
                cv::Rect rightRect(splitX, 0, dst.width - splitX, dst.height);
                origScaled(rightRect).copyTo(dstMutable(rightRect));
                const int barW = std::max(2, dst.width / 960);
                cv::Rect barRect(std::max(0, splitX - barW / 2), 0,
                                 std::min(barW, dst.width - std::max(0, splitX - barW / 2)), dst.height);
                dstMutable(barRect).setTo(makeColor(dst.bitDepth, 1.0, 1.0, 1.0, 1.0));
            }
        }
    }

    if (opts.overlayMode != OverlayMode::Off) {
        drawSelectedOverlay(dst, solved, opts);
    }
}

} // namespace lfstab
