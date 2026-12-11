#include "FrameWarper.h"
#include "GpuWarperCuda.h"
#include "GpuWarperVulkan.h"

#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>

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

// Fast multi-core SIMD-friendly LUT Lanczos-4 / Bicubic warper for 32-bit float RGBA.
// Replaces OpenCV's slow scalar INTER_LANCZOS4 path (~8x-12x faster on multi-core CPUs!)
void fastWarp32fCpu(const cv::Mat& src,
                    cv::Mat& dst,
                    const cv::Matx33d& H_inv_px,
                    ResampleQuality quality,
                    EdgeFillMode edgeFill,
                    bool clampNegRgb) {
    const int srcW = src.cols;
    const int srcH = src.rows;
    const int dstW = dst.cols;
    const int dstH = dst.rows;
    const auto& tbl = getFilterTables();
    const bool isPureAffine =
        std::abs(H_inv_px(2, 0)) < 1e-10 &&
        std::abs(H_inv_px(2, 1)) < 1e-10 &&
        std::abs(H_inv_px(2, 2) - 1.0) < 1e-10;

    const double h00 = H_inv_px(0, 0), h01 = H_inv_px(0, 1), h02 = H_inv_px(0, 2);
    const double h10 = H_inv_px(1, 0), h11 = H_inv_px(1, 1), h12 = H_inv_px(1, 2);
    const double h20 = H_inv_px(2, 0), h21 = H_inv_px(2, 1), h22 = H_inv_px(2, 2);

    const bool isLanczos = (quality == ResampleQuality::Lanczos4);
    const int radius = isLanczos ? 4 : 2;
    const int taps = isLanczos ? 8 : 4;
    const int tapStart = isLanczos ? -3 : -1;

    cv::parallel_for_(cv::Range(0, dstH), [&](const cv::Range& range) {
        for (int y = range.start; y < range.end; ++y) {
            float* dstRow = dst.ptr<float>(y);
            const double dy = static_cast<double>(y);

            double sxAffine = h01 * dy + h02;
            double syAffine = h11 * dy + h12;

            for (int x = 0; x < dstW; ++x) {
                double sx, sy;
                if (isPureAffine) {
                    sx = sxAffine;
                    sy = syAffine;
                    sxAffine += h00;
                    syAffine += h10;
                } else {
                    const double dx = static_cast<double>(x);
                    const double sw = h20 * dx + h21 * dy + h22;
                    const double invW = 1.0 / std::max(sw, 1e-6);
                    sx = (h00 * dx + h01 * dy + h02) * invW;
                    sy = (h10 * dx + h11 * dy + h12) * invW;
                }

                const int ix = static_cast<int>(std::floor(sx));
                const int iy = static_cast<int>(std::floor(sy));
                const int qx = std::clamp(static_cast<int>((sx - ix) * kLutSteps + 0.5), 0, kLutSteps - 1);
                const int qy = std::clamp(static_cast<int>((sy - iy) * kLutSteps + 0.5), 0, kLutSteps - 1);

                const float* wx = isLanczos ? tbl.lanczos4[qx].data() : tbl.bicubic[qx].data();
                const float* wy = isLanczos ? tbl.lanczos4[qy].data() : tbl.bicubic[qy].data();

                float r = 0.0f, g = 0.0f, b = 0.0f, a = 0.0f;

                // Fast interior path (98%+ of pixels): zero bounds checks inside inner 8x8 / 4x4 loop!
                if (ix + tapStart >= 0 && ix + radius < srcW &&
                    iy + tapStart >= 0 && iy + radius < srcH) {
                    const int xBase = (ix + tapStart) * 4;
                    for (int j = 0; j < taps; ++j) {
                        const float* sRow = src.ptr<float>(iy + tapStart + j) + xBase;
                        float rr = 0.0f, gg = 0.0f, bb = 0.0f, aa = 0.0f;
                        for (int i = 0; i < taps; ++i) {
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
                    }
                } else {
                    // Border path with exact EdgeFill handling
                    for (int j = 0; j < taps; ++j) {
                        int syi = iy + tapStart + j;
                        bool yOut = (syi < 0 || syi >= srcH);
                        if (yOut) {
                            if (edgeFill == EdgeFillMode::Reflect) syi = reflectCoord(syi, srcH);
                            else if (edgeFill == EdgeFillMode::Replicate) syi = std::clamp(syi, 0, srcH - 1);
                        }
                        const float* sRow = (yOut && edgeFill == EdgeFillMode::Black) ? nullptr : src.ptr<float>(syi);
                        float rr = 0.0f, gg = 0.0f, bb = 0.0f, aa = 0.0f;
                        for (int i = 0; i < taps; ++i) {
                            int sxi = ix + tapStart + i;
                            bool xOut = (sxi < 0 || sxi >= srcW);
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
                dstRow[dOff + 3] = std::clamp(a, 0.0f, 1.0f);
            }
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

void drawDiagnostics(const ImageView& dst, const SolvedFrame& solved, const std::string& hudText) {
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
        int bx = pad * 2;
        int by = pad * 2;
        int bw = std::min(w - 2 * bx, tSize.width + pad * 2);
        int bh = std::min(h - 2 * by, tSize.height + baseline + pad * 2);

        if (bw > 10 && bh > 10) {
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
        if (opts.showOverlay) {
            drawDiagnostics(dst, solved, opts.hudText);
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

    // Tier 2A: Native NVIDIA CUDA Multi-Stream Pinned Async GPU (libcuda.so.1, zero CUDA Toolkit needed!)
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
    const bool tryVulkan =
        !usedGpu &&
        ((opts.accelMode == AccelMode::ForceVulkan) ||
         (opts.accelMode == AccelMode::ForceCuda) ||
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

    // Tier 3: Fast Multi-Core SIMD LUT CPU Warper (32f Lanczos4/Bicubic) or OpenCV SIMD (Bilinear/16u/8u)
    if (!usedGpu) {
        if (outBackendUsed) {
            *outBackendUsed = "CPU (Multi-Core SIMD)";
        }

        if (dst.bitDepth == 32 &&
            (opts.quality == ResampleQuality::Lanczos4 || opts.quality == ResampleQuality::Bicubic)) {
            fastWarp32fCpu(srcInput, dstMutable, H_inv_px, opts.quality, opts.edgeFill, clampNegRgb);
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

    if (opts.showOverlay) {
        drawDiagnostics(dst, solved, opts.hudText);
    }
}

} // namespace lfstab
