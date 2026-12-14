#pragma once

#include <opencv2/core.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>

namespace lfstab {

enum class StabilizeMode : int {
    Perspective        = 0, // 8-DOF Homography (Pan, Tilt, Roll, Zoom, Perspective)
    Similarity         = 1, // 4-DOF (Pan, Tilt, Roll, Zoom)
    Translation        = 2, // 2-DOF (Pan, Tilt only)
    TranslationHorizon = 3  // 3-DOF Rigid (Pan, Tilt + Horizon/Roll Lock — no zoom/perspective warp)
};

enum class PathSolverType : int {
    CinematicL1 = 0, // IRLS L1 optimal cinematographic camera path
    Gaussian    = 1  // Zero-phase boundary-reflected Gaussian smoothing
};

enum class ZoomMode : int {
    AutoFixed   = 0, // Minimum constant zoom across clip segment (no breathing)
    AutoDynamic = 1, // Smoothly varies zoom only around shaky spikes
    Off         = 2  // Manual zoom only
};

enum class ResampleQuality : int {
    Lanczos4 = 0, // Sharpest, preserves micro-detail
    Bicubic  = 1, // Smooth, zero ringing on graphics
    Bilinear = 2  // Fast preview
};

enum class EdgeFillMode : int {
    Black     = 0,
    Reflect   = 1,
    Replicate = 2
};

// Frame normalized dimensions using s_norm = 0.5 * max(W, H)
struct NormDims {
    double cx{0.0};
    double cy{0.0};
    double sNorm{1.0};
    double halfW{1.0};
    double halfH{1.0};

    static NormDims fromSize(int w, int h) {
        NormDims d;
        // Exact symmetric center of integer pixel indices [0 .. w-1] x [0 .. h-1]
        // guarantees exact 0.0-pixel symmetry under vertical flip (rowBytes > 0 vs rowBytes < 0).
        d.cx = 0.5 * static_cast<double>(std::max(1, w) - 1);
        d.cy = 0.5 * static_cast<double>(std::max(1, h) - 1);
        d.sNorm = 0.5 * static_cast<double>(std::max(1, std::max(w, h)));
        d.halfW = (0.5 * static_cast<double>(w)) / d.sNorm;
        d.halfH = (0.5 * static_cast<double>(h)) / d.sNorm;
        return d;
    }

    static NormDims fromAspect(double aspect) {
        NormDims d;
        if (aspect >= 1.0) {
            d.halfW = 1.0;
            d.halfH = 1.0 / std::max(0.1, aspect);
        } else {
            d.halfW = std::max(0.1, aspect);
            d.halfH = 1.0;
        }
        return d;
    }
};

inline bool isFiniteMat33(const cv::Matx33d& M) {
    for (int i = 0; i < 9; ++i) {
        if (!std::isfinite(M.val[i])) return false;
    }
    return true;
}

inline double matInfNorm33(const cv::Matx33d& M) {
    double best = 0.0;
    for (int r = 0; r < 3; ++r) {
        double rowSum = std::abs(M(r, 0)) + std::abs(M(r, 1)) + std::abs(M(r, 2));
        if (rowSum > best) best = rowSum;
    }
    return best;
}

inline cv::Matx33d normalizeUnitDet(const cv::Matx33d& H) {
    if (!isFiniteMat33(H)) return cv::Matx33d::eye();
    double d = cv::determinant(H);
    if (!std::isfinite(d) || d <= 1e-12) return cv::Matx33d::eye();
    double invCbrt = 1.0 / std::cbrt(d);
    return H * invCbrt;
}

inline cv::Matx33d normalizeH22(const cv::Matx33d& H) {
    if (!isFiniteMat33(H)) return cv::Matx33d::eye();
    double h22 = H(2, 2);
    if (!std::isfinite(h22) || std::abs(h22) < 1e-12) return cv::Matx33d::eye();
    return H * (1.0 / h22);
}

// Compute exp(A) for 3x3 matrix using scaling and squaring + 12-term Taylor series
inline cv::Matx33d matExp3x3(const cv::Matx33d& A) {
    if (!isFiniteMat33(A)) return cv::Matx33d::eye();
    double norm = matInfNorm33(A);
    if (norm < 1e-15) return cv::Matx33d::eye();

    int s = 0;
    if (norm > 0.25) {
        s = static_cast<int>(std::ceil(std::log2(norm / 0.25)));
        s = std::clamp(s, 0, 16);
    }

    cv::Matx33d B = A * std::ldexp(1.0, -s);
    cv::Matx33d result = cv::Matx33d::eye();
    cv::Matx33d term = cv::Matx33d::eye();

    for (int k = 1; k <= 14; ++k) {
        term = (term * B) * (1.0 / static_cast<double>(k));
        result += term;
        if (matInfNorm33(term) < 1e-16) break;
    }

    for (int i = 0; i < s; ++i) {
        result = result * result;
    }
    return isFiniteMat33(result) ? result : cv::Matx33d::eye();
}

// Principal square root of 3x3 matrix near I via Denman-Beavers iteration
inline bool matSqrt3x3(const cv::Matx33d& M, cv::Matx33d& outSqrt) {
    cv::Matx33d Y = M;
    cv::Matx33d Z = cv::Matx33d::eye();
    for (int iter = 0; iter < 12; ++iter) {
        double detY = cv::determinant(Y);
        double detZ = cv::determinant(Z);
        if (!std::isfinite(detY) || !std::isfinite(detZ) || std::abs(detY) < 1e-12 || std::abs(detZ) < 1e-12) {
            return false;
        }
        cv::Matx33d Ynext = (Y + Z.inv()) * 0.5;
        cv::Matx33d Znext = (Z + Y.inv()) * 0.5;
        double diff = matInfNorm33(Ynext - Y);
        Y = Ynext;
        Z = Znext;
        if (diff < 1e-13) break;
    }
    if (!isFiniteMat33(Y)) return false;
    outSqrt = Y;
    return true;
}

// Compute log(H) in sl(3) for H in SL(3) (normalized to det = 1)
inline cv::Matx33d matLogSL3(const cv::Matx33d& H_in) {
    cv::Matx33d M = normalizeUnitDet(H_in);
    int s = 0;
    while (matInfNorm33(M - cv::Matx33d::eye()) > 0.25 && s < 8) {
        cv::Matx33d root;
        if (!matSqrt3x3(M, root)) {
            return cv::Matx33d::zeros();
        }
        M = normalizeUnitDet(root);
        ++s;
    }

    cv::Matx33d X = M - cv::Matx33d::eye();
    if (matInfNorm33(X) > 0.85) {
        return cv::Matx33d::zeros();
    }

    cv::Matx33d sum = cv::Matx33d::zeros();
    cv::Matx33d xPow = X;
    for (int k = 1; k <= 20; ++k) {
        double coeff = ((k & 1) ? 1.0 : -1.0) / static_cast<double>(k);
        sum += xPow * coeff;
        if (matInfNorm33(xPow) < 1e-15) break;
        xPow = xPow * X;
    }

    cv::Matx33d L = sum * std::ldexp(1.0, s);
    // Project strictly onto sl(3) (zero trace)
    double tr = (L(0, 0) + L(1, 1) + L(2, 2)) / 3.0;
    L(0, 0) -= tr;
    L(1, 1) -= tr;
    L(2, 2) -= tr;
    return isFiniteMat33(L) ? L : cv::Matx33d::zeros();
}

// Pack 8 independent sl(3) coordinates from a traceless 3x3 matrix L
// Basis:
// 0: tx = L(0,2)
// 1: ty = L(1,2)
// 2: rot = 0.5 * (L(1,0) - L(0,1))
// 3: scale = 0.5 * (L(0,0) + L(1,1))    (note L(2,2) = -2*scale)
// 4: aspect = 0.5 * (L(0,0) - L(1,1))
// 5: shear = 0.5 * (L(0,1) + L(1,0))
// 6: px = L(2,0)
// 7: py = L(2,1)
using Vec8d = std::array<double, 8>;

inline Vec8d sl3ToVec8(const cv::Matx33d& L) {
    return {
        L(0, 2),
        L(1, 2),
        0.5 * (L(1, 0) - L(0, 1)),
        0.5 * (L(0, 0) + L(1, 1)),
        0.5 * (L(0, 0) - L(1, 1)),
        0.5 * (L(0, 1) + L(1, 0)),
        L(2, 0),
        L(2, 1)
    };
}

inline cv::Matx33d vec8ToSl3(const Vec8d& v) {
    cv::Matx33d L;
    L(0, 0) = v[3] + v[4];
    L(0, 1) = v[5] - v[2];
    L(0, 2) = v[0];
    L(1, 0) = v[5] + v[2];
    L(1, 1) = v[3] - v[4];
    L(1, 2) = v[1];
    L(2, 0) = v[6];
    L(2, 1) = v[7];
    L(2, 2) = -2.0 * v[3];
    return L;
}

// Project a normalized 2D point through 3x3 homography
inline bool projectPoint(const cv::Matx33d& H, double u, double v, double& outU, double& outV) {
    double w = H(2, 0) * u + H(2, 1) * v + H(2, 2);
    if (!std::isfinite(w) || w <= 1e-4) return false;
    outU = (H(0, 0) * u + H(0, 1) * v + H(0, 2)) / w;
    outV = (H(1, 0) * u + H(1, 1) * v + H(1, 2)) / w;
    return std::isfinite(outU) && std::isfinite(outV);
}

// Sanity check for a single-frame step homography in normalized space
inline bool isWellConditionedStepH(const cv::Matx33d& H_in, double halfW, double halfH) {
    if (!isFiniteMat33(H_in)) return false;
    cv::Matx33d H = normalizeH22(H_in);
    double det = cv::determinant(H);
    if (!std::isfinite(det) || det < 0.25 || det > 4.0) return false;

    // Perspective terms should be modest for a single inter-frame step
    if (std::abs(H(2, 0)) > 0.35 || std::abs(H(2, 1)) > 0.35) return false;

    const double cu[4] = {-halfW, halfW, halfW, -halfW};
    const double cv[4] = {-halfH, -halfH, halfH, halfH};
    double ou[4], ov[4];
    for (int i = 0; i < 4; ++i) {
        double w = H(2, 0) * cu[i] + H(2, 1) * cv[i] + H(2, 2);
        if (w < 0.35 || w > 3.0) return false;
        ou[i] = (H(0, 0) * cu[i] + H(0, 1) * cv[i] + H(0, 2)) / w;
        ov[i] = (H(1, 0) * cu[i] + H(1, 1) * cv[i] + H(1, 2)) / w;
        // Reject wild displacements (> 80% of frame in 1 frame)
        if (std::abs(ou[i] - cu[i]) > 1.2 || std::abs(ov[i] - cv[i]) > 1.2) return false;
    }

    // Check convex counter-clockwise quad orientation preserved
    for (int i = 0; i < 4; ++i) {
        int j = (i + 1) % 4;
        int k = (i + 2) % 4;
        double cross = (ou[j] - ou[i]) * (ov[k] - ov[j]) - (ov[j] - ov[i]) * (ou[k] - ou[j]);
        if (cross <= 1e-4) return false;
    }
    return true;
}

// Check if all 4 output corners under zoom z map strictly inside source bounds
// invCorrNorm = C_t^{-1} maps stabilized normalized coords -> raw input normalized coords
inline bool cornersInsideWithZoom(const cv::Matx33d& invCorrNorm,
                                  double halfW, double halfH,
                                  double zoom, double marginNorm) {
    const double invZ = 1.0 / std::max(1.0, zoom);
    const double limW = std::max(0.01, halfW - marginNorm);
    const double limH = std::max(0.01, halfH - marginNorm);
    const double cu[4] = {-halfW * invZ, halfW * invZ, halfW * invZ, -halfW * invZ};
    const double cv[4] = {-halfH * invZ, -halfH * invZ, halfH * invZ, halfH * invZ};

    for (int i = 0; i < 4; ++i) {
        double su = 0.0, sv = 0.0;
        if (!projectPoint(invCorrNorm, cu[i], cv[i], su, sv)) return false;
        if (std::abs(su) > limW || std::abs(sv) > limH) return false;
    }
    return true;
}

// Exact analytical minimum zoom >= 1.0 so output frame stays strictly inside source image
inline double computeMinZoomForInvCorrection(const cv::Matx33d& invCorrNorm,
                                             double halfW, double halfH,
                                             double marginNorm = 0.001,
                                             double maxZoomCap = 4.0) {
    if (cornersInsideWithZoom(invCorrNorm, halfW, halfH, 1.0, marginNorm)) {
        return 1.0;
    }
    // Check that center itself maps inside source bounds; otherwise zoom cannot fix it
    double cU = 0.0, cV = 0.0;
    if (!projectPoint(invCorrNorm, 0.0, 0.0, cU, cV) ||
        std::abs(cU) >= (halfW - marginNorm) ||
        std::abs(cV) >= (halfH - marginNorm)) {
        return maxZoomCap;
    }

    double lo = 1.0;
    double hi = 1.05;
    while (hi < maxZoomCap && !cornersInsideWithZoom(invCorrNorm, halfW, halfH, hi, marginNorm)) {
        lo = hi;
        hi = std::min(maxZoomCap, hi * 1.35);
    }
    if (!cornersInsideWithZoom(invCorrNorm, halfW, halfH, hi, marginNorm)) {
        return maxZoomCap;
    }

    for (int iter = 0; iter < 24; ++iter) {
        double mid = 0.5 * (lo + hi);
        if (cornersInsideWithZoom(invCorrNorm, halfW, halfH, mid, marginNorm)) {
            hi = mid;
        } else {
            lo = mid;
        }
    }
    return hi;
}

// Compute worst-case linear magnification (>= 1.0 when zooming in) of output frame relative to source.
// Catches BOTH border-crop zoom (appliedZoom) AND intrinsic scale/perspective zoom inside invCorrNorm!
inline double computeEffectiveMagnification(const cv::Matx33d& invCorrNorm,
                                            double halfW, double halfH,
                                            double appliedZoom = 1.0) {
    const double invZ = 1.0 / std::max(1.0, appliedZoom);
    const double cu[4] = {-halfW * invZ, halfW * invZ, halfW * invZ, -halfW * invZ};
    const double cv[4] = {-halfH * invZ, -halfH * invZ, halfH * invZ, halfH * invZ};
    double su[4], sv[4];
    for (int i = 0; i < 4; ++i) {
        if (!projectPoint(invCorrNorm, cu[i], cv[i], su[i], sv[i])) {
            return 100.0;
        }
    }
    const double topLen   = std::hypot(su[1] - su[0], sv[1] - sv[0]);
    const double botLen   = std::hypot(su[2] - su[3], sv[2] - sv[3]);
    const double leftLen  = std::hypot(su[3] - su[0], sv[3] - sv[0]);
    const double rightLen = std::hypot(su[2] - su[1], sv[2] - sv[1]);
    const double minH = std::max(1e-6, std::min(topLen, botLen));
    const double minV = std::max(1e-6, std::min(leftLen, rightLen));
    const double edgeMag = std::max((2.0 * halfW) / minH, (2.0 * halfH) / minV);

    double area2 = 0.0;
    for (int i = 0; i < 4; ++i) {
        int j = (i + 1) % 4;
        area2 += su[i] * sv[j] - su[j] * sv[i];
    }
    const double quadArea = std::max(1e-9, 0.5 * std::abs(area2));
    const double fullArea = (2.0 * halfW) * (2.0 * halfH);
    const double areaMag  = std::sqrt(fullArea / quadArea);

    return std::max(edgeMag, areaMag);
}

// Verify both strict source-frame containment AND that effective visual magnification
// (combining border-crop zoom and intrinsic scale/perspective warp) stays within maxAllowedZoom.
inline bool isCorrectionWithinZoomBudget(const cv::Matx33d& invCorrNorm,
                                         double halfW, double halfH,
                                         double maxAllowedZoom,
                                         double marginNorm) {
    if (!cornersInsideWithZoom(invCorrNorm, halfW, halfH, maxAllowedZoom, marginNorm)) {
        return false;
    }
    const double reqZ = computeMinZoomForInvCorrection(
        invCorrNorm, halfW, halfH, marginNorm, maxAllowedZoom + 0.5);
    const double effMag = computeEffectiveMagnification(invCorrNorm, halfW, halfH, reqZ);
    return effMag <= (maxAllowedZoom + 1e-3);
}

// Conjugate a normalized homography by FlipY = diag(1, -1, 1) to convert between
// canonical top-down (+v down) and OpenFX/OpenGL bottom-up (+v up) coordinate spaces.
inline cv::Matx33d flipYHomography(const cv::Matx33d& H) {
    cv::Matx33d out = H;
    out(0, 1) = -out(0, 1);
    out(1, 0) = -out(1, 0);
    out(1, 2) = -out(1, 2);
    out(2, 1) = -out(2, 1);
    return out;
}

// Convert a normalized inverse warp H_inv_norm = C_t^{-1} * diag(1/z, 1/z, 1)
// mapping dst normalized coords -> src normalized coords into pixel-space inverse warp
// H_inv_px suitable for warpPerspective(..., WARP_INVERSE_MAP) even when src and dst sizes differ.
inline cv::Matx33d normToPixelHomography(const cv::Matx33d& H_norm,
                                         const NormDims& srcDims,
                                         const NormDims& dstDims) {
    cv::Matx33d N_dst(
        1.0 / dstDims.sNorm, 0.0, -dstDims.cx / dstDims.sNorm,
        0.0, 1.0 / dstDims.sNorm, -dstDims.cy / dstDims.sNorm,
        0.0, 0.0, 1.0
    );
    cv::Matx33d Ninv_src(
        srcDims.sNorm, 0.0, srcDims.cx,
        0.0, srcDims.sNorm, srcDims.cy,
        0.0, 0.0, 1.0
    );
    return normalizeH22(Ninv_src * H_norm * N_dst);
}

inline cv::Matx33d normToPixelHomography(const cv::Matx33d& H_norm, const NormDims& dims) {
    return normToPixelHomography(H_norm, dims, dims);
}

inline bool isNearlyIdentity(const cv::Matx33d& H_px, double tol = 1e-4) {
    cv::Matx33d H = normalizeH22(H_px);
    cv::Matx33d diff = H - cv::Matx33d::eye();
    // Translation tolerance ~0.01 px, linear/perspective tolerance tighter
    if (std::abs(diff(0, 2)) > 0.01 || std::abs(diff(1, 2)) > 0.01) return false;
    if (std::abs(diff(0, 0)) > tol || std::abs(diff(0, 1)) > tol ||
        std::abs(diff(1, 0)) > tol || std::abs(diff(1, 1)) > tol ||
        std::abs(diff(2, 0)) > 1e-7 || std::abs(diff(2, 1)) > 1e-7) {
        return false;
    }
    return true;
}

} // namespace lfstab
