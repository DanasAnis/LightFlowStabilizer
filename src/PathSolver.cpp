#include "PathSolver.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <vector>

namespace lfstab {

namespace {

// Solve symmetric positive definite banded linear system A x = b with half-bandwidth B = 3.
// band[i][k] stores A(i, i + k) for k = 0, 1, 2, 3 (upper triangle).
// In-place LDL^T factorization in O(N) time.
bool solveSpdBanded3(std::vector<std::array<double, 4>>& band,
                     std::vector<double>& rhs) {
    const int n = static_cast<int>(rhs.size());
    if (n == 0) return true;

    // L stored in lower entries via L(i+k, i) for k=1..3, D stored in diag[i]
    std::vector<double> D(n, 0.0);
    std::vector<std::array<double, 4>> L(n, {1.0, 0.0, 0.0, 0.0});

    for (int i = 0; i < n; ++i) {
        double d = band[i][0];
        for (int p = std::max(0, i - 3); p < i; ++p) {
            double lip = L[p][i - p];
            d -= lip * lip * D[p];
        }
        if (!std::isfinite(d) || d <= 1e-14) {
            return false;
        }
        D[i] = d;
        const double invD = 1.0 / d;

        const int maxK = std::min(3, n - 1 - i);
        for (int k = 1; k <= maxK; ++k) {
            double s = band[i][k];
            for (int p = std::max(0, i + k - 3); p < i; ++p) {
                s -= L[p][i - p] * L[p][i + k - p] * D[p];
            }
            L[i][k] = s * invD;
        }
    }

    // Forward substitution: L y = b
    for (int i = 0; i < n; ++i) {
        double yi = rhs[i];
        for (int p = std::max(0, i - 3); p < i; ++p) {
            yi -= L[p][i - p] * rhs[p];
        }
        rhs[i] = yi;
    }

    // Diagonal scaling: D z = y
    for (int i = 0; i < n; ++i) {
        rhs[i] /= D[i];
    }

    // Backward substitution: L^T x = z
    for (int i = n - 1; i >= 0; --i) {
        double xi = rhs[i];
        const int maxK = std::min(3, n - 1 - i);
        for (int k = 1; k <= maxK; ++k) {
            xi -= L[i][k] * rhs[i + k];
        }
        rhs[i] = xi;
    }
    return true;
}

// Helper to add weight * (v * v^T) for a small stencil starting at index idx0
inline void addStencil(std::vector<std::array<double, 4>>& band,
                       int idx0, const double* coeff, int len, double weight) {
    for (int a = 0; a < len; ++a) {
        const int r = idx0 + a;
        const double wa = weight * coeff[a];
        for (int b = a; b < len; ++b) {
            band[r][b - a] += wa * coeff[b];
        }
    }
}

// Cinematographic L1/IRLS 1D Optimal Camera Path (Grundmann-inspired)
// Minimizes: sum 0.5*(s_i - p_i)^2 + w1*||D1 s||_1 + w2*||D2 s||_1 + w3*||D3 s||_1
std::vector<double> smoothChannelL1IRLS(const std::vector<double>& raw,
                                        double smoothParam,
                                        double epsScale) {
    const int n = static_cast<int>(raw.size());
    if (n <= 2 || smoothParam <= 1e-4) {
        return raw;
    }

    // Exponential mapping so smooth slider [0..1] feels perceptually linear
    // smooth = 0.0 -> tiny, 0.35 -> Resolve default, 1.0 -> heavy steadicam
    const double sCurve = std::pow(10.0, smoothParam * 3.0) - 1.0; // 0 .. 999
    const double w1 = 0.25 * sCurve * epsScale;
    const double w2 = 3.50 * sCurve * epsScale;
    const double w3 = 18.0 * sCurve * epsScale;

    const double eps1 = 0.002 * epsScale;
    const double eps2 = 0.001 * epsScale;
    const double eps3 = 0.0005 * epsScale;

    std::vector<double> sol = raw;
    std::vector<std::array<double, 4>> band(n);
    std::vector<double> rhs(n);

    static constexpr double kD1[2] = {-1.0, 1.0};
    static constexpr double kD2[3] = {1.0, -2.0, 1.0};
    static constexpr double kD3[4] = {-1.0, 3.0, -3.0, 1.0};

    const int kIterations = 16;
    for (int iter = 0; iter < kIterations; ++iter) {
        for (int i = 0; i < n; ++i) {
            band[i] = {1.0, 0.0, 0.0, 0.0}; // Data fidelity term: 1.0 * (s_i - p_i)^2
            rhs[i] = raw[i];
        }

        // First derivative (constant / tripod segments)
        if (w1 > 0.0 && n >= 2) {
            for (int i = 0; i < n - 1; ++i) {
                double d1 = sol[i + 1] - sol[i];
                double wt = w1 / std::sqrt(d1 * d1 + eps1 * eps1);
                addStencil(band, i, kD1, 2, wt);
            }
        }

        // Second derivative (constant-velocity cinema pans)
        if (w2 > 0.0 && n >= 3) {
            for (int i = 0; i < n - 2; ++i) {
                double d2 = sol[i] - 2.0 * sol[i + 1] + sol[i + 2];
                double wt = w2 / std::sqrt(d2 * d2 + eps2 * eps2);
                addStencil(band, i, kD2, 3, wt);
            }
        }

        // Third derivative (smooth pan ease-in / ease-out)
        if (w3 > 0.0 && n >= 4) {
            for (int i = 0; i < n - 3; ++i) {
                double d3 = -sol[i] + 3.0 * sol[i + 1] - 3.0 * sol[i + 2] + sol[i + 3];
                double wt = w3 / std::sqrt(d3 * d3 + eps3 * eps3);
                addStencil(band, i, kD3, 4, wt);
            }
        }

        if (!solveSpdBanded3(band, rhs)) {
            break;
        }
        sol.swap(rhs);
    }

    return sol;
}

// Zero-phase Gaussian smoothing with odd-reflection (anti-symmetric) boundary padding
// Anti-symmetric reflection p(-k) = 2*p(0) - p(k) preserves linear pan velocity at clip ends!
std::vector<double> smoothChannelGaussian(const std::vector<double>& raw,
                                          double smoothParam) {
    const int n = static_cast<int>(raw.size());
    if (n <= 2 || smoothParam <= 1e-4) {
        return raw;
    }

    const int radius = std::clamp(static_cast<int>(std::round(2.0 + smoothParam * 68.0)), 2, 80);
    const double sigma = std::max(1.0, radius * 0.42);

    std::vector<double> kernel(2 * radius + 1);
    double wSum = 0.0;
    for (int k = -radius; k <= radius; ++k) {
        double w = std::exp(-(static_cast<double>(k * k)) / (2.0 * sigma * sigma));
        kernel[k + radius] = w;
        wSum += w;
    }
    for (double& w : kernel) w /= wSum;

    auto samplePadded = [&](int idx) -> double {
        if (idx < 0) {
            int r = std::min(n - 1, -idx);
            return 2.0 * raw[0] - raw[r];
        }
        if (idx >= n) {
            int r = std::max(0, 2 * (n - 1) - idx);
            return 2.0 * raw[n - 1] - raw[r];
        }
        return raw[idx];
    };

    std::vector<double> out(n, 0.0);
    for (int i = 0; i < n; ++i) {
        double acc = 0.0;
        for (int k = -radius; k <= radius; ++k) {
            acc += kernel[k + radius] * samplePadded(i + k);
        }
        out[i] = acc;
    }
    return out;
}

// Smooth lower envelope: returns smoothAlpha[i] <= rawAlpha[i] everywhere without abrupt pops
std::vector<double> buildSmoothLowerEnvelope(const std::vector<double>& rawAlpha, int radius) {
    const int n = static_cast<int>(rawAlpha.size());
    if (n <= 1 || radius <= 0) return rawAlpha;

    // 1. Morphological erosion (temporal min window) so smooth average stays below peaks
    std::vector<double> eroded(n, 1.0);
    for (int i = 0; i < n; ++i) {
        double mn = 1.0;
        int lo = std::max(0, i - radius);
        int hi = std::min(n - 1, i + radius);
        for (int j = lo; j <= hi; ++j) {
            if (rawAlpha[j] < mn) mn = rawAlpha[j];
        }
        eroded[i] = mn;
    }

    // 2. Gaussian smooth the eroded curve
    const double sigma = std::max(1.0, radius * 0.55);
    std::vector<double> out(n, 1.0);
    for (int i = 0; i < n; ++i) {
        double sum = 0.0, wSum = 0.0;
        int lo = std::max(0, i - radius * 2);
        int hi = std::min(n - 1, i + radius * 2);
        for (int j = lo; j <= hi; ++j) {
            double d = static_cast<double>(j - i);
            double w = std::exp(-(d * d) / (2.0 * sigma * sigma));
            sum += eroded[j] * w;
            wSum += w;
        }
        double val = (wSum > 0.0) ? (sum / wSum) : eroded[i];
        // Strictly enforce <= rawAlpha[i] so max zoom limit is NEVER violated
        out[i] = std::min(rawAlpha[i], std::clamp(val, 0.0, 1.0));
    }
    return out;
}

// Smooth upper envelope for Dynamic Auto-Zoom: guarantees smoothZoom[i] >= reqZoom[i] everywhere
std::vector<double> buildSmoothUpperEnvelope(const std::vector<double>& reqZoom, int radius) {
    const int n = static_cast<int>(reqZoom.size());
    if (n <= 1 || radius <= 0) return reqZoom;

    // 1. Temporal max dilation
    std::vector<double> dilated(n, 1.0);
    for (int i = 0; i < n; ++i) {
        double mx = 1.0;
        int lo = std::max(0, i - radius);
        int hi = std::min(n - 1, i + radius);
        for (int j = lo; j <= hi; ++j) {
            if (reqZoom[j] > mx) mx = reqZoom[j];
        }
        dilated[i] = mx;
    }

    // 2. Wide Gaussian smooth so zoom gently breathes in/out without jarring steps
    const double sigma = std::max(2.0, radius * 0.65);
    std::vector<double> out(n, 1.0);
    for (int i = 0; i < n; ++i) {
        double sum = 0.0, wSum = 0.0;
        int lo = std::max(0, i - radius * 2);
        int hi = std::min(n - 1, i + radius * 2);
        for (int j = lo; j <= hi; ++j) {
            double d = static_cast<double>(j - i);
            double w = std::exp(-(d * d) / (2.0 * sigma * sigma));
            sum += dilated[j] * w;
            wSum += w;
        }
        double val = (wSum > 0.0) ? (sum / wSum) : dilated[i];
        // Guarantee strict containment >= reqZoom[i]
        out[i] = std::max(reqZoom[i], val);
    }
    return out;
}

} // namespace

double PathSolver::maxZoomFromCroppingRatio(double croppingRatio) {
    const double cr = std::clamp(croppingRatio, 0.0, 1.0);
    // Cropping ratio curve:
    // cr = 0.00 -> 1.50x (allows aggressive crop)
    // cr = 0.50 -> 1.20x (balanced default)
    // cr = 0.75 -> 1.08x (high quality preservation)
    // cr = 0.90 -> 1.024x (ultra-minimal crop)
    // cr = 1.00 -> 1.00x (zero auto-crop)
    return 1.0 + 0.50 * std::pow(1.0 - cr, 1.32);
}

SolvedTrajectory PathSolver::solve(const std::map<int, FrameStepMotion>& steps,
                                   const SolveSettings& settings) {
    SolvedTrajectory result;
    if (steps.empty()) {
        return result;
    }

    const NormDims dims = NormDims::fromAspect(settings.aspectRatio);
    const double strength = std::clamp(settings.strength, 0.0, 1.0);
    const double smooth = std::clamp(settings.smooth, 0.0, 1.0);
    const double manualZoom = 1.0 + std::max(0.0, settings.manualZoomPct) / 100.0;
    const double maxAllowedZoom = maxZoomFromCroppingRatio(settings.croppingRatio);
    // Safety margin (~0.6% of half-width: clears pixel [0..W-1] boundary + Lanczos-4 4-tap filter radius)
    const double borderSafetyNorm = 0.006;

    // 1. Split frames into continuous shot segments (splitting at frame gaps or scene cuts)
    std::vector<std::vector<const FrameStepMotion*>> segments;
    double inlierSum = 0.0;
    int inlierN = 0;

    for (const auto& kv : steps) {
        const FrameStepMotion& st = kv.second;
        inlierSum += st.inlierRatio;
        ++inlierN;

        const bool startsNewSegment =
            segments.empty() ||
            (st.frame != segments.back().back()->frame + 1) ||
            ((st.flags & FrameStepMotion::kFlagCut) != 0);

        if (startsNewSegment) {
            segments.emplace_back();
        }
        segments.back().push_back(&st);
    }

    result.segmentCount = static_cast<int>(segments.size());
    result.totalFrames = inlierN;
    result.avgInlierRatio = (inlierN > 0) ? (inlierSum / inlierN) : 1.0;

    // Active DOF count per mode:
    // Translation:        2 (tx, ty)
    // TranslationHorizon: 3 (tx, ty, Z-axis horizon roll — strictly rigid, zero scale/perspective)
    // Similarity:         4 (tx, ty, rot, logScale)
    // Perspective:        8 (tx, ty, rot, logScale, aspect, shear, px, py)
    const int activeDofs = (settings.mode == StabilizeMode::Translation)        ? 2
                         : (settings.mode == StabilizeMode::TranslationHorizon) ? 3
                         : (settings.mode == StabilizeMode::Similarity)         ? 4
                         : 8;

    // Natural per-channel scale factors for L1 IRLS Charbonnier epsilon & weights
    static constexpr std::array<double, 8> kChannelEpsScale = {
        1.0,  // tx
        1.0,  // ty
        0.5,  // rot (radians)
        0.35, // log-scale
        0.25, // aspect
        0.25, // shear
        0.20, // perspective px
        0.20  // perspective py
    };

    // 2. Solve each continuous segment independently
    for (const auto& seg : segments) {
        const int n = static_cast<int>(seg.size());
        if (n == 0) continue;

        // Build cumulative 8D tangent-space trajectory Q[0..n-1]
        std::array<std::vector<double>, 8> rawTraj;
        for (int c = 0; c < 8; ++c) {
            rawTraj[c].assign(n, 0.0);
        }

        for (int i = 1; i < n; ++i) {
            cv::Matx33d F = seg[i]->stepMatrixForMode(settings.mode);
            cv::Matx33d L = matLogSL3(F);
            Vec8d v = sl3ToVec8(L);
            for (int c = 0; c < activeDofs; ++c) {
                rawTraj[c][i] = rawTraj[c][i - 1] + v[c];
            }
        }

        // Compute desired smooth trajectory S[0..n-1]
        std::array<std::vector<double>, 8> smoothTraj;
        for (int c = 0; c < 8; ++c) {
            smoothTraj[c].assign(n, 0.0);
        }

        if (settings.cameraLock) {
            // Lock to middle frame of the segment -> minimizes max displacement & preserves quality!
            const int refIdx = n / 2;
            for (int c = 0; c < activeDofs; ++c) {
                std::fill(smoothTraj[c].begin(), smoothTraj[c].end(), rawTraj[c][refIdx]);
            }
        } else {
            for (int c = 0; c < activeDofs; ++c) {
                // In Translation + Horizon mode, give the Z-axis roll channel (c == 2) firmer
                // horizon-locking smoothing so the horizon and vertical lines stay level and steady
                // without affecting X/Y pan responsiveness.
                double chanSmooth = smooth;
                if (settings.mode == StabilizeMode::TranslationHorizon && c == 2) {
                    chanSmooth = std::min(1.0, smooth * 1.35 + 0.25);
                }
                if (settings.solver == PathSolverType::CinematicL1) {
                    smoothTraj[c] = smoothChannelL1IRLS(rawTraj[c], chanSmooth, kChannelEpsScale[c]);
                } else {
                    smoothTraj[c] = smoothChannelGaussian(rawTraj[c], chanSmooth);
                }
            }
        }

        // Compute raw tangent-space correction deltaQ[i] = (smooth[i] - raw[i]) * strength
        std::vector<Vec8d> deltaQ(n);
        for (int i = 0; i < n; ++i) {
            deltaQ[i].fill(0.0);
            for (int c = 0; c < activeDofs; ++c) {
                deltaQ[i][c] = (smoothTraj[c][i] - rawTraj[c][i]) * strength;
            }
        }

        // 3. Enforce Cropping Ratio budget (when Auto-Zoom is active)
        // Smoothly dampens extreme bumps so one bad jolt never ruins the entire clip's sharpness!
        std::vector<double> alpha(n, 1.0);
        if (settings.zoomMode != ZoomMode::Off && strength > 1e-5) {
            std::vector<double> rawAlpha(n, 1.0);
            bool anyExceeded = false;

            for (int i = 0; i < n; ++i) {
                Vec8d negDelta;
                for (int c = 0; c < 8; ++c) negDelta[c] = -deltaQ[i][c];
                cv::Matx33d invC = matExp3x3(vec8ToSl3(negDelta));
                double reqZ = computeMinZoomForInvCorrection(invC, dims.halfW, dims.halfH, borderSafetyNorm, 4.0);

                if (reqZ > maxAllowedZoom) {
                    anyExceeded = true;
                    // Binary search for largest alpha in [0, 1] such that reqZoom <= maxAllowedZoom
                    double lo = 0.0, hi = 1.0;
                    for (int it = 0; it < 16; ++it) {
                        double mid = 0.5 * (lo + hi);
                        Vec8d scaledNeg;
                        for (int c = 0; c < 8; ++c) scaledNeg[c] = -deltaQ[i][c] * mid;
                        cv::Matx33d invMid = matExp3x3(vec8ToSl3(scaledNeg));
                        if (cornersInsideWithZoom(invMid, dims.halfW, dims.halfH, maxAllowedZoom, borderSafetyNorm)) {
                            lo = mid;
                        } else {
                            hi = mid;
                        }
                    }
                    rawAlpha[i] = lo;
                }
            }

            if (anyExceeded) {
                alpha = buildSmoothLowerEnvelope(rawAlpha, std::min(12, std::max(2, n / 8)));
            }
        }

        // 4. Build final inverse correction matrices & exact per-frame required zoom
        std::vector<cv::Matx33d> invCorrs(n, cv::Matx33d::eye());
        std::vector<double> reqZooms(n, 1.0);
        double segMaxReqZoom = 1.0;

        for (int i = 0; i < n; ++i) {
            Vec8d negDelta;
            for (int c = 0; c < 8; ++c) {
                negDelta[c] = -deltaQ[i][c] * alpha[i];
            }
            invCorrs[i] = normalizeH22(matExp3x3(vec8ToSl3(negDelta)));
            reqZooms[i] = computeMinZoomForInvCorrection(
                invCorrs[i], dims.halfW, dims.halfH, borderSafetyNorm, 4.0);
            if (reqZooms[i] > segMaxReqZoom) {
                segMaxReqZoom = reqZooms[i];
            }
        }

        // 5. Compute applied zoom curve according to ZoomMode
        std::vector<double> appliedZooms(n, 1.0);
        if (settings.zoomMode == ZoomMode::AutoFixed) {
            double zFixed = std::min(segMaxReqZoom, maxAllowedZoom);
            // If exact fixed zoom is slightly above maxAllowedZoom due to numerical epsilon, ensure containment
            zFixed = std::max(zFixed, segMaxReqZoom);
            std::fill(appliedZooms.begin(), appliedZooms.end(), zFixed * manualZoom);
        } else if (settings.zoomMode == ZoomMode::AutoDynamic) {
            int zRadius = std::clamp(static_cast<int>(std::round(8.0 + smooth * 20.0)), 6, 30);
            std::vector<double> envZoom = buildSmoothUpperEnvelope(reqZooms, zRadius);
            for (int i = 0; i < n; ++i) {
                appliedZooms[i] = envZoom[i] * manualZoom;
            }
        } else {
            std::fill(appliedZooms.begin(), appliedZooms.end(), manualZoom);
        }

        // 6. Assemble final inverse warps H_inv_norm = C_t^{-1} * diag(1/z, 1/z, 1)
        for (int i = 0; i < n; ++i) {
            SolvedFrame sf;
            sf.frame = seg[i]->frame;
            sf.invCorrNorm = invCorrs[i];
            sf.requiredZoom = reqZooms[i];
            sf.appliedZoom = appliedZooms[i];
            sf.dampingAlpha = alpha[i];
            sf.isCut = (seg[i]->flags & FrameStepMotion::kFlagCut) != 0;

            const double invZ = 1.0 / std::max(1.0, sf.appliedZoom);
            cv::Matx33d invZoomMat(
                invZ, 0.0, 0.0,
                0.0, invZ, 0.0,
                0.0, 0.0, 1.0
            );
            sf.invWarpNorm = normalizeH22(invCorrs[i] * invZoomMat);

            if (sf.appliedZoom > result.maxAppliedZoom) {
                result.maxAppliedZoom = sf.appliedZoom;
            }
            result.frames[sf.frame] = sf;
        }
    }

    return result;
}

} // namespace lfstab
