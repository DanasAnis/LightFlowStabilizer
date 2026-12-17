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

// Forward declaration for smooth IRLS warm-start
std::vector<double> smoothChannelGaussian(const std::vector<double>& raw, double smoothParam);

// Cinematographic L1/IRLS 1D Optimal Camera Path (Grundmann-inspired) with
// Active-Set Boundary-Targeted Crop Corridor:
// - Inside +/-maxDelta, the path evolves purely under L1 1st/2nd/3rd derivative smoothness
//   (zero corridor drag, zero jitter bleed-through).
// - Only when the smooth path pushes outside [raw[i] - wall, raw[i] + wall] does a one-sided
//   barrier gently steer it toward the *corridor boundary* (never toward noisy raw[i]!),
//   acting like a stiff steel wire threaded through a wavy tunnel so high-frequency shake is
//   crushed even while riding the edge of the crop budget during long pans.
std::vector<double> smoothChannelL1IRLS(const std::vector<double>& raw,
                                        double smoothParam,
                                        double epsScale,
                                        double maxDelta = 0.0) {
    const int n = static_cast<int>(raw.size());
    if (n <= 2 || smoothParam <= 1e-4) {
        return raw;
    }

    // Exponential mapping so smooth slider [0..1] feels perceptually linear
    // smooth = 0.0 -> tiny, 0.35 -> balanced gimbal, 0.75-1.0 -> heavy steadicam
    const double sCurve = std::pow(10.0, smoothParam * 3.0) - 1.0; // 0 .. 999
    const double w1 = 0.30 * sCurve * epsScale;
    const double w2 = 4.20 * sCurve * epsScale;
    const double w3 = 22.0 * sCurve * epsScale;

    const double eps1 = 0.002 * epsScale;
    const double eps2 = 0.001 * epsScale;
    const double eps3 = 0.0005 * epsScale;

    const bool useCorridor = (maxDelta > 1e-4);
    const double wallDelta = 0.94 * maxDelta;
    // Scale barrier stiffness gently relative to smoothing scale so high-frequency
    // hand shake on single frames never overwhelms 2nd/3rd-derivative spline stiffness!
    const double barrierBase = std::max(8.0, 0.20 * sCurve);

    std::vector<double> sol = smoothChannelGaussian(raw, std::min(1.0, smoothParam * 0.85));
    std::vector<std::array<double, 4>> band(n);
    std::vector<double> rhs(n);

    static constexpr double kD1[2] = {-1.0, 1.0};
    static constexpr double kD2[3] = {1.0, -2.0, 1.0};
    static constexpr double kD3[4] = {-1.0, 3.0, -3.0, 1.0};

    const int kIterations = 20;
    for (int iter = 0; iter < kIterations; ++iter) {
        for (int i = 0; i < n; ++i) {
            double diag = 1.0;
            double b = raw[i];
            if (useCorridor) {
                const double diff = sol[i] - raw[i];
                const double absDiff = std::abs(diff);
                if (absDiff > wallDelta) {
                    const double over = (absDiff - wallDelta) / std::max(1e-5, maxDelta);
                    const double bw = std::min(barrierBase * (1.0 + 18.0 * over * over),
                                               barrierBase * 40.0);
                    const double bound = raw[i] + ((diff >= 0.0) ? wallDelta : -wallDelta);
                    diag += bw;
                    b += bw * bound;
                }
            }
            band[i] = {diag, 0.0, 0.0, 0.0};
            rhs[i] = b;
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

// Active-Set Boundary-Targeted L1 Tripod Lock solver for Camera Lock mode.
// - When the raw trajectory fits inside +/-maxDelta around its median (true handheld tripod shot),
//   locks to an exact constant median value (0.0 velocity, rock-steady tripod).
// - When a giant moving foreground object (e.g. passing train) or an intentional pan pushes
//   beyond +/-maxDelta, threads a ultra-stiff L1/cubic spline inside the safe crop corridor:
//   * Uses a one-sided active-set barrier targeting the *corridor wall* (raw[i] +/- wallDelta),
//     NEVER pulling toward noisy raw[i] and NEVER post-clamping to raw[i] +/- safeDelta!
//   * High-frequency handheld jitter is completely crushed even while gliding along a long pan.
std::vector<double> solveCameraLockChannel(const std::vector<double>& raw,
                                           double maxDelta,
                                           double epsScale) {
    const int n = static_cast<int>(raw.size());
    if (n <= 1) return raw;

    std::vector<double> sorted = raw;
    std::nth_element(sorted.begin(), sorted.begin() + n / 2, sorted.end());
    const double med = sorted[n / 2];

    const double safeDelta = std::max(1e-4, maxDelta);
    double maxAbsDev = 0.0;
    for (int i = 0; i < n; ++i) {
        maxAbsDev = std::max(maxAbsDev, std::abs(raw[i] - med));
    }

    // Fast exact tripod lock when entire shot fits inside the safe crop corridor!
    if (maxAbsDev <= safeDelta) {
        return std::vector<double>(n, med);
    }

    // Initialize with a very smooth low-pass path (never raw-clamped!)
    std::vector<double> sol = smoothChannelGaussian(raw, 0.95);

    const double w1 = 260.0 * epsScale;
    const double w2 = 1600.0 * epsScale;
    const double w3 = 6000.0 * epsScale;
    const double eps1 = 0.0012 * epsScale;
    const double eps2 = 0.0006 * epsScale;
    const double eps3 = 0.0003 * epsScale;
    const double wallDelta = 0.94 * safeDelta;

    std::vector<std::array<double, 4>> band(n);
    std::vector<double> rhs(n);

    static constexpr double kD1[2] = {-1.0, 1.0};
    static constexpr double kD2[3] = {1.0, -2.0, 1.0};
    static constexpr double kD3[4] = {-1.0, 3.0, -3.0, 1.0};

    const int kIterations = 24;
    for (int iter = 0; iter < kIterations; ++iter) {
        for (int i = 0; i < n; ++i) {
            // Tiny interior regularization keeps SPD well-conditioned while allowing dead-flat holds
            double diag = 0.0005;
            double b = 0.0005 * raw[i];

            const double diff = sol[i] - raw[i];
            const double absDiff = std::abs(diff);
            if (absDiff > wallDelta) {
                const double over = (absDiff - wallDelta) / safeDelta;
                // Progressive one-sided wall barrier targeting the smooth boundary (NOT raw[i]!):
                // Strong enough to keep the spline inside the crop corridor, gentle enough that
                // w2/w3 spline stiffness crushes frame-to-frame handheld shake completely!
                const double bw = std::min(120.0 * (1.0 + 25.0 * over * over), 4000.0);
                const double bound = raw[i] + ((diff >= 0.0) ? wallDelta : -wallDelta);
                diag += bw;
                b += bw * bound;
            }
            band[i] = {diag, 0.0, 0.0, 0.0};
            rhs[i] = b;
        }

        if (n >= 2) {
            for (int i = 0; i < n - 1; ++i) {
                double d1 = sol[i + 1] - sol[i];
                double wt = w1 / std::sqrt(d1 * d1 + eps1 * eps1);
                addStencil(band, i, kD1, 2, wt);
            }
        }
        if (n >= 3) {
            for (int i = 0; i < n - 2; ++i) {
                double d2 = sol[i] - 2.0 * sol[i + 1] + sol[i + 2];
                double wt = w2 / std::sqrt(d2 * d2 + eps2 * eps2);
                addStencil(band, i, kD2, 3, wt);
            }
        }
        if (n >= 4) {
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

    // Do NOT hard-clamp sol[i] to raw[i] +/- safeDelta here!
    // Hard-clamping stamps raw handheld shake directly back into the solved path;
    // any residual 1-2% peak overshoot is smoothly absorbed by Step 3's envelope damper.
    return sol;
}

// Smooth feasible-corridor refit pass:
// Given current smooth path `cur`, raw trajectory `raw`, and per-frame violation weights
// `violW[i] >= 0` + feasible targets `target[i]` (where violW[i] > 0 only on frames exceeding
// the 2D Crop Ratio zoom budget), solves an O(N) banded spline that bends smoothly into the
// feasible corridor along the low-frequency pan trend while crushing high-frequency hand shake!
std::vector<double> refitChannelToFeasibleCorridor(const std::vector<double>& cur,
                                                   const std::vector<double>& target,
                                                   const std::vector<double>& violW,
                                                   double epsScale,
                                                   bool cameraLock) {
    const int n = static_cast<int>(cur.size());
    if (n <= 3) return target;

    // Balanced 2nd & 3rd derivative stiffness filters out all 3-12 Hz handheld shake from `target`
    // while cleanly pulling low-frequency pan lag strictly inside the 2D crop budget (alpha -> 1.0!).
    const double w1 = (cameraLock ? 30.0 : 4.0) * epsScale;
    const double w2 = (cameraLock ? 650.0 : 320.0) * epsScale;
    const double w3 = (cameraLock ? 3200.0 : 1600.0) * epsScale;

    std::vector<std::array<double, 4>> band(n);
    std::vector<double> rhs(n);

    static constexpr double kD1[2] = {-1.0, 1.0};
    static constexpr double kD2[3] = {1.0, -2.0, 1.0};
    static constexpr double kD3[4] = {-1.0, 3.0, -3.0, 1.0};

    for (int i = 0; i < n; ++i) {
        const double keepW = cameraLock ? 0.05 : 0.35;
        const double pushW = violW[i];
        band[i] = {keepW + pushW, 0.0, 0.0, 0.0};
        rhs[i] = keepW * cur[i] + pushW * target[i];
    }

    if (n >= 2) {
        for (int i = 0; i < n - 1; ++i) addStencil(band, i, kD1, 2, w1);
    }
    if (n >= 3) {
        for (int i = 0; i < n - 2; ++i) addStencil(band, i, kD2, 3, w2);
    }
    if (n >= 4) {
        for (int i = 0; i < n - 3; ++i) addStencil(band, i, kD3, 4, w3);
    }

    if (!solveSpdBanded3(band, rhs)) {
        return cur;
    }
    return rhs;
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

    // Natural per-channel scale factors for L1 IRLS Charbonnier epsilon & weights.
    // Scale tx by dims.halfW (e.g. 1.778 for 16:9) so horizontal smoothing stiffness matches
    // vertical stiffness in screen-fraction units instead of being 1.78x weaker during pans!
    const std::array<double, 8> channelEpsScale = {
        std::max(1.0, dims.halfW), // tx (aspect-compensated for widescreen 16:9 / 2.39:1)
        1.0,                       // ty
        0.5,                       // rot (radians)
        0.35,                      // log-scale
        0.25,                      // aspect
        0.25,                      // shear
        0.20,                      // perspective px
        0.20                       // perspective py
    };

    // 2. Solve each continuous segment independently
    for (const auto& seg : segments) {
        const int n = static_cast<int>(seg.size());
        if (n == 0) continue;

        // Extract per-frame 8D tangent-space steps
        std::vector<Vec8d> stepVecs(n);
        for (int i = 0; i < n; ++i) stepVecs[i].fill(0.0);
        for (int i = 1; i < n; ++i) {
            cv::Matx33d F = seg[i]->stepMatrixForMode(settings.mode);
            cv::Matx33d L = matLogSL3(F);
            stepVecs[i] = sl3ToVec8(L);
        }

        // Physical Scale-Pump & Foreground-Rewind Stutter Guard (Similarity & Perspective modes):
        // A handheld camera cannot physically shake zoom by > ~0.8%/frame (|v[3]| > 0.0027 in sl(3),
        // where visual scale = exp(3 * v[3])). Larger per-frame scale steps come from either:
        //   (a) a giant approaching/receding foreground object (e.g. locomotive filling 70%+ of frame)
        //       momentarily hijacking optical flow, or
        //   (b) an intentional lens zoom.
        // Canceling a +4%/frame foreground expansion by zooming the frame out -4% on that frame
        // visually "rewinds" the approaching object back to its previous frame's size ("repeating
        // frame" stutter). Soft-capping per-frame scale-step innovation preserves subtle handheld
        // scale stabilization while making backward zoom-rewind stutters mathematically impossible!
        if (activeDofs >= 4 && n >= 4) {
            constexpr double kScaleStepKnee = 0.0024; // ~0.72%/frame visual scale innovation
            for (int i = 1; i < n; ++i) {
                const double vs = stepVecs[i][3];
                if (std::abs(vs) > 1e-6) {
                    stepVecs[i][3] = kScaleStepKnee * std::tanh(vs / kScaleStepKnee);
                }
            }
        }

        // Build cumulative 8D tangent-space trajectory Q[0..n-1]
        std::array<std::vector<double>, 8> rawTraj;
        for (int c = 0; c < 8; ++c) {
            rawTraj[c].assign(n, 0.0);
        }
        for (int i = 1; i < n; ++i) {
            for (int c = 0; c < activeDofs; ++c) {
                rawTraj[c][i] = rawTraj[c][i - 1] + stepVecs[i][c];
            }
        }

        // Compute desired smooth trajectory S[0..n-1]
        std::array<std::vector<double>, 8> smoothTraj;
        for (int c = 0; c < 8; ++c) {
            smoothTraj[c].assign(n, 0.0);
        }

        if (settings.cameraLock) {
            // Corridor-constrained L1 Tripod Lock:
            // - Exact constant median lock whenever shake fits inside the Cropping Ratio budget.
            // - Smooth drift-bounded tripod holds when a giant moving subject (e.g. passing train)
            //   causes cumulative optical-flow or scale drift, preventing extreme zoom-in degradation!
            const double effBudget = (settings.zoomMode != ZoomMode::Off)
                                   ? std::max(1.03, maxAllowedZoom)
                                   : 1.30;
            const double fracShift = std::max(0.02, 1.0 - 1.0 / effBudget);
            const double zoomAllow = std::max(0.03, effBudget - 1.0);

            // Per-channel safe tripod corridor bounds (note sl(3) scale channel c=3 gives exp(3*v[3]) zoom!)
            const std::array<double, 8> lockMaxDelta = {
                dims.halfW * fracShift * 0.92,                         // 0: tx
                dims.halfH * fracShift * 0.92,                         // 1: ty
                std::min(0.22, zoomAllow * 0.45),                      // 2: rot (rad)
                std::min(0.032, std::log(1.0 + zoomAllow * 0.40) / 3.0), // 3: logScale (caps intrinsic scale <= ~8-10%)
                std::min(0.025, zoomAllow * 0.10),                     // 4: aspect
                std::min(0.025, zoomAllow * 0.10),                     // 5: shear
                std::min(0.025, zoomAllow * 0.10),                     // 6: px
                std::min(0.025, zoomAllow * 0.10)                      // 7: py
            };
            for (int c = 0; c < activeDofs; ++c) {
                smoothTraj[c] = solveCameraLockChannel(rawTraj[c], lockMaxDelta[c], channelEpsScale[c]);
            }
        } else {
            const double effBudget = (settings.zoomMode != ZoomMode::Off)
                                   ? std::max(1.03, maxAllowedZoom)
                                   : 0.0;
            const double fracShift = (effBudget > 0.0) ? std::max(0.02, 1.0 - 1.0 / effBudget) : 0.0;
            const double zoomAllow = (effBudget > 0.0) ? std::max(0.03, effBudget - 1.0) : 0.0;
            const std::array<double, 8> corridorMaxDelta = {
                dims.halfW * fracShift * 0.96,
                dims.halfH * fracShift * 0.96,
                std::min(0.24, zoomAllow * 0.50),
                (effBudget > 0.0) ? std::min(0.040, std::log(1.0 + zoomAllow * 0.55) / 3.0) : 0.0,
                std::min(0.030, zoomAllow * 0.14),
                std::min(0.030, zoomAllow * 0.14),
                std::min(0.030, zoomAllow * 0.14),
                std::min(0.030, zoomAllow * 0.14)
            };

            for (int c = 0; c < activeDofs; ++c) {
                // Gimbal Roll Smoothing: give Z-axis horizon roll (c == 2) firmer smoothing
                // across all rotational modes so horizons stay level like a 3-axis gimbal!
                double chanSmooth = smooth;
                if (c == 2 && activeDofs >= 3) {
                    const double rollBoost = (settings.mode == StabilizeMode::TranslationHorizon) ? 0.25 : 0.18;
                    chanSmooth = std::min(1.0, smooth * 1.35 + rollBoost);
                }
                if (settings.solver == PathSolverType::CinematicL1) {
                    smoothTraj[c] = smoothChannelL1IRLS(rawTraj[c], chanSmooth, channelEpsScale[c],
                                                        corridorMaxDelta[c]);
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

        // Optional CMOS Rolling Shutter ("Jello") Dewarp matrix S_rs[i]:
        // Compensates linear top-to-bottom scanline skew from fast horizontal/vertical camera velocity.
        // Composing S_rs directly into invCorrNorm makes rolling shutter dewarp 100% zero-cost
        // on CUDA, Vulkan, OpenGL, and CPU, AND automatically included in Auto-Zoom containment!
        const double rsStrength = std::clamp(settings.rollingShutter, 0.0, 1.0) * strength;
        std::vector<cv::Matx33d> rsMats(n, cv::Matx33d::eye());
        if (rsStrength > 1e-4 && n >= 2) {
            std::vector<double> vxRaw(n, 0.0), vyRaw(n, 0.0);
            for (int i = 0; i < n; ++i) {
                const int i0 = std::max(0, i - 1);
                const int i1 = std::min(n - 1, i + 1);
                const double dt = static_cast<double>(std::max(1, i1 - i0));
                vxRaw[i] = (rawTraj[0][i1] - rawTraj[0][i0]) / dt;
                vyRaw[i] = (rawTraj[1][i1] - rawTraj[1][i0]) / dt;
            }
            const double invFullH = 1.0 / std::max(1e-4, 2.0 * dims.halfH);
            const double maxRsX = 0.14 * dims.halfW;
            const double maxRsY = 0.10 * dims.halfH;
            for (int i = 0; i < n; ++i) {
                const int im = std::max(0, i - 1);
                const int ip = std::min(n - 1, i + 1);
                // 3-tap temporal smooth prevents single-frame noise jitter on scanline shear
                const double vx = 0.25 * vxRaw[im] + 0.50 * vxRaw[i] + 0.25 * vxRaw[ip];
                const double vy = 0.25 * vyRaw[im] + 0.50 * vyRaw[i] + 0.25 * vyRaw[ip];
                const double rsX = std::clamp(vx * rsStrength, -maxRsX, maxRsX);
                const double rsY = std::clamp(vy * rsStrength, -maxRsY, maxRsY);
                rsMats[i] = cv::Matx33d(
                    1.0, rsX * invFullH, 0.0,
                    0.0, 1.0 + rsY * invFullH, 0.0,
                    0.0, 0.0, 1.0
                );
            }
        }

        // 2.5 Joint 2D Feasible-Corridor Refit (when Auto-Zoom is active):
        // Eliminates micro-jitter bleed-through on shaky pans!
        // Instead of relying heavily on Step 3's raw alpha-blending (which mixes (1 - alpha) of
        // raw handheld shake back into the output whenever multi-DOF corrections exceed maxAllowedZoom),
        // we iteratively bend `smoothTraj` via a stiff 2nd/3rd-derivative spline into the exact 2D
        // Crop Ratio box. The stiff spline follows the low-frequency pan trend cleanly while
        // crushing high-frequency hand shake so alpha stays near 1.0!
        if (settings.zoomMode != ZoomMode::Off && strength > 1e-5 && n >= 6) {
            const double refitBudget = std::max(1.015, maxAllowedZoom * 0.985);
            const int kOuterRefits = 6;
            for (int pass = 0; pass < kOuterRefits; ++pass) {
                std::vector<double> violW(n, 0.0);
                std::array<std::vector<double>, 8> targets;
                for (int c = 0; c < activeDofs; ++c) {
                    targets[c] = smoothTraj[c];
                }

                int exceedCount = 0;
                const double passGain = 32.0 * std::pow(1.75, static_cast<double>(pass));

                for (int i = 0; i < n; ++i) {
                    Vec8d negDelta;
                    for (int c = 0; c < 8; ++c) {
                        negDelta[c] = -(smoothTraj[c][i] - rawTraj[c][i]) * strength;
                    }
                    cv::Matx33d invC = normalizeH22(rsMats[i] * matExp3x3(vec8ToSl3(negDelta)));

                    if (!isCorrectionWithinZoomBudget(invC, dims.halfW, dims.halfH, refitBudget, borderSafetyNorm)) {
                        ++exceedCount;
                        double lo = 0.0, hi = 1.0;
                        for (int it = 0; it < 12; ++it) {
                            double mid = 0.5 * (lo + hi);
                            Vec8d scNeg;
                            for (int c = 0; c < 8; ++c) scNeg[c] = negDelta[c] * mid;
                            cv::Matx33d rsBlend = cv::Matx33d::eye() + (rsMats[i] - cv::Matx33d::eye()) * mid;
                            cv::Matx33d invMid = normalizeH22(rsBlend * matExp3x3(vec8ToSl3(scNeg)));
                            if (isCorrectionWithinZoomBudget(invMid, dims.halfW, dims.halfH, refitBudget, borderSafetyNorm)) {
                                lo = mid;
                            } else {
                                hi = mid;
                            }
                        }
                        const double shortfall = std::max(0.02, 1.0 - lo);
                        violW[i] = passGain * shortfall;
                        for (int c = 0; c < activeDofs; ++c) {
                            targets[c][i] = rawTraj[c][i] + lo * (smoothTraj[c][i] - rawTraj[c][i]);
                        }
                    }
                }

                if (exceedCount == 0) {
                    break;
                }

                for (int c = 0; c < activeDofs; ++c) {
                    smoothTraj[c] = refitChannelToFeasibleCorridor(
                        smoothTraj[c], targets[c], violW, channelEpsScale[c], settings.cameraLock);
                }
            }

            // Recompute tangent-space corrections from the refined smooth trajectory
            for (int i = 0; i < n; ++i) {
                deltaQ[i].fill(0.0);
                for (int c = 0; c < activeDofs; ++c) {
                    deltaQ[i][c] = (smoothTraj[c][i] - rawTraj[c][i]) * strength;
                }
            }
        }

        // 2.6 Smooth scale-correction slew guard (prevents rapid zoom pumping / visual frame-rewind)
        if (activeDofs >= 4 && n >= 5) {
            std::vector<double> scCorr(n, 0.0);
            for (int i = 0; i < n; ++i) scCorr[i] = deltaQ[i][3];
            // 5-tap zero-phase binomial smooth on scale correction alone eliminates 1-frame zoom chatter
            // without touching X/Y translation or horizon roll cancellation!
            for (int pass = 0; pass < 2; ++pass) {
                std::vector<double> tmp = scCorr;
                for (int i = 0; i < n; ++i) {
                    const double s_m2 = scCorr[std::max(0, i - 2)];
                    const double s_m1 = scCorr[std::max(0, i - 1)];
                    const double s_0  = scCorr[i];
                    const double s_p1 = scCorr[std::min(n - 1, i + 1)];
                    const double s_p2 = scCorr[std::min(n - 1, i + 2)];
                    tmp[i] = 0.0625 * (s_m2 + 4.0 * s_m1 + 6.0 * s_0 + 4.0 * s_p1 + s_p2);
                }
                scCorr.swap(tmp);
            }
            for (int i = 0; i < n; ++i) deltaQ[i][3] = scCorr[i];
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
                cv::Matx33d invC = normalizeH22(rsMats[i] * matExp3x3(vec8ToSl3(negDelta)));

                if (!isCorrectionWithinZoomBudget(invC, dims.halfW, dims.halfH, maxAllowedZoom, borderSafetyNorm)) {
                    anyExceeded = true;
                    // Binary search for largest alpha in [0, 1] such that BOTH border containment
                    // AND effective visual magnification stay strictly <= maxAllowedZoom!
                    double lo = 0.0, hi = 1.0;
                    for (int it = 0; it < 16; ++it) {
                        double mid = 0.5 * (lo + hi);
                        Vec8d scaledNeg;
                        for (int c = 0; c < 8; ++c) scaledNeg[c] = -deltaQ[i][c] * mid;
                        cv::Matx33d rsBlend = cv::Matx33d::eye() + (rsMats[i] - cv::Matx33d::eye()) * mid;
                        cv::Matx33d invMid = normalizeH22(rsBlend * matExp3x3(vec8ToSl3(scaledNeg)));
                        if (isCorrectionWithinZoomBudget(invMid, dims.halfW, dims.halfH, maxAllowedZoom, borderSafetyNorm)) {
                            lo = mid;
                        } else {
                            hi = mid;
                        }
                    }
                    rawAlpha[i] = lo;
                }
            }

            if (anyExceeded) {
                alpha = buildSmoothLowerEnvelope(rawAlpha, std::min(18, std::max(3, n / 6)));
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
            cv::Matx33d rsBlend = cv::Matx33d::eye() + (rsMats[i] - cv::Matx33d::eye()) * alpha[i];
            invCorrs[i] = normalizeH22(rsBlend * matExp3x3(vec8ToSl3(negDelta)));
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

            const double effMag = computeEffectiveMagnification(invCorrs[i], dims.halfW, dims.halfH, sf.appliedZoom);
            if (std::max(sf.appliedZoom, effMag) > result.maxAppliedZoom) {
                result.maxAppliedZoom = std::max(sf.appliedZoom, effMag);
            }
            result.frames[sf.frame] = sf;
        }
    }

    return result;
}

} // namespace lfstab
