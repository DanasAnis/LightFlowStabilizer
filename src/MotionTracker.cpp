#include "MotionTracker.h"

#include <opencv2/calib3d.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/video/tracking.hpp>

#include <algorithm>
#include <cmath>
#include <numeric>
#include <vector>

namespace lfstab {

namespace {

double computeMedian(std::vector<double>& v) {
    if (v.empty()) return 0.0;
    size_t mid = v.size() / 2;
    std::nth_element(v.begin(), v.begin() + mid, v.end());
    double m = v[mid];
    if ((v.size() & 1) == 0 && mid > 0) {
        double m2 = *std::max_element(v.begin(), v.begin() + mid);
        return 0.5 * (m + m2);
    }
    return m;
}

// Compute robust Huber-IRLS 2D translation estimate in normalized coords
void estimateRobustTranslation(const std::vector<cv::Point2f>& p0,
                               const std::vector<cv::Point2f>& p1,
                               double& outDx, double& outDy,
                               int& outInliers) {
    const size_t n = p0.size();
    if (n == 0) {
        outDx = 0.0;
        outDy = 0.0;
        outInliers = 0;
        return;
    }
    std::vector<double> dxs(n), dys(n);
    for (size_t i = 0; i < n; ++i) {
        dxs[i] = static_cast<double>(p1[i].x - p0[i].x);
        dys[i] = static_cast<double>(p1[i].y - p0[i].y);
    }
    std::vector<double> tmpX = dxs, tmpY = dys;
    double mx = computeMedian(tmpX);
    double my = computeMedian(tmpY);

    // Compute MAD for adaptive Huber threshold
    std::vector<double> dists(n);
    for (size_t i = 0; i < n; ++i) {
        dists[i] = std::hypot(dxs[i] - mx, dys[i] - my);
    }
    std::vector<double> tmpD = dists;
    double mad = std::max(0.002, computeMedian(tmpD) * 1.4826);
    double thresh = std::max(0.004, 2.5 * mad);

    // 4 iterations of Huber IRLS
    double tx = mx, ty = my;
    for (int it = 0; it < 4; ++it) {
        double wSum = 0.0, sx = 0.0, sy = 0.0;
        for (size_t i = 0; i < n; ++i) {
            double r = std::hypot(dxs[i] - tx, dys[i] - ty);
            double w = (r <= thresh) ? 1.0 : (thresh / std::max(1e-9, r));
            // Hard Tukey-like cutoff for extreme outliers (> 5*thresh)
            if (r > 5.0 * thresh) w = 0.0;
            sx += w * dxs[i];
            sy += w * dys[i];
            wSum += w;
        }
        if (wSum > 1e-9) {
            tx = sx / wSum;
            ty = sy / wSum;
        }
    }

    int inliers = 0;
    for (size_t i = 0; i < n; ++i) {
        if (std::hypot(dxs[i] - tx, dys[i] - ty) <= std::max(0.008, 3.0 * mad)) {
            ++inliers;
        }
    }
    outDx = tx;
    outDy = ty;
    outInliers = inliers;
}

double computeFrameMAD(const cv::Mat& a, const cv::Mat& b) {
    cv::Mat sa, sb;
    cv::resize(a, sa, cv::Size(32, 18), 0, 0, cv::INTER_AREA);
    cv::resize(b, sb, cv::Size(32, 18), 0, 0, cv::INTER_AREA);
    cv::Mat diff;
    cv::absdiff(sa, sb, diff);
    return cv::mean(diff)[0] / 255.0;
}

void detectBucketedFeatures(const cv::Mat& gray,
                            const AnalysisConfig& cfg,
                            double qualityLevel,
                            std::vector<cv::Point2f>& outPts) {
    outPts.clear();
    const int cols = std::max(2, cfg.gridCols);
    const int rows = std::max(2, cfg.gridRows);
    const int cellW = gray.cols / cols;
    const int cellH = gray.rows / rows;
    if (cellW < 16 || cellH < 16) return;

    const double maskFrac = std::clamp(cfg.centerMask, 0.0, 0.7);
    const float mMinX = gray.cols * (0.5f - static_cast<float>(maskFrac) * 0.5f);
    const float mMaxX = gray.cols * (0.5f + static_cast<float>(maskFrac) * 0.5f);
    const float mMinY = gray.rows * (0.5f - static_cast<float>(maskFrac) * 0.5f);
    const float mMaxY = gray.rows * (0.5f + static_cast<float>(maskFrac) * 0.5f);

    const double minDist = std::max(6.0, std::min(cellW, cellH) / 6.5);
    const int totalCells = cols * rows;
    std::vector<std::vector<cv::Point2f>> perCell(static_cast<size_t>(totalCells));

    cv::parallel_for_(cv::Range(0, totalCells), [&](const cv::Range& range) {
        std::vector<cv::Point2f> cellPts;
        for (int idx = range.start; idx < range.end; ++idx) {
            const int r = idx / cols;
            const int c = idx % cols;
            const int y0 = r * cellH;
            const int h = (r == rows - 1) ? (gray.rows - y0) : cellH;
            const int x0 = c * cellW;
            const int w = (c == cols - 1) ? (gray.cols - x0) : cellW;

            cv::Mat roi = gray(cv::Rect(x0, y0, w, h));
            cellPts.clear();
            cv::goodFeaturesToTrack(
                roi, cellPts,
                cfg.maxFeaturesPerCell,
                qualityLevel,
                minDist,
                cv::noArray(),
                3,
                false,
                0.04
            );

            auto& dst = perCell[static_cast<size_t>(idx)];
            dst.reserve(cellPts.size());
            for (const auto& pt : cellPts) {
                float gx = pt.x + static_cast<float>(x0);
                float gy = pt.y + static_cast<float>(y0);
                if (gx < 6.0f || gx > gray.cols - 7.0f || gy < 6.0f || gy > gray.rows - 7.0f) {
                    continue;
                }
                if (maskFrac > 0.01 &&
                    gx >= mMinX && gx <= mMaxX &&
                    gy >= mMinY && gy <= mMaxY) {
                    continue;
                }
                dst.emplace_back(gx, gy);
            }
        }
    });

    outPts.reserve(static_cast<size_t>(totalCells * cfg.maxFeaturesPerCell));
    for (const auto& cell : perCell) {
        outPts.insert(outPts.end(), cell.begin(), cell.end());
    }
}

} // namespace

cv::Mat MotionTracker::buildLumaProxy(const ImageView& view, int targetWidth) {
    if (!view.valid || view.mat.empty() || view.width <= 0 || view.height <= 0) {
        return {};
    }

    const int safeW = std::max(160, std::min(targetWidth, view.width));
    const double scale = static_cast<double>(safeW) / static_cast<double>(view.width);
    const int safeH = std::max(90, static_cast<int>(std::round(view.height * scale)));

    // Direct single-pass parallel area-sampled luma downsample (avoids allocating/resizing
    // a 132 MB 4-channel float intermediate on 4K footage — ~2x faster analysis!).
    // ALWAYS outputs canonical top-down orientation (row 0 = top of screen) regardless of
    // whether the host passed rowBytes > 0 (OFX bottom-up) or rowBytes < 0 (top-down),
    // preventing vertical/rotational shifts if a host flips rowBytes between pause and playback!
    cv::Mat gray(safeH, safeW, CV_8UC1);
    const bool srcIsBottomUp = !view.bottomUp;
    const double xStep = static_cast<double>(view.width) / static_cast<double>(safeW);
    const double yStep = static_cast<double>(view.height) / static_cast<double>(safeH);
    const int tapStepX = std::max(1, static_cast<int>(std::floor(xStep * 0.5)));
    const int tapStepY = std::max(1, static_cast<int>(std::floor(yStep * 0.5)));

    auto mapSrcY = [&](int logicalY) -> int {
        return srcIsBottomUp ? (view.height - 1 - logicalY) : logicalY;
    };

    if (view.bitDepth == 32) {
        cv::parallel_for_(cv::Range(0, safeH), [&](const cv::Range& range) {
            for (int y = range.start; y < range.end; ++y) {
                const int sy0 = std::min(view.height - 1, static_cast<int>(y * yStep));
                const int sy1 = std::min(view.height, std::max(sy0 + 1, static_cast<int>((y + 1) * yStep)));
                uint8_t* dst = gray.ptr<uint8_t>(y);
                for (int x = 0; x < safeW; ++x) {
                    const int sx0 = std::min(view.width - 1, static_cast<int>(x * xStep));
                    const int sx1 = std::min(view.width, std::max(sx0 + 1, static_cast<int>((x + 1) * xStep)));
                    float lumSum = 0.0f;
                    int cnt = 0;
                    for (int sy = sy0; sy < sy1; sy += tapStepY) {
                        const float* row = view.mat.ptr<float>(mapSrcY(sy));
                        for (int sx = sx0; sx < sx1; sx += tapStepX) {
                            const int idx = sx * 4;
                            float r = std::max(0.0f, row[idx + 0]);
                            float g = std::max(0.0f, row[idx + 1]);
                            float b = std::max(0.0f, row[idx + 2]);
                            lumSum += 0.2126f * r + 0.7152f * g + 0.0722f * b;
                            ++cnt;
                        }
                    }
                    float lum = lumSum / static_cast<float>(std::max(1, cnt));
                    if (lum > 1.0f) {
                        lum = 1.0f + (lum - 1.0f) / (1.0f + 0.5f * (lum - 1.0f));
                        lum = std::min(lum, 1.5f) * (1.0f / 1.5f);
                    } else {
                        lum *= (1.0f / 1.5f);
                    }
                    float lifted = std::sqrt(std::clamp(lum, 0.0f, 1.0f));
                    dst[x] = static_cast<uint8_t>(lifted * 255.0f + 0.5f);
                }
            }
        });
    } else if (view.bitDepth == 16) {
        cv::parallel_for_(cv::Range(0, safeH), [&](const cv::Range& range) {
            for (int y = range.start; y < range.end; ++y) {
                const int sy0 = std::min(view.height - 1, static_cast<int>(y * yStep));
                const int sy1 = std::min(view.height, std::max(sy0 + 1, static_cast<int>((y + 1) * yStep)));
                uint8_t* dst = gray.ptr<uint8_t>(y);
                for (int x = 0; x < safeW; ++x) {
                    const int sx0 = std::min(view.width - 1, static_cast<int>(x * xStep));
                    const int sx1 = std::min(view.width, std::max(sx0 + 1, static_cast<int>((x + 1) * xStep)));
                    uint64_t lumSum = 0;
                    uint64_t cnt = 0;
                    for (int sy = sy0; sy < sy1; sy += tapStepY) {
                        const uint16_t* row = view.mat.ptr<uint16_t>(mapSrcY(sy));
                        for (int sx = sx0; sx < sx1; sx += tapStepX) {
                            const int idx = sx * 4;
                            lumSum += (54u * row[idx + 0] + 183u * row[idx + 1] + 19u * row[idx + 2]) >> 8;
                            ++cnt;
                        }
                    }
                    dst[x] = static_cast<uint8_t>((lumSum / std::max<uint64_t>(1, cnt)) >> 8);
                }
            }
        });
    } else {
        cv::parallel_for_(cv::Range(0, safeH), [&](const cv::Range& range) {
            for (int y = range.start; y < range.end; ++y) {
                const int sy0 = std::min(view.height - 1, static_cast<int>(y * yStep));
                const int sy1 = std::min(view.height, std::max(sy0 + 1, static_cast<int>((y + 1) * yStep)));
                uint8_t* dst = gray.ptr<uint8_t>(y);
                for (int x = 0; x < safeW; ++x) {
                    const int sx0 = std::min(view.width - 1, static_cast<int>(x * xStep));
                    const int sx1 = std::min(view.width, std::max(sx0 + 1, static_cast<int>((x + 1) * xStep)));
                    uint32_t lumSum = 0;
                    uint32_t cnt = 0;
                    for (int sy = sy0; sy < sy1; sy += tapStepY) {
                        const uint8_t* row = view.mat.ptr<uint8_t>(mapSrcY(sy));
                        for (int sx = sx0; sx < sx1; sx += tapStepX) {
                            const int idx = sx * 4;
                            lumSum += (54u * row[idx + 0] + 183u * row[idx + 1] + 19u * row[idx + 2]) >> 8;
                            ++cnt;
                        }
                    }
                    dst[x] = static_cast<uint8_t>(lumSum / std::max<uint32_t>(1, cnt));
                }
            }
        });
    }

    // Apply mild CLAHE so flat Log / low-contrast shots track just as solidly as graded footage
    cv::Mat enhanced;
    auto clahe = cv::createCLAHE(2.0, cv::Size(8, 8));
    clahe->apply(gray, enhanced);
    return enhanced;
}

uint64_t MotionTracker::computeProxyHash(const cv::Mat& gray) {
    if (gray.empty()) return 0;
    uint64_t h = 14695981039346656037ULL;
    const int stepY = std::max(1, gray.rows / 24);
    const int stepX = std::max(1, gray.cols / 32);
    for (int y = stepY / 2; y < gray.rows; y += stepY) {
        const uint8_t* row = gray.ptr<uint8_t>(y);
        for (int x = stepX / 2; x < gray.cols; x += stepX) {
            h ^= static_cast<uint64_t>(row[x]);
            h *= 1099511628211ULL;
        }
    }
    return h;
}

FrameStepMotion MotionTracker::estimateStep(const cv::Mat& prevGray,
                                            const cv::Mat& currGray,
                                            int frameIndex,
                                            const AnalysisConfig& cfg,
                                            const FrameStepMotion* prevStep) {
    FrameStepMotion out;
    out.frame = frameIndex;

    if (prevGray.empty() || currGray.empty() || prevGray.size() != currGray.size()) {
        return out;
    }

    const int w = prevGray.cols;
    const int h = prevGray.rows;
    const NormDims dims = NormDims::fromSize(w, h);

    // 1. Spatially bucketed feature detection (guaranteed full-frame coverage)
    std::vector<cv::Point2f> prevPts;
    detectBucketedFeatures(prevGray, cfg, 0.01, prevPts);
    if (prevPts.size() < 40) {
        detectBucketedFeatures(prevGray, cfg, 0.002, prevPts);
    }
    if (prevPts.size() < 12) {
        out.flags |= FrameStepMotion::kFlagCut;
        out.inlierRatio = 0.0f;
        return out;
    }

    // 2. Bidirectional Pyramidal Lucas-Kanade Optical Flow
    std::vector<cv::Point2f> currPts, backPts;
    std::vector<uchar> fwdStatus, bwdStatus;
    std::vector<float> fwdErr, bwdErr;

    const cv::Size winSize(21, 21);
    const int maxLevel = 4;
    const cv::TermCriteria termCrit(cv::TermCriteria::COUNT + cv::TermCriteria::EPS, 30, 0.01);

    cv::calcOpticalFlowPyrLK(prevGray, currGray, prevPts, currPts, fwdStatus, fwdErr, winSize, maxLevel, termCrit);

    // Initialize backward track from forward result
    backPts = prevPts;
    cv::calcOpticalFlowPyrLK(currGray, prevGray, currPts, backPts, bwdStatus, bwdErr, winSize, maxLevel, termCrit,
                             cv::OPTFLOW_USE_INITIAL_FLOW);

    // Filter with strict Forward-Backward consistency check (eliminates occlusions & blur drift)
    std::vector<cv::Point2f> normPrev, normCurr;
    normPrev.reserve(prevPts.size());
    normCurr.reserve(prevPts.size());

    const float fbMaxErrPx = 1.25f;
    for (size_t i = 0; i < prevPts.size(); ++i) {
        if (!fwdStatus[i] || !bwdStatus[i]) continue;
        if (fwdErr[i] > 28.0f || bwdErr[i] > 28.0f) continue;
        const auto& p0 = prevPts[i];
        const auto& p1 = currPts[i];
        const auto& pb = backPts[i];
        if (!std::isfinite(p1.x) || !std::isfinite(p1.y) || !std::isfinite(pb.x) || !std::isfinite(pb.y)) continue;
        if (p1.x < 1.0f || p1.x >= w - 1.0f || p1.y < 1.0f || p1.y >= h - 1.0f) continue;

        float fbErr = std::hypot(p0.x - pb.x, p0.y - pb.y);
        if (fbErr > fbMaxErrPx) continue;

        // Convert immediately to centered normalized coords [-1, 1] x [-a, a]
        normPrev.emplace_back(
            static_cast<float>((p0.x - dims.cx) / dims.sNorm),
            static_cast<float>((p0.y - dims.cy) / dims.sNorm)
        );
        normCurr.emplace_back(
            static_cast<float>((p1.x - dims.cx) / dims.sNorm),
            static_cast<float>((p1.y - dims.cy) / dims.sNorm)
        );
    }

    const size_t nGood = normPrev.size();
    const double frameMad = computeFrameMAD(prevGray, currGray);

    if (nGood < 12 || (frameMad > 0.38 && nGood < prevPts.size() / 4)) {
        out.flags |= FrameStepMotion::kFlagCut;
        out.inlierRatio = 0.0f;
        out.inlierCount = 0;
        return out;
    }

    // Tight reprojection threshold in normalized units (~1.5 px in proxy space) so slow-moving
    // horizontal foreground edges (e.g. distant passing train cars/traffic) cannot contaminate tx
    const double ransacThreshNorm = 1.5 / dims.sNorm;

    // 3. Estimate 2-DOF Translation (Huber IRLS)
    int transInliers = 0;
    estimateRobustTranslation(normPrev, normCurr, out.transDx, out.transDy, transInliers);

    // 4. Estimate 4-DOF Similarity (Translation + Rotation + Scale) via RANSAC + LM refinement
    // With 2-Pass Background-Preferred Foreground Rejection:
    // If a large moving foreground object (e.g. passing train, bus, or person) captures the primary
    // RANSAC model with high motion while the remaining static background forms a coherent low-motion
    // cluster across multiple quadrants, lock onto the static background instead!
    cv::Mat simInliers;
    cv::Mat simAff = cv::estimateAffinePartial2D(
        normPrev, normCurr, simInliers,
        cv::RANSAC, ransacThreshNorm, 2000, 0.995, 15
    );

    std::vector<cv::Point2f> bgPrevPts, bgCurrPts;
    bool switchedToBackgroundCluster = false;

    int simInlierCount = 0;
    if (!simAff.empty() && simAff.rows == 2 && simAff.cols == 3) {
        double a = simAff.at<double>(0, 0);
        double b = simAff.at<double>(1, 0);
        double tx = simAff.at<double>(0, 2);
        double ty = simAff.at<double>(1, 2);
        double scale = std::hypot(a, b);
        double angle = std::atan2(b, a);
        int cnt1 = !simInliers.empty() ? cv::countNonZero(simInliers) : 0;

        // Check for a static background cluster among rejected outliers.
        // Combines radial-expansion foreground detection with temporal motion continuity (`prevStep`)
        // so once locked onto the static background, RANSAC never flip-flops frame-by-frame onto
        // a giant passing foreground object (eliminating alternating horizontal sawtooth jitter!).
        const double logS1 = std::log(std::max(1e-3, scale));
        const double absLogS1 = std::abs(logS1);
        const double mag1 = std::hypot(tx, ty) + absLogS1 * 2.5;
        const bool hasPrev = (prevStep != nullptr) && ((prevStep->flags & FrameStepMotion::kFlagCut) == 0);
        const double prevDist1 = hasPrev
            ? (std::hypot(tx - prevStep->simDx, ty - prevStep->simDy) +
               3.0 * std::abs(logS1 - prevStep->simLogScale))
            : 0.0;

        if (!simInliers.empty() && (mag1 > 0.012 || absLogS1 > 0.008 || (hasPrev && prevDist1 > 0.015))) {
            std::vector<cv::Point2f> outPrev, outCurr;
            outPrev.reserve(normPrev.size());
            outCurr.reserve(normCurr.size());
            for (size_t i = 0; i < normPrev.size(); ++i) {
                if (!simInliers.at<uchar>(static_cast<int>(i))) {
                    outPrev.push_back(normPrev[i]);
                    outCurr.push_back(normCurr[i]);
                }
            }
            if (outPrev.size() >= 10) {
                cv::Mat inl2;
                cv::Mat aff2 = cv::estimateAffinePartial2D(
                    outPrev, outCurr, inl2,
                    cv::RANSAC, ransacThreshNorm, 1500, 0.995, 12
                );
                if (!aff2.empty() && !inl2.empty()) {
                    const int cnt2 = cv::countNonZero(inl2);
                    const double a2 = aff2.at<double>(0, 0);
                    const double b2 = aff2.at<double>(1, 0);
                    const double tx2 = aff2.at<double>(0, 2);
                    const double ty2 = aff2.at<double>(1, 2);
                    const double s2 = std::hypot(a2, b2);
                    const double ang2 = std::atan2(b2, a2);
                    const double logS2 = std::log(std::max(1e-3, s2));
                    const double absLogS2 = std::abs(logS2);
                    const double mag2 = std::hypot(tx2, ty2) + absLogS2 * 2.5;
                    const double prevDist2 = hasPrev
                        ? (std::hypot(tx2 - prevStep->simDx, ty2 - prevStep->simDy) +
                           3.0 * std::abs(logS2 - prevStep->simLogScale))
                        : 0.0;

                    int qCounts2[4] = {0, 0, 0, 0};
                    for (size_t i = 0; i < outPrev.size(); ++i) {
                        if (inl2.at<uchar>(static_cast<int>(i))) {
                            const auto& pt = outPrev[i];
                            int q = (pt.x >= 0.0f ? 1 : 0) | (pt.y >= 0.0f ? 2 : 0);
                            ++qCounts2[q];
                        }
                    }
                    // Require >= 5 inliers in a quadrant to count as well-supported for 4-DOF fit
                    // (prevents 1 stray point across an axis from fitting a noisy lever-arm scale/roll!)
                    const int qCnt2 = (qCounts2[0] >= 5 ? 1 : 0) + (qCounts2[1] >= 5 ? 1 : 0) +
                                      (qCounts2[2] >= 5 ? 1 : 0) + (qCounts2[3] >= 5 ? 1 : 0);

                    // Case A (multi-quadrant): Approaching/receding foreground vs calm static background
                    const bool isExpandingFgMulti = (cnt2 >= 14 && cnt2 * 12 >= cnt1 && qCnt2 >= 2 &&
                                                     absLogS1 > 0.010 &&
                                                     absLogS1 > 0.60 * std::abs(angle) &&
                                                     absLogS2 < 0.0055 &&
                                                     absLogS2 < 0.45 * absLogS1 &&
                                                     std::hypot(tx2, ty2) < 0.034 &&
                                                     mag2 < 0.48 * mag1);
                    // Case B (lateral): Fast laterally-moving foreground vs broad static background
                    const bool isLateralFg = (cnt2 >= 20 && cnt2 * 4 >= cnt1 && qCnt2 >= 2 &&
                                              mag1 > 0.015 &&
                                              mag2 < 0.35 * mag1);
                    // Case T (temporal continuity): Cluster 2 stays continuous with previous frame's
                    // background lock while Cluster 1 jumped suddenly onto a moving foreground!
                    const bool isTemporalBgMulti = (hasPrev &&
                                                    cnt2 >= 14 && cnt2 * 12 >= cnt1 && qCnt2 >= 2 &&
                                                    absLogS2 < 0.0055 &&
                                                    std::hypot(tx2, ty2) < 0.034 &&
                                                    prevDist1 > 0.016 &&
                                                    prevDist2 < 0.40 * prevDist1 &&
                                                    mag2 < 0.55 * mag1);

                    if (s2 > 0.85 && s2 < 1.18 && std::abs(ang2) < 0.3 &&
                        (isExpandingFgMulti || isLateralFg || isTemporalBgMulti)) {
                        a = a2; b = b2; tx = tx2; ty = ty2; scale = s2; angle = ang2;
                        cnt1 = cnt2;
                        switchedToBackgroundCluster = true;
                        bgPrevPts.reserve(cnt2);
                        bgCurrPts.reserve(cnt2);
                        for (size_t i = 0; i < outPrev.size(); ++i) {
                            if (inl2.at<uchar>(static_cast<int>(i))) {
                                bgPrevPts.push_back(outPrev[i]);
                                bgCurrPts.push_back(outCurr[i]);
                            }
                        }
                    }
                }

                // Case C (1-quadrant / narrow-strip fallback for extreme occlusion, e.g. 72% locomotive + blown sky):
                // Uses clean zero-zoom rigid translation consensus + spatial span + temporal continuity
                // so a full-height left background strip NEVER flip-flops at borderline expansion rates (0.012-0.018)!
                if (!switchedToBackgroundCluster &&
                    (absLogS1 > 0.010 || (hasPrev && prevDist1 > 0.016 && absLogS1 > 0.007))) {
                    double tbgX = 0.0, tbgY = 0.0;
                    int tbgCnt = 0;
                    estimateRobustTranslation(outPrev, outCurr, tbgX, tbgY, tbgCnt);
                    int tightCnt = 0;
                    float minX = 1e9f, maxX = -1e9f, minY = 1e9f, maxY = -1e9f;
                    const double tightThr = ransacThreshNorm * 1.4;
                    for (size_t i = 0; i < outPrev.size(); ++i) {
                        const double ex = static_cast<double>(outCurr[i].x - outPrev[i].x) - tbgX;
                        const double ey = static_cast<double>(outCurr[i].y - outPrev[i].y) - tbgY;
                        if (std::hypot(ex, ey) <= tightThr) {
                            ++tightCnt;
                            const auto& pt = outPrev[i];
                            if (pt.x < minX) minX = pt.x;
                            if (pt.x > maxX) maxX = pt.x;
                            if (pt.y < minY) minY = pt.y;
                            if (pt.y > maxY) maxY = pt.y;
                        }
                    }
                    const bool hasBgSpan = ((maxX - minX) >= 0.25f * static_cast<float>(dims.halfW)) ||
                                           ((maxY - minY) >= 0.35f * static_cast<float>(dims.halfH));
                    const bool touchesEdge = (minX < -0.55f * static_cast<float>(dims.halfW)) ||
                                             (maxX >  0.55f * static_cast<float>(dims.halfW)) ||
                                             (minY < -0.55f * static_cast<float>(dims.halfH)) ||
                                             (maxY >  0.55f * static_cast<float>(dims.halfH));
                    const double tbgMag = std::hypot(tbgX, tbgY);
                    const double prevDistBg = hasPrev
                        ? (std::hypot(tbgX - prevStep->simDx, tbgY - prevStep->simDy) +
                           3.0 * std::abs(prevStep->simLogScale))
                        : 0.0;
                    const bool radialDominant = (absLogS1 > 0.60 * std::abs(angle));
                    const bool strongExpand = (absLogS1 > 0.012 && radialDominant &&
                                               tbgMag < 0.034 && tbgMag < 0.48 * mag1);
                    const bool temporalHold = (hasPrev && absLogS1 > 0.008 && radialDominant &&
                                               tbgMag < 0.034 &&
                                               prevDist1 > 0.016 &&
                                               prevDistBg < 0.42 * prevDist1 &&
                                               tbgMag < 0.60 * mag1);
                    if (tightCnt >= 10 && tightCnt * 18 >= cnt1 && hasBgSpan && touchesEdge &&
                        (strongExpand || temporalHold)) {
                        a = 1.0; b = 0.0; tx = tbgX; ty = tbgY; scale = 1.0; angle = 0.0;
                        cnt1 = tightCnt;
                        switchedToBackgroundCluster = true;
                    }
                }
            }

            // Case D (Swallowed-Background Recovery via 1-Point RANSAC Zero-Zoom Mode Search):
            // When a giant approaching foreground expands radially (|log(scale)| > 0.010), its
            // predicted motion at one edge can momentarily coincide within ~1px of the static
            // background's shake, causing Pass-1 RANSAC to swallow the background into `simInliers`.
            // Pre-filtering to points that deviate slightly from Pass 1's radial model (`ePass1 > 0.25*thr`)
            // cleanly strips out the locomotive's own interior points (which fit Pass 1 to <0.3px)
            // while retaining swallowed background points so a 1-point rigid-translation RANSAC recovers
            // the exact static background with zero locomotive bias or false single-layer triggers.
            if (!switchedToBackgroundCluster && normPrev.size() >= 30 &&
                (absLogS1 > 0.011 || (hasPrev && absLogS1 > 0.008 && prevDist1 > 0.016))) {
                const double tightThr = ransacThreshNorm * 0.55; // ~0.82 px rigid-translation tolerance
                const double minPass1Dev = ransacThreshNorm * 0.22; // ~0.33 px deviation from Pass-1 warp
                std::vector<size_t> candIdx;
                candIdx.reserve(normPrev.size());
                for (size_t i = 0; i < normPrev.size(); ++i) {
                    const double px = static_cast<double>(normPrev[i].x);
                    const double py = static_cast<double>(normPrev[i].y);
                    const double predX = a * px - b * py + tx;
                    const double predY = b * px + a * py + ty;
                    const double ePass1 = std::hypot(static_cast<double>(normCurr[i].x) - predX,
                                                     static_cast<double>(normCurr[i].y) - predY);
                    if (ePass1 > minPass1Dev) {
                        candIdx.push_back(i);
                    }
                }

                if (candIdx.size() >= 10) {
                    int bestModeCnt = 0;
                    double bestTx = 0.0, bestTy = 0.0;
                    for (size_t k = 0; k < candIdx.size(); ++k) {
                        const size_t idx = candIdx[k];
                        const double cx0 = static_cast<double>(normCurr[idx].x - normPrev[idx].x);
                        const double cy0 = static_cast<double>(normCurr[idx].y - normPrev[idx].y);
                        int cnt = 0;
                        for (size_t j = 0; j < candIdx.size(); ++j) {
                            const size_t jIdx = candIdx[j];
                            const double dx = static_cast<double>(normCurr[jIdx].x - normPrev[jIdx].x) - cx0;
                            const double dy = static_cast<double>(normCurr[jIdx].y - normPrev[jIdx].y) - cy0;
                            if (dx * dx + dy * dy <= tightThr * tightThr) {
                                ++cnt;
                            }
                        }
                        if (cnt > bestModeCnt) {
                            bestModeCnt = cnt;
                            bestTx = cx0;
                            bestTy = cy0;
                        }
                    }

                    if (bestModeCnt >= 10) {
                        // Refine pure translation mean strictly on consensus points that fit rigid
                        // translation strictly better than Pass 1's Similarity model!
                        double sx = 0.0, sy = 0.0;
                        double sumErrRigid = 0.0, sumErrPass1 = 0.0;
                        int tightCnt = 0;
                        float minX = 1e9f, maxX = -1e9f, minY = 1e9f, maxY = -1e9f;
                        for (size_t i = 0; i < normPrev.size(); ++i) {
                            const double px = static_cast<double>(normPrev[i].x);
                            const double py = static_cast<double>(normPrev[i].y);
                            const double vx = static_cast<double>(normCurr[i].x) - px;
                            const double vy = static_cast<double>(normCurr[i].y) - py;
                            const double eRigid = std::hypot(vx - bestTx, vy - bestTy);
                            if (eRigid <= tightThr) {
                                const double predX = a * px - b * py + tx;
                                const double predY = b * px + a * py + ty;
                                const double ePass1 = std::hypot(static_cast<double>(normCurr[i].x) - predX,
                                                                 static_cast<double>(normCurr[i].y) - predY);
                                if (eRigid < ePass1) {
                                    sx += vx; sy += vy;
                                    sumErrRigid += eRigid;
                                    sumErrPass1 += ePass1;
                                    ++tightCnt;
                                    if (normPrev[i].x < minX) minX = normPrev[i].x;
                                    if (normPrev[i].x > maxX) maxX = normPrev[i].x;
                                    if (normPrev[i].y < minY) minY = normPrev[i].y;
                                    if (normPrev[i].y > maxY) maxY = normPrev[i].y;
                                }
                            }
                        }
                        if (tightCnt >= 10 && sumErrRigid < 0.55 * sumErrPass1) {
                            const double tbgX = sx / static_cast<double>(tightCnt);
                            const double tbgY = sy / static_cast<double>(tightCnt);
                            const bool hasBgSpan = ((maxX - minX) >= 0.25f * static_cast<float>(dims.halfW)) ||
                                                   ((maxY - minY) >= 0.35f * static_cast<float>(dims.halfH));
                            const bool touchesEdge = (minX < -0.55f * static_cast<float>(dims.halfW)) ||
                                                     (maxX >  0.55f * static_cast<float>(dims.halfW)) ||
                                                     (minY < -0.55f * static_cast<float>(dims.halfH)) ||
                                                     (maxY >  0.55f * static_cast<float>(dims.halfH));
                            const double tbgMag = std::hypot(tbgX, tbgY);
                            const double prevDistBg = hasPrev
                                ? (std::hypot(tbgX - prevStep->simDx, tbgY - prevStep->simDy) +
                                   3.0 * std::abs(prevStep->simLogScale))
                                : 0.0;
                            const bool radialDominant = (absLogS1 > 0.65 * std::abs(angle));
                            const bool strongCalm = (absLogS1 > 0.012 && radialDominant &&
                                                     tbgMag < 0.034 && tbgMag < 0.48 * mag1);
                            const bool tempCalm   = (hasPrev && absLogS1 > 0.008 && radialDominant &&
                                                     tbgMag < 0.034 &&
                                                     prevDist1 > 0.016 &&
                                                     prevDistBg < 0.45 * prevDist1 &&
                                                     tbgMag < 0.60 * mag1);
                            if (tightCnt * 20 >= cnt1 && hasBgSpan && touchesEdge && (strongCalm || tempCalm)) {
                                a = 1.0; b = 0.0; tx = tbgX; ty = tbgY; scale = 1.0; angle = 0.0;
                                cnt1 = tightCnt;
                                switchedToBackgroundCluster = true;
                            }
                        }
                    }
                }
            }
        }

        if (std::isfinite(scale) && scale > 0.75 && scale < 1.35 &&
            std::isfinite(angle) && std::abs(angle) < 0.6 &&
            std::isfinite(tx) && std::isfinite(ty)) {
            out.simDx = tx;
            out.simDy = ty;
            out.simAngle = angle;
            out.simLogScale = std::log(scale);
            simInlierCount = cnt1;
            // When similarity RANSAC has strong support, its centered (tx, ty) is
            // cleanly decoupled from camera roll and zoom, improving Translation mode accuracy.
            if (simInlierCount >= 16) {
                out.transDx = tx;
                out.transDy = ty;
            }
        } else {
            out.simDx = out.transDx;
            out.simDy = out.transDy;
            simInlierCount = transInliers;
        }
    } else {
        out.simDx = out.transDx;
        out.simDy = out.transDy;
        simInlierCount = transInliers;
    }

    // 5. Estimate 8-DOF Perspective Homography via USAC_MAGSAC
    // If 2-pass clustering locked onto a static background cluster, fit homography on background points only!
    const auto& homPrev = (switchedToBackgroundCluster && bgPrevPts.size() >= 20) ? bgPrevPts : normPrev;
    const auto& homCurr = (switchedToBackgroundCluster && bgCurrPts.size() >= 20) ? bgCurrPts : normCurr;
    bool perspOk = false;
    int perspInlierCount = 0;
    if (homPrev.size() >= 20) {
        cv::Mat homInliers;
        cv::Mat Hmat = cv::findHomography(
            homPrev, homCurr,
            cv::USAC_MAGSAC, ransacThreshNorm * 1.15, homInliers, 2500, 0.995
        );
        if (!Hmat.empty() && Hmat.rows == 3 && Hmat.cols == 3) {
            cv::Matx33d H;
            for (int r = 0; r < 3; ++r) {
                for (int c = 0; c < 3; ++c) {
                    H(r, c) = Hmat.at<double>(r, c);
                }
            }
            H = normalizeH22(H);
            perspInlierCount = !homInliers.empty() ? cv::countNonZero(homInliers) : 0;

            // Verify spatial distribution of homography inliers (need spread across >= 3 quadrants)
            int quadMask = 0;
            if (!homInliers.empty()) {
                for (int i = 0; i < homInliers.rows; ++i) {
                    if (homInliers.at<uchar>(i)) {
                        int q = (homPrev[i].x >= 0.0f ? 1 : 0) | (homPrev[i].y >= 0.0f ? 2 : 0);
                        quadMask |= (1 << q);
                    }
                }
            }
            int quadCount = ((quadMask & 1) ? 1 : 0) + ((quadMask & 2) ? 1 : 0) +
                            ((quadMask & 4) ? 1 : 0) + ((quadMask & 8) ? 1 : 0);

            if (perspInlierCount >= 16 && quadCount >= 3 &&
                isWellConditionedStepH(H, dims.halfW, dims.halfH)) {
                out.H_persp = H;
                perspOk = true;
            }
        }
    }

    if (!perspOk) {
        // Gracefully fall back to clean 4-DOF similarity matrix for Perspective mode on this frame
        out.flags |= FrameStepMotion::kFlagPerspFallback;
        out.H_persp = out.stepMatrixForMode(StabilizeMode::Similarity);
    }

    const int bestInliers = std::max({perspInlierCount, simInlierCount, transInliers});
    out.inlierCount = static_cast<uint16_t>(std::min(bestInliers, 65535));
    out.inlierRatio = static_cast<float>(bestInliers) / static_cast<float>(std::max<size_t>(1, prevPts.size()));

    // Final scene-cut check if coherent tracked matches genuinely collapsed.
    // Guard against false scene cuts during fast motion-blurred whip-pans or giant passing objects
    // (where FB-consistent flow `fbRatio` remains healthy or 2-layer clustering locked onto background,
    // whereas real edit cuts collapse BOTH `fbRatio` and geometric inliers).
    const float fbRatio = static_cast<float>(nGood) / static_cast<float>(std::max<size_t>(1, prevPts.size()));
    if (!switchedToBackgroundCluster &&
        (bestInliers < 10 ||
         (out.inlierRatio < 0.055f && fbRatio < 0.18f) ||
         (out.inlierRatio < 0.09f && frameMad > 0.22))) {
        out.flags |= FrameStepMotion::kFlagCut;
        out.H_persp = cv::Matx33d::eye();
        out.simDx = out.simDy = out.simAngle = out.simLogScale = 0.0;
        out.transDx = out.transDy = 0.0;
    }

    return out;
}

} // namespace lfstab
