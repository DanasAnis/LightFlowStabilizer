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
                                            const AnalysisConfig& cfg) {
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

    // Reprojection threshold in normalized units (~2.2 px in proxy space)
    const double ransacThreshNorm = 2.2 / dims.sNorm;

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

        // Check for a large static background cluster among rejected outliers
        const double mag1 = std::hypot(tx, ty) + std::abs(std::log(std::max(1e-3, scale))) * 0.75;
        if (!simInliers.empty() && mag1 > 0.015) {
            std::vector<cv::Point2f> outPrev, outCurr;
            outPrev.reserve(normPrev.size());
            outCurr.reserve(normCurr.size());
            for (size_t i = 0; i < normPrev.size(); ++i) {
                if (!simInliers.at<uchar>(static_cast<int>(i))) {
                    outPrev.push_back(normPrev[i]);
                    outCurr.push_back(normCurr[i]);
                }
            }
            if (outPrev.size() >= 24) {
                cv::Mat inl2;
                cv::Mat aff2 = cv::estimateAffinePartial2D(
                    outPrev, outCurr, inl2,
                    cv::RANSAC, ransacThreshNorm, 1200, 0.99, 10
                );
                if (!aff2.empty() && !inl2.empty()) {
                    const int cnt2 = cv::countNonZero(inl2);
                    const double a2 = aff2.at<double>(0, 0);
                    const double b2 = aff2.at<double>(1, 0);
                    const double tx2 = aff2.at<double>(0, 2);
                    const double ty2 = aff2.at<double>(1, 2);
                    const double s2 = std::hypot(a2, b2);
                    const double ang2 = std::atan2(b2, a2);
                    const double mag2 = std::hypot(tx2, ty2) + std::abs(std::log(std::max(1e-3, s2))) * 0.75;

                    int qMask2 = 0;
                    for (size_t i = 0; i < outPrev.size(); ++i) {
                        if (inl2.at<uchar>(static_cast<int>(i))) {
                            int q = (outPrev[i].x >= 0.0f ? 1 : 0) | (outPrev[i].y >= 0.0f ? 2 : 0);
                            qMask2 |= (1 << q);
                        }
                    }
                    const int qCnt2 = ((qMask2 & 1) ? 1 : 0) + ((qMask2 & 2) ? 1 : 0) +
                                      ((qMask2 & 4) ? 1 : 0) + ((qMask2 & 8) ? 1 : 0);

                    if (cnt2 >= 20 && cnt2 * 4 >= cnt1 && qCnt2 >= 2 &&
                        s2 > 0.85 && s2 < 1.18 && std::abs(ang2) < 0.3 &&
                        mag2 < 0.35 * mag1) {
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

    // Final scene-cut check if coherent tracked matches collapsed
    // Normal handheld frames maintain 40%-95% inlier ratio; hard scene cuts drop below ~8%-15%.
    if (bestInliers < 12 ||
        out.inlierRatio < 0.08f ||
        (out.inlierRatio < 0.16f && frameMad > 0.14)) {
        out.flags |= FrameStepMotion::kFlagCut;
        out.H_persp = cv::Matx33d::eye();
        out.simDx = out.simDy = out.simAngle = out.simLogScale = 0.0;
        out.transDx = out.transDy = 0.0;
    }

    return out;
}

} // namespace lfstab
