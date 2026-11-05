#ifndef WRAPPEDPHASEINPUT_H
#define WRAPPEDPHASEINPUT_H

#include <opencv2/core.hpp>
#include <algorithm>
#include <cmath>
#include <limits>
#include <string>

namespace wrapped_phase_input {
constexpr double twoPi = 6.28318530717958647692;

inline bool floatingImage(const cv::Mat& phase)
{
    return !phase.empty() && phase.channels() == 1
        && (phase.depth() == CV_32F || phase.depth() == CV_64F);
}

inline bool fail(std::string* error, const char* message)
{
    if (error) *error = message;
    return false;
}

template<typename Pixel>
inline bool scanRectangle(const cv::Mat& phase, cv::Rect* region, std::string* error)
{
    int minimumX = phase.cols;
    int minimumY = phase.rows;
    int maximumX = -1;
    int maximumY = -1;
    std::size_t finiteCount = 0;
    // The representable 2*pi endpoint is accepted and normalized during packing.
    const Pixel upper = static_cast<Pixel>(twoPi);
    for (int y = 0; y < phase.rows; ++y) {
        const Pixel* row = phase.ptr<Pixel>(y);
        for (int x = 0; x < phase.cols; ++x) {
            const Pixel value = row[x];
            if (std::isnan(value)) {
                continue;
            }
            if (!std::isfinite(value) || value < 0 || value > upper) {
                return fail(error, "有效相位须在[0, 2π]弧度内，不能含Inf或越界值。");
            }
            ++finiteCount;
            minimumX = std::min(minimumX, x);
            maximumX = std::max(maximumX, x);
            minimumY = std::min(minimumY, y);
            maximumY = std::max(maximumY, y);
        }
    }
    if (finiteCount == 0) {
        return fail(error, "包裹相位全为NaN，没有有效矩形ROI。");
    }
    const cv::Rect bounds(minimumX, minimumY,
                          maximumX - minimumX + 1, maximumY - minimumY + 1);
    // Every finite pixel lies in bounds. Equal area therefore proves there
    // are no NaN holes, without scanning the rectangle a second time.
    if (finiteCount != static_cast<std::size_t>(bounds.width) * bounds.height) {
        return fail(error, "有效像素必须构成完整矩形ROI，矩形内部不能有NaN空洞。");
    }
    if (region) {
        *region = bounds;
    }
    return true;
}

inline bool inferRegion(const cv::Mat& phase, cv::Rect* region, std::string* error = nullptr)
{
    if (!floatingImage(phase)) return fail(error, "包裹相位必须是单通道float32/float64弧度图。");
    return phase.depth() == CV_32F ? scanRectangle<float>(phase, region, error)
                                  : scanRectangle<double>(phase, region, error);
}

inline bool valid(const cv::Mat& phase) { return inferRegion(phase, nullptr); }

// Validate each file's rectangular mask before intersecting the participating
// frequencies/directions with the optional manual ROI. Coordinates stay global.
template<typename Camera>
inline bool commonRegion(const Camera& images, int directionCount,
                         const cv::Rect& requested, cv::Rect* region, std::string* error)
{
    cv::Rect common(0, 0, images[0][0][0].cols, images[0][0][0].rows);
    for (int direction = 0; direction < directionCount; ++direction) {
        for (const auto& frequencyImages : images[direction]) {
            cv::Rect rectangle;
            if (!inferRegion(frequencyImages[0], &rectangle, error)) {
                return false;
            }
            common &= rectangle;
        }
    }
    if (requested.width > 0 && requested.height > 0) common &= requested;
    if (common.empty()) return fail(error, "三频/双方向TIFF标记ROI与手动ROI没有共同有效矩形。");
    *region = common;
    return true;
}
} // namespace wrapped_phase_input
#endif
