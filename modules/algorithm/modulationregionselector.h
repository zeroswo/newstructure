#ifndef MODULATIONREGIONSELECTOR_H
#define MODULATIONREGIONSELECTOR_H

#include "threefrequencyfourstepreconstructor.h"

#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <cmath>
#include <string>

namespace modulation_region {

// Filter the 8-connected components by area, then enclose the survivors.
inline cv::Rect retainedEightConnectedBounds(const cv::Mat& mask, double minimumRelativeSize)
{
    cv::Mat labels, stats, centroids;
    const int count = cv::connectedComponentsWithStats(mask, labels, stats, centroids,
                                                       8, CV_32S, cv::CCL_GRANA);
    int largestArea = 0;
    for (int i = 1; i < count; ++i) {
        largestArea = std::max(largestArea, stats.at<int>(i, cv::CC_STAT_AREA));
    }

    const double minimumArea = largestArea * minimumRelativeSize;
    cv::Rect combined;
    for (int i = 1; i < count; ++i) {
        const int* component = stats.ptr<int>(i);
        if (component[cv::CC_STAT_AREA] >= minimumArea) {
            combined |= cv::Rect(component[cv::CC_STAT_LEFT], component[cv::CC_STAT_TOP],
                                 component[cv::CC_STAT_WIDTH], component[cv::CC_STAT_HEIGHT]);
        }
    }
    return combined;
}

template<typename Pixel>
inline cv::Rect frequencyBounds(
    const ThreeFrequencyFourStepImages::PhaseGroup& images,
    const cv::Rect& manualRegion, double threshold, double minimumRelativeSize)
{
    cv::Mat mask(manualRegion.height, manualRegion.width, CV_8UC1);
    const double minimumSquaredAmplitude = 4.0 * threshold * threshold;
    for (int y = 0; y < manualRegion.height; ++y) {
        unsigned char* output = mask.ptr<unsigned char>(y);
        const Pixel* i0 = images[0].ptr<Pixel>(manualRegion.y + y) + manualRegion.x;
        const Pixel* i1 = images[1].ptr<Pixel>(manualRegion.y + y) + manualRegion.x;
        const Pixel* i2 = images[2].ptr<Pixel>(manualRegion.y + y) + manualRegion.x;
        const Pixel* i3 = images[3].ptr<Pixel>(manualRegion.y + y) + manualRegion.x;
        for (int x = 0; x < manualRegion.width; ++x) {
            const double c = static_cast<int>(i0[x]) - static_cast<int>(i2[x]);
            const double s = static_cast<int>(i3[x]) - static_cast<int>(i1[x]);
            output[x] = c * c + s * s >= minimumSquaredAmplitude;
        }
    }
    cv::Rect bounds = retainedEightConnectedBounds(mask, minimumRelativeSize);
    if (!bounds.empty()) {
        bounds.x += manualRegion.x;
        bounds.y += manualRegion.y;
    }
    return bounds;
}

// Each frequency is segmented inside the original manual ROI, independently of
// previous intersections. Disabled directions contribute the full manual ROI.
inline bool selectCalculationRegion(
    const std::array<ThreeFrequencyFourStepImages::DirectionGroup, 2>& images,
    const cv::Rect& manualRegion,
    const std::array<ThreeFrequencyFourStepDirectionOptions, 2>& options,
    int directionCount, const std::string& cameraName,
    cv::Rect* result, std::string* errorMessage)
{
    const auto fail = [&](const std::string& message) {
        if (errorMessage != nullptr) {
            *errorMessage = cameraName + message;
        }
        return false;
    };
    if (result == nullptr || manualRegion.empty()
        || directionCount < 1 || directionCount > 2) {
        return fail("：计算区域参数无效。");
    }
    cv::Rect common = manualRegion;
    for (int direction = 0; direction < directionCount; ++direction) {
        const auto& option = options[direction];
        if (!option.enableModulationRegionSelection) {
            continue;
        }
        const std::string name = direction == 0 ? " X方向" : " Y方向";
        if (!std::isfinite(option.modulationRegionThreshold)
            || option.modulationRegionThreshold < 0.0) {
            return fail(name + "：区域调制度阈值必须是非负有限值。");
        }
        if (!std::isfinite(option.minimumComponentRelativeSize)
            || option.minimumComponentRelativeSize < 0.0 || option.minimumComponentRelativeSize > 1.0) {
            return fail(name + "：连通域最小相对点数比例必须在[0,1]内。");
        }
        cv::Rect directionRegion = manualRegion;
        for (int frequency = 0; frequency < 3; ++frequency) {
            const auto& group = images[direction][frequency];
            for (const cv::Mat& image : group) {
                if (image.empty() || image.channels() != 1
                    || (image.depth() != CV_8U && image.depth() != CV_16U)
                    || image.type() != group[0].type()
                    || image.size() != group[0].size()
                    || (manualRegion & cv::Rect(0, 0, image.cols, image.rows))
                        != manualRegion) {
                    return fail(name + "：区域选择的四步图像或手动ROI无效。");
                }
            }
            const cv::Rect bounds = group[0].depth() == CV_8U
                ? frequencyBounds<unsigned char>(group, manualRegion,
                                                  option.modulationRegionThreshold, option.minimumComponentRelativeSize)
                : frequencyBounds<std::uint16_t>(group, manualRegion,
                                                 option.modulationRegionThreshold, option.minimumComponentRelativeSize);
            if (bounds.empty()) {
                return fail(name + " T" + std::to_string(frequency + 1)
                    + "：手动ROI内没有通过调制度阈值的点，停止计算。");
            }
            directionRegion &= bounds;
        }
        if (directionRegion.empty()) {
            return fail(name + "：三个频率保留连通域的共同外接矩形交集为空，停止计算。");
        }
        common &= directionRegion;
    }
    if (common.empty()) {
        return fail("：X/Y方向计算矩形交集为空，停止计算。");
    }
    *result = common;
    return true;
}

} // namespace modulation_region

#endif // MODULATIONREGIONSELECTOR_H
