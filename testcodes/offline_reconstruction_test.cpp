// Headless reconstruction harness: drives ThreeFrequencyFourStepReconstructor on
// a data directory without the GUI, so regression runs and glass-refraction runs
// can be compared by numbers instead of screenshots.
//
// Usage:
//
//   offline_reconstruction_test <dataDir> <calibration.xml> <dual 0|1>
//                               [xT1 xT2 xT3] [yT1 yT2 yT3]
//
// <dataDir> must contain L/ and R/ with numerically named BMP files; the first
// 12 (single phase) or 24 (dual phase, first Y then X) images of each side are
// used, matching threeFrequencyFourStepInputGroup().
//
// Output is one "key=value" line per field; point-cloud sums are order
// independent so they are stable against the atomic point compaction order.

#include "threefrequencyfourstepreconstructor.h"

#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <string>
#include <vector>

namespace {

constexpr int kImagesPerDirection = 12;

std::vector<std::filesystem::path> listImages(const std::filesystem::path& directory)
{
    std::vector<std::filesystem::path> files;
    if (!std::filesystem::is_directory(directory)) {
        return files;
    }
    for (const auto& entry : std::filesystem::directory_iterator(directory)) {
        if (!entry.is_regular_file()) continue;
        const std::string extension = entry.path().extension().string();
        if (extension == ".bmp" || extension == ".BMP" || extension == ".tif"
            || extension == ".tiff" || extension == ".png") {
            files.push_back(entry.path());
        }
    }
    std::sort(files.begin(), files.end(),
              [](const std::filesystem::path& left, const std::filesystem::path& right) {
                  const std::string a = left.stem().string();
                  const std::string b = right.stem().string();
                  const bool aNumeric = !a.empty()
                      && a.find_first_not_of("0123456789") == std::string::npos;
                  const bool bNumeric = !b.empty()
                      && b.find_first_not_of("0123456789") == std::string::npos;
                  if (aNumeric && bNumeric) {
                      return std::stoll(a) < std::stoll(b);
                  }
                  if (aNumeric != bNumeric) return aNumeric;
                  return a < b;
              });
    return files;
}

cv::Mat readGray(const std::filesystem::path& path)
{
    cv::Mat image = cv::imread(path.string(), cv::IMREAD_UNCHANGED);
    if (image.empty()) {
        return image;
    }
    if (image.channels() > 1) {
        cv::Mat gray;
        cv::cvtColor(image, gray, cv::COLOR_BGR2GRAY);
        image = gray;
    }
    return image;
}

} // namespace

int main(int argc, char** argv)
{
    if (argc < 4) {
        std::printf("usage: %s <dataDir> <calibration.xml> <dual 0|1> "
                    "[xT1 xT2 xT3] [yT1 yT2 yT3]\n", argv[0]);
        return 2;
    }
    const std::filesystem::path dataDirectory(argv[1]);
    const std::string calibrationPath(argv[2]);
    const bool dualPhase = std::atoi(argv[3]) != 0;
    std::array<int, 3> xPeriods{24, 26, 28};
    std::array<int, 3> yPeriods{24, 26, 28};
    for (int index = 0; index < 3 && 4 + index < argc; ++index) {
        xPeriods[index] = std::atoi(argv[4 + index]);
    }
    for (int index = 0; index < 3 && 7 + index < argc; ++index) {
        yPeriods[index] = std::atoi(argv[7 + index]);
    }

    const auto leftFiles = listImages(dataDirectory / "L");
    const auto rightFiles = listImages(dataDirectory / "R");
    const int needed = dualPhase ? 2 * kImagesPerDirection : kImagesPerDirection;
    if (static_cast<int>(leftFiles.size()) < needed
        || static_cast<int>(rightFiles.size()) < needed) {
        std::printf("error=need %d images per side, found L=%zu R=%zu\n", needed,
                    leftFiles.size(), rightFiles.size());
        return 1;
    }

    ThreeFrequencyFourStepImages images;
    const int directionCount = dualPhase ? 2 : 1;
    for (int group = 0; group < directionCount; ++group) {
        const int direction = dualPhase ? 1 - group : 0;
        for (int frequency = 0; frequency < 3; ++frequency) {
            for (int step = 0; step < 4; ++step) {
                const int index = group * kImagesPerDirection + frequency * 4 + step;
                images.left[direction][frequency][step] = readGray(leftFiles[index]);
                images.right[direction][frequency][step] = readGray(rightFiles[index]);
                if (images.left[direction][frequency][step].empty()
                    || images.right[direction][frequency][step].empty()) {
                    std::printf("error=cannot read image index %d\n", index);
                    return 1;
                }
            }
        }
    }

    ThreeFrequencyFourStepOptions options;
    options.matchingMode = dualPhase ? ThreeFrequencyFourStepMatchingMode::DualPhase
                                     : ThreeFrequencyFourStepMatchingMode::PhaseAndEpipolar;
    options.directions[0].fringePeriods = xPeriods;
    options.directions[1].fringePeriods = yPeriods;
    options.subpixelMethod = SubpixelRefinementMethod::CentralDifference;
    options.retainMatchDiagnostics = false;

    ThreeFrequencyFourStepReconstructor reconstructor;
    std::string error;
    const cv::Size leftSize = images.left[0][0][0].size();
    const cv::Size rightSize = images.right[0][0][0].size();
    if (!reconstructor.buildCoordinateLut(leftSize, rightSize, calibrationPath,
                                          &error)) {
        std::printf("error=LUT: %s\n", error.c_str());
        return 1;
    }

    ThreeFrequencyFourStepResult result;
    if (!reconstructor.reconstruct(images, options, &result, &error)) {
        std::printf("error=reconstruct: %s\n", error.c_str());
        return 1;
    }

    std::vector<ThreeFrequencyFourStepPoint> points;
    if (!reconstructor.downloadPointCloud(&points, &error)) {
        std::printf("error=download: %s\n", error.c_str());
        return 1;
    }

    double sumX = 0.0, sumY = 0.0, sumZ = 0.0;
    double sumX2 = 0.0, sumY2 = 0.0, sumZ2 = 0.0;
    double minimumZ = 1.0e300, maximumZ = -1.0e300;
    for (const auto& point : points) {
        sumX += point.x;
        sumY += point.y;
        sumZ += point.z;
        sumX2 += static_cast<double>(point.x) * point.x;
        sumY2 += static_cast<double>(point.y) * point.y;
        sumZ2 += static_cast<double>(point.z) * point.z;
        minimumZ = std::min(minimumZ, static_cast<double>(point.z));
        maximumZ = std::max(maximumZ, static_cast<double>(point.z));
    }

    std::printf("points=%zu\n", points.size());
    std::printf("coarse_matched=%zu\n", result.coarseMatchedCount);
    std::printf("subpixel_refined=%zu\n", result.subpixelRefinedCount);
    std::printf("sum=%.9e %.9e %.9e\n", sumX, sumY, sumZ);
    std::printf("sumsq=%.9e %.9e %.9e\n", sumX2, sumY2, sumZ2);
    if (!points.empty()) {
        std::printf("z_range=%.9g %.9g\n", minimumZ, maximumZ);
        std::printf("z_mean=%.9g\n", sumZ / static_cast<double>(points.size()));
        std::vector<double> depths;
        depths.reserve(points.size());
        for (const auto& point : points) depths.push_back(point.z);
        std::sort(depths.begin(), depths.end());
        const auto percentile = [&depths](double fraction) {
            const std::size_t index = std::min(
                depths.size() - 1,
                static_cast<std::size_t>(fraction * static_cast<double>(depths.size())));
            return depths[index];
        };
        std::printf("z_percentiles=%.9g %.9g %.9g %.9g %.9g %.9g %.9g\n",
                    percentile(0.001), percentile(0.01), percentile(0.05),
                    percentile(0.50), percentile(0.95), percentile(0.99),
                    percentile(0.999));
        std::size_t below300 = 0, above1600 = 0;
        for (const double depth : depths) {
            if (depth < 300.0) ++below300;
            if (depth > 1600.0) ++above1600;
        }
        std::printf("z_outside_300_1600=%zu %zu\n", below300, above1600);
    }
    return 0;
}
