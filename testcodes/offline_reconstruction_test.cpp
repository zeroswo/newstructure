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
// HARNESS_PRESET=fast|optimized loads the same defaults as the offline page.
// HARNESS_TIMING_REPEATS=N reports one stage timing row per reconstruction.
// HARNESS_PIXEL_MODULATION=0|1 overrides the preset's per-pixel filter.
// HARNESS_MODULATION_THRESHOLD sets the modulation amplitude threshold for both axes.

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
    if (const char* preset = std::getenv("HARNESS_PRESET")) {
        const std::string name(preset);
        if (name != "fast" && name != "optimized") {
            std::printf("error=HARNESS_PRESET must be fast or optimized\n");
            return 2;
        }
        options = threeFrequencyFourStepPreset(name == "fast"
            ? ThreeFrequencyFourStepPreset::Fast : ThreeFrequencyFourStepPreset::Optimized);
    } else {
        options.subpixelMethod = SubpixelRefinementMethod::CentralDifference;
        options.phaseEnhancement.enableSwt = false;
    }
    options.matchingMode = dualPhase ? ThreeFrequencyFourStepMatchingMode::DualPhase
                                     : ThreeFrequencyFourStepMatchingMode::PhaseAndEpipolar;
    options.directions[0].fringePeriods = xPeriods;
    options.directions[1].fringePeriods = yPeriods;
    options.retainMatchDiagnostics = false;
    if (const char* enabled = std::getenv("HARNESS_PIXEL_MODULATION")) {
        options.enablePixelModulationFilter = std::atoi(enabled) != 0;
    }
    int repeats = 1;
    if (const char* count = std::getenv("HARNESS_TIMING_REPEATS")) {
        repeats = std::atoi(count);
        if (repeats < 1) return 2;
        options.collectTimings = true;
    }
    if (const char* method = std::getenv("HARNESS_SUBPIXEL_METHOD")) {
        options.subpixelMethod = static_cast<SubpixelRefinementMethod>(std::atoi(method));
    }
    const auto scalar = [](const char* name, double* value) {
        if (const char* text = std::getenv(name)) *value = std::strtod(text, nullptr);
    };
    for (auto& direction : options.directions) {
        scalar("HARNESS_MODULATION_THRESHOLD", &direction.modulationRegionThreshold);
    }
    auto& optimization = options.refractiveOptimization;
    if (const char* enabled = std::getenv("HARNESS_COARSE_ALTERNATIVES")) {
        optimization.tryCoarseAlternatives = std::atoi(enabled) != 0;
    }
    if (const char* radius = std::getenv("HARNESS_CODE_RADIUS")) {
        const double value = std::strtod(radius, nullptr);
        options.projectorCoordinateSearchRadiusPixels.fill(value);
    }
    if (const char* residual = std::getenv("HARNESS_HETERODYNE_RESIDUAL")) {
        const double value = std::strtod(residual, nullptr);
        for (auto& direction : options.directions) {
            direction.enableHeterodyneResidualRejection = value > 0.0;
            if (value > 0.0) direction.maximumHeterodyneResidualRadians = value;
        }
    }
    if (const char* reject = std::getenv("HARNESS_REJECT_INCONSISTENT_ORDER")) {
        for (auto& direction : options.directions) {
            direction.rejectInconsistentMiddleFrequencyOrder = std::atoi(reject) != 0;
        }
    }
    if (const char* strength = std::getenv("HARNESS_SWT_STRENGTH")) {
        options.phaseEnhancement.enableSwt = true;
        options.phaseEnhancement.swtStrength = std::strtod(strength, nullptr);
    }
    if (const char* radius = std::getenv("HARNESS_RECIPROCAL_RADIUS")) {
        optimization.reciprocalCheck = true;
        optimization.reciprocalRadiusPixels = std::atoi(radius);
    }
    scalar("HARNESS_PIXEL_OFFSET", &optimization.maximumPixelOffset);
    scalar("HARNESS_PHASE_RESIDUAL", &optimization.maximumPhaseResidual);
    scalar("HARNESS_INITIALIZATION_DISTANCE", &optimization.maximumInitializationDistance);
    scalar("HARNESS_COORDINATE_JUMP", &optimization.maximumCoordinateJump);
    scalar("HARNESS_STEP_TOLERANCE", &optimization.stepTolerance);
    if (const char* iterations = std::getenv("HARNESS_ITERATIONS")) optimization.maximumIterations = std::atoi(iterations);
    const auto roi = [](const char* name, cv::Rect* rectangle) {
        if (const char* text = std::getenv(name)) {
            int x, y, w, h;
            if (std::sscanf(text, "%d,%d,%d,%d", &x, &y, &w, &h) != 4 || w <= 0 || h <= 0) return false;
            *rectangle = cv::Rect(x, y, w, h);
        }
        return true;
    };
    if (!roi("HARNESS_ROI_LEFT", &images.leftRoi) || !roi("HARNESS_ROI_RIGHT", &images.rightRoi)) return 2;
    if (!images.leftRoi.empty() || !images.rightRoi.empty()) {
        for (auto& direction : options.directions) direction.enableModulationRegionSelection = false;
    }
    // HARNESS_DUMP_ORGANIZED=<path> writes the left-pixel-indexed point map so two
    // runs can be compared point by point.
    const char* dumpPath = std::getenv("HARNESS_DUMP_ORGANIZED");
    options.retainOrganizedPointMap = dumpPath != nullptr;
    const bool dumpPhysical = std::getenv("HARNESS_DUMP_PHYSICAL") != nullptr;

    ThreeFrequencyFourStepReconstructor reconstructor;
    std::string error;
    const cv::Size leftSize = images.left[0][0][0].size();
    const cv::Size rightSize = images.right[0][0][0].size();
    ThreeFrequencyFourStepCalibrationInfo calibration;
    if (!reconstructor.buildCoordinateLut(leftSize, rightSize, calibrationPath,
                                          &error, &calibration)) {
        std::printf("error=LUT: %s\n", error.c_str());
        return 1;
    }

    ThreeFrequencyFourStepResult result;
    // Exercise unsupported reconstruction modes before running the A baseline.
    if (std::getenv("HARNESS_CHECK_REFRACTION_CONTRACT") != nullptr) {
        for (int mode = 0; mode < 3; ++mode) {
            auto unsupported = options;
            if (mode == 0) unsupported.useGlassRefraction = false;
            if (mode == 1) unsupported.matchingMode = ThreeFrequencyFourStepMatchingMode::PhaseAndEpipolar;
            if (mode == 2) unsupported.subpixelMethod = SubpixelRefinementMethod::EpipolarPlane1D;
            error.clear();
            if (reconstructor.reconstruct(images, unsupported, &result, &error)
                || error.empty()) {
                std::printf("error=unsupported refraction mode %d was not rejected\n", mode);
                return 1;
            }
        }
        std::printf("refraction_contract=passed (disabled glass, single phase, epipolar refinement)\n");
        error.clear();
    }
    if (options.collectTimings) {
        std::printf("modulation_threshold=%.4f,%.4f\n",
            options.directions[0].modulationRegionThreshold,
            options.directions[1].modulationRegionThreshold);
        std::printf("timings_ms=run,total,roi_and_pack,upload,phase_and_heterodyne,matching,subpixel,triangulation\n");
    }
    for (int run = 1; run <= repeats; ++run) {
        if (!reconstructor.reconstruct(images, options, &result, &error)) {
            std::printf("error=reconstruct: %s\n", error.c_str());
            return 1;
        }
        if (options.collectTimings) {
            const auto& t = result.timings;
            std::printf("timing_ms=%d,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f\n", run,
                t.totalMs, t.roiAndPackingMs, t.uploadMs, t.phaseAndHeterodyneMs,
                t.matchingMs, t.subpixelMs, t.triangulationMs);
        }
    }
    if (options.collectTimings) {
        std::printf("roi_left=%d,%d,%d,%d\nroi_right=%d,%d,%d,%d\n",
            result.leftOriginX, result.leftOriginY, result.width, result.height,
            result.rightOriginX, result.rightOriginY, result.rightWidth, result.rightHeight);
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
    if (static_cast<int>(options.subpixelMethod) >= 4) {
        std::printf("refraction_diagnostics=");
        for (auto count : result.refractiveDiagnostics) std::printf(" %u", count);
        std::printf("\n");
    }
    if (options.subpixelMethod == SubpixelRefinementMethod::SymmetricRefractedLM) {
        const auto& d = result.refractiveDiagnostics;
        std::printf("staged_output coarse=%u ray=%u symmetric=%u rejected=%u\n",
                    d[9]-d[3], d[3]-d[6], d[6], d[0]-d[9]);
        std::printf("coarse_candidate_review retried=%u replaced=%u rescued=%u\n",
                    d[kCoarseCandidateRetries], d[kCoarseCandidateReplacements], d[kCoarseCandidateRescues]);
    }

    if (dumpPath != nullptr) {
        std::vector<ThreeFrequencyFourStepPoint> organized;
        if (!reconstructor.downloadOrganizedPointMap(&organized, &error)) {
            std::printf("error=organized: %s\n", error.c_str());
            return 1;
        } else if (std::FILE* handle = std::fopen(dumpPath, "wb")) {
            if (dumpPhysical) {
                const auto& rotation = calibration.leftRectificationRotation;
                for (auto& point : organized) {
                    const auto p = point;
                    point = {static_cast<float>(rotation[0] * p.x + rotation[3] * p.y + rotation[6] * p.z),
                             static_cast<float>(rotation[1] * p.x + rotation[4] * p.y + rotation[7] * p.z),
                             static_cast<float>(rotation[2] * p.x + rotation[5] * p.y + rotation[8] * p.z)};
                }
            }
            const int header[4] = {result.width, result.height, result.leftOriginX,
                                   result.leftOriginY};
            std::fwrite(header, sizeof(int), 4, handle);
            std::fwrite(organized.data(), sizeof(ThreeFrequencyFourStepPoint),
                        organized.size(), handle);
            std::fclose(handle);
            std::printf("organized_dump=%s count=%zu size=%dx%d\n", dumpPath,
                        organized.size(), result.width, result.height);
        } else {
            std::printf("error=cannot write %s\n", dumpPath);
            return 1;
        }
    }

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
