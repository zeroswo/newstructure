#ifndef POINTCLOUDRESIDUAL_H
#define POINTCLOUDRESIDUAL_H

#include <cmath>
#include <cstdint>
#include <string>

// Evaluate final XYZ using neighborhoods in the original left-camera pixel grid.
// The center is never a fit observation; image boundaries truncate the window.
struct PointCloudResidualOptions
{
    int windowSize = 7;
    int minimumNeighbors = 20;
    double spatialSigmaPixels = 2.0;
    bool enableRobustFit = true;
    double huberFactor = 1.5; // Huber cutoff = factor * neighborhood normal-residual RMS.
};

enum class PointCloudFitStatus : std::uint8_t
{
    NoPoint = 0,
    InsufficientNeighbors = 1,
    DegenerateFit = 2,
    Evaluated = 3
};

inline bool validatePointCloudResidualOptions(const PointCloudResidualOptions& options,
                                              std::string* error)
{
    const auto fail = [error](const char* message) { if (error) *error = message; return false; };
    if (options.windowSize < 5 || options.windowSize > 31 || options.windowSize % 2 == 0)
        return fail("Point residual window must be odd and in [5, 31].");
    if (options.minimumNeighbors < 12 || options.minimumNeighbors > options.windowSize * options.windowSize - 1)
        return fail("Point residual minimum neighbors must be in [12, window^2-1].");
    if (!std::isfinite(options.spatialSigmaPixels) || options.spatialSigmaPixels <= 0.0
        || options.spatialSigmaPixels > 31.0)
        return fail("Point residual spatial sigma must be finite and in (0, 31].");
    if (options.enableRobustFit && (!std::isfinite(options.huberFactor)
        || options.huberFactor < 0.1 || options.huberFactor > 10.0))
        return fail("Point residual Huber factor must be finite and in [0.1, 10].");
    return true;
}

#endif
