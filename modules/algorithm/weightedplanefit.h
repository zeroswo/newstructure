#ifndef WEIGHTEDPLANEFIT_H
#define WEIGHTEDPLANEFIT_H

#include <cmath>

enum class SubpixelRefinementMethod {
    CentralDifference = 0,
    EpipolarPlane1D = 3,
    RefractedRayDistance = 4,
    BidirectionalRayMean = 5,
    SymmetricRefractedLM = 6
};

// Distances inherit calibration T's unit (normally mm); phase values are decoded
// projector coordinates in pixels.
struct RefractiveOptimizationOptions {
    bool reciprocalCheck = false;
    int reciprocalRadiusPixels = 1; // Chebyshev radius: 1 includes the 8 neighbors.
    int maximumIterations = 50;
    double initialDamping = 1.0e-3;
    double differenceStep = 0.01;
    double maximumStep = 5.0;
    double stepTolerance = 1.0e-4;
    // Acceptance parameters for the earlier single-ray and ray-mean modes.
    double maximumPixelOffset = 1.0;
    double maximumPhaseResidual = 1.0;
    double maximumInitializationDistance = 2.0;
    double maximumCoordinateJump = 10.0;
    double leftPhaseSigma = 1.0;
    double rightPhaseSigma = 1.0;
    int initialSearchSamples = 21;
    double initialSearchRadius = 5.0;
    // Optional quality filters in the staged reconstruction path.
    bool enableQualityGates = true;
    bool tryCoarseAlternatives = true;
};

// Stages 0..9, solver failures 10..16, initial-search attempts/rescues 17..18.
// In the staged mode, 0 counts coarse candidates, 3 successful ray points,
// 6 successful symmetric points and 9 all emitted points including fallbacks.
constexpr int kCoarseCandidateRetries = 19;
constexpr int kCoarseCandidateReplacements = 20;
constexpr int kCoarseCandidateRescues = 21;
constexpr int kRefractiveDiagnosticCount = 22;

#ifdef __CUDACC__
#define PLANE_HD __host__ __device__
#else
#define PLANE_HD
#endif

namespace weighted_plane {
PLANE_HD inline bool finite(double value)
{
#ifdef __CUDA_ARCH__
    return isfinite(value);
#else
    return std::isfinite(value);
#endif
}
PLANE_HD inline double root(double value)
{
#ifdef __CUDA_ARCH__
    return sqrt(value);
#else
    return std::sqrt(value);
#endif
}
// Separable Gaussian weights, sigma = 1 pixel, offsets in [-2, 2].
PLANE_HD inline double weight(int offset)
{
    return offset == 0 ? 1.0
        : (offset == -1 || offset == 1 ? 0.6065306597126334 : 0.1353352832366127);
}

struct Fit
{
    double a[3][3]{};
    double b[2][3]{};
    double energy[2]{};
    int count = 0;

    PLANE_HD void add(int x, int y, double first, double second)
    {
        const double w = weight(x) * weight(y);
        const double p[] = {1.0, static_cast<double>(x), static_cast<double>(y)};
        const double values[] = {first, second};
        for (int i = 0; i < 3; ++i) {
            for (int j = 0; j < 3; ++j) a[i][j] += w * p[i] * p[j];
            for (int channel = 0; channel < 2; ++channel)
                b[channel][i] += w * p[i] * values[channel];
        }
        for (int channel = 0; channel < 2; ++channel)
            energy[channel] += w * values[channel] * values[channel];
        ++count;
    }

    // At least nine valid positions; reject collinear or ill-conditioned support.
    PLANE_HD bool solve(double coefficients[2][3], double rms[2]) const
    {
        if (count < 9 || !finite(a[0][0]) || a[0][0] <= 0.0) return false;
        double l[3][3]{};
        for (int i = 0; i < 3; ++i)
            for (int j = 0; j <= i; ++j) {
                double value = a[i][j];
                for (int k = 0; k < j; ++k) value -= l[i][k] * l[j][k];
                if (!finite(value)) return false;
                if (i == j) {
                    if (value <= 1.0e-8 * a[0][0]) return false;
                    l[i][j] = root(value);
                } else l[i][j] = value / l[j][j];
            }
        for (int channel = 0; channel < 2; ++channel) {
            double z[3]{};
            for (int i = 0; i < 3; ++i) {
                double value = b[channel][i];
                for (int k = 0; k < i; ++k) value -= l[i][k] * z[k];
                z[i] = value / l[i][i];
            }
            double error = energy[channel];
            for (int i = 2; i >= 0; --i) {
                double value = z[i];
                for (int k = i + 1; k < 3; ++k) value -= l[k][i] * coefficients[channel][k];
                coefficients[channel][i] = value / l[i][i];
                if (!finite(coefficients[channel][i])) return false;
                error -= coefficients[channel][i] * b[channel][i];
            }
            rms[channel] = root((error > 0.0 ? error : 0.0) / a[0][0]);
            if (!finite(rms[channel])) return false;
        }
        return true;
    }
};
}
#undef PLANE_HD
#endif
