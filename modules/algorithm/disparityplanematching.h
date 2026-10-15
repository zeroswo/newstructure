#ifndef DISPARITYPLANEMATCHING_H
#define DISPARITYPLANEMATCHING_H

#include "weightedplanefit.h"
#include <cstdint>
#include <string>

enum class PhaseInterpolation { Bilinear = 0, Bicubic = 1 };

struct DisparityPlaneOptions {
    int windowSize = 7;                 // Original LEFT-camera integer support.
    int minimumSupport = 25;
    double spatialSigmaPixels = 2.0;
    PhaseInterpolation interpolation = PhaseInterpolation::Bilinear;
    bool enableHuber = true;
    double huberDelta = 1.5;            // Threshold AFTER dividing by residualScale.
    double residualScale[2] = {1.0, 1.0}; // Projector pixels, not camera/disparity pixels.
    int maximumIterations = 20;
    double maximumCenterOffsetPixels = 1.0; // Per original right-image axis, from coarse match.
};

inline bool validateDisparityPlaneOptions(const DisparityPlaneOptions& o, std::string* error)
{
    const auto fail = [error](const char* text) { if (error) *error = text; return false; };
    if (o.windowSize < 5 || o.windowSize > 11 || o.windowSize % 2 != 1
        || o.minimumSupport < 9 || o.minimumSupport > o.windowSize * o.windowSize)
        return fail("Disparity-plane window must be odd in [5,11], support in [9,window squared].");
    if (!std::isfinite(o.spatialSigmaPixels) || o.spatialSigmaPixels <= 0
        || !std::isfinite(o.huberDelta) || o.huberDelta <= 0
        || !std::isfinite(o.maximumCenterOffsetPixels) || o.maximumCenterOffsetPixels <= 0
        || o.maximumCenterOffsetPixels > 3 || o.maximumIterations < 1 || o.maximumIterations > 50)
        return fail("Invalid disparity-plane sigma, Huber threshold, offset (0,3], or iterations [1,50].");
    for (double scale : o.residualScale)
        if (!std::isfinite(scale) || scale <= 0)
            return fail("Disparity-plane residual scales must be positive finite projector pixels.");
    if (o.interpolation != PhaseInterpolation::Bilinear && o.interpolation != PhaseInterpolation::Bicubic)
        return fail("Unknown disparity-plane interpolation method.");
    return true;
}

#ifdef __CUDACC__
#define DP_HD __host__ __device__
#else
#define DP_HD
#endif

namespace disparity_plane {
constexpr int maximumWindow = 11;
constexpr int supportWords = (maximumWindow * maximumWindow + 31) / 32;
DP_HD inline double absValue(double x) { return x < 0 ? -x : x; }
DP_HD inline double maximum(double a, double b) { return a > b ? a : b; }
DP_HD inline double gaussian(int x, int y, double sigma) {
    return exp(-0.5 * (double(x) * x + double(y) * y) / (sigma * sigma));
}
DP_HD inline double loss(double r, const DisparityPlaneOptions& o) {
    const double a = absValue(r);
    return !o.enableHuber || a <= o.huberDelta ? 0.5 * r * r
        : o.huberDelta * (a - 0.5 * o.huberDelta);
}
DP_HD inline double robustWeight(double r, const DisparityPlaneOptions& o) {
    const double a = absValue(r);
    return !o.enableHuber || a <= o.huberDelta ? 1.0 : o.huberDelta / a;
}

// Interpolatory Keys cubic convolution (a=-0.5), with its own analytic derivative.
DP_HD inline void cubicWeights(double t, double w[4], double g[4]) {
    const double t2 = t * t, t3 = t2 * t;
    w[0] = -0.5 * t + t2 - 0.5 * t3;
    w[1] = 1 - 2.5 * t2 + 1.5 * t3;
    w[2] = 0.5 * t + 2 * t2 - 1.5 * t3;
    w[3] = -0.5 * t2 + 0.5 * t3;
    g[0] = -0.5 + 2 * t - 1.5 * t2;
    g[1] = -5 * t + 4.5 * t2;
    g[2] = 0.5 + 4 * t - 4.5 * t2;
    g[3] = -t + 1.5 * t2;
}

DP_HD inline bool interpolate(const float* values, const std::uint8_t* valid,
    int width, int height, double x, double y, PhaseInterpolation method,
    double* value, double* gx, double* gy)
{
    if (!values || !weighted_plane::finite(x) || !weighted_plane::finite(y)
        || x < 0 || y < 0 || x >= width - 1 || y >= height - 1) return false;
    const int ix = int(floor(x)), iy = int(floor(y));
    const double tx = x - ix, ty = y - iy;
    double wx[4]{}, wy[4]{}, dx[4]{}, dy[4]{};
    int n = 2, bx = ix, by = iy;
    if (method == PhaseInterpolation::Bicubic) {
        if (ix < 1 || iy < 1 || ix + 2 >= width || iy + 2 >= height) return false;
        n = 4; --bx; --by;
        cubicWeights(tx, wx, dx); cubicWeights(ty, wy, dy);
    } else {
        wx[0] = 1 - tx; wx[1] = tx; dx[0] = -1; dx[1] = 1;
        wy[0] = 1 - ty; wy[1] = ty; dy[0] = -1; dy[1] = 1;
    }
    *value = *gx = *gy = 0;
    for (int j = 0; j < n; ++j) for (int i = 0; i < n; ++i) {
        const int p = (by + j) * width + bx + i;
        const double f = values[p];
        // Derivatives can depend on a corner whose VALUE weight is zero.
        if ((valid && !valid[p]) || !weighted_plane::finite(f)) return false;
        *value += wx[i] * wy[j] * f;
        *gx += dx[i] * wy[j] * f; *gy += wx[i] * dy[j] * f;
    }
    return weighted_plane::finite(*value) && weighted_plane::finite(*gx)
        && weighted_plane::finite(*gy);
}

struct System {
    double h[3][3]{}, g[3]{}, cost = 0;
    int observations = 0;
    DP_HD void add(double r, const double j[3], double spatialWeight,
                   const DisparityPlaneOptions& o) {
        cost += spatialWeight * loss(r, o);
        const double w = spatialWeight * robustWeight(r, o);
        for (int a = 0; a < 3; ++a) {
            g[a] += w * j[a] * r;
            for (int b = 0; b < 3; ++b) h[a][b] += w * j[a] * j[b];
        }
        ++observations;
    }
};

// Tiny SPD solve. Relative pivots test the UNDAMPED information matrix as well.
DP_HD inline bool solve3(const double h[3][3], const double rhs[3], double out[3]) {
    const double scale = maximum(h[0][0], maximum(h[1][1], h[2][2]));
    if (!weighted_plane::finite(scale) || scale <= 1e-12) return false;
    double l[3][3]{};
    for (int i = 0; i < 3; ++i) for (int j = 0; j <= i; ++j) {
        double v = h[i][j];
        for (int k = 0; k < j; ++k) v -= l[i][k] * l[j][k];
        if (!weighted_plane::finite(v)) return false;
        if (i == j) { if (v <= 1e-8 * scale) return false; l[i][j] = sqrt(v); }
        else l[i][j] = v / l[j][j];
    }
    double z[3]{};
    for (int i = 0; i < 3; ++i) {
        double v = rhs[i]; for (int k = 0; k < i; ++k) v -= l[i][k] * z[k];
        z[i] = v / l[i][i];
    }
    for (int i = 2; i >= 0; --i) {
        double v = z[i]; for (int k = i + 1; k < 3; ++k) v -= l[k][i] * out[k];
        out[i] = v / l[i][i]; if (!weighted_plane::finite(out[i])) return false;
    }
    return true;
}

// Sampler::evaluate must use exactly the same support on EVERY trial, and return
// false for invalid samples/bounds. Huber's actual cost, not the IRLS surrogate,
// decides acceptance. No penalty pulls the solution back to quantized coarse data.
template<class Sampler>
DP_HD bool optimize(const Sampler& sampler, const DisparityPlaneOptions& o,
                    double theta[3], double* initialCost = nullptr, double* finalCost = nullptr)
{
    System current;
    if (!sampler.evaluate(theta, &current) || !weighted_plane::finite(current.cost)) return false;
    if (initialCost) *initialCost = current.cost;
    double lambda = 1e-3;
    bool madeProgress = false;
    for (int iteration = 0; iteration < o.maximumIterations; ++iteration) {
        double rhs[3], undamped[3]{};
        for (int i = 0; i < 3; ++i) rhs[i] = -current.g[i];
        if (!solve3(current.h, rhs, undamped)) return false;
        double norm = 0; for (double v : undamped) norm = maximum(norm, absValue(v));
        if (norm < 1e-5) { if (finalCost) *finalCost = current.cost; return true; }
        bool accepted = false;
        for (int trial = 0; trial < 12; ++trial) {
            double h[3][3], delta[3]{};
            for (int i = 0; i < 3; ++i) for (int j = 0; j < 3; ++j) h[i][j] = current.h[i][j];
            for (int i = 0; i < 3; ++i) h[i][i] += lambda * maximum(current.h[i][i], 1e-12);
            if (!solve3(h, rhs, delta)) return false;
            double candidate[3]; for (int i = 0; i < 3; ++i) candidate[i] = theta[i] + delta[i];
            System next;
            const bool valid = sampler.evaluate(candidate, &next) && weighted_plane::finite(next.cost)
                && next.observations == current.observations;
            double movement = 0; for (double v : delta) movement = maximum(movement, absValue(v));
            // Bilinear interpolation is piecewise differentiable: a minimum can
            // sit on a cell boundary with nonzero one-sided gradient. Use the LM
            // parameter/function stopping criteria after actual descent too.
            if (valid && madeProgress && movement < 1e-5
                && absValue(next.cost - current.cost) <= 1e-10 * maximum(1.0, current.cost)) {
                if (finalCost) *finalCost = current.cost;
                return true;
            }
            if (valid && next.cost < current.cost) {
                double predicted = 0;
                for (int i = 0; i < 3; ++i) {
                    predicted -= current.g[i] * delta[i];
                    for (int j = 0; j < 3; ++j) predicted -= 0.5 * delta[i] * current.h[i][j] * delta[j];
                }
                const double gain = predicted > 0 ? (current.cost - next.cost) / predicted : 0;
                if (gain > 0.75) lambda = maximum(1e-12, lambda / 3);
                else if (gain < 0.25) lambda *= 3;
                for (int i = 0; i < 3; ++i) theta[i] = candidate[i];
                current = next; accepted = true; madeProgress = true; break;
            }
            lambda *= 10;
        }
        if (!accepted) return false;
    }
    // Exhaustion is not silently reported as successful convergence.
    double rhs[3], step[3]{}; for (int i = 0; i < 3; ++i) rhs[i] = -current.g[i];
    if (!solve3(current.h, rhs, step)) return false;
    double norm = 0; for (double v : step) norm = maximum(norm, absValue(v));
    if (finalCost) *finalCost = current.cost;
    return norm < 1e-4;
}
} // namespace disparity_plane
#undef DP_HD
#endif
