#ifndef DISPARITYPLANEREFINEMENT_CUH
#define DISPARITYPLANEREFINEMENT_CUH

// Included after CUDA coordinate helpers. Support is an original-left pixel
// window, the disparity plane lives in rectified pixels, right sampling is raw.
struct DisparityPatch {
    const float* left[2];
    const float* right[2];
    const float* leftRectX;
    const float* leftRectY;
    const float* rightRectX;
    const float* rightRectY;
    const std::uint8_t* leftValid;
    const std::uint8_t* rightValid;
    const std::int32_t* coarseMatches;
    ImageRegion leftRegion, rightRegion;
    int lutWidth, cx, cy;
    bool dual;
    double centerRectX, centerRectY, coarseRawX, coarseRawY;
    DisparityPlaneOptions options;
    std::uint32_t support[disparity_plane::supportWords]{};

    __device__ bool observation(int i, std::size_t* pixel, double* sx, double* sy,
                               double basis[3]) const {
        const int radius = options.windowSize / 2;
        const int x = cx + i % options.windowSize - radius;
        const int y = cy + i / options.windowSize - radius;
        if (x < 0 || y < 0 || x >= leftRegion.width || y >= leftRegion.height) return false;
        *pixel = static_cast<std::size_t>(y) * leftRegion.width + x;
        if (!leftValid[*pixel] || !isfinite(left[0][*pixel])
            || (dual && !isfinite(left[1][*pixel]))) return false;
        const auto lut = coordinateLutIndex(*pixel, leftRegion, lutWidth);
        *sx = leftRectX[lut]; *sy = leftRectY[lut];
        basis[0] = 1; basis[1] = (*sx - centerRectX) / radius;
        basis[2] = (*sy - centerRectY) / radius;
        return isfinite(*sx) && isfinite(*sy);
    }
    __device__ double weight(int i) const {
        const int radius = options.windowSize / 2;
        return disparity_plane::gaussian(i % options.windowSize - radius,
            i / options.windowSize - radius, options.spatialSigmaPixels);
    }
    __device__ bool centerPosition(const double theta[3], double* x, double* y) const {
        double gx, gy;
        return g_cameraModels[1].evaluate(centerRectX - theta[0], centerRectY, x, y, &gx, &gy)
            // LUT coordinates are float; allow their sub-millipixel roundoff at
            // the inclusive original-image offset boundary.
            && fabs(*x - coarseRawX) <= options.maximumCenterOffsetPixels + 1e-4
            && fabs(*y - coarseRawY) <= options.maximumCenterOffsetPixels + 1e-4;
    }
    __device__ bool sample(int i, const double theta[3], double residual[2], double derivative[2],
                           double basis[3]) const {
        std::size_t p; double sx, sy;
        if (!observation(i, &p, &sx, &sy, basis)) return false;
        const double d = theta[0] + theta[1] * basis[1] + theta[2] * basis[2];
        double x, y, dxds, dyds;
        if (!g_cameraModels[1].evaluate(sx - d, sy, &x, &y, &dxds, &dyds)) return false;
        x -= rightRegion.x; y -= rightRegion.y;
        for (int c = 0; c < (dual ? 2 : 1); ++c) {
            double value, gx, gy;
            if (!disparity_plane::interpolate(right[c], rightValid, rightRegion.width,
                rightRegion.height, x, y, options.interpolation, &value, &gx, &gy)) return false;
            residual[c] = (left[c][p] - value) / options.residualScale[c];
            // r=UL-UR(sx-d): two minus signs cancel.
            derivative[c] = (gx * dxds + gy * dyds) / options.residualScale[c];
            if (!isfinite(residual[c]) || !isfinite(derivative[c])) return false;
        }
        return true;
    }
    __device__ bool evaluate(const double theta[3], disparity_plane::System* system) const {
        double x, y;
        if (!centerPosition(theta, &x, &y)) return false;
        for (int i = 0; i < options.windowSize * options.windowSize; ++i) {
            if (!(support[i / 32] & (1U << (i % 32)))) continue;
            double r[2]{}, derivative[2]{}, basis[3];
            // Fixed support: an invalid trial is rejected, never quietly truncated.
            if (!sample(i, theta, r, derivative, basis)) return false;
            for (int c = 0; c < (dual ? 2 : 1); ++c) {
                double j[3]; for (int k = 0; k < 3; ++k) j[k] = derivative[c] * basis[k];
                system->add(r[c], j, weight(i), options);
            }
        }
        return true;
    }
    __device__ bool coarseObservation(int i, double epipolarRadius, double* d, double basis[3]) const {
        std::size_t p; double sx, sy;
        if (!observation(i, &p, &sx, &sy, basis)) return false;
        const auto candidate = coarseMatches[p];
        if (candidate < 0) return false;
        const auto lut = coordinateLutIndex(candidate, rightRegion, lutWidth);
        const double rx = rightRectX[lut], ry = rightRectY[lut];
        if (!isfinite(rx) || !isfinite(ry) || fabs(sy - ry) > epipolarRadius) return false;
        *d = sx - rx; return true;
    }
    __device__ void initialize(double epipolarRadius, double theta[3]) const {
        // Coarse matches provide initialization ONLY. No coarse-disparity penalty
        // is present in the subsequent phase objective.
        const double centerCoarse = theta[0];
        for (int pass = 0; pass < 4; ++pass) {
            double h[3][3]{}, rhs[3]{}, solution[3]{}; int count = 0;
            for (int i = 0; i < options.windowSize * options.windowSize; ++i) {
                double d, basis[3];
                if (!coarseObservation(i, epipolarRadius, &d, basis)) continue;
                double w = weight(i);
                if (pass > 0) {
                    const double r = fabs(theta[0] + theta[1] * basis[1] + theta[2] * basis[2] - d);
                    if (r > 0.75) w *= 0.75 / r;
                }
                for (int a = 0; a < 3; ++a) {
                    rhs[a] += w * basis[a] * d;
                    for (int b = 0; b < 3; ++b) h[a][b] += w * basis[a] * basis[b];
                }
                ++count;
            }
            if (count < 9 || !disparity_plane::solve3(h, rhs, solution)) {
                theta[0] = centerCoarse; theta[1] = theta[2] = 0; return;
            }
            for (int k = 0; k < 3; ++k) theta[k] = solution[k];
        }
        double x, y;
        if (!centerPosition(theta, &x, &y)) {
            theta[0] = centerCoarse; theta[1] = theta[2] = 0;
        }
    }
};

__global__ void refineDisparityPlaneKernel(
    const float* firstLeft, const float* firstRight,
    const float* secondLeft, const float* secondRight,
    const float* rectXLeft, const float* rectYLeft,
    const float* rectXRight, const float* rectYRight,
    const std::uint8_t* validLeft, const std::uint8_t* validRight,
    const std::int32_t* matchedRightIndex, const std::uint8_t* epipolarAccepted,
    std::size_t pixelCount, ImageRegion leftRegion, ImageRegion rightRegion,
    int lutWidth, bool dual, DisparityPlaneOptions options, double epipolarRadius,
    double firstRadius, double secondRadius, float* refinedX, float* costs,
    std::uint32_t* counters)
{
    const std::size_t p = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (p >= pixelCount || matchedRightIndex[p] < 0) return;
    const auto rightPixel = matchedRightIndex[p];
    const auto leftLut = coordinateLutIndex(p, leftRegion, lutWidth);
    const auto rightLut = coordinateLutIndex(rightPixel, rightRegion, lutWidth);
    DisparityPatch patch{};
    patch.left[0] = firstLeft; patch.left[1] = secondLeft;
    patch.right[0] = firstRight; patch.right[1] = secondRight;
    patch.leftRectX = rectXLeft; patch.leftRectY = rectYLeft;
    patch.rightRectX = rectXRight; patch.rightRectY = rectYRight;
    patch.leftValid = validLeft; patch.rightValid = validRight;
    patch.coarseMatches = matchedRightIndex;
    patch.leftRegion = leftRegion; patch.rightRegion = rightRegion;
    patch.lutWidth = lutWidth; patch.dual = dual; patch.options = options;
    patch.cx = int(p % leftRegion.width); patch.cy = int(p / leftRegion.width);
    patch.centerRectX = rectXLeft[leftLut]; patch.centerRectY = rectYLeft[leftLut];
    patch.coarseRawX = rightRegion.x + rightPixel % rightRegion.width;
    patch.coarseRawY = rightRegion.y + rightPixel / rightRegion.width;
    double theta[3] = {patch.centerRectX - rectXRight[rightLut], 0, 0};
    patch.initialize(epipolarRadius, theta);
    int supportCount = 0;
    for (int i = 0; i < options.windowSize * options.windowSize; ++i) {
        double r[2]{}, g[2]{}, basis[3];
        if (patch.sample(i, theta, r, g, basis)) {
            patch.support[i / 32] |= 1U << (i % 32); ++supportCount;
        }
    }
    const int center = (options.windowSize * options.windowSize) / 2;
    if (supportCount < options.minimumSupport
        || !(patch.support[center / 32] & (1U << (center % 32)))) {
        atomicAdd(counters + 5, 1U); atomicAdd(counters + 6, 1U); return;
    }
    if (!disparity_plane::optimize(patch, options, theta)) {
        atomicAdd(counters + 5, 1U); atomicAdd(counters + 7, 1U); return;
    }
    double r[2]{}, g[2]{}, basis[3];
    const bool accepted = patch.sample(center, theta, r, g, basis)
            && fabs(r[0] * options.residualScale[0]) <= firstRadius
            && (!dual || fabs(r[1] * options.residualScale[1]) <= secondRadius);
    if (!accepted) { atomicAdd(counters + 5, 1U); atomicAdd(counters + 8, 1U); return; }
    const double resultX = patch.centerRectX - theta[0];
    if (!isfinite(resultX)) { atomicAdd(counters + 5, 1U); atomicAdd(counters + 8, 1U); return; }
    refinedX[p] = static_cast<float>(resultX);
    const double e0 = r[0] * options.residualScale[0] / firstRadius;
    const double e1 = dual ? r[1] * options.residualScale[1] / secondRadius : 0;
    costs[p] = static_cast<float>(sqrt(e0 * e0 + e1 * e1));
    // The previous kernel supplied the existing epipolar/integer fallback. Move
    // its accepted count to the joint count when this new solution replaces it.
    if (epipolarAccepted[p]) atomicSub(counters + 3, 1U);
    else atomicAdd(counters, 1U);
    atomicAdd(counters + 4, 1U);
}
#endif
