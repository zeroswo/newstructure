#ifndef RIGHTPLANEREFINEMENT_CUH
#define RIGHTPLANEREFINEMENT_CUH

// Included after the CUDA coordinate and interpolation helpers.
__device__ bool acceptRightRefinedCoordinate(
    const float* firstRight, const float* secondRight,
    const float* rectifiedX, const float* rectifiedY,
    ImageRegion region, int lutWidth, int lutHeight, int cx, int cy, bool dual,
    double leftFirst, double leftSecond, double firstCenter, double secondCenter,
    double firstRadius, double secondRadius, double dx, double dy,
    float* acceptedX, float* acceptedCost)
{
    if (!isfinite(dx) || !isfinite(dy) || fabs(dx) > 1.0 || fabs(dy) > 1.0) return false;
    const double x = cx + dx, y = cy + dy;
    const double originalX = region.x + x, originalY = region.y + y;
    const double first = bilinearImageValue(firstRight, x, y, region.width, region.height);
    const double second = dual
        ? bilinearImageValue(secondRight, x, y, region.width, region.height)
        : bilinearImageValue(rectifiedY, originalX, originalY, lutWidth, lutHeight);
    const float rightX = bilinearImageValue(rectifiedX, originalX, originalY, lutWidth, lutHeight);
    if (!isfinite(first) || !isfinite(second) || !isfinite(rightX)) return false;
    const double e0 = fabs(leftFirst - first), e1 = fabs(leftSecond - second);
    if (e0 > firstRadius || e1 > secondRadius) return false;
    const double cost = (e0 / firstRadius) * (e0 / firstRadius)
        + (e1 / secondRadius) * (e1 / secondRadius);
    const double c0 = (leftFirst - firstCenter) / firstRadius;
    const double c1 = (leftSecond - secondCenter) / secondRadius;
    if (cost > c0 * c0 + c1 * c1) return false;
    *acceptedX = rightX;
    *acceptedCost = dual ? static_cast<float>(sqrt(cost)) : static_cast<float>(e0 / firstRadius);
    return true;
}

__device__ bool tryRightPlaneRefinement(
    const float* firstRight, const float* secondRight,
    const float* rectifiedX, const float* rectifiedY,
    const std::uint8_t* valid, ImageRegion region, int lutWidth, int lutHeight,
    int cx, int cy, bool dual, double leftFirst, double leftSecond,
    double firstRadius, double secondRadius, float* acceptedX, float* acceptedCost)
{
    const std::size_t center = static_cast<std::size_t>(cy) * region.width + cx;
    if (!valid[center]) return false;
    const double firstCenter = firstRight[center];
    const double secondCenter = secondMatchingCoordinate(
        center, secondRight, rectifiedY, region, lutWidth, dual);
    if (!isfinite(firstCenter) || !isfinite(secondCenter)
        || !isfinite(leftFirst) || !isfinite(leftSecond)) return false;

    weighted_plane::Fit fit;
    for (int dy = -2; dy <= 2; ++dy)
        for (int dx = -2; dx <= 2; ++dx) {
            const int x = cx + dx, y = cy + dy;
            if (x < 0 || x >= region.width || y < 0 || y >= region.height) continue;
            const std::size_t p = static_cast<std::size_t>(y) * region.width + x;
            if (!valid[p]) continue;
            const double first = firstRight[p];
            const double second = dual ? secondRight[p] : 0.0;
            if (!isfinite(first) || !isfinite(second)) continue;
            // Subtract center values to keep the normal equations well scaled.
            fit.add(dx, dy, first - firstCenter, dual ? second - secondCenter : 0.0);
        }
    double a[2][3]{}, rms[2]{};
    if (!fit.solve(a, rms) || rms[0] > firstRadius
        || (dual && rms[1] > secondRadius)) return false;
    double j10 = a[1][1], j11 = a[1][2];
    double modelSecond = secondCenter + a[1][0];
    if (!dual) {
        // Epipolar Y remains a calibrated LUT, without phase-plane fitting.
        const double ymx = secondMatchingCoordinate(center - 1, secondRight, rectifiedY, region, lutWidth, false);
        const double ypx = secondMatchingCoordinate(center + 1, secondRight, rectifiedY, region, lutWidth, false);
        const double ymy = secondMatchingCoordinate(center - region.width, secondRight, rectifiedY, region, lutWidth, false);
        const double ypy = secondMatchingCoordinate(center + region.width, secondRight, rectifiedY, region, lutWidth, false);
        if (!isfinite(ymx) || !isfinite(ypx) || !isfinite(ymy) || !isfinite(ypy)) return false;
        j10 = 0.5 * (ypx - ymx); j11 = 0.5 * (ypy - ymy);
        modelSecond = secondCenter;
    }
    const double j00 = a[0][1], j01 = a[0][2];
    const double determinant = j00 * j11 - j01 * j10;
    const double norm = j00 * j00 + j01 * j01 + j10 * j10 + j11 * j11;
    if (!isfinite(determinant) || !isfinite(norm) || norm <= 1.0e-12
        || fabs(determinant) <= 1.0e-6 * max(1.0, norm)) return false;
    const double r0 = leftFirst - (firstCenter + a[0][0]);
    const double r1 = leftSecond - modelSecond;
    const double dx = (j11 * r0 - j01 * r1) / determinant;
    const double dy = (j00 * r1 - j10 * r0) / determinant;
    // Validate against actual maps, not the fitted planes' nearly zero residual.
    return acceptRightRefinedCoordinate(firstRight, secondRight, rectifiedX, rectifiedY,
        region, lutWidth, lutHeight, cx, cy, dual, leftFirst, leftSecond,
        firstCenter, secondCenter, firstRadius, secondRadius, dx, dy, acceptedX, acceptedCost);
}
#endif
