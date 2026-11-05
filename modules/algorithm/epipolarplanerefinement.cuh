#ifndef EPIPOLARPLANEREFINEMENT_CUH
#define EPIPOLARPLANEREFINEMENT_CUH

__device__ bool acceptEpipolarRefinedCoordinate(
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

// Fit in original right-camera pixels, then evaluate on the calibrated epipolar
// curve raw(s, leftRectifiedY). Single phase solves U_R(s)-U_L=0; dual phase
// minimizes normalized U/V residuals with one scalar Gauss-Newton update.
__device__ bool evaluateEpipolarPlane(const double a[2][3], double firstCenter,
    double secondCenter, int cx, int cy, ImageRegion region, bool dual,
    double sx, double sy, double leftFirst, double leftSecond, double firstRadius,
    double secondRadius, double* dx, double* dy, double* cost, double* gradient, double* curvature)
{
    double x, y, gx, gy;
    if (!g_cameraModels[1].evaluate(sx, sy, &x, &y, &gx, &gy)) return false;
    *dx = x - (region.x + cx); *dy = y - (region.y + cy);
    if (fabs(*dx) > 1.0 || fabs(*dy) > 1.0) return false;
    const double r0 = (firstCenter + a[0][0] + a[0][1] * *dx + a[0][2] * *dy - leftFirst) / firstRadius;
    const double d0 = (a[0][1] * gx + a[0][2] * gy) / firstRadius;
    const double r1 = dual
        ? (secondCenter + a[1][0] + a[1][1] * *dx + a[1][2] * *dy - leftSecond) / secondRadius : 0.0;
    const double d1 = dual ? (a[1][1] * gx + a[1][2] * gy) / secondRadius : 0.0;
    *cost = r0 * r0 + r1 * r1;
    *gradient = r0 * d0 + r1 * d1;
    *curvature = d0 * d0 + d1 * d1;
    return isfinite(*cost) && isfinite(*gradient) && isfinite(*curvature);
}

__device__ bool tryEpipolarPlaneRefinement(
    const float* firstRight, const float* secondRight, const float* rectifiedX,
    const float* rectifiedY, const std::uint8_t* valid, ImageRegion region,
    int lutWidth, int lutHeight, int cx, int cy, bool dual,
    double leftFirst, double leftSecond, double leftRectifiedY,
    double firstRadius, double secondRadius, float* acceptedX, float* acceptedCost)
{
    const std::size_t center = static_cast<std::size_t>(cy) * region.width + cx;
    if (!valid[center] || !isfinite(leftFirst) || !isfinite(leftSecond) || !isfinite(leftRectifiedY)) return false;
    const double firstCenter = firstRight[center];
    const double secondCenter = secondMatchingCoordinate(center, secondRight, rectifiedY, region, lutWidth, dual);
    if (!isfinite(firstCenter) || !isfinite(secondCenter)) return false;
    weighted_plane::Fit fit;
    for (int dy = -2; dy <= 2; ++dy)
        for (int dx = -2; dx <= 2; ++dx) {
            const int x = cx + dx, y = cy + dy;
            if (x < 0 || x >= region.width || y < 0 || y >= region.height) continue;
            const std::size_t p = static_cast<std::size_t>(y) * region.width + x;
            if (!valid[p]) continue;
            const double first = firstRight[p], second = dual ? secondRight[p] : 0.0;
            if (!isfinite(first) || !isfinite(second)) continue;
            fit.add(dx, dy, first - firstCenter, dual ? second - secondCenter : 0.0);
        }
    double a[2][3]{}, rms[2]{};
    if (!fit.solve(a, rms) || rms[0] > firstRadius || (dual && rms[1] > secondRadius)) return false;
    const std::size_t lutCenter = coordinateLutIndex(center, region, lutWidth);
    double sx = rectifiedX[lutCenter], dx = 0.0, dy = 0.0;
    bool converged = false;
    for (int iteration = 0; iteration <= 8; ++iteration) {
        double cost, gradient, curvature;
        if (!evaluateEpipolarPlane(a, firstCenter, secondCenter, cx, cy, region, dual,
                sx, leftRectifiedY, leftFirst, leftSecond, firstRadius, secondRadius,
                &dx, &dy, &cost, &gradient, &curvature) || curvature <= 1.0e-12) return false;
        const double step = -gradient / curvature;
        if (!isfinite(step)) return false;
        if (fabs(step) <= 1.0e-5) { converged = true; break; }
        if (iteration == 8) break;
        bool advanced = false;
        double damping = 1.0;
        for (int trial = 0; trial < 8; ++trial, damping *= 0.5) {
            const double candidate = sx + damping * step;
            double nx, ny, nextCost, ng, nc;
            if (evaluateEpipolarPlane(a, firstCenter, secondCenter, cx, cy, region, dual,
                    candidate, leftRectifiedY, leftFirst, leftSecond, firstRadius, secondRadius,
                    &nx, &ny, &nextCost, &ng, &nc) && nextCost < cost) {
                sx = candidate; advanced = true; break;
            }
        }
        if (!advanced) return false;
    }
    if (!converged) return false;
    const double originalX = region.x + cx + dx, originalY = region.y + cy + dy;
    const double actualRectifiedY = bilinearImageValue(rectifiedY, originalX, originalY, lutWidth, lutHeight);
    const double actualRectifiedX = bilinearImageValue(rectifiedX, originalX, originalY, lutWidth, lutHeight);
    // Confirm the analytic inverse and the existing sampled LUT agree locally.
    if (!isfinite(actualRectifiedY) || !isfinite(actualRectifiedX)
        || fabs(actualRectifiedY - leftRectifiedY) > 1.0e-3
        || fabs(actualRectifiedX - sx) > 1.0e-3) return false;
    if (!acceptEpipolarRefinedCoordinate(firstRight, secondRight, rectifiedX, rectifiedY,
            region, lutWidth, lutHeight, cx, cy, dual, leftFirst, leftSecond,
            firstCenter, secondCenter, firstRadius, secondRadius, dx, dy, acceptedX, acceptedCost)) return false;
    // Q triangulation uses the scalar solved in rectified coordinates directly.
    *acceptedX = static_cast<float>(sx);
    return true;
}
#endif
