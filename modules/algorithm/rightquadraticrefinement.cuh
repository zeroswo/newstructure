#ifndef RIGHTQUADRATICREFINEMENT_CUH
#define RIGHTQUADRATICREFINEMENT_CUH

__device__ bool quadraticRightModel(const double a[2][6], double dx, double dy,
    bool dual, double firstCenter, double secondCenter, const float* rectifiedY,
    int originalX, int originalY, int width, int height,
    double* first, double* second, double j[4])
{
    weighted_quadratic::evaluate(a[0], dx, dy, first, &j[0], &j[1]);
    *first += firstCenter;
    if (dual) {
        weighted_quadratic::evaluate(a[1], dx, dy, second, &j[2], &j[3]);
        *second += secondCenter;
    } else {
        const double x = originalX + dx, y = originalY + dy;
        if (x < 0.0 || y < 0.0 || x >= width - 1 || y >= height - 1) return false;
        const int ix = static_cast<int>(floor(x)), iy = static_cast<int>(floor(y));
        const double fx = x - ix, fy = y - iy;
        const std::size_t p = static_cast<std::size_t>(iy) * width + ix;
        const double s00 = rectifiedY[p], s10 = rectifiedY[p + 1];
        const double s01 = rectifiedY[p + width], s11 = rectifiedY[p + width + 1];
        if (!isfinite(s00) || !isfinite(s10) || !isfinite(s01) || !isfinite(s11)) return false;
        *second = (1.0 - fy) * ((1.0 - fx) * s00 + fx * s10)
            + fy * ((1.0 - fx) * s01 + fx * s11);
        j[2] = (1.0 - fy) * (s10 - s00) + fy * (s11 - s01);
        j[3] = (1.0 - fx) * (s01 - s00) + fx * (s11 - s10);
    }
    for (int i = 0; i < 4; ++i) if (!isfinite(j[i])) return false;
    return isfinite(*first) && isfinite(*second);
}

__device__ bool tryRightQuadraticRefinement(
    const float* firstRight, const float* secondRight,
    const float* rectifiedX, const float* rectifiedY,
    const std::uint8_t* valid, ImageRegion region, int lutWidth, int lutHeight,
    int cx, int cy, bool dual, double leftFirst, double leftSecond,
    double firstRadius, double secondRadius, float* acceptedX, float* acceptedCost)
{
    const std::size_t center = static_cast<std::size_t>(cy) * region.width + cx;
    if (!valid[center]) return false;
    const double firstCenter = firstRight[center];
    const double secondCenter = secondMatchingCoordinate(center, secondRight, rectifiedY, region, lutWidth, dual);
    if (!isfinite(firstCenter) || !isfinite(secondCenter)
        || !isfinite(leftFirst) || !isfinite(leftSecond)) return false;
    weighted_quadratic::Fit fit;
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
    double a[2][6]{}, rms[2]{};
    if (!fit.solve(a, rms) || rms[0] > firstRadius || (dual && rms[1] > secondRadius)) return false;
    double dx = 0.0, dy = 0.0;
    bool converged = false;
    for (int iteration = 0; iteration <= 8; ++iteration) {
        double first, second, j[4];
        if (!quadraticRightModel(a, dx, dy, dual, firstCenter, secondCenter, rectifiedY,
                region.x + cx, region.y + cy, lutWidth, lutHeight, &first, &second, j)) return false;
        const double determinant = j[0] * j[3] - j[1] * j[2];
        const double norm = j[0] * j[0] + j[1] * j[1] + j[2] * j[2] + j[3] * j[3];
        if (!isfinite(determinant) || norm <= 1.0e-12
            || fabs(determinant) <= 1.0e-6 * max(1.0, norm)) return false;
        const double r0 = leftFirst - first, r1 = leftSecond - second;
        const double cost = (r0 / firstRadius) * (r0 / firstRadius)
            + (r1 / secondRadius) * (r1 / secondRadius);
        if (cost <= 1.0e-12) { converged = true; break; }
        if (iteration == 8) break;
        const double sx = (j[3] * r0 - j[1] * r1) / determinant;
        const double sy = (j[0] * r1 - j[2] * r0) / determinant;
        if (!isfinite(sx) || !isfinite(sy)) return false;
        bool advanced = false;
        double damping = 1.0;
        for (int trial = 0; trial < 8; ++trial, damping *= 0.5) {
            const double nextX = dx + damping * sx, nextY = dy + damping * sy;
            if (fabs(nextX) > 1.0 || fabs(nextY) > 1.0) continue;
            double nf, ns, nj[4];
            if (!quadraticRightModel(a, nextX, nextY, dual, firstCenter, secondCenter, rectifiedY,
                    region.x + cx, region.y + cy, lutWidth, lutHeight, &nf, &ns, nj)) continue;
            const double e0 = (leftFirst - nf) / firstRadius, e1 = (leftSecond - ns) / secondRadius;
            if (e0 * e0 + e1 * e1 < cost) {
                dx = nextX; dy = nextY; advanced = true; break;
            }
        }
        if (!advanced) return false;
    }
    if (!converged) return false;
    return acceptRightRefinedCoordinate(firstRight, secondRight, rectifiedX, rectifiedY,
        region, lutWidth, lutHeight, cx, cy, dual, leftFirst, leftSecond,
        firstCenter, secondCenter, firstRadius, secondRadius, dx, dy, acceptedX, acceptedCost);
}
#endif
