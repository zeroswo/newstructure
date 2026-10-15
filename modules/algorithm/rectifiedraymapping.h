#ifndef RECTIFIEDRAYMAPPING_H
#define RECTIFIEDRAYMAPPING_H
#include "weightedplanefit.h"
#ifdef __CUDACC__
#define RAY_HD __host__ __device__
#else
#define RAY_HD
#endif

// Maps a rectified ray back to original distorted camera pixels.
// inverseRectificationH = inverse(newK * R). Derivatives hold rectified Y fixed.
struct RectifiedRayMapping
{
    double fx, fy, cx, cy, skew;
    double distortion[5];
    double inverseRectificationH[9];

    RAY_HD bool evaluate(double sx, double sy, double* rawX, double* rawY,
                         double* dxds, double* dyds) const
    {
        const double* h = inverseRectificationH;
        const double w = h[6] * sx + h[7] * sy + h[8];
        if (!weighted_plane::finite(w) || (w < 0.0 ? -w : w) <= 1.0e-15) return false;
        const double x = (h[0] * sx + h[1] * sy + h[2]) / w;
        const double y = (h[3] * sx + h[4] * sy + h[5]) / w;
        const double gx = (h[0] - x * h[6]) / w;
        const double gy = (h[3] - y * h[6]) / w;
        const double r2 = x * x + y * y, gr2 = 2.0 * (x * gx + y * gy);
        const double k1 = distortion[0], k2 = distortion[1], k3 = distortion[4];
        const double p1 = distortion[2], p2 = distortion[3];
        const double radial = 1.0 + k1 * r2 + k2 * r2 * r2 + k3 * r2 * r2 * r2;
        const double gradRadial = (k1 + 2.0 * k2 * r2 + 3.0 * k3 * r2 * r2) * gr2;
        const double xd = x * radial + 2.0 * p1 * x * y + p2 * (r2 + 2.0 * x * x);
        const double yd = y * radial + p1 * (r2 + 2.0 * y * y) + 2.0 * p2 * x * y;
        const double cross = gx * y + x * gy;
        const double gxd = gx * radial + x * gradRadial + 2.0 * p1 * cross + p2 * (gr2 + 4.0 * x * gx);
        const double gyd = gy * radial + y * gradRadial + p1 * (gr2 + 4.0 * y * gy) + 2.0 * p2 * cross;
        *rawX = fx * xd + skew * yd + cx; *rawY = fy * yd + cy;
        *dxds = fx * gxd + skew * gyd; *dyds = fy * gyd;
        return weighted_plane::finite(*rawX) && weighted_plane::finite(*rawY)
            && weighted_plane::finite(*dxds) && weighted_plane::finite(*dyds);
    }
};
#undef RAY_HD
#endif
