#ifndef WEIGHTEDQUADRATICFIT_H
#define WEIGHTEDQUADRATICFIT_H

#include "weightedplanefit.h"
#ifdef __CUDACC__
#define QUAD_HD __host__ __device__
#else
#define QUAD_HD
#endif

namespace weighted_quadratic {
QUAD_HD inline void basis(double x, double y, double p[6])
{
    x *= 0.5; y *= 0.5;
    p[0] = 1.0; p[1] = x; p[2] = y;
    p[3] = x * x; p[4] = x * y; p[5] = y * y;
}
QUAD_HD inline void evaluate(const double a[6], double x, double y,
                             double* value, double* gx, double* gy)
{
    x *= 0.5; y *= 0.5;
    *value = a[0] + a[1] * x + a[2] * y + a[3] * x * x + a[4] * x * y + a[5] * y * y;
    *gx = 0.5 * (a[1] + 2.0 * a[3] * x + a[4] * y);
    *gy = 0.5 * (a[2] + a[4] * x + 2.0 * a[5] * y);
}

struct Fit
{
    int x[25]{}, y[25]{};
    double values[25][2]{};
    int count = 0;

    QUAD_HD void add(int dx, int dy, double first, double second)
    {
        if (count >= 25) return;
        x[count] = dx; y[count] = dy;
        values[count][0] = first; values[count][1] = second;
        ++count;
    }

    // Reorthogonalized QR on the weighted design matrix, without normal equations.
    QUAD_HD bool solve(double a[2][6], double rms[2]) const
    {
        if (count < 15) return false;
        double q[25][6]{}, rhs[25][2]{}, r[6][6]{}, sumWeight = 0.0;
        for (int n = 0; n < count; ++n) {
            double p[6]; basis(x[n], y[n], p);
            const double w = weighted_plane::weight(x[n]) * weighted_plane::weight(y[n]);
            const double sw = weighted_plane::root(w);
            sumWeight += w;
            for (int i = 0; i < 6; ++i) q[n][i] = sw * p[i];
            for (int c = 0; c < 2; ++c) rhs[n][c] = sw * values[n][c];
        }
        double maximumDiagonal = 0.0, minimumDiagonal = 1.0e300;
        for (int i = 0; i < 6; ++i) {
            for (int pass = 0; pass < 2; ++pass)
                for (int k = 0; k < i; ++k) {
                    double projection = 0.0;
                    for (int n = 0; n < count; ++n) projection += q[n][k] * q[n][i];
                    r[k][i] += projection;
                    for (int n = 0; n < count; ++n) q[n][i] -= projection * q[n][k];
                }
            double squaredNorm = 0.0;
            for (int n = 0; n < count; ++n) squaredNorm += q[n][i] * q[n][i];
            r[i][i] = weighted_plane::root(squaredNorm);
            if (!weighted_plane::finite(r[i][i])) return false;
            if (r[i][i] > maximumDiagonal) maximumDiagonal = r[i][i];
            if (r[i][i] < minimumDiagonal) minimumDiagonal = r[i][i];
            if (minimumDiagonal <= 1.0e-6 * maximumDiagonal) return false;
            for (int n = 0; n < count; ++n) q[n][i] /= r[i][i];
        }
        for (int c = 0; c < 2; ++c) {
            for (int i = 5; i >= 0; --i) {
                double value = 0.0;
                for (int n = 0; n < count; ++n) value += q[n][i] * rhs[n][c];
                for (int k = i + 1; k < 6; ++k) value -= r[i][k] * a[c][k];
                a[c][i] = value / r[i][i];
                if (!weighted_plane::finite(a[c][i])) return false;
            }
            double error = 0.0;
            for (int n = 0; n < count; ++n) {
                double value, gx, gy;
                evaluate(a[c], x[n], y[n], &value, &gx, &gy);
                const double delta = value - values[n][c];
                error += weighted_plane::weight(x[n]) * weighted_plane::weight(y[n]) * delta * delta;
            }
            rms[c] = weighted_plane::root(error / sumWeight);
            if (!weighted_plane::finite(rms[c])) return false;
        }
        return true;
    }
};
}
#undef QUAD_HD
#endif
