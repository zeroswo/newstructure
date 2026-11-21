#ifndef GLASSREFRACTION_H
#define GLASSREFRACTION_H

#include <cmath>

#ifdef __CUDACC__
#define GLASS_HD __host__ __device__
#else
#define GLASS_HD
#endif

/**
 * @brief 单层、两侧同介质的平面平行玻璃板折射模型。
 *
 * 光线进入玻璃后方向改变，穿出时重新变回入射方向，因此出射光线与入射光线
 * **严格平行**，只有起点被横移。所有出射光线都穿过"过光心、沿玻璃法向的轴"上
 * 的一点，轴高只依赖光线与法向的夹角：
 *
 *     c1 = v·n̂,  c2 = sqrt(1 - η²(1-c1²)),  η = 1/n_glass
 *     s(θ) = d·(1 - η·c1/c2)
 *
 * 平板沿法向平移只让出射点沿同一方向滑动，不改变直线本身，所以玻璃到相机的
 * 距离不可辨识，也不需要——标定只需 n、d 和法向。
 *
 * 本文件是 __host__ __device__ 双用实现，CPU 单元测试与 CUDA 三角化共用同一份
 * 数学，避免两处公式漂移。
 */
namespace glassrefraction {

GLASS_HD inline bool finite(double value)
{
#if defined(__CUDA_ARCH__)
    return isfinite(value);
#else
    return std::isfinite(value);
#endif
}

GLASS_HD inline double squareRoot(double value)
{
#if defined(__CUDA_ARCH__)
    return sqrt(value);
#else
    return std::sqrt(value);
#endif
}

/** @brief 平板参数。法向为相机坐标系下的单位向量，指向物方。 */
struct Plate
{
    double normal[3] = {0.0, 0.0, 1.0};
    double eta = 1.0;         ///< 1 / 玻璃折射率（相对空气）
    double thickness = 0.0;   ///< 与标定平移向量 T 同单位

    GLASS_HD bool valid() const
    {
        const double length2 = normal[0] * normal[0] + normal[1] * normal[1]
            + normal[2] * normal[2];
        return finite(eta) && eta > 0.0 && eta <= 1.0 && finite(thickness)
            && thickness >= 0.0 && finite(length2)
            && squareRoot(length2) > 1.0e-6;
    }
};

/**
 * @brief 由矫正坐标反解未去畸变的归一化方向。
 *
 * inverseRectificationH 是把 (xu,yu,1) 映射到 (x′,y′,1) 的矩阵 H 的逆，其中
 * H = P 左侧 3×3 新内参 × 极线矫正旋转。这里只做齐次除法与归一化，不再套畸变
 * 模型——方向与针孔相机完全一致，折射只改变起点。
 */
GLASS_HD inline bool directionFromRectified(const double inverseRectificationH[9],
                                            double rectifiedX,
                                            double rectifiedY,
                                            double direction[3])
{
    const double w = inverseRectificationH[6] * rectifiedX
        + inverseRectificationH[7] * rectifiedY + inverseRectificationH[8];
    if (!finite(w) || (w < 0.0 ? -w : w) <= 1.0e-15) {
        return false;
    }
    const double x = (inverseRectificationH[0] * rectifiedX
                      + inverseRectificationH[1] * rectifiedY
                      + inverseRectificationH[2]) / w;
    const double y = (inverseRectificationH[3] * rectifiedX
                      + inverseRectificationH[4] * rectifiedY
                      + inverseRectificationH[5]) / w;
    const double length = squareRoot(x * x + y * y + 1.0);
    if (!finite(length) || length <= 1.0e-15) {
        return false;
    }
    direction[0] = x / length;
    direction[1] = y / length;
    direction[2] = 1.0 / length;
    return finite(direction[0]) && finite(direction[1]) && finite(direction[2]);
}

GLASS_HD inline bool refractionCosines(const Plate& plate, const double direction[3],
                                       double& incidentCosine, double& refractedCosine)
{
    if (!plate.valid()) {
        return false;
    }
    incidentCosine = direction[0] * plate.normal[0]
        + direction[1] * plate.normal[1]
        + direction[2] * plate.normal[2];
    // 光线必须朝物方传播；掠射或反向时判死。
    if (!finite(incidentCosine) || incidentCosine <= 1.0e-9) {
        return false;
    }
    const double eta = plate.eta;
    const double sin2 = eta * eta * (1.0 - incidentCosine * incidentCosine);
    if (!finite(sin2) || sin2 >= 1.0) {
        return false;
    }
    refractedCosine = squareRoot(1.0 - sin2);
    return true;
}

/**
 * @brief 由出射方向求玻璃外那一段直线的起点。
 *
 * 起点取"过光心的平行平面"上的入射点，因此 origin 的长度单位与 T 一致。
 * axisHeight 非空时返回该光线与法向轴的交点高度 s(θ)，供诊断使用。
 */
GLASS_HD inline bool emergentRay(const Plate& plate,
                                 const double direction[3],
                                 double origin[3],
                                 double* axisHeight = nullptr)
{
    double c1, c2;
    if (!refractionCosines(plate, direction, c1, c2)) {
        return false;
    }
    const double eta = plate.eta;
    const double travel = plate.thickness / c2;
    // v2 = η·v + (c2 - η·c1)·n̂，出射方向仍是 v，起点 O = (d/c2)·v2。
    const double bend = c2 - eta * c1;
    origin[0] = travel * (eta * direction[0] + bend * plate.normal[0]);
    origin[1] = travel * (eta * direction[1] + bend * plate.normal[1]);
    origin[2] = travel * (eta * direction[2] + bend * plate.normal[2]);
    if (axisHeight != nullptr) {
        *axisHeight = plate.thickness - plate.thickness * eta * c1 / c2;
    }
    return finite(origin[0]) && finite(origin[1]) && finite(origin[2]);
}

/** @brief 取出射直线与玻璃法向轴的交点，双光线最近点求解可直接使用。 */
GLASS_HD inline bool emergentRayOnNormalAxis(const Plate& plate,
                                             const double direction[3],
                                             double origin[3])
{
    double c1, c2;
    if (!refractionCosines(plate, direction, c1, c2)) {
        return false;
    }
    // The glass-exit point differs from this origin by (d * eta / c2) * direction.
    const double height = plate.thickness * (1.0 - plate.eta * c1 / c2);
    origin[0] = height * plate.normal[0];
    origin[1] = height * plate.normal[1];
    origin[2] = height * plate.normal[2];
    return finite(origin[0]) && finite(origin[1]) && finite(origin[2]);
}

/** @brief 3×3 行优先矩阵乘向量。 */
GLASS_HD inline void applyMatrix3(const double matrix[9], const double vector[3],
                                  double result[3])
{
    result[0] = matrix[0] * vector[0] + matrix[1] * vector[1] + matrix[2] * vector[2];
    result[1] = matrix[3] * vector[0] + matrix[4] * vector[1] + matrix[5] * vector[2];
    result[2] = matrix[6] * vector[0] + matrix[7] * vector[1] + matrix[8] * vector[2];
}

/** @brief 把右相机的点（含平移）转到左相机坐标系：O_L = Rᵀ·(O_R - T)。 */
GLASS_HD inline void transformToLeft(const double rotationTranspose[9],
                                     const double translation[3],
                                     const double pointInRight[3],
                                     double pointInLeft[3])
{
    const double shifted[3] = {pointInRight[0] - translation[0],
                               pointInRight[1] - translation[1],
                               pointInRight[2] - translation[2]};
    applyMatrix3(rotationTranspose, shifted, pointInLeft);
}

/**
 * @brief 两条直线的最近点。
 *
 * 出射光线在空气中都是直线，正确配对时两线相交，因此把"两条折射光线相交"
 * 作为几何约束，取公垂线中点作为三维点。distance 返回两线最短距离，可用于
 * 判定配对的几何一致性。
 */
GLASS_HD inline bool intersectRays(const double origin1[3], const double direction1[3],
                                   const double origin2[3], const double direction2[3],
                                   double point[3], double* distance = nullptr,
                                   bool rejectNearParallel = true)
{
    const double w[3] = {origin1[0] - origin2[0], origin1[1] - origin2[1],
                         origin1[2] - origin2[2]};
    const double b = direction1[0] * direction2[0] + direction1[1] * direction2[1]
        + direction1[2] * direction2[2];
    const double d = direction1[0] * w[0] + direction1[1] * w[1] + direction1[2] * w[2];
    const double e = direction2[0] * w[0] + direction2[1] * w[1] + direction2[2] * w[2];
    const double denominator = 1.0 - b * b;
    // With the quality gate disabled, only require a nonsingular system.
    if (!finite(denominator) || denominator <= (rejectNearParallel ? 1.0e-9 : 0.0)) {
        return false;
    }
    const double first = (b * e - d) / denominator;
    const double second = (e - b * d) / denominator;
    const double point1[3] = {origin1[0] + first * direction1[0],
                              origin1[1] + first * direction1[1],
                              origin1[2] + first * direction1[2]};
    const double point2[3] = {origin2[0] + second * direction2[0],
                              origin2[1] + second * direction2[1],
                              origin2[2] + second * direction2[2]};
    point[0] = 0.5 * (point1[0] + point2[0]);
    point[1] = 0.5 * (point1[1] + point2[1]);
    point[2] = 0.5 * (point1[2] + point2[2]);
    if (distance != nullptr) {
        const double delta[3] = {point1[0] - point2[0], point1[1] - point2[1],
                                 point1[2] - point2[2]};
        *distance = squareRoot(delta[0] * delta[0] + delta[1] * delta[1]
                               + delta[2] * delta[2]);
    }
    return finite(point[0]) && finite(point[1]) && finite(point[2]);
}

} // namespace glassrefraction

#undef GLASS_HD
#endif // GLASSREFRACTION_H
