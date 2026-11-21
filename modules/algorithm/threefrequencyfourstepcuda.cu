#include "threefrequencyfourstepcuda_p.h"

#include <cub/cub.cuh>
#include <cooperative_groups.h>
#include <cuda_runtime.h>
#include <cufft.h>
#include "rectifiedraymapping.h"
#include "glassrefraction.h"

#include <algorithm>
#include <cfloat>
#include <climits>
#include <cmath>
#include <cstdint>
#include <limits>
#include <new>
#include <numeric>
#include <mutex>
#include <string>
#include <vector>

namespace three_frequency_four_step_cuda {
namespace {

constexpr int kCameraCount = 2;
constexpr int kDirectionCount = 2;
constexpr int kFrequencyCount = 3;
constexpr int kPhaseStepCount = 4;
constexpr int kPlanesPerCamera = kFrequencyCount * kPhaseStepCount;
constexpr int kThreadCount = 256;
// Camera/Q constants are shared by CUDA contexts in this process. Serialize
// full geometry operations and reactivate each context's calibration before run.
std::mutex geometryExecutionMutex;
constexpr float kTwoPiFloat = 6.28318530717958647692F;
// 深度单位与标定平移向量T一致；当前离线重建仅保留两米范围内的点。
constexpr double kMaximumReconstructionDepth = 2000.0;
/**
 * 折射三角化的几何一致性门限：两条出射光线的最短距离与物距之比。
 * 2e-4 在当前标定下约等于 1.5 投影像素，用来剔除相位偶然相同但几何上
 * 不成立的配对（匹配阶段已不使用极线约束）。
 */
constexpr double kMaximumRayDistanceRatio = 2.0e-4;

struct HeterodyneParameters
{
    float periods[kFrequencyCount];
    float firstDifferenceSpatialFrequencies[2];
    float unambiguousCoordinateRange;
    float maximumResidualRadians;
    float minimumSquaredModulationAmplitude;
    int secondDifferenceSign;
    int rejectInconsistentMiddleFrequencyOrder;
};

void setError(std::string* errorMessage, const std::string& message)
{
    if (errorMessage != nullptr) {
        *errorMessage = message;
    }
}

/**
 * CUDA Runtime API均返回cudaError_t。集中检查可以确保任何显存分配、复制或Kernel
 * 错误都转换成上层能够显示的文本，而不是静默产生空结果。
 */
bool checkCuda(cudaError_t status,
               const char* operation,
               std::string* errorMessage)
{
    if (status == cudaSuccess) {
        return true;
    }
    setError(errorMessage,
             std::string(operation) + " failed: " + cudaGetErrorString(status));
    return false;
}

bool buildHeterodyneParameters(const MatchParameters& parameters,
                               int direction,
                               HeterodyneParameters* deviceParameters,
                               std::string* errorMessage)
{
    if (deviceParameters == nullptr) {
        setError(errorMessage, "Missing heterodyne parameter output.");
        return false;
    }
    if (direction < 0 || direction >= kDirectionCount) {
        setError(errorMessage, "Invalid fringe direction.");
        return false;
    }
    if (!std::isfinite(parameters.projectorCoordinateBinSizePixels)
        || parameters.projectorCoordinateBinSizePixels <= 0.0
        || !std::isfinite(parameters.epipolarBinSize)
        || parameters.epipolarBinSize <= 0.0
        || !std::isfinite(parameters.projectorCoordinateSearchRadiusPixels[direction])
        || parameters.projectorCoordinateSearchRadiusPixels[direction] <= 0.0
        || !std::isfinite(parameters.epipolarSearchRadiusPixels)
        || parameters.epipolarSearchRadiusPixels <= 0.0
        || (parameters.enableHeterodyneResidualRejection[direction]
            && (!std::isfinite(
                    parameters.maximumHeterodyneResidualRadians[direction])
                || parameters.maximumHeterodyneResidualRadians[direction] <= 0.0
                || parameters.maximumHeterodyneResidualRadians[direction]
                    > 0.5 * kTwoPiFloat))) {
        setError(errorMessage,
                 "Invalid projector-coordinate, epipolar, or heterodyne residual parameters.");
        return false;
    }

    for (int frequency = 0; frequency < kFrequencyCount; ++frequency) {
        const int period = parameters.fringePeriods[direction][frequency];
        if (period < 2 || period > 4096) {
            setError(errorMessage, "Fringe periods must be integers in [2, 4096].");
            return false;
        }
        for (int other = frequency + 1; other < kFrequencyCount; ++other) {
            if (period == parameters.fringePeriods[direction][other]) {
                setError(errorMessage, "The three fringe periods must be distinct.");
                return false;
            }
        }
        deviceParameters->periods[frequency] = static_cast<float>(period);
    }

    std::int64_t unambiguousRange = 1;
    for (const int period : parameters.fringePeriods[direction]) {
        const std::int64_t divisor = std::gcd(
            unambiguousRange, static_cast<std::int64_t>(period));
        const std::int64_t factor = period / divisor;
        if (unambiguousRange > 16777216LL / factor) {
            setError(errorMessage,
                     "The least common multiple of the fringe periods exceeds 16777216.");
            return false;
        }
        unambiguousRange *= factor;
    }

    // 在三频联合周期L内，各原始相位分别走L/T_i圈。二阶差分
    // (phi0-phi1)-(phi1-phi2)在L内走下面这么多圈。绝对值必须为1，
    // 才能由二阶差分相位在[0,L)内直接得到全局唯一粗坐标。
    const std::int64_t secondDifferenceCycles
        = unambiguousRange / parameters.fringePeriods[direction][0]
        - 2 * (unambiguousRange / parameters.fringePeriods[direction][1])
        + unambiguousRange / parameters.fringePeriods[direction][2];
    if (std::abs(secondDifferenceCycles) != 1) {
        setError(errorMessage,
                 "The selected fringe periods do not produce one globally unique "
                 "second-order difference cycle over their least-common-multiple range.");
        return false;
    }

    deviceParameters->unambiguousCoordinateRange
        = static_cast<float>(unambiguousRange);
    deviceParameters->maximumResidualRadians = static_cast<float>(
        parameters.maximumHeterodyneResidualRadians[direction]);
    deviceParameters->minimumSquaredModulationAmplitude
        = parameters.minimumSquaredModulationAmplitude[direction];
    deviceParameters->firstDifferenceSpatialFrequencies[0]
        = 1.0F / deviceParameters->periods[0]
        - 1.0F / deviceParameters->periods[1];
    deviceParameters->firstDifferenceSpatialFrequencies[1]
        = 1.0F / deviceParameters->periods[1]
        - 1.0F / deviceParameters->periods[2];
    deviceParameters->secondDifferenceSign
        = secondDifferenceCycles > 0 ? 1 : -1;
    deviceParameters->rejectInconsistentMiddleFrequencyOrder
        = parameters.rejectInconsistentMiddleFrequencyOrder[direction] ? 1 : 0;
    return true;
}

/**
 * 简单的RAII显存缓冲区。对象离开作用域时自动cudaFree，避免错误分支遗漏释放。
 */
template<typename T>
class DeviceBuffer
{
public:
    DeviceBuffer() = default;
    ~DeviceBuffer()
    {
        reset();
    }

    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;

    bool allocate(std::size_t count, std::string* errorMessage)
    {
        reset();
        if (count == 0) {
            return true;
        }

        T* pointer = nullptr;
        if (!checkCuda(cudaMalloc(reinterpret_cast<void**>(&pointer),
                                  count * sizeof(T)),
                       "cudaMalloc", errorMessage)) {
            return false;
        }
        data_ = pointer;
        count_ = count;
        return true;
    }

    void reset()
    {
        if (data_ != nullptr) {
            cudaFree(data_);
            data_ = nullptr;
            count_ = 0;
        }
    }

    T* data() { return data_; }
    const T* data() const { return data_; }
    std::size_t count() const { return count_; }

private:
    T* data_ = nullptr;
    std::size_t count_ = 0;
};

/**
 * 单个相机的GPU常量参数。
 * 这些矩阵在一次标定下不会变化，constant memory适合所有线程广播读取。
 */
struct DeviceCameraModel : RectifiedRayMapping
{
    double rectificationH[9];
};

__constant__ DeviceCameraModel g_cameraModels[kCameraCount];
__constant__ double g_reprojectionQ[16];

/** 折射三角化常量：各相机平板法向、折射率比与厚度，以及双目外参。 */
struct GlassDeviceModel
{
    double normal[kCameraCount][3];
    double eta;
    double thickness;
    bool enabled;
};

__constant__ GlassDeviceModel g_glassModel;
__constant__ double g_stereoRotationTranspose[9];
__constant__ double g_stereoTranslation[3];
__constant__ double g_leftRectificationRotation[9];

struct GridParameters
{
    double firstMinimum;
    double secondMinimum;
    double firstBinSize;
    double secondBinSize;
    int firstBinCount;
    int secondBinCount;
};

__device__ float wrapToTwoPi(float value)
{
    float wrapped = value - kTwoPiFloat * floorf(value / kTwoPiFloat);
    // 浮点舍入偶尔可能得到恰好2π，将其统一到半开区间[0,2π)。
    if (wrapped >= kTwoPiFloat) {
        wrapped = 0.0F;
    }
    return wrapped;
}

__device__ float circularPhaseDistance(float first, float second)
{
    const float difference = fabsf(first - second);
    return fminf(difference, kTwoPiFloat - difference);
}

/**
 * 一个线程完成一个整图原始像素的一整条坐标链：
 * K^-1归一化 -> 五参数逆畸变 -> 极线旋转和新内参投影。
 * 结果作为LUT常驻显存，重建时不再重复计算。
 */
__global__ void coordinateLutKernel(int width,
                                    int height,
                                    int side,
                                    float* rectX,
                                    float* rectY)
{
    const int xRaw = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    const int yRaw = static_cast<int>(blockIdx.y * blockDim.y + threadIdx.y);
    if (xRaw >= width || yRaw >= height || side >= kCameraCount) {
        return;
    }

    const std::size_t pixel = static_cast<std::size_t>(yRaw) * width + xRaw;
    const DeviceCameraModel& model = g_cameraModels[side];
    //命中+广播

    // K是标准上三角内参矩阵，齐次坐标的第三个分量恒为1。这里直接对方程
    // K * [xDistorted, yDistorted, 1]^T = [xRaw, yRaw, 1]^T 做从下向上回代：
    //   yDistorted = (yRaw - cy) / fy
    //   xDistorted = (xRaw - cx - skew * yDistorted) / fx
    // 相比先求完整K逆矩阵再逐像素相乘，这样少读取4个double，也省去了多次乘加
    // 和无意义的homogeneousW除法，同时仍保留参考XML中的非零skew项。
    const double distortedY = (static_cast<double>(yRaw) - model.cy) / model.fy;
    const double distortedX = (static_cast<double>(xRaw) - model.cx
                               - model.skew * distortedY) / model.fx;

    const double k1 = model.distortion[0];
    const double k2 = model.distortion[1];
    const double p1 = model.distortion[2];
    const double p2 = model.distortion[3];
    const double k3 = model.distortion[4];

    double undistortedX = distortedX;
    double undistortedY = distortedY;
    // 与OpenCV undistortPoints的默认迭代次数保持一致。固定次数也能避免线程分支发散。
    #pragma unroll
    for (int iteration = 0; iteration < 5; ++iteration) {
        const double radius2 = undistortedX * undistortedX
            + undistortedY * undistortedY;
        const double radius4 = radius2 * radius2;
        const double radius6 = radius4 * radius2;
        const double radial = 1.0 + k1 * radius2 + k2 * radius4 + k3 * radius6;
        const double deltaX = 2.0 * p1 * undistortedX * undistortedY
            + p2 * (radius2 + 2.0 * undistortedX * undistortedX);
        const double deltaY = p1 * (radius2 + 2.0 * undistortedY * undistortedY)
            + 2.0 * p2 * undistortedX * undistortedY;
        undistortedX = (distortedX - deltaX) / radial;
        undistortedY = (distortedY - deltaY) / radial;
    }

    // H已经在CPU上合并了新内参和极线矫正旋转，减少每个GPU线程的矩阵运算量。
    const double rectifiedXHomogeneous = model.rectificationH[0] * undistortedX
        + model.rectificationH[1] * undistortedY + model.rectificationH[2];
    const double rectifiedYHomogeneous = model.rectificationH[3] * undistortedX
        + model.rectificationH[4] * undistortedY + model.rectificationH[5];
    const double rectifiedW = model.rectificationH[6] * undistortedX
        + model.rectificationH[7] * undistortedY + model.rectificationH[8];

    if (!isfinite(rectifiedW) || fabs(rectifiedW) <= 1.0e-15) {
        rectX[pixel] = nanf("");
        rectY[pixel] = nanf("");
        return;
    }
    const double correctedX = rectifiedXHomogeneous / rectifiedW;
    const double correctedY = rectifiedYHomogeneous / rectifiedW;
    rectX[pixel] = isfinite(correctedX) ? static_cast<float>(correctedX) : nanf("");
    rectY[pixel] = isfinite(correctedY) ? static_cast<float>(correctedY) : nanf("");
}

template<typename Pixel>
__global__ void rawPhaseComponentsKernel(const Pixel* images,
                                         std::size_t pixelCount,
                                         float2* components)
{
    const std::size_t pixel = static_cast<std::size_t>(blockIdx.x)
        * blockDim.x + threadIdx.x;
    if (pixel >= pixelCount) {
        return;
    }

    for (int frequency = 0; frequency < kFrequencyCount; ++frequency) {
        const std::size_t firstPlane = static_cast<std::size_t>(
            frequency * kPhaseStepCount);
        const float cosineComponent = static_cast<float>(
            images[(firstPlane + 0) * pixelCount + pixel])
            - static_cast<float>(images[(firstPlane + 2) * pixelCount + pixel]);
        const float sineComponent = static_cast<float>(
            images[(firstPlane + 3) * pixelCount + pixel])
            - static_cast<float>(images[(firstPlane + 1) * pixelCount + pixel]);
        // 保留原始差分的符号和幅度，不先求相位或归一化。
        components[static_cast<std::size_t>(frequency) * pixelCount + pixel]
            = make_float2(cosineComponent, sineComponent);
    }
}

__global__ void filterModulationKernel(const float2* components, std::size_t pixelCount,
                                       float threshold, bool requirePreviouslyValid,
                                       std::uint8_t* validMask)
{
    const std::size_t pixel = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (pixel >= pixelCount || (requirePreviouslyValid && validMask[pixel] == 0U)) {
        return;
    }
    bool valid = true;
#pragma unroll
    for (int frequency = 0; frequency < kFrequencyCount; ++frequency) {
        const float2 cs = components[frequency * pixelCount + pixel];
        valid = valid && (cs.x * cs.x + cs.y * cs.y >= threshold);
    }
    validMask[pixel] = valid ? 1U : 0U;
}

__global__ void phaseComponentsToWrappedPhaseKernel(const float2* components,
                                                     std::size_t count,
                                                     float* phases)
{
    const std::size_t p = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (p >= count) return;
    const float2 pair = components[p];
    phases[p] = wrapToTwoPi(atan2f(pair.y, pair.x));
}

#include "wrappedphasetv.cuh"
#include "wrappedphaseswt.cuh"
#include "complexphasefilter.cuh"
#include "wrappedphasebm3d.cuh"
#include "wrappedphasewff.cuh"
#include "phaseenhancementpipeline.cuh"

// Imported phases carry no fringe amplitude. Work on the unit circle inside
// the finite rectangular ROI; its original camera offset is kept by the caller.
__global__ void wrappedPhaseComponentsKernel(const float* phases,
                                             std::size_t pixelCount,
                                             float2* components)
{
    const std::size_t p = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (p >= pixelCount) return;
    for (int f = 0; f < kFrequencyCount; ++f) {
        const std::size_t i = f * pixelCount + p;
        float sine, cosine;
        sincosf(phases[i], &sine, &cosine);
        components[i] = make_float2(cosine, sine);
    }
}

bool enhanceImportedPhases(const float* input, float2* components, float* output,
                          int width, int height, PhaseEnhancementOptions options,
                          SwtWorkspace& workspace,
                          TvWorkspace& tvWorkspace,
                          ComplexBm3dWorkspace& bm3dWorkspace, ComplexWffWorkspace& wffWorkspace,
                          cudaStream_t stream, std::string* errorMessage, DtcwtWorkspace* dtcwt = nullptr)
{
    options.dtcwt.inputSource = SwtInputSource::NormalizedComponents;
    options.swtInputSource = SwtInputSource::NormalizedComponents;
    options.tvInputSource = TvInputSource::NormalizedComponents;
    options.bm3d.inputSource = ComplexInputSource::NormalizedComponents;
    options.wff.inputSource = ComplexInputSource::NormalizedComponents;
    if (!validatePhaseEnhancement(options, errorMessage)) return false;
    const std::size_t count = static_cast<std::size_t>(width) * height;
    wrappedPhaseComponentsKernel<<<(count + kThreadCount - 1) / kThreadCount,
        kThreadCount, 0, stream>>>(input, count, components);
    if (!checkCuda(cudaGetLastError(), "construct imported unit C/S", errorMessage)) return false;
    if (count > 1 && (hasActiveSwt(options) || hasActiveDtcwt(options) || hasActiveTv(options) || hasActiveWff(options)
        || (hasActiveBm3d(options) && width >= options.bm3d.blockSize && height >= options.bm3d.blockSize)))
        return enhancePhaseComponents(components, output, width, height, options,
                                      workspace, tvWorkspace, bm3dWorkspace, wffWorkspace, stream, errorMessage, dtcwt);
    // Keep an exact bypass (including zero) instead of an atan2 round trip.
    return checkCuda(cudaMemcpyAsync(output, input, kFrequencyCount * count * sizeof(float),
        cudaMemcpyDeviceToDevice, stream), "copy unfiltered imported phases", errorMessage);
}

#include "pointcloudresidual.cuh"

/**
 * 三个可配置周期的包相位共同确定投影坐标。先计算相邻两组一阶差分，再对
 * 两组一阶差分计算二阶差分；二阶差分在三周期最小公倍范围内恰好走一圈，
 * 因而给出全局唯一粗坐标。粗坐标先分别解开两组一阶差分，再由两组一阶
 * 绝对相位逐级解三组原始整数级次。最终仍由三路展开相位做最小二乘细化；
 * RejectByResidual特化决定是否编译三路最大圆周残差硬判死。
 */
template<bool RejectByResidual>
__device__ bool solveProjectorCoordinate(const float phases[kFrequencyCount],
                                         HeterodyneParameters parameters,
                                         float* projectorCoordinate)
{
    const float firstDifference01 = wrapToTwoPi(phases[0] - phases[1]);
    const float firstDifference12 = wrapToTwoPi(phases[1] - phases[2]);
    const float secondDifference = parameters.secondDifferenceSign > 0
        ? wrapToTwoPi(firstDifference01 - firstDifference12)
        : wrapToTwoPi(firstDifference12 - firstDifference01);
    const float globalCoordinate
        = parameters.unambiguousCoordinateRange
            * secondDifference / kTwoPiFloat;

    if (!isfinite(globalCoordinate)) {
        *projectorCoordinate = nanf("");
        return false;
    }

    // 二阶差分粗坐标只负责解开两组一阶差分。这里保留一阶差分的符号空间
    // 频率，因此周期顺序改变时仍能恢复正向的投影坐标。
    const float firstDifferenceOrder01 = roundf(
        globalCoordinate * parameters.firstDifferenceSpatialFrequencies[0]
        - firstDifference01 / kTwoPiFloat);
    const float firstDifferenceOrder12 = roundf(
        globalCoordinate * parameters.firstDifferenceSpatialFrequencies[1]
        - firstDifference12 / kTwoPiFloat);
    const float absoluteFirstDifference01 = firstDifference01
        + kTwoPiFloat * firstDifferenceOrder01;
    const float absoluteFirstDifference12 = firstDifference12
        + kTwoPiFloat * firstDifferenceOrder12;
    const float firstDifferenceCoordinate01 = absoluteFirstDifference01
        / (kTwoPiFloat * parameters.firstDifferenceSpatialFrequencies[0]);
    const float firstDifferenceCoordinate12 = absoluteFirstDifference12
        / (kTwoPiFloat * parameters.firstDifferenceSpatialFrequencies[1]);

    // 再由相邻的一阶绝对相位解原始级次。中间频率会得到两份级次；关闭
    // 一致性判死时固定采用T1/T2这一路，开启且两份不同则立即判死。
    float orders[kFrequencyCount];
    orders[0] = roundf(firstDifferenceCoordinate01 / parameters.periods[0]
                       - phases[0] / kTwoPiFloat);
    const float middleOrderFrom01 = roundf(
        firstDifferenceCoordinate01 / parameters.periods[1]
        - phases[1] / kTwoPiFloat);
    const float middleOrderFrom12 = roundf(
        firstDifferenceCoordinate12 / parameters.periods[1]
        - phases[1] / kTwoPiFloat);
    orders[1] = middleOrderFrom01;
    orders[2] = roundf(firstDifferenceCoordinate12 / parameters.periods[2]
                       - phases[2] / kTwoPiFloat);

    if (!isfinite(firstDifferenceCoordinate01)
        || !isfinite(firstDifferenceCoordinate12)
        || (parameters.rejectInconsistentMiddleFrequencyOrder != 0
            && middleOrderFrom01 != middleOrderFrom12)) {
        *projectorCoordinate = nanf("");
        return false;
    }

    // 级次固定后，仍按原算法用三路展开相位共同做最小二乘精化。
    float numerator = 0.0F;
    float denominator = 0.0F;
#pragma unroll
    for (int frequency = 0; frequency < kFrequencyCount; ++frequency) {
        const float inversePeriod = 1.0F / parameters.periods[frequency];
        const float unwrappedPhase = phases[frequency]
            + kTwoPiFloat * orders[frequency];
        numerator += inversePeriod * unwrappedPhase;
        denominator += inversePeriod * inversePeriod;
    }
    const float refinedCoordinate = numerator
        / (kTwoPiFloat * denominator);

    if (!isfinite(refinedCoordinate)) {
        *projectorCoordinate = nanf("");
        return false;
    }

    if constexpr (RejectByResidual) {
        float maximumResidual = 0.0F;
#pragma unroll
        for (int frequency = 0; frequency < kFrequencyCount; ++frequency) {
            const float predictedPhase = wrapToTwoPi(
                kTwoPiFloat * refinedCoordinate / parameters.periods[frequency]);
            maximumResidual = fmaxf(
                maximumResidual,
                circularPhaseDistance(predictedPhase, phases[frequency]));
        }
        if (maximumResidual > parameters.maximumResidualRadians) {
            *projectorCoordinate = nanf("");
            return false;
        }
    }
    *projectorCoordinate = refinedCoordinate;
    return true;
}

template<bool RejectByResidual>
__global__ void solveProjectorCoordinateKernel(
    const float* wrappedPhase,
    std::size_t pixelCount,
    bool requirePreviouslyValid,
    std::uint8_t* validMask,
    HeterodyneParameters parameters,
    float* projectorCoordinate)
{
    const std::size_t pixel = static_cast<std::size_t>(blockIdx.x)
        * blockDim.x + threadIdx.x;
    if (pixel >= pixelCount) {
        return;
    }
    if (requirePreviouslyValid && validMask[pixel] == 0) {
        projectorCoordinate[pixel] = nanf("");
        return;
    }

    float phases[kFrequencyCount];
#pragma unroll
    for (int frequency = 0; frequency < kFrequencyCount; ++frequency) {
        phases[frequency]
            = wrappedPhase[static_cast<std::size_t>(frequency) * pixelCount + pixel];
    }
    validMask[pixel] = solveProjectorCoordinate<RejectByResidual>(
        phases, parameters, &projectorCoordinate[pixel]) ? 1U : 0U;
}

/**
 * 无相位增强时直接从四步图像求投影坐标。快速重建特化先检查三频调制度，
 * 再算包裹相位和外差残差。
 */
template<typename Pixel, bool RejectByResidual, bool FilterModulation>
__global__ void rawPhaseAndProjectorCoordinateKernel(
    const Pixel* images,
    std::size_t pixelCount,
    HeterodyneParameters parameters,
    bool requirePreviouslyValid,
    std::uint8_t* validMask,
    float* projectorCoordinate)
{
    const std::size_t pixel = static_cast<std::size_t>(blockIdx.x)
        * blockDim.x + threadIdx.x;
    if (pixel >= pixelCount) {
        return;
    }
    if (requirePreviouslyValid && validMask[pixel] == 0U) {
        projectorCoordinate[pixel] = nanf("");
        return;
    }

    float phases[kFrequencyCount];
    [[maybe_unused]] float2 components[kFrequencyCount];
#pragma unroll
    for (int frequency = 0; frequency < kFrequencyCount; ++frequency) {
        const std::size_t firstPlane = static_cast<std::size_t>(
            frequency * kPhaseStepCount);
        const float intensity0 = static_cast<float>(
            images[(firstPlane + 0) * pixelCount + pixel]);
        const float intensity1 = static_cast<float>(
            images[(firstPlane + 1) * pixelCount + pixel]);
        const float intensity2 = static_cast<float>(
            images[(firstPlane + 2) * pixelCount + pixel]);
        const float intensity3 = static_cast<float>(
            images[(firstPlane + 3) * pixelCount + pixel]);
        const float cosineComponent = intensity0 - intensity2;
        const float sineComponent = intensity3 - intensity1;
        if constexpr (FilterModulation) {
            const float squaredAmplitude = cosineComponent * cosineComponent
                + sineComponent * sineComponent;
            if (squaredAmplitude < parameters.minimumSquaredModulationAmplitude) {
                validMask[pixel] = 0U;
                projectorCoordinate[pixel] = nanf("");
                return;
            }
            components[frequency] = make_float2(cosineComponent, sineComponent);
        } else {
            phases[frequency] = wrapToTwoPi(atan2f(sineComponent, cosineComponent));
        }
    }
    if constexpr (FilterModulation) {
#pragma unroll
        for (int frequency = 0; frequency < kFrequencyCount; ++frequency) {
            phases[frequency] = wrapToTwoPi(
                atan2f(components[frequency].y, components[frequency].x));
        }
    }

    validMask[pixel] = solveProjectorCoordinate<RejectByResidual>(
        phases, parameters, &projectorCoordinate[pixel]) ? 1U : 0U;
}

void launchSolveProjectorCoordinate(
    int blockCount,
    cudaStream_t stream,
    const float* wrappedPhase,
    std::size_t pixelCount,
    bool requirePreviouslyValid,
    std::uint8_t* validMask,
    HeterodyneParameters parameters,
    bool rejectByResidual,
    float* projectorCoordinate)
{
    if (rejectByResidual) {
        solveProjectorCoordinateKernel<true><<<
            blockCount, kThreadCount, 0, stream>>>(
            wrappedPhase, pixelCount, requirePreviouslyValid, validMask,
            parameters, projectorCoordinate);
    } else {
        solveProjectorCoordinateKernel<false><<<
            blockCount, kThreadCount, 0, stream>>>(
            wrappedPhase, pixelCount, requirePreviouslyValid, validMask,
            parameters, projectorCoordinate);
    }
}

template<bool FilterModulation, typename Pixel>
void launchRawPhaseKernel(
    int blockCount,
    cudaStream_t stream,
    const Pixel* images,
    std::size_t pixelCount,
    HeterodyneParameters parameters,
    bool requirePreviouslyValid,
    bool rejectByResidual,
    std::uint8_t* validMask,
    float* projectorCoordinate)
{
    if (rejectByResidual) {
        rawPhaseAndProjectorCoordinateKernel<Pixel, true, FilterModulation><<<
            blockCount, kThreadCount, 0, stream>>>(
            images, pixelCount, parameters,
            requirePreviouslyValid, validMask, projectorCoordinate);
    } else {
        rawPhaseAndProjectorCoordinateKernel<Pixel, false, FilterModulation><<<
            blockCount, kThreadCount, 0, stream>>>(
            images, pixelCount, parameters,
            requirePreviouslyValid, validMask, projectorCoordinate);
    }
}

template<typename Pixel>
void launchRawPhaseAndProjectorCoordinate(
    int blockCount, cudaStream_t stream, const Pixel* images, std::size_t pixelCount,
    HeterodyneParameters parameters, bool requirePreviouslyValid, bool rejectByResidual,
    std::uint8_t* validMask, float* projectorCoordinate)
{
    if (parameters.minimumSquaredModulationAmplitude > 0.0F) {
        launchRawPhaseKernel<true>(blockCount, stream, images, pixelCount, parameters,
            requirePreviouslyValid, rejectByResidual, validMask, projectorCoordinate);
    } else {
        launchRawPhaseKernel<false>(blockCount, stream, images, pixelCount, parameters,
            requirePreviouslyValid, rejectByResidual, validMask, projectorCoordinate);
    }
}

__global__ void applyCombinedValidityKernel(
    const std::uint8_t* validMask,
    std::size_t pixelCount,
    float* projectorCoordinate)
{
    const std::size_t pixel = static_cast<std::size_t>(blockIdx.x)
        * blockDim.x + threadIdx.x;
    if (pixel < pixelCount && validMask[pixel] == 0U) {
        projectorCoordinate[pixel] = nanf("");
    }
}

__device__ int clampBin(int value, int count)
{
    return max(0, min(value, count - 1));
}

__device__ int gridKey(float firstCoordinate,
                       double secondCoordinate,
                       const GridParameters& grid)
{
    const int firstBin = clampBin(
        static_cast<int>(floor((static_cast<double>(firstCoordinate)
                                - grid.firstMinimum) / grid.firstBinSize)),
        grid.firstBinCount);
    const int secondBin = clampBin(
        static_cast<int>(floor((secondCoordinate - grid.secondMinimum)
                               / grid.secondBinSize)),
        grid.secondBinCount);
    // 二维bin展平成唯一的一维单元编号，是不产生碰撞的perfect hash。
    return secondBin * grid.firstBinCount + firstBin;
}

__device__ std::size_t coordinateLutIndex(std::size_t roiPixel,
                                          ImageRegion region,
                                          int lutWidth)
{
    const int xLocal = static_cast<int>(
        roiPixel % static_cast<std::size_t>(region.width));
    const int yLocal = static_cast<int>(
        roiPixel / static_cast<std::size_t>(region.width));
    return static_cast<std::size_t>(region.y + yLocal) * lutWidth
        + region.x + xLocal;
}

__device__ float secondMatchingCoordinate(
    std::size_t pixel,
    const float* secondProjectorCoordinate,
    const float* rectifiedYLookup,
    ImageRegion region,
    int lutWidth,
    bool useDualPhase)
{
    return useDualPhase
        ? secondProjectorCoordinate[pixel]
        : rectifiedYLookup[coordinateLutIndex(pixel, region, lutWidth)];
}

/**
 * 对行优先单通道浮点图做双线性采样。只有权重非零的角点必须为有限值，因而在
 * 恰好落到整数像素时不会被零权重邻点的NaN误伤。
 */
__device__ float bilinearImageValue(const float* values,
                                    double x,
                                    double y,
                                    int width,
                                    int height)
{
    if (values == nullptr || width <= 0 || height <= 0
        || !isfinite(x) || !isfinite(y)
        || x < 0.0 || y < 0.0
        || x > static_cast<double>(width - 1)
        || y > static_cast<double>(height - 1)) {
        return nanf("");
    }

    const int x0 = static_cast<int>(floor(x));
    const int y0 = static_cast<int>(floor(y));
    const int x1 = min(x0 + 1, width - 1);
    const int y1 = min(y0 + 1, height - 1);
    const double fractionX = x - x0;
    const double fractionY = y - y0;
    const double weights[4] = {
        (1.0 - fractionX) * (1.0 - fractionY),
        fractionX * (1.0 - fractionY),
        (1.0 - fractionX) * fractionY,
        fractionX * fractionY
    };
    const float samples[4] = {
        values[static_cast<std::size_t>(y0) * width + x0],
        values[static_cast<std::size_t>(y0) * width + x1],
        values[static_cast<std::size_t>(y1) * width + x0],
        values[static_cast<std::size_t>(y1) * width + x1]
    };

    double interpolated = 0.0;
    for (int sample = 0; sample < 4; ++sample) {
        if (weights[sample] <= 0.0) {
            continue;
        }
        if (!isfinite(samples[sample])) {
            return nanf("");
        }
        interpolated += weights[sample] * samples[sample];
    }
    return static_cast<float>(interpolated);
}

/**
 * 右图像的第二个网格坐标。极线模式用矫正 Y；折射模式换成投影 Y，
 * 使网格完全由两个投影坐标构成，几何量不参与匹配。
 */
template<bool ProjectorSecondAxis>
__device__ float gridSecondCoordinate(const float* secondCoordinateRight,
                                      const float* rectifiedYRightLut,
                                      std::size_t pixel,
                                      ImageRegion rightRegion,
                                      int lutWidth)
{
    if constexpr (ProjectorSecondAxis) {
        return secondCoordinateRight != nullptr ? secondCoordinateRight[pixel]
                                                : nanf("");
    } else {
        return rectifiedYRightLut[coordinateLutIndex(pixel, rightRegion, lutWidth)];
    }
}

template<bool ProjectorSecondAxis>
__global__ void countRightGridKernel(const float* firstCoordinateRight,
                                     const float* secondCoordinateRight,
                                     const float* rectifiedYRightLut,
                                     const std::uint8_t* validMaskRight,
                                     std::size_t pixelCount,
                                     ImageRegion rightRegion,
                                     int lutWidth,
                                     GridParameters grid,
                                     std::uint32_t* cellCounts)
{
    const std::size_t pixel = static_cast<std::size_t>(blockIdx.x)
        * blockDim.x + threadIdx.x;
    if (pixel >= pixelCount || validMaskRight[pixel] == 0
        || !isfinite(firstCoordinateRight[pixel])) {
        return;
    }
    const float secondCoordinate = gridSecondCoordinate<ProjectorSecondAxis>(
        secondCoordinateRight, rectifiedYRightLut, pixel, rightRegion, lutWidth);
    if (!isfinite(secondCoordinate)) {
        return;
    }
    const int key = gridKey(firstCoordinateRight[pixel],
                            static_cast<double>(secondCoordinate), grid);
    atomicAdd(&cellCounts[key], 1U);
}

template<bool ProjectorSecondAxis>
__global__ void scatterRightGridKernel(const float* firstCoordinateRight,
                                       const float* secondCoordinateRight,
                                       const float* rectifiedYRightLut,
                                       const std::uint8_t* validMaskRight,
                                       std::size_t pixelCount,
                                       ImageRegion rightRegion,
                                       int lutWidth,
                                       GridParameters grid,
                                       std::uint32_t* cellCursors,
                                       std::uint32_t* orderedRightIndices)
{
    const std::size_t pixel = static_cast<std::size_t>(blockIdx.x)
        * blockDim.x + threadIdx.x;
    if (pixel >= pixelCount || validMaskRight[pixel] == 0
        || !isfinite(firstCoordinateRight[pixel])) {
        return;
    }
    const float secondCoordinate = gridSecondCoordinate<ProjectorSecondAxis>(
        secondCoordinateRight, rectifiedYRightLut, pixel, rightRegion, lutWidth);
    if (!isfinite(secondCoordinate)) {
        return;
    }
    const int key = gridKey(firstCoordinateRight[pixel],
                            static_cast<double>(secondCoordinate), grid);
    // cellCursors初始值是每个桶的offset。atomicAdd为当前线程分配唯一写入位置。
    const std::uint32_t destination = atomicAdd(&cellCursors[key], 1U);
    orderedRightIndices[destination] = static_cast<std::uint32_t>(pixel);
}

__global__ void writeFinalGridOffsetKernel(const std::uint32_t* cellCounts,
                                           std::uint32_t* cellOffsets,
                                           int cellCount)
{
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        cellOffsets[cellCount] = cellOffsets[cellCount - 1]
            + cellCounts[cellCount - 1];
    }
}

// Threads that reach the same successful path reserve one contiguous range per warp.
__device__ std::uint32_t reserveCompactedIndices(std::uint32_t* count)
{
    const auto group = cooperative_groups::coalesced_threads();
    std::uint32_t first = 0;
    if (group.thread_rank() == 0) first = atomicAdd(count, group.size());
    return group.shfl(first, 0) + group.thread_rank();
}

/**
 * 左图到右图的粗匹配。Refraction=true 时网格与门限都只用两个投影坐标
 * (uₚ, vₚ)，不再出现矫正 Y；否则保持原有的相位—极线语义。
 */
template<bool Refraction>
__global__ void matchLeftToRightKernel(const float* firstCoordinateLeft,
                                       const float* firstCoordinateRight,
                                       const float* secondCoordinateLeft,
                                       const float* secondCoordinateRight,
                                       const float* rectifiedYLeftLut,
                                       const float* rectifiedYRightLut,
                                       const std::uint8_t* validMaskLeft,
                                       std::size_t leftPixelCount,
                                       ImageRegion leftRegion,
                                       ImageRegion rightRegion,
                                       int lutWidth,
                                       bool useDualPhase,
                                       GridParameters grid,
                                       const std::uint32_t* cellOffsets,
                                       const std::uint32_t* orderedRightIndices,
                                       int firstBinSearchRadius,
                                       int secondBinSearchRadius,
                                       double maximumFirstCoordinateError,
                                       double maximumSecondCoordinateError,
                                       double maximumEpipolarError,
                                       std::int32_t* matchedRightIndex,
                                       float* matchedCost,
                                       std::uint32_t* coarseMatchedCount)
{
    const std::size_t leftPixel = static_cast<std::size_t>(blockIdx.x)
        * blockDim.x + threadIdx.x;
    if (leftPixel >= leftPixelCount) {
        return;
    }
    if (validMaskLeft[leftPixel] == 0
        || !isfinite(firstCoordinateLeft[leftPixel])) {
        matchedRightIndex[leftPixel] = -1;
        if (matchedCost) matchedCost[leftPixel] = FLT_MAX;
        return;
    }

    const float leftFirstCoordinate = firstCoordinateLeft[leftPixel];
    // 极线模式第二坐标是矫正 Y；折射模式换成投影 Y，整个匹配过程不含几何量。
    const float leftRectifiedY = Refraction
        ? 0.0F
        : rectifiedYLeftLut[coordinateLutIndex(leftPixel, leftRegion, lutWidth)];
    const float leftSecondCoordinate = Refraction
        ? secondCoordinateLeft[leftPixel]
        : (useDualPhase ? secondCoordinateLeft[leftPixel] : leftRectifiedY);
    if (!isfinite(leftSecondCoordinate)
        || (!Refraction && !isfinite(leftRectifiedY))) {
        matchedRightIndex[leftPixel] = -1;
        if (matchedCost) matchedCost[leftPixel] = FLT_MAX;
        return;
    }
    const int centerFirstBin = static_cast<int>(floor(
        (static_cast<double>(leftFirstCoordinate) - grid.firstMinimum)
        / grid.firstBinSize));
    const double centerSecondValue = Refraction
        ? static_cast<double>(leftSecondCoordinate)
        : static_cast<double>(leftRectifiedY);
    const int centerSecondBin = static_cast<int>(floor(
        (centerSecondValue - grid.secondMinimum) / grid.secondBinSize));

    double bestScoreSquared = DBL_MAX;
    std::int32_t bestRightIndex = -1;
    for (int secondOffset = -secondBinSearchRadius;
         secondOffset <= secondBinSearchRadius;
         ++secondOffset) {
        const int secondBin = centerSecondBin + secondOffset;
        if (secondBin < 0 || secondBin >= grid.secondBinCount) {
            continue;
        }
        for (int firstOffset = -firstBinSearchRadius;
             firstOffset <= firstBinSearchRadius;
             ++firstOffset) {
            const int firstBin = centerFirstBin + firstOffset;
            if (firstBin < 0 || firstBin >= grid.firstBinCount) {
                continue;
            }

            const int key = secondBin * grid.firstBinCount + firstBin;
            const std::uint32_t begin = cellOffsets[key];
            const std::uint32_t end = cellOffsets[key + 1];
            for (std::uint32_t position = begin; position < end; ++position) {
                const std::uint32_t rightPixel = orderedRightIndices[position];
                const double firstError = fabs(static_cast<double>(leftFirstCoordinate)
                                               - firstCoordinateRight[rightPixel]);
                if (firstError > maximumFirstCoordinateError) continue;
                const double normalizedFirstError = firstError / maximumFirstCoordinateError;
                double scoreSquared = normalizedFirstError * normalizedFirstError;
                if (scoreSquared > bestScoreSquared) continue;

                if constexpr (Refraction) {
                    const double secondError = fabs(static_cast<double>(leftSecondCoordinate)
                                                    - secondCoordinateRight[rightPixel]);
                    if (!isfinite(secondError)
                        || secondError > maximumSecondCoordinateError) continue;
                    const double normalizedSecondError
                        = secondError / maximumSecondCoordinateError;
                    scoreSquared += normalizedSecondError * normalizedSecondError;
                } else {
                    const float rightRectifiedY = rectifiedYRightLut[coordinateLutIndex(rightPixel, rightRegion, lutWidth)];
                    if (fabs(static_cast<double>(leftRectifiedY) - rightRectifiedY) > maximumEpipolarError) continue;
                    if (useDualPhase) {
                        const double secondError = fabs(static_cast<double>(leftSecondCoordinate)
                                                        - secondCoordinateRight[rightPixel]);
                        if (secondError > maximumSecondCoordinateError) continue;
                        const double normalizedSecondError = secondError / maximumSecondCoordinateError;
                        scoreSquared += normalizedSecondError * normalizedSecondError;
                    }
                }
                if (scoreSquared < bestScoreSquared
                    || (scoreSquared == bestScoreSquared
                        && (bestRightIndex < 0
                            || rightPixel < static_cast<std::uint32_t>(bestRightIndex)))) {
                    bestScoreSquared = scoreSquared;
                    bestRightIndex = static_cast<std::int32_t>(rightPixel);
                }
            }
        }
    }

    matchedRightIndex[leftPixel] = bestRightIndex;
    if (bestRightIndex >= 0) reserveCompactedIndices(coarseMatchedCount);
    if (matchedCost) {
        matchedCost[leftPixel] = bestRightIndex < 0
            ? FLT_MAX
            : static_cast<float>(sqrt(bestScoreSquared));
    }
}

// Search successive rings of the existing projector-coordinate grid. A ring
// can end the search only when every unvisited cell is farther away.
__global__ void matchNearestProjectorCodeKernel(
    const float* leftX, const float* leftY, const float* rightX, const float* rightY,
    const std::uint8_t* validLeft, std::size_t leftCount, GridParameters grid,
    const std::uint32_t* cellOffsets, const std::uint32_t* rightIndices,
    std::int32_t* matches, float* costs, std::uint32_t* matchedCount)
{
    const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= leftCount) return;
    matches[i] = -1;
    if (costs) costs[i] = FLT_MAX;
    const double x = leftX[i], y = leftY[i];
    if (!validLeft[i] || !isfinite(x) || !isfinite(y)
        || cellOffsets[grid.firstBinCount * grid.secondBinCount] == 0) return;

    const int key = gridKey(x, y, grid);
    int lowX = key % grid.firstBinCount, highX = lowX;
    int lowY = key / grid.firstBinCount, highY = lowY;
    double bestSquared = DBL_MAX;
    int bestIndex = -1;
    const auto scanCell = [&](int col, int row) {
        const int cell = row * grid.firstBinCount + col;
        for (std::uint32_t j = cellOffsets[cell]; j < cellOffsets[cell + 1]; ++j) {
            const int index = static_cast<int>(rightIndices[j]);
            const double dx = x - rightX[index], dy = y - rightY[index];
            const double squared = dx * dx + dy * dy;
            if (squared < bestSquared || (squared == bestSquared && index < bestIndex)) {
                bestSquared = squared;
                bestIndex = index;
            }
        }
    };
    scanCell(lowX, lowY);
    while (true) {
        const bool west = lowX > 0, east = highX + 1 < grid.firstBinCount;
        const bool south = lowY > 0, north = highY + 1 < grid.secondBinCount;
        if (!west && !east && !south && !north) break;
        double lowerBound = DBL_MAX;
        if (west) lowerBound = min(lowerBound, x - (grid.firstMinimum + lowX * grid.firstBinSize));
        if (east) lowerBound = min(lowerBound, grid.firstMinimum + (highX + 1) * grid.firstBinSize - x);
        if (south) lowerBound = min(lowerBound, y - (grid.secondMinimum + lowY * grid.secondBinSize));
        if (north) lowerBound = min(lowerBound, grid.secondMinimum + (highY + 1) * grid.secondBinSize - y);
        if (lowerBound > 0 && bestSquared < lowerBound * lowerBound) break;

        if (west) for (int row = lowY; row <= highY; ++row) scanCell(lowX - 1, row);
        if (east) for (int row = lowY; row <= highY; ++row) scanCell(highX + 1, row);
        lowX -= west;
        highX += east;
        if (south) for (int col = lowX; col <= highX; ++col) scanCell(col, lowY - 1);
        if (north) for (int col = lowX; col <= highX; ++col) scanCell(col, highY + 1);
        lowY -= south;
        highY += north;
    }
    matches[i] = bestIndex;
    if (bestIndex >= 0) {
        reserveCompactedIndices(matchedCount);
        if (costs) costs[i] = static_cast<float>(sqrt(bestSquared));
    }
}

#include "epipolarplanerefinement.cuh"

/**
 * 在整数右图候选附近对两个匹配坐标做一次Newton细化。极线模式使用
 * F=(投影X, 矫正Y)，双相位模式使用F=(投影X, 投影Y)。Jacobian由中心点的
 * 上下左右邻点作中央差分，并用2x2显式逆矩阵公式求解原始右图坐标增量。
 *
 * 任一保护条件失败时保留整数候选的矫正X坐标，使亚像素细化不会降低原有点云
 * 有效率。成功时同时把matchCost更新为细化后的模式对应代价。
 */
template<bool Refraction>
__global__ void refineMatchedRightCoordinateKernel(
    const float* firstCoordinateLeft,
    const float* firstCoordinateRight,
    const float* secondCoordinateLeft,
    const float* secondCoordinateRight,
    const float* rectifiedXRightLut,
    const float* rectifiedYLeftLut,
    const float* rectifiedYRightLut,
    const std::uint8_t* validMaskRight,
    const std::int32_t* matchedRightIndex,
    std::size_t leftPixelCount,
    ImageRegion leftRegion,
    ImageRegion rightRegion,
    int lutWidth,
    int lutHeight,
    bool useDualPhase,
    SubpixelRefinementMethod subpixelMethod,
    double maximumFirstCoordinateError,
    double maximumSecondCoordinateError,
    double maximumEpipolarError,
    float* matchedCost,
    float* refinedRightRectifiedX,
    float* refinedRightOriginalX,
    float* refinedRightOriginalY,
    std::uint32_t* subpixelRefinedCount)
{
    const std::size_t leftPixel = static_cast<std::size_t>(blockIdx.x)
        * blockDim.x + threadIdx.x;
    if (leftPixel >= leftPixelCount) {
        return;
    }

    const std::int32_t rightPixelSigned = matchedRightIndex[leftPixel];
    if (rightPixelSigned < 0) {
        refinedRightRectifiedX[leftPixel] = nanf("");
        if (refinedRightOriginalX != nullptr) refinedRightOriginalX[leftPixel] = nanf("");
        if (refinedRightOriginalY != nullptr) refinedRightOriginalY[leftPixel] = nanf("");
        return;
    }

    const std::size_t rightPixel = static_cast<std::size_t>(rightPixelSigned);
    const std::size_t rightLutPixel = coordinateLutIndex(
        rightPixel, rightRegion, lutWidth);
    // 默认结果是原来的整数匹配；后续任一检查失败都安全退回这里。
    refinedRightRectifiedX[leftPixel] = rectifiedXRightLut[rightLutPixel];

    const int centerX = static_cast<int>(
        rightPixel % static_cast<std::size_t>(rightRegion.width));
    const int centerY = static_cast<int>(
        rightPixel / static_cast<std::size_t>(rightRegion.width));
    // 折射三角化按原图坐标取右图光线，因此整点候选也先写入。
    if (refinedRightOriginalX != nullptr) {
        refinedRightOriginalX[leftPixel] = static_cast<float>(rightRegion.x + centerX);
    }
    if (refinedRightOriginalY != nullptr) {
        refinedRightOriginalY[leftPixel] = static_cast<float>(rightRegion.y + centerY);
    }
    if (centerX <= 0 || centerX >= rightRegion.width - 1
        || centerY <= 0 || centerY >= rightRegion.height - 1) {
        return;
    }

    if (subpixelMethod == SubpixelRefinementMethod::EpipolarPlane1D) {
        float refinedX = 0.0F, refinedCost = 0.0F;
        if (tryEpipolarPlaneRefinement(firstCoordinateRight, secondCoordinateRight,
                rectifiedXRightLut, rectifiedYRightLut, validMaskRight,
                rightRegion, lutWidth, lutHeight, centerX, centerY, useDualPhase,
                firstCoordinateLeft[leftPixel], secondMatchingCoordinate(
                    leftPixel, secondCoordinateLeft, rectifiedYLeftLut, leftRegion, lutWidth, useDualPhase),
                rectifiedYLeftLut[coordinateLutIndex(leftPixel, leftRegion, lutWidth)],
                maximumFirstCoordinateError, maximumSecondCoordinateError, &refinedX, &refinedCost)) {
            refinedRightRectifiedX[leftPixel] = refinedX;
            if (matchedCost) matchedCost[leftPixel] = refinedCost;
            reserveCompactedIndices(subpixelRefinedCount);
        }
        // This method's failures retain the integer candidate directly.
        return;
    }
    const std::size_t minusX = rightPixel - 1;
    const std::size_t plusX = rightPixel + 1;
    const std::size_t minusY = rightPixel
        - static_cast<std::size_t>(rightRegion.width);
    const std::size_t plusY = rightPixel
        + static_cast<std::size_t>(rightRegion.width);
    if (validMaskRight[rightPixel] == 0
        || validMaskRight[minusX] == 0 || validMaskRight[plusX] == 0
        || validMaskRight[minusY] == 0 || validMaskRight[plusY] == 0) {
        return;
    }

    const double firstCenter = firstCoordinateRight[rightPixel];
    const double firstMinusX = firstCoordinateRight[minusX];
    const double firstPlusX = firstCoordinateRight[plusX];
    const double firstMinusY = firstCoordinateRight[minusY];
    const double firstPlusY = firstCoordinateRight[plusY];
    const double secondCenter = secondMatchingCoordinate(
        rightPixel, secondCoordinateRight, rectifiedYRightLut,
        rightRegion, lutWidth, useDualPhase);
    const double secondMinusX = secondMatchingCoordinate(
        minusX, secondCoordinateRight, rectifiedYRightLut,
        rightRegion, lutWidth, useDualPhase);
    const double secondPlusX = secondMatchingCoordinate(
        plusX, secondCoordinateRight, rectifiedYRightLut,
        rightRegion, lutWidth, useDualPhase);
    const double secondMinusY = secondMatchingCoordinate(
        minusY, secondCoordinateRight, rectifiedYRightLut,
        rightRegion, lutWidth, useDualPhase);
    const double secondPlusY = secondMatchingCoordinate(
        plusY, secondCoordinateRight, rectifiedYRightLut,
        rightRegion, lutWidth, useDualPhase);
    if (!isfinite(firstCenter)
        || !isfinite(firstMinusX) || !isfinite(firstPlusX)
        || !isfinite(firstMinusY) || !isfinite(firstPlusY)
        || !isfinite(secondCenter)
        || !isfinite(secondMinusX) || !isfinite(secondPlusX)
        || !isfinite(secondMinusY) || !isfinite(secondPlusY)) {
        return;
    }

    const double leftFirst = firstCoordinateLeft[leftPixel];
    const double leftSecond = secondMatchingCoordinate(
        leftPixel, secondCoordinateLeft, rectifiedYLeftLut,
        leftRegion, lutWidth, useDualPhase);
    if (!isfinite(leftFirst) || !isfinite(leftSecond)) {
        return;
    }

    // J = [du/dx du/dy; ds/dx ds/dy]，s在两种模式下分别为矫正Y或投影Y。
    const double j00 = 0.5 * (firstPlusX - firstMinusX);
    const double j01 = 0.5 * (firstPlusY - firstMinusY);
    const double j10 = 0.5 * (secondPlusX - secondMinusX);
    const double j11 = 0.5 * (secondPlusY - secondMinusY);
    const double determinant = j00 * j11 - j01 * j10;
    const double jacobianNormSquared = j00 * j00 + j01 * j01
        + j10 * j10 + j11 * j11;
    if (!isfinite(determinant) || !isfinite(jacobianNormSquared)
        || jacobianNormSquared <= 1.0e-12
        || fabs(determinant)
            <= 1.0e-6 * max(1.0, jacobianNormSquared)) {
        return;
    }

    const double firstResidual = leftFirst - firstCenter;
    const double secondResidual = leftSecond - secondCenter;
    // 2x2显式逆矩阵：delta = J^{-1} * residual。
    const double deltaX = (j11 * firstResidual
                           - j01 * secondResidual) / determinant;
    const double deltaY = (j00 * secondResidual
                           - j10 * firstResidual) / determinant;
    constexpr double kMaximumSubpixelOffset = 1.0;
    if (!isfinite(deltaX) || !isfinite(deltaY)
        || fabs(deltaX) > kMaximumSubpixelOffset
        || fabs(deltaY) > kMaximumSubpixelOffset) {
        return;
    }

    const double refinedLocalX = centerX + deltaX;
    const double refinedLocalY = centerY + deltaY;
    const float refinedFirst = bilinearImageValue(
        firstCoordinateRight, refinedLocalX, refinedLocalY,
        rightRegion.width, rightRegion.height);
    const double refinedOriginalX = rightRegion.x + refinedLocalX;
    const double refinedOriginalY = rightRegion.y + refinedLocalY;
    const float refinedSecond = useDualPhase
        ? bilinearImageValue(secondCoordinateRight,
                             refinedLocalX, refinedLocalY,
                             rightRegion.width, rightRegion.height)
        : bilinearImageValue(rectifiedYRightLut,
                             refinedOriginalX, refinedOriginalY,
                             lutWidth, lutHeight);
    const float refinedRectifiedX = bilinearImageValue(
        rectifiedXRightLut, refinedOriginalX, refinedOriginalY,
        lutWidth, lutHeight);
    if (!isfinite(refinedFirst) || !isfinite(refinedSecond)
        || !isfinite(refinedRectifiedX)) {
        return;
    }

    if constexpr (!Refraction) {
        // 极线模式与双相位的几何一致性校验；折射模式的几何约束在三角化阶段。
        if (useDualPhase) {
            const float refinedY = bilinearImageValue(rectifiedYRightLut, refinedOriginalX, refinedOriginalY,
                                                      lutWidth, lutHeight);
            const float leftY = rectifiedYLeftLut[coordinateLutIndex(leftPixel, leftRegion, lutWidth)];
            if (!isfinite(refinedY) || fabs(static_cast<double>(leftY) - refinedY) > maximumEpipolarError) return;
        }
    }

    const double refinedFirstError = fabs(leftFirst - refinedFirst);
    const double refinedSecondError = fabs(leftSecond - refinedSecond);
    if (refinedFirstError > maximumFirstCoordinateError
        || refinedSecondError > maximumSecondCoordinateError) {
        return;
    }

    const double coarseFirstNormalized
        = fabs(firstResidual) / maximumFirstCoordinateError;
    const double coarseSecondNormalized
        = fabs(secondResidual) / maximumSecondCoordinateError;
    const double refinedFirstNormalized
        = refinedFirstError / maximumFirstCoordinateError;
    const double refinedSecondNormalized
        = refinedSecondError / maximumSecondCoordinateError;
    const double coarseResidualSquared
        = coarseFirstNormalized * coarseFirstNormalized
        + coarseSecondNormalized * coarseSecondNormalized;
    const double refinedResidualSquared
        = refinedFirstNormalized * refinedFirstNormalized
        + refinedSecondNormalized * refinedSecondNormalized;
    if (refinedResidualSquared > coarseResidualSquared) {
        return;
    }

    refinedRightRectifiedX[leftPixel] = refinedRectifiedX;
    if (refinedRightOriginalX != nullptr) refinedRightOriginalX[leftPixel] = static_cast<float>(refinedOriginalX);
    if (refinedRightOriginalY != nullptr) refinedRightOriginalY[leftPixel] = static_cast<float>(refinedOriginalY);
    if (matchedCost) matchedCost[leftPixel] = useDualPhase
        ? static_cast<float>(sqrt(refinedResidualSquared))
        : static_cast<float>(refinedFirstNormalized);
    // Count accepted solutions, including zero offsets, only after every guard passed.
    reserveCompactedIndices(subpixelRefinedCount);
}

/**
 * 使用stereoRectify生成的Q矩阵和细化后的右图矫正X坐标，把有效左右匹配直接变换
 * 为三维点。每个线程处理一个左图像素；有效点用原子计数器压紧到连续数组，避免
 * 把无效占位点传回CPU。
 */
__global__ void triangulateMatchedPointsKernel(
    const std::int32_t* matchedRightIndex,
    const float* rectifiedXLeftLut,
    const float* rectifiedYLeftLut,
    const float* refinedRightRectifiedX,
    std::size_t pixelCount,
    ImageRegion leftRegion,
    int lutWidth,
    Point3D* compactPoints,
    std::uint32_t* compactPointCount,
    Point3D* organizedPoints)
{
    const std::size_t leftPixel = static_cast<std::size_t>(blockIdx.x)
        * blockDim.x + threadIdx.x;
    if (leftPixel >= pixelCount) {
        return;
    }

    if (organizedPoints) organizedPoints[leftPixel] = Point3D{nanf(""), nanf(""), nanf("")};

    const std::int32_t rightPixel = matchedRightIndex[leftPixel];
    if (rightPixel < 0) {
        return;
    }

    const std::size_t leftLutPixel = coordinateLutIndex(
        leftPixel, leftRegion, lutWidth);
    const double leftX = rectifiedXLeftLut[leftLutPixel];
    const double leftY = rectifiedYLeftLut[leftLutPixel];
    const double rightX = refinedRightRectifiedX[leftPixel];
    if (!isfinite(rightX)) {
        return;
    }
    const double disparity = leftX - rightX;
    const double homogeneousX = g_reprojectionQ[0] * leftX
        + g_reprojectionQ[1] * leftY
        + g_reprojectionQ[2] * disparity + g_reprojectionQ[3];
    const double homogeneousY = g_reprojectionQ[4] * leftX
        + g_reprojectionQ[5] * leftY
        + g_reprojectionQ[6] * disparity + g_reprojectionQ[7];
    const double homogeneousZ = g_reprojectionQ[8] * leftX
        + g_reprojectionQ[9] * leftY
        + g_reprojectionQ[10] * disparity + g_reprojectionQ[11];
    const double homogeneousW = g_reprojectionQ[12] * leftX
        + g_reprojectionQ[13] * leftY
        + g_reprojectionQ[14] * disparity + g_reprojectionQ[15];
    if (!isfinite(homogeneousW) || fabs(homogeneousW) <= 1.0e-12) {
        return;
    }

    const double pointX = homogeneousX / homogeneousW;
    const double pointY = homogeneousY / homogeneousW;
    const double pointZ = homogeneousZ / homogeneousW;
    // Z只能在Q矩阵重投影后得到；在原子压紧与点云写入前立即判死。
    if (!isfinite(pointX) || !isfinite(pointY) || !isfinite(pointZ)
        || pointZ <= 0.0
        || pointZ > kMaximumReconstructionDepth
        || fabs(pointX) > FLT_MAX || fabs(pointY) > FLT_MAX) {
        return;
    }

    const std::uint32_t outputIndex = reserveCompactedIndices(compactPointCount);
    compactPoints[outputIndex] = Point3D{
        static_cast<float>(pointX),
        static_cast<float>(pointY),
        static_cast<float>(pointZ)
    };
    if (organizedPoints) organizedPoints[leftPixel] = compactPoints[outputIndex];
}

/**
 * @brief 折射三角化：把左右两条玻璃折射光线求最近点。
 *
 * Q 矩阵假定两条光线都是中心投影，隔着平板玻璃时不成立。这里按标定的 n、d 与
 * 各相机法向还原每个像素的出射光线（方向与针孔一致，起点被横移），在左相机系
 * 求公垂线中点，再乘左矫正旋转回到与 Q 矩阵相同的输出坐标系。
 */
__global__ void triangulateRefractedPointsKernel(
    const std::int32_t* matchedRightIndex,
    const float* rectifiedXLeftLut,
    const float* rectifiedYLeftLut,
    const float* rectifiedXRightLut,
    const float* rectifiedYRightLut,
    const float* refinedRightOriginalX,
    const float* refinedRightOriginalY,
    std::size_t pixelCount,
    ImageRegion leftRegion,
    int lutWidth,
    int lutHeight,
    Point3D* compactPoints,
    std::uint32_t* compactPointCount,
    Point3D* organizedPoints)
{
    const std::size_t leftPixel = static_cast<std::size_t>(blockIdx.x)
        * blockDim.x + threadIdx.x;
    if (leftPixel >= pixelCount) {
        return;
    }

    if (organizedPoints) organizedPoints[leftPixel] = Point3D{nanf(""), nanf(""), nanf("")};

    if (matchedRightIndex[leftPixel] < 0 || !g_glassModel.enabled
        || refinedRightOriginalX == nullptr || refinedRightOriginalY == nullptr) {
        return;
    }

    const std::size_t leftLutPixel = coordinateLutIndex(leftPixel, leftRegion, lutWidth);
    const double leftX = rectifiedXLeftLut[leftLutPixel];
    const double leftY = rectifiedYLeftLut[leftLutPixel];
    const double rightOriginalX = refinedRightOriginalX[leftPixel];
    const double rightOriginalY = refinedRightOriginalY[leftPixel];
    if (!isfinite(leftX) || !isfinite(leftY) || !isfinite(rightOriginalX)
        || !isfinite(rightOriginalY)) {
        return;
    }

    const double rightX = bilinearImageValue(rectifiedXRightLut, rightOriginalX,
                                             rightOriginalY, lutWidth, lutHeight);
    const double rightY = bilinearImageValue(rectifiedYRightLut, rightOriginalX,
                                             rightOriginalY, lutWidth, lutHeight);
    if (!isfinite(rightX) || !isfinite(rightY)) {
        return;
    }

    glassrefraction::Plate leftPlate;
    glassrefraction::Plate rightPlate;
    leftPlate.eta = rightPlate.eta = g_glassModel.eta;
    leftPlate.thickness = rightPlate.thickness = g_glassModel.thickness;
#pragma unroll
    for (int index = 0; index < 3; ++index) {
        leftPlate.normal[index] = g_glassModel.normal[0][index];
        rightPlate.normal[index] = g_glassModel.normal[1][index];
    }

    double direction[3];
    double leftOrigin[3];
    if (!glassrefraction::directionFromRectified(
            g_cameraModels[0].inverseRectificationH, leftX, leftY, direction)) {
        return;
    }
    const double leftDirection[3] = {direction[0], direction[1], direction[2]};
    if (!glassrefraction::emergentRayOnNormalAxis(leftPlate, leftDirection, leftOrigin)) {
        return;
    }

    double rightOrigin[3];
    if (!glassrefraction::directionFromRectified(
            g_cameraModels[1].inverseRectificationH, rightX, rightY, direction)) {
        return;
    }
    if (!glassrefraction::emergentRayOnNormalAxis(rightPlate, direction, rightOrigin)) {
        return;
    }
    double rightDirectionLeft[3];
    double rightOriginLeft[3];
    glassrefraction::applyMatrix3(g_stereoRotationTranspose, direction,
                                  rightDirectionLeft);
    glassrefraction::transformToLeft(g_stereoRotationTranspose,
                                     g_stereoTranslation, rightOrigin,
                                     rightOriginLeft);

    double pointInLeft[3];
    double rayDistance = 0.0;
    if (!glassrefraction::intersectRays(leftOrigin, leftDirection, rightOriginLeft,
                                        rightDirectionLeft, pointInLeft,
                                        &rayDistance)) {
        return;
    }

    // 正确配对的两条出射光线应相交。匹配阶段不再用极线约束后，相位偶然相同但
    // 几何上不成立的配对会在这里暴露：用精确光线间距按物距归一化后判死，
    // 2e-4 约等于 1.5 投影像素（1.5/7350），与标定焦距无关。
    const double rangeInLeft = sqrt(pointInLeft[0] * pointInLeft[0]
                                    + pointInLeft[1] * pointInLeft[1]
                                    + pointInLeft[2] * pointInLeft[2]);
    if (!isfinite(rayDistance) || !isfinite(rangeInLeft) || rangeInLeft <= 0.0
        || rayDistance > kMaximumRayDistanceRatio * rangeInLeft) {
        return;
    }

    // 与 Q 矩阵三角化保持相同的输出坐标系（矫正左相机系）。
    double point[3];
    glassrefraction::applyMatrix3(g_leftRectificationRotation, pointInLeft, point);

    const double pointX = point[0];
    const double pointY = point[1];
    const double pointZ = point[2];
    if (!isfinite(pointX) || !isfinite(pointY) || !isfinite(pointZ)
        || pointZ <= 0.0 || pointZ > kMaximumReconstructionDepth
        || fabs(pointX) > FLT_MAX || fabs(pointY) > FLT_MAX) {
        return;
    }

    const std::uint32_t outputIndex = reserveCompactedIndices(compactPointCount);
    compactPoints[outputIndex] = Point3D{
        static_cast<float>(pointX),
        static_cast<float>(pointY),
        static_cast<float>(pointZ)
    };
    if (organizedPoints) organizedPoints[leftPixel] = compactPoints[outputIndex];
}

#include "refractiveoptimization.cuh"

struct RadiusOutlierDeviceParameters
{
    float horizontalPixelRadius;
    float verticalPixelRadius;
    float disparityPixelRadius;
    float rectifiedFocalLengthX;
    float rectifiedFocalLengthY;
    float focalLengthTimesBaseline;
    std::uint32_t minimumNeighborCount;
};

constexpr std::uint64_t kEmptyPointCloudHashKey
    = std::numeric_limits<std::uint64_t>::max();
constexpr int kPointCloudGridCoordinateBits = 21;
constexpr int kPointCloudGridCoordinateBias
    = 1 << (kPointCloudGridCoordinateBits - 1);
constexpr std::uint64_t kPointCloudGridCoordinateMask
    = (std::uint64_t{1} << kPointCloudGridCoordinateBits) - 1;

__device__ bool encodePointCloudGridKey(int x, int y, int z,
                                       std::uint64_t* key)
{
    constexpr int minimum = -kPointCloudGridCoordinateBias;
    constexpr int maximum = kPointCloudGridCoordinateBias - 1;
    if (x < minimum || x > maximum
        || y < minimum || y > maximum
        || z < minimum || z > maximum) {
        return false;
    }
    const std::uint64_t encodedX = static_cast<std::uint64_t>(
        x + kPointCloudGridCoordinateBias);
    const std::uint64_t encodedY = static_cast<std::uint64_t>(
        y + kPointCloudGridCoordinateBias);
    const std::uint64_t encodedZ = static_cast<std::uint64_t>(
        z + kPointCloudGridCoordinateBias);
    *key = (encodedX << (2 * kPointCloudGridCoordinateBits))
        | (encodedY << kPointCloudGridCoordinateBits)
        | encodedZ;
    return true;
}

__device__ std::size_t pointCloudHashSlot(std::uint64_t key,
                                          std::size_t tableMask)
{
    // SplitMix64终结器；表长是2的幂，因此最后直接取mask。
    key ^= key >> 30;
    key *= 0xbf58476d1ce4e5b9ULL;
    key ^= key >> 27;
    key *= 0x94d049bb133111ebULL;
    key ^= key >> 31;
    return static_cast<std::size_t>(key) & tableMask;
}

__device__ bool pointToPixelDisparityFeature(
    const Point3D& point,
    const RadiusOutlierDeviceParameters& parameters,
    float3* feature,
    int3* cell)
{
    if (!isfinite(point.x) || !isfinite(point.y) || !isfinite(point.z)
        || point.z <= 0.0F) {
        return false;
    }
    const float inverseZ = 1.0F / point.z;
    const float u = parameters.rectifiedFocalLengthX * point.x * inverseZ;
    const float v = parameters.rectifiedFocalLengthY * point.y * inverseZ;
    const float disparity = parameters.focalLengthTimesBaseline * inverseZ;
    if (!isfinite(u) || !isfinite(v) || !isfinite(disparity)) {
        return false;
    }

    const float gridX = floorf(u / parameters.horizontalPixelRadius);
    const float gridY = floorf(v / parameters.verticalPixelRadius);
    const float gridZ = floorf(disparity / parameters.disparityPixelRadius);
    constexpr float minimum = static_cast<float>(-kPointCloudGridCoordinateBias);
    constexpr float maximum = static_cast<float>(kPointCloudGridCoordinateBias - 1);
    if (gridX < minimum || gridX > maximum
        || gridY < minimum || gridY > maximum
        || gridZ < minimum || gridZ > maximum) {
        return false;
    }
    *feature = make_float3(u, v, disparity);
    *cell = make_int3(static_cast<int>(gridX),
                      static_cast<int>(gridY),
                      static_cast<int>(gridZ));
    return true;
}

__global__ void buildPointCloudHashGridKernel(
    const Point3D* points,
    std::size_t pointCount,
    RadiusOutlierDeviceParameters parameters,
    float3* features,
    int3* cells,
    std::uint64_t* hashKeys,
    std::int32_t* hashHeads,
    std::int32_t* nextPoint,
    std::size_t hashTableSize)
{
    const std::size_t pointIndex = static_cast<std::size_t>(blockIdx.x)
        * blockDim.x + threadIdx.x;
    if (pointIndex >= pointCount) {
        return;
    }

    float3 feature{};
    int3 cell{};
    nextPoint[pointIndex] = -1;
    if (!pointToPixelDisparityFeature(
            points[pointIndex], parameters, &feature, &cell)) {
        features[pointIndex] = make_float3(NAN, NAN, NAN);
        return;
    }
    features[pointIndex] = feature;
    cells[pointIndex] = cell;

    std::uint64_t key = 0;
    if (!encodePointCloudGridKey(cell.x, cell.y, cell.z, &key)) {
        return;
    }
    const std::size_t tableMask = hashTableSize - 1;
    std::size_t slot = pointCloudHashSlot(key, tableMask);
    for (std::size_t probe = 0; probe < hashTableSize; ++probe) {
        auto* const atomicKey = reinterpret_cast<unsigned long long*>(
            hashKeys + slot);
        const unsigned long long previousKey = atomicCAS(
            atomicKey,
            static_cast<unsigned long long>(kEmptyPointCloudHashKey),
            static_cast<unsigned long long>(key));
        if (previousKey == kEmptyPointCloudHashKey || previousKey == key) {
            nextPoint[pointIndex] = atomicExch(
                hashHeads + slot, static_cast<std::int32_t>(pointIndex));
            return;
        }
        slot = (slot + 1) & tableMask;
    }
}

__device__ std::int32_t findPointCloudHashHead(
    std::uint64_t key,
    const std::uint64_t* hashKeys,
    const std::int32_t* hashHeads,
    std::size_t hashTableSize)
{
    const std::size_t tableMask = hashTableSize - 1;
    std::size_t slot = pointCloudHashSlot(key, tableMask);
    for (std::size_t probe = 0; probe < hashTableSize; ++probe) {
        const std::uint64_t storedKey = hashKeys[slot];
        if (storedKey == key) {
            return hashHeads[slot];
        }
        if (storedKey == kEmptyPointCloudHashKey) {
            return -1;
        }
        slot = (slot + 1) & tableMask;
    }
    return -1;
}

__global__ void radiusOutlierFilterKernel(
    const Point3D* inputPoints,
    std::size_t pointCount,
    RadiusOutlierDeviceParameters parameters,
    const float3* features,
    const int3* cells,
    const std::uint64_t* hashKeys,
    const std::int32_t* hashHeads,
    const std::int32_t* nextPoint,
    std::size_t hashTableSize,
    Point3D* outputPoints,
    std::uint32_t* outputPointCount)
{
    const std::size_t pointIndex = static_cast<std::size_t>(blockIdx.x)
        * blockDim.x + threadIdx.x;
    if (pointIndex >= pointCount) {
        return;
    }
    const float3 center = features[pointIndex];
    if (!isfinite(center.x) || !isfinite(center.y) || !isfinite(center.z)) {
        return;
    }
    const int3 centerCell = cells[pointIndex];
    std::uint32_t neighborCount = 0;

    for (int dz = -1; dz <= 1 && neighborCount < parameters.minimumNeighborCount;
         ++dz) {
        for (int dy = -1;
             dy <= 1 && neighborCount < parameters.minimumNeighborCount; ++dy) {
            for (int dx = -1;
                 dx <= 1 && neighborCount < parameters.minimumNeighborCount; ++dx) {
                std::uint64_t neighborKey = 0;
                if (!encodePointCloudGridKey(centerCell.x + dx,
                                             centerCell.y + dy,
                                             centerCell.z + dz,
                                             &neighborKey)) {
                    continue;
                }
                std::int32_t candidateIndex = findPointCloudHashHead(
                    neighborKey, hashKeys, hashHeads, hashTableSize);
                while (candidateIndex >= 0
                       && neighborCount < parameters.minimumNeighborCount) {
                    if (static_cast<std::size_t>(candidateIndex) != pointIndex) {
                        const float3 candidate = features[candidateIndex];
                        const float du = (candidate.x - center.x)
                            / parameters.horizontalPixelRadius;
                        const float dv = (candidate.y - center.y)
                            / parameters.verticalPixelRadius;
                        const float dd = (candidate.z - center.z)
                            / parameters.disparityPixelRadius;
                        if (du * du + dv * dv + dd * dd <= 1.0F) {
                            ++neighborCount;
                        }
                    }
                    candidateIndex = nextPoint[candidateIndex];
                }
            }
        }
    }

    if (neighborCount >= parameters.minimumNeighborCount) {
        const std::uint32_t outputIndex = atomicAdd(outputPointCount, 1U);
        outputPoints[outputIndex] = inputPoints[pointIndex];
    }
}

/**
 * CUB默认分别提供Min和Max归约。若连续调用两次，输入数组会被完整读取两遍。
 * 这里把每个输入值转换成(minimum=value, maximum=value)，再用一个归约算子同时
 * 合并两个字段，因此每个范围只需遍历一次输入数组。
 */
template<typename T>
struct MinMaxValue
{
    T minimum;
    T maximum;
};

template<typename T>
struct MakeMinMaxValue
{
    __host__ __device__ MinMaxValue<T> operator()(const T& value) const
    {
        // 调制度未过阈值的相位以及对应坐标写成NaN。归约时把NaN映射为
        // 幺元，使这些dead像素既不改变范围，也不进入后续网格。
        if (value != value) {
            return MinMaxValue<T>{
                std::numeric_limits<T>::max(),
                std::numeric_limits<T>::lowest()
            };
        }
        return MinMaxValue<T>{value, value};
    }
};

template<typename T>
struct CombineMinMaxValues
{
    __host__ __device__ MinMaxValue<T> operator()(const MinMaxValue<T>& left,
                                                   const MinMaxValue<T>& right) const
    {
        return MinMaxValue<T>{
            left.minimum < right.minimum ? left.minimum : right.minimum,
            left.maximum > right.maximum ? left.maximum : right.maximum
        };
    }
};

/**
 * 一次MinMax归约所需的结果缓冲区和CUB临时缓冲区。
 * prepare()只查询并分配显存；launch()才把归约提交到指定Stream。
 * 两阶段拆开后，可以在任何Kernel启动前完成cudaMalloc，保持单Stream流水线连续。
 */
template<typename T>
struct MinMaxReductionWorkspace
{
    DeviceBuffer<MinMaxValue<T>> result;
    DeviceBuffer<std::uint8_t> temporaryStorage;
    std::size_t temporaryStorageBytes = 0;
};

template<typename T>
bool prepareMinMaxReduction(const T* deviceValues,
                            int valueCount,
                            cudaStream_t stream,
                            MinMaxReductionWorkspace<T>* workspace,
                            std::string* errorMessage)
{
    using InputIterator = cub::TransformInputIterator<
        MinMaxValue<T>, MakeMinMaxValue<T>, const T*>;
    const InputIterator input(deviceValues, MakeMinMaxValue<T>{});
    const MinMaxValue<T> initialValue{
        std::numeric_limits<T>::max(),
        std::numeric_limits<T>::lowest()
    };

    if (!checkCuda(cub::DeviceReduce::Reduce(
                       nullptr,
                       workspace->temporaryStorageBytes,
                       input,
                       workspace->result.data(),
                       valueCount,
                       CombineMinMaxValues<T>{},
                       initialValue,
                       stream),
                   "query CUB one-pass MinMax temporary storage", errorMessage)
        || !workspace->result.allocate(1, errorMessage)
        || !workspace->temporaryStorage.allocate(
            std::max<std::size_t>(1, workspace->temporaryStorageBytes),
            errorMessage)) {
        return false;
    }
    return true;
}

template<typename T>
bool launchMinMaxReduction(const T* deviceValues,
                           int valueCount,
                           cudaStream_t stream,
                           MinMaxReductionWorkspace<T>* workspace,
                           std::string* errorMessage)
{
    using InputIterator = cub::TransformInputIterator<
        MinMaxValue<T>, MakeMinMaxValue<T>, const T*>;
    const InputIterator input(deviceValues, MakeMinMaxValue<T>{});
    const MinMaxValue<T> initialValue{
        std::numeric_limits<T>::max(),
        std::numeric_limits<T>::lowest()
    };
    return checkCuda(cub::DeviceReduce::Reduce(
                         workspace->temporaryStorage.data(),
                         workspace->temporaryStorageBytes,
                         input,
                         workspace->result.data(),
                         valueCount,
                         CombineMinMaxValues<T>{},
                         initialValue,
                         stream),
                     "CUB one-pass MinMax reduction", errorMessage);
}

} // namespace

struct Context
{
    // LUT建立和每次重建都使用同一条非阻塞Stream。
    cudaStream_t stream = nullptr;
    bool executionObjectsReady = false;
    // Reuse each camera's enhancement buffers across frequencies/directions/frames.
    std::array<SwtWorkspace, kCameraCount> swtWorkspaces;
    std::array<DtcwtWorkspace, kCameraCount> dtcwtWorkspaces;
    std::array<TvWorkspace, kCameraCount> tvWorkspaces;
    std::array<ComplexBm3dWorkspace, kCameraCount> bm3dWorkspaces;
    std::array<ComplexWffWorkspace, kCameraCount> wffWorkspaces;
    DeviceBuffer<float> rectifiedXLut;
    DeviceBuffer<float> rectifiedYLut;
    int coordinateLutWidth = 0;
    int coordinateLutHeight = 0;
    bool coordinateLutReady = false;
    std::array<DeviceCameraModel, kCameraCount> cameraModels{};
    std::array<double, 16> reprojectionQ{};
    GlassModel glass;
    std::array<double, 9> stereoRotationTranspose{};
    std::array<double, 3> stereoTranslation{};
    std::array<double, 9> leftRectificationRotation{};
    std::array<float, kCameraCount> rectifiedYMinimum{};
    std::array<float, kCameraCount> rectifiedYMaximum{};
    double rectifiedFocalLengthX = 0.0;
    double rectifiedFocalLengthY = 0.0;
    double focalLengthTimesBaseline = 0.0;
    DeviceBuffer<Point3D> rawPointCloud;
    DeviceBuffer<Point3D> organizedPointMap;
    ImageRegion organizedRegion;
    bool organizedPointsReady = false;
    PointCloudResidualWorkspace pointResidualWorkspace;
    DeviceBuffer<Point3D> filteredPointCloud;
    std::size_t rawPointCloudCount = 0;
    std::size_t filteredPointCloudCount = 0;
    bool pointCloudReady = false;
    bool filteredPointCloudActive = false;
};

namespace {

void resetPointCloud(Context* context)
{
    if (context == nullptr) {
        return;
    }
    context->rawPointCloud.reset();
    context->filteredPointCloud.reset();
    context->rawPointCloudCount = 0;
    context->organizedRegion = {};
    context->organizedPointsReady = false;
    context->filteredPointCloudCount = 0;
    context->pointCloudReady = false;
    context->filteredPointCloudActive = false;
}

void resetCoordinateLut(Context* context)
{
    if (context == nullptr) {
        return;
    }
    context->rectifiedXLut.reset();
    context->rectifiedYLut.reset();
    context->coordinateLutWidth = 0;
    context->coordinateLutHeight = 0;
    context->coordinateLutReady = false;
    context->rectifiedYMinimum.fill(0.0F);
    context->rectifiedYMaximum.fill(0.0F);
    context->rectifiedFocalLengthX = 0.0;
    context->rectifiedFocalLengthY = 0.0;
    context->focalLengthTimesBaseline = 0.0;
    context->glass = GlassModel{};
    resetPointCloud(context);
}

void releaseExecutionObjects(Context* context)
{
    if (context == nullptr) {
        return;
    }
    resetCoordinateLut(context);
    if (context->stream != nullptr) {
        cudaStreamDestroy(context->stream);
        context->stream = nullptr;
    }
    context->executionObjectsReady = false;
}

bool ensureExecutionObjects(Context* context, std::string* errorMessage)
{
    if (context->executionObjectsReady) {
        return true;
    }

    // cudaStreamNonBlocking避免与legacy default stream产生隐式同步。
    if (!checkCuda(cudaStreamCreateWithFlags(&context->stream,
                                              cudaStreamNonBlocking),
                   "create reconstruction CUDA stream", errorMessage)) {
        releaseExecutionObjects(context);
        return false;
    }

    context->executionObjectsReady = true;
    return true;
}

} // namespace

Context* createContext()
{
    return new (std::nothrow) Context;
}

void destroyContext(Context* context)
{
    if (context != nullptr) {
        releaseExecutionObjects(context);
        delete context;
    }
}

bool buildCoordinateLut(Context* context,
                        int width,
                        int height,
                        const Calibration& calibration,
                        std::string* errorMessage)
{
    const std::lock_guard<std::mutex> geometryLock(geometryExecutionMutex);
    if (!calibration.glass.enabled) {
        setError(errorMessage, "This branch requires calibration with a Glass model.");
        return false;
    }
    if (context == nullptr || width <= 0 || height <= 0) {
        setError(errorMessage, "Invalid CUDA context or coordinate-LUT image size.");
        return false;
    }

    int deviceCount = 0;
    if (!checkCuda(cudaGetDeviceCount(&deviceCount), "cudaGetDeviceCount", errorMessage)
        || deviceCount <= 0) {
        if (deviceCount <= 0) {
            setError(errorMessage, "No CUDA-capable device was found.");
        }
        return false;
    }
    if (!ensureExecutionObjects(context, errorMessage)) {
        return false;
    }

    resetCoordinateLut(context);
    const std::size_t pixelCount = static_cast<std::size_t>(width) * height;
    if (pixelCount == 0
        || pixelCount > static_cast<std::size_t>(std::numeric_limits<int>::max())
        || pixelCount > std::numeric_limits<std::size_t>::max() / kCameraCount) {
        setError(errorMessage, "The coordinate-LUT image is too large.");
        return false;
    }
    const std::size_t totalPixelCount = kCameraCount * pixelCount;
    if (!context->rectifiedXLut.allocate(totalPixelCount, errorMessage)
        || !context->rectifiedYLut.allocate(totalPixelCount, errorMessage)) {
        resetCoordinateLut(context);
        return false;
    }

    float* const rectifiedXLeft = context->rectifiedXLut.data();
    float* const rectifiedXRight = rectifiedXLeft + pixelCount;
    float* const rectifiedYLeft = context->rectifiedYLut.data();
    float* const rectifiedYRight = rectifiedYLeft + pixelCount;
    MinMaxReductionWorkspace<float> leftYRangeWorkspace;
    MinMaxReductionWorkspace<float> rightYRangeWorkspace;
    if (!prepareMinMaxReduction(rectifiedYLeft,
                                static_cast<int>(pixelCount),
                                context->stream,
                                &leftYRangeWorkspace,
                                errorMessage)
        || !prepareMinMaxReduction(rectifiedYRight,
                                   static_cast<int>(pixelCount),
                                   context->stream,
                                   &rightYRangeWorkspace,
                                   errorMessage)) {
        resetCoordinateLut(context);
        return false;
    }

    DeviceCameraModel hostModels[kCameraCount]{};
    for (int side = 0; side < kCameraCount; ++side) {
        const CameraIntrinsics& intrinsics = calibration.intrinsics[side];
        hostModels[side].fx = intrinsics.fx;
        hostModels[side].fy = intrinsics.fy;
        hostModels[side].cx = intrinsics.cx;
        hostModels[side].cy = intrinsics.cy;
        hostModels[side].skew = intrinsics.skew;
        std::copy(calibration.distortion[side].begin(),
                  calibration.distortion[side].end(),
                  hostModels[side].distortion);
        std::copy(calibration.rectificationH[side].begin(),
                  calibration.rectificationH[side].end(),
                  hostModels[side].rectificationH);
        std::copy(calibration.inverseRectificationH[side].begin(),
                  calibration.inverseRectificationH[side].end(),
                  hostModels[side].inverseRectificationH);
    }
    std::copy_n(hostModels, kCameraCount, context->cameraModels.begin());
    context->reprojectionQ = calibration.reprojectionQ;
    context->glass = calibration.glass;
    context->stereoRotationTranspose = calibration.stereoRotationTranspose;
    context->stereoTranslation = calibration.stereoTranslation;
    context->leftRectificationRotation = calibration.leftRectificationRotation;

    GlassDeviceModel hostGlass{};
    hostGlass.eta = calibration.glass.eta;
    hostGlass.thickness = calibration.glass.thickness;
    hostGlass.enabled = calibration.glass.enabled;
    for (int side = 0; side < kCameraCount; ++side) {
        std::copy(calibration.glass.normal[side].begin(),
                  calibration.glass.normal[side].end(),
                  hostGlass.normal[side]);
    }

    if (!checkCuda(cudaMemcpyToSymbolAsync(g_cameraModels,
                                           hostModels,
                                           sizeof(hostModels),
                                           0,
                                           cudaMemcpyHostToDevice,
                                           context->stream),
                   "upload stereo camera constants", errorMessage)
        || !checkCuda(cudaMemcpyToSymbolAsync(g_reprojectionQ,
                                              calibration.reprojectionQ.data(),
                                              sizeof(g_reprojectionQ),
                                              0,
                                              cudaMemcpyHostToDevice,
                                              context->stream),
                      "upload stereo reprojection matrix", errorMessage)
        || !checkCuda(cudaMemcpyToSymbolAsync(g_glassModel,
                                              &hostGlass,
                                              sizeof(hostGlass),
                                              0,
                                              cudaMemcpyHostToDevice,
                                              context->stream),
                      "upload glass refraction constants", errorMessage)
        || !checkCuda(cudaMemcpyToSymbolAsync(g_stereoRotationTranspose,
                                              calibration.stereoRotationTranspose.data(),
                                              sizeof(g_stereoRotationTranspose),
                                              0,
                                              cudaMemcpyHostToDevice,
                                              context->stream),
                      "upload stereo rotation transpose", errorMessage)
        || !checkCuda(cudaMemcpyToSymbolAsync(g_stereoTranslation,
                                              calibration.stereoTranslation.data(),
                                              sizeof(g_stereoTranslation),
                                              0,
                                              cudaMemcpyHostToDevice,
                                              context->stream),
                      "upload stereo translation", errorMessage)
        || !checkCuda(cudaMemcpyToSymbolAsync(g_leftRectificationRotation,
                                              calibration.leftRectificationRotation.data(),
                                              sizeof(g_leftRectificationRotation),
                                              0,
                                              cudaMemcpyHostToDevice,
                                              context->stream),
                      "upload left rectification rotation", errorMessage)) {
        resetCoordinateLut(context);
        return false;
    }

    const dim3 coordinateBlock(16, 16, 1);
    const dim3 coordinateGrid(
        (width + coordinateBlock.x - 1) / coordinateBlock.x,
        (height + coordinateBlock.y - 1) / coordinateBlock.y);
    coordinateLutKernel<<<coordinateGrid, coordinateBlock, 0, context->stream>>>(
        width, height, 0, rectifiedXLeft, rectifiedYLeft);
    coordinateLutKernel<<<coordinateGrid, coordinateBlock, 0, context->stream>>>(
        width, height, 1, rectifiedXRight, rectifiedYRight);
    if (!checkCuda(cudaGetLastError(), "launch stereo coordinate-LUT kernels",
                   errorMessage)
        || !launchMinMaxReduction(rectifiedYLeft,
                                  static_cast<int>(pixelCount),
                                  context->stream,
                                  &leftYRangeWorkspace,
                                  errorMessage)
        || !launchMinMaxReduction(rectifiedYRight,
                                  static_cast<int>(pixelCount),
                                  context->stream,
                                  &rightYRangeWorkspace,
                                  errorMessage)) {
        resetCoordinateLut(context);
        return false;
    }

    std::array<MinMaxValue<float>, kCameraCount> yRanges{};
    if (!checkCuda(cudaMemcpyAsync(&yRanges[0],
                                   leftYRangeWorkspace.result.data(),
                                   sizeof(MinMaxValue<float>),
                                   cudaMemcpyDeviceToHost,
                                   context->stream),
                   "copy left coordinate-LUT range", errorMessage)
        || !checkCuda(cudaMemcpyAsync(&yRanges[1],
                                      rightYRangeWorkspace.result.data(),
                                      sizeof(MinMaxValue<float>),
                                      cudaMemcpyDeviceToHost,
                                      context->stream),
                      "copy right coordinate-LUT range", errorMessage)
        || !checkCuda(cudaStreamSynchronize(context->stream),
                      "wait for stereo coordinate-LUT build", errorMessage)) {
        resetCoordinateLut(context);
        return false;
    }

    for (int side = 0; side < kCameraCount; ++side) {
        if (!std::isfinite(yRanges[side].minimum)
            || !std::isfinite(yRanges[side].maximum)
            || yRanges[side].minimum > yRanges[side].maximum) {
            resetCoordinateLut(context);
            setError(errorMessage,
                     "The generated coordinate LUT contains no finite rectified coordinates.");
            return false;
        }
        context->rectifiedYMinimum[side] = yRanges[side].minimum;
        context->rectifiedYMaximum[side] = yRanges[side].maximum;
    }
    context->coordinateLutWidth = width;
    context->coordinateLutHeight = height;
    context->rectifiedFocalLengthX = calibration.rectifiedFocalLengthX;
    context->rectifiedFocalLengthY = calibration.rectifiedFocalLengthY;
    context->focalLengthTimesBaseline = calibration.focalLengthTimesBaseline;
    context->coordinateLutReady = true;
    return true;
}

bool isCoordinateLutReady(const Context* context, int width, int height)
{
    return context != nullptr && context->coordinateLutReady
        && width > 0 && height > 0
        && context->coordinateLutWidth == width
        && context->coordinateLutHeight == height;
}

bool hasGlassRefraction(const Context* context)
{
    return context != nullptr && context->coordinateLutReady && context->glass.enabled;
}

void clearCoordinateLut(Context* context)
{
    resetCoordinateLut(context);
}

class ReconstructionCudaTiming
{
public:
    enum Mark { UploadStart, PhaseStart, PhaseEnd, MatchStart, MatchEnd, RefineEnd, TriangulationEnd };

    explicit ReconstructionCudaTiming(bool enabled) : enabled_(enabled) {}

    ~ReconstructionCudaTiming()
    {
        for (auto event : events_) {
            if (event != nullptr) cudaEventDestroy(event);
        }
    }

    bool initialize(std::string* errorMessage)
    {
        if (enabled_) {
            for (auto& event : events_) {
                if (!checkCuda(cudaEventCreate(&event), "create reconstruction timing event",
                               errorMessage)) return false;
            }
        }
        return true;
    }

    bool record(Mark mark, cudaStream_t stream, std::string* errorMessage) const
    {
        return !enabled_ || checkCuda(cudaEventRecord(events_[mark], stream),
                                      "record reconstruction timing event", errorMessage);
    }

    bool read(Output* output, std::string* errorMessage) const
    {
        return !enabled_
            || (elapsed(UploadStart, PhaseStart, &output->uploadMs, errorMessage)
                && elapsed(PhaseStart, PhaseEnd, &output->phaseAndHeterodyneMs, errorMessage)
                && elapsed(MatchStart, MatchEnd, &output->matchingMs, errorMessage)
                && elapsed(MatchEnd, RefineEnd, &output->subpixelMs, errorMessage)
                && elapsed(RefineEnd, TriangulationEnd, &output->triangulationMs, errorMessage));
    }

private:
    bool elapsed(Mark from, Mark to, float* ms, std::string* errorMessage) const
    {
        return checkCuda(cudaEventElapsedTime(ms, events_[from], events_[to]),
                         "read reconstruction timing", errorMessage);
    }

    bool enabled_;
    std::array<cudaEvent_t, TriangulationEnd + 1> events_{};
};

bool run(Context* context,
         const std::array<ImageRegion, 2>& regions,
         const std::uint8_t* hostImages,
         int bytesPerPixel,
         const MatchParameters& parameters,
         Output* output,
         std::string* errorMessage)
{
    const std::lock_guard<std::mutex> geometryLock(geometryExecutionMutex);
    if (context == nullptr || hostImages == nullptr || output == nullptr) {
        setError(errorMessage, "Invalid CUDA context, image buffer, or output object.");
        return false;
    }
    if (!parameters.useDualPhase || !parameters.useGlassRefraction
        || !context->glass.enabled
        || (parameters.subpixelMethod != SubpixelRefinementMethod::CentralDifference
            && parameters.subpixelMethod != SubpixelRefinementMethod::RefractedRayDistance
            && parameters.subpixelMethod != SubpixelRefinementMethod::BidirectionalRayMean
            && parameters.subpixelMethod != SubpixelRefinementMethod::SymmetricRefractedLM)) {
        setError(errorMessage,
                 "This branch requires Glass calibration, dual phase, and a supported refractive refinement method.");
        return false;
    }
    if (parameters.useWrappedPhases ? bytesPerPixel != sizeof(float)
                                    : (bytesPerPixel != 1 && bytesPerPixel != 2)) {
        setError(errorMessage, "The phase kernel supports only 8-bit or 16-bit grayscale images.");
        return false;
    }
    if (!validatePhaseEnhancement(parameters.phaseEnhancement, errorMessage)) return false;
    ReconstructionCudaTiming timing(parameters.collectTimings);
    if (!timing.initialize(errorMessage)) return false;
    std::array<HeterodyneParameters, kDirectionCount> heterodyneParameters{};
    if (!buildHeterodyneParameters(parameters, 0, &heterodyneParameters[0],
                                    errorMessage)
        || (parameters.useDualPhase
            && !buildHeterodyneParameters(parameters, 1,
                                           &heterodyneParameters[1],
                                           errorMessage))) {
        return false;
    }

    output->rightIndexForLeft.clear();
    output->matchCost.clear();
    output->pointCloudCount = 0;
    output->coarseMatchedCount = 0;
    output->subpixelRefinedCount = 0;
    resetPointCloud(context);

    std::array<std::size_t, kCameraCount> pixelCounts{};
    for (int side = 0; side < kCameraCount; ++side) {
        const ImageRegion& region = regions[side];
        if (region.x < 0 || region.y < 0 || region.width <= 0 || region.height <= 0) {
            setError(errorMessage, "The CUDA image regions must be non-empty and non-negative.");
            return false;
        }
        if (!context->coordinateLutReady
            || region.x > context->coordinateLutWidth - region.width
            || region.y > context->coordinateLutHeight - region.height) {
            setError(errorMessage,
                     "The coordinate LUT is missing or does not cover the requested ROI.");
            return false;
        }
        pixelCounts[side] = static_cast<std::size_t>(region.width) * region.height;
        if (pixelCounts[side] > static_cast<std::size_t>(std::numeric_limits<int>::max())) {
            setError(errorMessage, "The pixel count of one camera ROI exceeds INT_MAX.");
            return false;
        }
    }
    const std::size_t leftPixelCount = pixelCounts[0];
    const std::size_t rightPixelCount = pixelCounts[1];
    const int directionCount = parameters.useDualPhase ? kDirectionCount : 1;
    const int planesPerDirection = parameters.useWrappedPhases ? kFrequencyCount : kPlanesPerCamera;
    const int planesPerCamera = directionCount * planesPerDirection;
    if (leftPixelCount + rightPixelCount > std::numeric_limits<std::size_t>::max()
                                               / (planesPerCamera * bytesPerPixel)) {
        setError(errorMessage, "The packed ROI input is too large.");
        return false;
    }
    const std::size_t totalPixelCount = leftPixelCount + rightPixelCount;
    const std::size_t inputBytes = planesPerCamera
        * totalPixelCount * bytesPerPixel;
    const std::size_t rightInputOffsetBytes = planesPerCamera
        * leftPixelCount * bytesPerPixel;
    const std::size_t leftSecondInputOffsetBytes = planesPerDirection
        * leftPixelCount * bytesPerPixel;
    const std::size_t rightSecondInputOffsetBytes = rightInputOffsetBytes
        + planesPerDirection * rightPixelCount * bytesPerPixel;

    int deviceCount = 0;
    if (!checkCuda(cudaGetDeviceCount(&deviceCount), "cudaGetDeviceCount", errorMessage)
        || deviceCount <= 0) {
        if (deviceCount <= 0) {
            setError(errorMessage, "No CUDA-capable device was found.");
        }
        return false;
    }
    if (!ensureExecutionObjects(context, errorMessage)) {
        return false;
    }

    // CUDA geometry constants are shared by contexts. Restore this context's
    // calibration while holding geometryExecutionMutex through stream completion.
    GlassDeviceModel activeGlass{};
    activeGlass.eta = context->glass.eta;
    activeGlass.thickness = context->glass.thickness;
    activeGlass.enabled = context->glass.enabled;
    for (int side = 0; side < kCameraCount; ++side) {
        std::copy(context->glass.normal[side].begin(),
                  context->glass.normal[side].end(), activeGlass.normal[side]);
    }
    if (!context->coordinateLutReady
        || !checkCuda(cudaMemcpyToSymbolAsync(g_cameraModels, context->cameraModels.data(),
                         sizeof(DeviceCameraModel) * kCameraCount, 0,
                         cudaMemcpyHostToDevice, context->stream),
                      "activate camera calibration", errorMessage)
        || !checkCuda(cudaMemcpyToSymbolAsync(g_reprojectionQ, context->reprojectionQ.data(),
                         sizeof(double) * 16, 0, cudaMemcpyHostToDevice, context->stream),
                      "activate reprojection matrix", errorMessage)
        || !checkCuda(cudaMemcpyToSymbolAsync(g_glassModel, &activeGlass,
                         sizeof(activeGlass), 0, cudaMemcpyHostToDevice, context->stream),
                      "activate glass refraction model", errorMessage)
        || !checkCuda(cudaMemcpyToSymbolAsync(g_stereoRotationTranspose,
                         context->stereoRotationTranspose.data(),
                         sizeof(double) * 9, 0, cudaMemcpyHostToDevice, context->stream),
                      "activate stereo rotation transpose", errorMessage)
        || !checkCuda(cudaMemcpyToSymbolAsync(g_stereoTranslation,
                         context->stereoTranslation.data(),
                         sizeof(double) * 3, 0, cudaMemcpyHostToDevice, context->stream),
                      "activate stereo translation", errorMessage)
        || !checkCuda(cudaMemcpyToSymbolAsync(g_leftRectificationRotation,
                         context->leftRectificationRotation.data(),
                         sizeof(double) * 9, 0, cudaMemcpyHostToDevice, context->stream),
                      "activate left rectification rotation", errorMessage)) {
        if (!context->coordinateLutReady) setError(errorMessage, "Coordinate LUT is not ready.");
        return false;
    }

    DeviceBuffer<std::uint8_t> deviceImages;
    DeviceBuffer<float> wrappedPhase;
    DeviceBuffer<float2> phaseComponents;
    DeviceBuffer<float> projectorCoordinate;
    DeviceBuffer<std::uint8_t> validMask;
    if (!deviceImages.allocate(inputBytes, errorMessage)
        || !projectorCoordinate.allocate(
            static_cast<std::size_t>(directionCount) * totalPixelCount,
            errorMessage)
        || !validMask.allocate(totalPixelCount, errorMessage)) {
        return false;
    }
    if (hasPhaseEnhancement(parameters.phaseEnhancement)
        && (!wrappedPhase.allocate(kFrequencyCount * totalPixelCount, errorMessage)
            || !phaseComponents.allocate(kFrequencyCount * totalPixelCount, errorMessage))) {
        return false;
    }

    const std::size_t fullPixelCount
        = static_cast<std::size_t>(context->coordinateLutWidth)
            * context->coordinateLutHeight;
    const float* const rectifiedXLeftLut = context->rectifiedXLut.data();
    const float* const rectifiedXRightLut
        = context->rectifiedXLut.data() + fullPixelCount;
    const float* const rectifiedYLeftLut = context->rectifiedYLut.data();
    const float* const rectifiedYRightLut
        = context->rectifiedYLut.data() + fullPixelCount;
    float* const wrappedPhaseLeft = hasPhaseEnhancement(parameters.phaseEnhancement)
        ? wrappedPhase.data() : nullptr;
    float* const wrappedPhaseRight = hasPhaseEnhancement(parameters.phaseEnhancement)
        ? wrappedPhase.data() + kFrequencyCount * leftPixelCount : nullptr;
    float2* const componentsLeft = phaseComponents.data();
    float2* const componentsRight = hasPhaseEnhancement(parameters.phaseEnhancement)
        ? phaseComponents.data() + kFrequencyCount * leftPixelCount : nullptr;
    float* const firstCoordinateLeft = projectorCoordinate.data();
    float* const firstCoordinateRight = projectorCoordinate.data()
        + leftPixelCount;
    float* const secondCoordinateLeft = parameters.useDualPhase
        ? projectorCoordinate.data() + totalPixelCount : nullptr;
    float* const secondCoordinateRight = parameters.useDualPhase
        ? projectorCoordinate.data() + totalPixelCount + leftPixelCount
        : nullptr;
    std::uint8_t* const validMaskLeft = validMask.data();
    std::uint8_t* const validMaskRight = validMask.data() + leftPixelCount;
    // 单Stream严格顺序：上传ROI；默认由一体化kernel完成相位、投影坐标
    // 与残差判死；后续坐标一律查显式建立的整图LUT。
    if (!timing.record(ReconstructionCudaTiming::UploadStart, context->stream, errorMessage)
        || !checkCuda(cudaMemcpyAsync(deviceImages.data(), hostImages, inputBytes,
                                   cudaMemcpyHostToDevice,
                                   context->stream),
                   parameters.useDualPhase
                       ? "upload 48 raw images asynchronously"
                       : "upload 24 raw images asynchronously",
                   errorMessage)
        || !timing.record(ReconstructionCudaTiming::PhaseStart, context->stream, errorMessage)) {
        return false;
    }

    const int leftPhaseBlockCount = static_cast<int>(
        (leftPixelCount + kThreadCount - 1) / kThreadCount);
    const int rightPhaseBlockCount = static_cast<int>(
        (rightPixelCount + kThreadCount - 1) / kThreadCount);
    if (parameters.useWrappedPhases) {
        for (int direction = 0; direction < directionCount; ++direction) {
            const auto* left = reinterpret_cast<const float*>(deviceImages.data()
                + direction * kFrequencyCount * leftPixelCount * sizeof(float));
            const auto* right = reinterpret_cast<const float*>(deviceImages.data()
                + rightInputOffsetBytes + direction * kFrequencyCount * rightPixelCount * sizeof(float));
            if (hasPhaseEnhancement(parameters.phaseEnhancement)) {
                if (!enhanceImportedPhases(left, componentsLeft, wrappedPhaseLeft,
                        regions[0].width, regions[0].height, parameters.phaseEnhancement,
                        context->swtWorkspaces[0], context->tvWorkspaces[0], context->bm3dWorkspaces[0], context->wffWorkspaces[0], context->stream, errorMessage, &context->dtcwtWorkspaces[0])
                    || !enhanceImportedPhases(right, componentsRight, wrappedPhaseRight,
                        regions[1].width, regions[1].height, parameters.phaseEnhancement,
                        context->swtWorkspaces[1], context->tvWorkspaces[1], context->bm3dWorkspaces[1], context->wffWorkspaces[1], context->stream, errorMessage, &context->dtcwtWorkspaces[1])) return false;
                left = wrappedPhaseLeft;
                right = wrappedPhaseRight;
            }
            launchSolveProjectorCoordinate(leftPhaseBlockCount, context->stream,
                left, leftPixelCount, direction > 0, validMaskLeft,
                heterodyneParameters[direction], parameters.enableHeterodyneResidualRejection[direction],
                direction == 0 ? firstCoordinateLeft : secondCoordinateLeft);
            launchSolveProjectorCoordinate(rightPhaseBlockCount, context->stream,
                right, rightPixelCount, direction > 0, validMaskRight,
                heterodyneParameters[direction], parameters.enableHeterodyneResidualRejection[direction],
                direction == 0 ? firstCoordinateRight : secondCoordinateRight);
            if (!checkCuda(cudaGetLastError(), "solve imported wrapped phases", errorMessage)) return false;
        }
    } else if (hasPhaseEnhancement(parameters.phaseEnhancement)) {
        // 滤波输入为主机已选出的完整矩形。先完整计算每个方向的原始C/S，
        // 不让X方向外差判死的像素影响Y方向的完整SWT计算矩形。
        for (int direction = 0; direction < directionCount; ++direction) {
            const float modulationThreshold
                = heterodyneParameters[direction].minimumSquaredModulationAmplitude;
            const std::size_t leftInputOffsetBytes = direction == 0
                ? 0 : leftSecondInputOffsetBytes;
            const std::size_t rightDirectionInputOffsetBytes = direction == 0
                ? rightInputOffsetBytes : rightSecondInputOffsetBytes;
            float* const coordinateLeft = direction == 0
                ? firstCoordinateLeft : secondCoordinateLeft;
            float* const coordinateRight = direction == 0
                ? firstCoordinateRight : secondCoordinateRight;

            if (bytesPerPixel == 1) {
                rawPhaseComponentsKernel<<<
                    leftPhaseBlockCount, kThreadCount, 0, context->stream>>>(
                    deviceImages.data() + leftInputOffsetBytes,
                    leftPixelCount, componentsLeft);
                rawPhaseComponentsKernel<<<
                    rightPhaseBlockCount, kThreadCount, 0, context->stream>>>(
                    deviceImages.data() + rightDirectionInputOffsetBytes,
                    rightPixelCount, componentsRight);
            } else {
                rawPhaseComponentsKernel<<<
                    leftPhaseBlockCount, kThreadCount, 0, context->stream>>>(
                    reinterpret_cast<const std::uint16_t*>(
                        deviceImages.data() + leftInputOffsetBytes),
                    leftPixelCount, componentsLeft);
                rawPhaseComponentsKernel<<<
                    rightPhaseBlockCount, kThreadCount, 0, context->stream>>>(
                    reinterpret_cast<const std::uint16_t*>(
                        deviceImages.data() + rightDirectionInputOffsetBytes),
                    rightPixelCount, componentsRight);
            }
            if (!checkCuda(cudaGetLastError(),
                           "launch raw C/S kernels", errorMessage)) {
                return false;
            }
            if (modulationThreshold > 0.0F) {
                filterModulationKernel<<<leftPhaseBlockCount, kThreadCount, 0, context->stream>>>(
                    componentsLeft, leftPixelCount, modulationThreshold, direction > 0, validMaskLeft);
                filterModulationKernel<<<rightPhaseBlockCount, kThreadCount, 0, context->stream>>>(
                    componentsRight, rightPixelCount, modulationThreshold, direction > 0, validMaskRight);
                if (!checkCuda(cudaGetLastError(), "filter modulation before phase enhancement",
                               errorMessage)) return false;
            }

            if (!enhancePhaseComponents(componentsLeft, wrappedPhaseLeft, regions[0].width,
                    regions[0].height, parameters.phaseEnhancement,
                    context->swtWorkspaces[0], context->tvWorkspaces[0], context->bm3dWorkspaces[0], context->wffWorkspaces[0], context->stream, errorMessage, &context->dtcwtWorkspaces[0])
                || !enhancePhaseComponents(componentsRight, wrappedPhaseRight, regions[1].width,
                    regions[1].height, parameters.phaseEnhancement,
                    context->swtWorkspaces[1], context->tvWorkspaces[1], context->bm3dWorkspaces[1], context->wffWorkspaces[1], context->stream, errorMessage, &context->dtcwtWorkspaces[1])) {
                return false;
            }

            const bool requirePreviouslyValid = direction > 0 || modulationThreshold > 0.0F;
            launchSolveProjectorCoordinate(
                leftPhaseBlockCount, context->stream,
                wrappedPhaseLeft, leftPixelCount, requirePreviouslyValid,
                validMaskLeft, heterodyneParameters[direction],
                parameters.enableHeterodyneResidualRejection[direction],
                coordinateLeft);
            launchSolveProjectorCoordinate(
                rightPhaseBlockCount, context->stream,
                wrappedPhaseRight, rightPixelCount, requirePreviouslyValid,
                validMaskRight, heterodyneParameters[direction],
                parameters.enableHeterodyneResidualRejection[direction],
                coordinateRight);
            if (!checkCuda(cudaGetLastError(),
                           "launch filtered projector-coordinate heterodyne kernels",
                           errorMessage)) {
                return false;
            }
        }
    } else {
        if (bytesPerPixel == 1) {
            launchRawPhaseAndProjectorCoordinate(
                leftPhaseBlockCount, context->stream,
                deviceImages.data(), leftPixelCount,
                heterodyneParameters[0], false,
                parameters.enableHeterodyneResidualRejection[0],
                validMaskLeft, firstCoordinateLeft);
            launchRawPhaseAndProjectorCoordinate(
                rightPhaseBlockCount, context->stream,
                deviceImages.data() + rightInputOffsetBytes,
                rightPixelCount, heterodyneParameters[0], false,
                parameters.enableHeterodyneResidualRejection[0],
                validMaskRight, firstCoordinateRight);
        } else {
            launchRawPhaseAndProjectorCoordinate(
                leftPhaseBlockCount, context->stream,
                reinterpret_cast<const std::uint16_t*>(deviceImages.data()),
                leftPixelCount, heterodyneParameters[0], false,
                parameters.enableHeterodyneResidualRejection[0], validMaskLeft,
                firstCoordinateLeft);
            launchRawPhaseAndProjectorCoordinate(
                rightPhaseBlockCount, context->stream,
                reinterpret_cast<const std::uint16_t*>(
                    deviceImages.data() + rightInputOffsetBytes),
                rightPixelCount, heterodyneParameters[0], false,
                parameters.enableHeterodyneResidualRejection[0], validMaskRight,
                firstCoordinateRight);
        }
        if (!checkCuda(cudaGetLastError(),
                        "launch fused raw phase/projector-coordinate kernels",
                       errorMessage)) {
            return false;
        }

        if (parameters.useDualPhase) {
            if (bytesPerPixel == 1) {
                launchRawPhaseAndProjectorCoordinate(
                    leftPhaseBlockCount, context->stream,
                    deviceImages.data() + leftSecondInputOffsetBytes,
                    leftPixelCount, heterodyneParameters[1], true,
                    parameters.enableHeterodyneResidualRejection[1],
                    validMaskLeft, secondCoordinateLeft);
                launchRawPhaseAndProjectorCoordinate(
                    rightPhaseBlockCount, context->stream,
                    deviceImages.data() + rightSecondInputOffsetBytes,
                    rightPixelCount, heterodyneParameters[1], true,
                    parameters.enableHeterodyneResidualRejection[1],
                    validMaskRight, secondCoordinateRight);
            } else {
                launchRawPhaseAndProjectorCoordinate(
                    leftPhaseBlockCount, context->stream,
                    reinterpret_cast<const std::uint16_t*>(
                        deviceImages.data() + leftSecondInputOffsetBytes),
                    leftPixelCount, heterodyneParameters[1], true,
                    parameters.enableHeterodyneResidualRejection[1],
                    validMaskLeft, secondCoordinateLeft);
                launchRawPhaseAndProjectorCoordinate(
                    rightPhaseBlockCount, context->stream,
                    reinterpret_cast<const std::uint16_t*>(
                        deviceImages.data() + rightSecondInputOffsetBytes),
                    rightPixelCount, heterodyneParameters[1], true,
                    parameters.enableHeterodyneResidualRejection[1],
                    validMaskRight, secondCoordinateRight);
            }
            if (!checkCuda(cudaGetLastError(),
                           "launch second-direction phase/projector-coordinate kernels",
                           errorMessage)) {
                return false;
            }
        }
    }


    if (!timing.record(ReconstructionCudaTiming::PhaseEnd, context->stream, errorMessage)) return false;

    // 折射模式下第二轴改成投影 Y：网格完全由两个投影坐标构成，几何量只出现在
    // 三角化；极线模式保持原有的相位—矫正 Y 网格。
    const bool refractionMatch = parameters.useGlassRefraction && context->glass.enabled;
    GridParameters grid{};
    grid.firstBinSize = parameters.projectorCoordinateBinSizePixels;
    grid.secondBinSize = refractionMatch ? parameters.projectorCoordinateBinSizePixels
                                         : parameters.epipolarBinSize;
    const double firstPadding
        = parameters.projectorCoordinateSearchRadiusPixels[0]
            + grid.firstBinSize;
    grid.firstMinimum = std::floor(-firstPadding / grid.firstBinSize)
        * grid.firstBinSize;
    const double firstMaximum
        = static_cast<double>(heterodyneParameters[0].unambiguousCoordinateRange)
            + firstPadding;

    if (refractionMatch) {
        const double secondPadding
            = parameters.projectorCoordinateSearchRadiusPixels[1]
                + grid.secondBinSize;
        grid.secondMinimum = std::floor(-secondPadding / grid.secondBinSize)
            * grid.secondBinSize;
        const double secondMaximum
            = static_cast<double>(heterodyneParameters[1].unambiguousCoordinateRange)
                + secondPadding;
        grid.secondBinCount = static_cast<int>(std::floor(
            (secondMaximum - grid.secondMinimum) / grid.secondBinSize)) + 1;
    } else {
        const double secondMaximum = context->rectifiedYMaximum[1];
        grid.secondMinimum = std::floor(context->rectifiedYMinimum[1] / grid.secondBinSize)
            * grid.secondBinSize;
        grid.secondBinCount = static_cast<int>(std::floor(
            (secondMaximum - grid.secondMinimum) / grid.secondBinSize)) + 1;
    }
    grid.firstBinCount = static_cast<int>(std::floor(
        (firstMaximum - grid.firstMinimum) / grid.firstBinSize)) + 1;

    const std::int64_t cellCount64 = static_cast<std::int64_t>(
        grid.firstBinCount) * grid.secondBinCount;
    if (grid.firstBinCount <= 0 || grid.secondBinCount <= 0
        || cellCount64 <= 0
        || cellCount64 > std::numeric_limits<int>::max()) {
        setError(errorMessage,
                 "The two-dimensional hash grid is too large; increase its bin sizes.");
        return false;
    }
    const int cellCount = static_cast<int>(cellCount64);

    DeviceBuffer<std::uint32_t> cellCounts;
    DeviceBuffer<std::uint32_t> cellOffsets;
    DeviceBuffer<std::uint32_t> cellCursors;
    DeviceBuffer<std::uint32_t> orderedRightIndices;
    DeviceBuffer<std::int32_t> matchedRightIndex;
    DeviceBuffer<float> matchedCost;
    DeviceBuffer<float> refinedRightRectifiedX;
    DeviceBuffer<float> refinedRightOriginalX;
    DeviceBuffer<float> refinedRightOriginalY;
    DeviceBuffer<std::uint32_t> matchCounts;
    DeviceBuffer<std::uint32_t> compactPointCount;
    DeviceBuffer<std::uint32_t> refractiveDiagnostics;
    if (!cellCounts.allocate(cellCount, errorMessage)
        || !cellOffsets.allocate(static_cast<std::size_t>(cellCount) + 1,
                                 errorMessage)
        || !cellCursors.allocate(cellCount, errorMessage)
        || !orderedRightIndices.allocate(rightPixelCount, errorMessage)
        || !matchedRightIndex.allocate(leftPixelCount, errorMessage)
        || (parameters.retainMatchDiagnostics && !matchedCost.allocate(leftPixelCount, errorMessage))
        || !refinedRightRectifiedX.allocate(leftPixelCount, errorMessage)
        || (refractionMatch
            && (!refinedRightOriginalX.allocate(leftPixelCount, errorMessage)
                || !refinedRightOriginalY.allocate(leftPixelCount, errorMessage)))
        || !matchCounts.allocate(2, errorMessage)
        || !context->rawPointCloud.allocate(leftPixelCount, errorMessage)
        || !compactPointCount.allocate(1, errorMessage)) {
        return false;
    }


    if (parameters.retainOrganizedPointMap && context->organizedPointMap.count() < leftPixelCount
        && !context->organizedPointMap.allocate(leftPixelCount, errorMessage)) return false;

    std::size_t scanTempBytes = 0;
    if (!checkCuda(cub::DeviceScan::ExclusiveSum(nullptr, scanTempBytes,
                                                 cellCounts.data(),
                                                 cellOffsets.data(),
                                                 cellCount,
                                                 context->stream),
                   "query CUB DeviceScan temporary storage", errorMessage)) {
        return false;
    }
    DeviceBuffer<std::uint8_t> scanTemporaryStorage;
    if (!scanTemporaryStorage.allocate(std::max<std::size_t>(1, scanTempBytes),
                                       errorMessage)
        || !timing.record(ReconstructionCudaTiming::MatchStart, context->stream, errorMessage)
        || !checkCuda(cudaMemsetAsync(cellCounts.data(), 0,
                                       static_cast<std::size_t>(cellCount)
                                           * sizeof(std::uint32_t),
                                       context->stream),
                      "clear hash-grid bucket counts", errorMessage)) {
        return false;
    }

    const int rightPixelBlockCount = static_cast<int>(
        (rightPixelCount + kThreadCount - 1) / kThreadCount);
    if (refractionMatch) {
        countRightGridKernel<true><<<rightPixelBlockCount, kThreadCount, 0, context->stream>>>(
            firstCoordinateRight, secondCoordinateRight, rectifiedYRightLut,
            validMaskRight, rightPixelCount, regions[1],
            context->coordinateLutWidth, grid, cellCounts.data());
    } else {
        countRightGridKernel<false><<<rightPixelBlockCount, kThreadCount, 0, context->stream>>>(
            firstCoordinateRight, secondCoordinateRight, rectifiedYRightLut,
            validMaskRight, rightPixelCount, regions[1],
            context->coordinateLutWidth, grid, cellCounts.data());
    }
    if (!checkCuda(cudaGetLastError(), "count right-image hash buckets", errorMessage)) {
        return false;
    }

    if (!checkCuda(cub::DeviceScan::ExclusiveSum(scanTemporaryStorage.data(),
                                                 scanTempBytes,
                                                 cellCounts.data(),
                                                 cellOffsets.data(),
                                                 cellCount,
                                                 context->stream),
                   "CUB DeviceScan::ExclusiveSum", errorMessage)) {
        return false;
    }

    writeFinalGridOffsetKernel<<<1, 1, 0, context->stream>>>(
        cellCounts.data(), cellOffsets.data(), cellCount);
    if (!checkCuda(cudaGetLastError(), "write final hash-grid offset", errorMessage)
        || !checkCuda(cudaMemcpyAsync(cellCursors.data(),
                                      cellOffsets.data(),
                                      static_cast<std::size_t>(cellCount)
                                          * sizeof(std::uint32_t),
                                      cudaMemcpyDeviceToDevice,
                                      context->stream),
                      "initialize hash-grid scatter cursors", errorMessage)) {
        return false;
    }

    if (refractionMatch) {
        scatterRightGridKernel<true><<<rightPixelBlockCount, kThreadCount, 0, context->stream>>>(
            firstCoordinateRight, secondCoordinateRight, rectifiedYRightLut,
            validMaskRight, rightPixelCount, regions[1],
            context->coordinateLutWidth, grid, cellCursors.data(),
            orderedRightIndices.data());
    } else {
        scatterRightGridKernel<false><<<rightPixelBlockCount, kThreadCount, 0, context->stream>>>(
            firstCoordinateRight, secondCoordinateRight, rectifiedYRightLut,
            validMaskRight, rightPixelCount, regions[1],
            context->coordinateLutWidth, grid, cellCursors.data(),
            orderedRightIndices.data());
    }
    if (!checkCuda(cudaGetLastError(), "scatter the right image into the hash grid", errorMessage)) {
        return false;
    }

    const int firstBinSearchRadius = static_cast<int>(std::ceil(
        parameters.projectorCoordinateSearchRadiusPixels[0]
        / grid.firstBinSize));
    const double secondSearchRadius = parameters.useDualPhase
        ? parameters.projectorCoordinateSearchRadiusPixels[1]
        : parameters.epipolarSearchRadiusPixels;
    const int secondBinSearchRadius = static_cast<int>(std::ceil(
        (refractionMatch ? parameters.projectorCoordinateSearchRadiusPixels[1]
                         : parameters.epipolarSearchRadiusPixels)
        / grid.secondBinSize));
    const int leftPixelBlockCount = static_cast<int>(
        (leftPixelCount + kThreadCount - 1) / kThreadCount);
    if (!checkCuda(cudaMemsetAsync(matchCounts.data(), 0, 2 * sizeof(std::uint32_t), context->stream),
                   "clear GPU match counts", errorMessage)) {
        return false;
    }

    const bool nearestCode = refractionMatch
        && parameters.subpixelMethod == SubpixelRefinementMethod::SymmetricRefractedLM
        && !parameters.refractiveOptimization.enableQualityGates;
    if (nearestCode) {
        matchNearestProjectorCodeKernel<<<leftPixelBlockCount, kThreadCount, 0, context->stream>>>(
            firstCoordinateLeft, secondCoordinateLeft, firstCoordinateRight, secondCoordinateRight,
            validMaskLeft, leftPixelCount, grid, cellOffsets.data(), orderedRightIndices.data(),
            matchedRightIndex.data(), matchedCost.data(), matchCounts.data());
    } else if (refractionMatch) {
        matchLeftToRightKernel<true><<<leftPixelBlockCount, kThreadCount, 0, context->stream>>>(
            firstCoordinateLeft, firstCoordinateRight, secondCoordinateLeft,
            secondCoordinateRight, rectifiedYLeftLut, rectifiedYRightLut,
            validMaskLeft, leftPixelCount, regions[0], regions[1],
            context->coordinateLutWidth, parameters.useDualPhase, grid,
            cellOffsets.data(), orderedRightIndices.data(), firstBinSearchRadius,
            secondBinSearchRadius,
            parameters.projectorCoordinateSearchRadiusPixels[0],
            secondSearchRadius, parameters.epipolarSearchRadiusPixels,
            matchedRightIndex.data(), matchedCost.data(), matchCounts.data());
    } else {
        matchLeftToRightKernel<false><<<leftPixelBlockCount, kThreadCount, 0, context->stream>>>(
            firstCoordinateLeft, firstCoordinateRight, secondCoordinateLeft,
            secondCoordinateRight, rectifiedYLeftLut, rectifiedYRightLut,
            validMaskLeft, leftPixelCount, regions[0], regions[1],
            context->coordinateLutWidth, parameters.useDualPhase, grid,
            cellOffsets.data(), orderedRightIndices.data(), firstBinSearchRadius,
            secondBinSearchRadius,
            parameters.projectorCoordinateSearchRadiusPixels[0],
            secondSearchRadius, parameters.epipolarSearchRadiusPixels,
            matchedRightIndex.data(), matchedCost.data(), matchCounts.data());
    }
    if (!checkCuda(cudaGetLastError(), "launch left-to-right matching kernel",
                   errorMessage)) {
        return false;
    }

    const bool experimental = parameters.subpixelMethod != SubpixelRefinementMethod::CentralDifference;
    const bool coarseAlternatives = refractionMatch && !nearestCode
        && parameters.subpixelMethod == SubpixelRefinementMethod::SymmetricRefractedLM
        && parameters.refractiveOptimization.tryCoarseAlternatives;
    const bool needsReverse = parameters.refractiveOptimization.reciprocalCheck
        || parameters.subpixelMethod == SubpixelRefinementMethod::BidirectionalRayMean;
    DeviceBuffer<std::int32_t> reverseIndices;
    DeviceBuffer<std::uint32_t> orderedLeftIndices, reverseCount, reverseCellOffsets;
    if (needsReverse) {
        if (!reverseIndices.allocate(rightPixelCount, errorMessage)
            || !orderedLeftIndices.allocate(leftPixelCount, errorMessage)
            || !reverseCount.allocate(1, errorMessage)
            || (coarseAlternatives && !reverseCellOffsets.allocate(static_cast<std::size_t>(cellCount)+1, errorMessage))
            || !checkCuda(cudaMemsetAsync(reverseCount.data(), 0, sizeof(std::uint32_t), context->stream), "clear reverse count", errorMessage)
            || !checkCuda(cudaMemsetAsync(cellCounts.data(), 0, cellCount * sizeof(std::uint32_t), context->stream), "clear left buckets", errorMessage)) return false;
        auto* reverseOffsets = coarseAlternatives ? reverseCellOffsets.data() : cellOffsets.data();
        countRightGridKernel<true><<<leftPixelBlockCount, kThreadCount, 0, context->stream>>>(
            firstCoordinateLeft, secondCoordinateLeft, rectifiedYLeftLut, validMaskLeft,
            leftPixelCount, regions[0], context->coordinateLutWidth, grid, cellCounts.data());
        if (!checkCuda(cudaGetLastError(), "count left buckets", errorMessage)
            || !checkCuda(cub::DeviceScan::ExclusiveSum(scanTemporaryStorage.data(), scanTempBytes,
                cellCounts.data(), reverseOffsets, cellCount, context->stream), "scan left buckets", errorMessage)) return false;
        writeFinalGridOffsetKernel<<<1, 1, 0, context->stream>>>(cellCounts.data(), reverseOffsets, cellCount);
        if (!checkCuda(cudaGetLastError(), "write left bucket end", errorMessage)
            || !checkCuda(cudaMemcpyAsync(cellCursors.data(), reverseOffsets, cellCount * sizeof(std::uint32_t),
                cudaMemcpyDeviceToDevice, context->stream), "initialize left cursors", errorMessage)) return false;
        scatterRightGridKernel<true><<<leftPixelBlockCount, kThreadCount, 0, context->stream>>>(
            firstCoordinateLeft, secondCoordinateLeft, rectifiedYLeftLut, validMaskLeft,
            leftPixelCount, regions[0], context->coordinateLutWidth, grid, cellCursors.data(), orderedLeftIndices.data());
        if (!checkCuda(cudaGetLastError(), "scatter left buckets", errorMessage)) return false;
        if (nearestCode) {
            matchNearestProjectorCodeKernel<<<rightPixelBlockCount, kThreadCount, 0, context->stream>>>(
                firstCoordinateRight, secondCoordinateRight, firstCoordinateLeft, secondCoordinateLeft,
                validMaskRight, rightPixelCount, grid, reverseOffsets, orderedLeftIndices.data(),
                reverseIndices.data(), nullptr, reverseCount.data());
        } else {
            matchLeftToRightKernel<true><<<rightPixelBlockCount, kThreadCount, 0, context->stream>>>(
            firstCoordinateRight, firstCoordinateLeft, secondCoordinateRight, secondCoordinateLeft,
            rectifiedYRightLut, rectifiedYLeftLut, validMaskRight, rightPixelCount, regions[1], regions[0],
            context->coordinateLutWidth, true, grid, reverseOffsets, orderedLeftIndices.data(),
            firstBinSearchRadius, secondBinSearchRadius, parameters.projectorCoordinateSearchRadiusPixels[0],
            parameters.projectorCoordinateSearchRadiusPixels[1], parameters.epipolarSearchRadiusPixels,
            reverseIndices.data(), nullptr, reverseCount.data());
        }
        if (!checkCuda(cudaGetLastError(), "match right to left", errorMessage)) return false;
        if (!coarseAlternatives) {
            refractiveReciprocalKernel<<<leftPixelBlockCount, kThreadCount, 0, context->stream>>>(
                matchedRightIndex.data(), reverseIndices.data(), leftPixelCount, regions[0], regions[1],
                parameters.refractiveOptimization.reciprocalRadiusPixels, matchedCost.data());
            if (!checkCuda(cudaGetLastError(), "check reciprocal matches", errorMessage)) return false;
        }
    }

    if (!timing.record(ReconstructionCudaTiming::MatchEnd, context->stream, errorMessage)) return false;
    if (refractionMatch && !experimental) {
        refineMatchedRightCoordinateKernel<true><<<leftPixelBlockCount, kThreadCount, 0,
                                                  context->stream>>>(
            firstCoordinateLeft, firstCoordinateRight, secondCoordinateLeft,
            secondCoordinateRight, rectifiedXRightLut, rectifiedYLeftLut,
            rectifiedYRightLut, validMaskRight, matchedRightIndex.data(),
            leftPixelCount, regions[0], regions[1], context->coordinateLutWidth,
            context->coordinateLutHeight, parameters.useDualPhase,
            parameters.subpixelMethod,
            parameters.projectorCoordinateSearchRadiusPixels[0],
            secondSearchRadius, parameters.epipolarSearchRadiusPixels,
            matchedCost.data(), refinedRightRectifiedX.data(),
            refinedRightOriginalX.data(), refinedRightOriginalY.data(),
            matchCounts.data() + 1);
    } else if (!refractionMatch) {
        refineMatchedRightCoordinateKernel<false><<<leftPixelBlockCount, kThreadCount, 0,
                                                   context->stream>>>(
            firstCoordinateLeft, firstCoordinateRight, secondCoordinateLeft,
            secondCoordinateRight, rectifiedXRightLut, rectifiedYLeftLut,
            rectifiedYRightLut, validMaskRight, matchedRightIndex.data(),
            leftPixelCount, regions[0], regions[1], context->coordinateLutWidth,
            context->coordinateLutHeight, parameters.useDualPhase,
            parameters.subpixelMethod,
            parameters.projectorCoordinateSearchRadiusPixels[0],
            secondSearchRadius, parameters.epipolarSearchRadiusPixels,
            matchedCost.data(), refinedRightRectifiedX.data(), nullptr, nullptr,
            matchCounts.data() + 1);
    }
    if (!checkCuda(cudaGetLastError(),
                   "launch local Jacobian subpixel refinement kernel",
                   errorMessage)) {
        return false;
    }

    if (!timing.record(ReconstructionCudaTiming::RefineEnd, context->stream, errorMessage)
        || !checkCuda(cudaMemsetAsync(compactPointCount.data(), 0,
                                   sizeof(std::uint32_t),
                                   context->stream),
                   "clear compact point-cloud count", errorMessage)) {
        return false;
    }
    if (refractionMatch && experimental) {
        if (!refractiveDiagnostics.allocate(kRefractiveDiagnosticCount, errorMessage)
            || !checkCuda(cudaMemsetAsync(refractiveDiagnostics.data(), 0,
                 kRefractiveDiagnosticCount*sizeof(std::uint32_t), context->stream), "clear refraction diagnostics", errorMessage)) return false;
        RefractiveFields fields{};
        fields.x[0]=firstCoordinateLeft; fields.x[1]=firstCoordinateRight;
        fields.y[0]=secondCoordinateLeft; fields.y[1]=secondCoordinateRight;
        fields.region[0]=regions[0]; fields.region[1]=regions[1];
        RefractiveCandidateGrid candidateGrid{};
        if (coarseAlternatives) {
            candidateGrid = {cellOffsets.data(), orderedRightIndices.data(),
                {grid.firstMinimum, grid.secondMinimum}, {grid.firstBinSize, grid.secondBinSize},
                {grid.firstBinCount, grid.secondBinCount}, {firstBinSearchRadius, secondBinSearchRadius},
                {parameters.projectorCoordinateSearchRadiusPixels[0], secondSearchRadius}};
        }
        optimizeRefractedMatchesKernel<<<leftPixelBlockCount, kThreadCount, 0, context->stream>>>(
            matchedRightIndex.data(), reverseIndices.data(), fields,
            rectifiedXLeftLut, rectifiedYLeftLut, rectifiedXRightLut, rectifiedYRightLut,
            context->coordinateLutWidth, context->coordinateLutHeight, leftPixelCount,
            parameters.subpixelMethod, parameters.refractiveOptimization,
            context->rawPointCloud.data(), compactPointCount.data(),
            parameters.retainOrganizedPointMap ? context->organizedPointMap.data() : nullptr,
            matchedCost.data(), matchCounts.data()+1, refractiveDiagnostics.data(), candidateGrid);
    } else if (refractionMatch) {
        triangulateRefractedPointsKernel<<<leftPixelBlockCount, kThreadCount, 0,
                                           context->stream>>>(
            matchedRightIndex.data(), rectifiedXLeftLut, rectifiedYLeftLut,
            rectifiedXRightLut, rectifiedYRightLut, refinedRightOriginalX.data(),
            refinedRightOriginalY.data(), leftPixelCount, regions[0],
            context->coordinateLutWidth, context->coordinateLutHeight,
            context->rawPointCloud.data(), compactPointCount.data(),
            parameters.retainOrganizedPointMap ? context->organizedPointMap.data()
                                               : nullptr);
    } else {
        triangulateMatchedPointsKernel<<<leftPixelBlockCount, kThreadCount, 0,
                                         context->stream>>>(
            matchedRightIndex.data(), rectifiedXLeftLut, rectifiedYLeftLut,
            refinedRightRectifiedX.data(), leftPixelCount, regions[0],
            context->coordinateLutWidth, context->rawPointCloud.data(),
            compactPointCount.data(),
            parameters.retainOrganizedPointMap ? context->organizedPointMap.data()
                                               : nullptr);
    }
    if (!checkCuda(cudaGetLastError(), "launch GPU point-cloud triangulation kernel",
                   errorMessage)
        || !timing.record(ReconstructionCudaTiming::TriangulationEnd, context->stream, errorMessage)) {
        return false;
    }

    if (parameters.retainMatchDiagnostics) {
        output->rightIndexForLeft.resize(leftPixelCount);
        output->matchCost.resize(leftPixelCount);
        if (!checkCuda(cudaMemcpyAsync(output->rightIndexForLeft.data(), matchedRightIndex.data(),
                                       leftPixelCount * sizeof(std::int32_t), cudaMemcpyDeviceToHost, context->stream),
                       "download stereo match indices", errorMessage)
            || !checkCuda(cudaMemcpyAsync(output->matchCost.data(), matchedCost.data(),
                                          leftPixelCount * sizeof(float), cudaMemcpyDeviceToHost, context->stream),
                          "download stereo match costs", errorMessage)) {
            return false;
        }
    }

    output->refractiveDiagnostics.fill(0);
    if (experimental && !checkCuda(cudaMemcpyAsync(output->refractiveDiagnostics.data(), refractiveDiagnostics.data(),
        kRefractiveDiagnosticCount*sizeof(std::uint32_t), cudaMemcpyDeviceToHost, context->stream), "download refraction diagnostics", errorMessage)) return false;
    std::uint32_t hostPointCount = 0;
    std::uint32_t hostMatchCounts[2]{};
    if (!checkCuda(cudaMemcpyAsync(hostMatchCounts, matchCounts.data(), sizeof(hostMatchCounts),
                                   cudaMemcpyDeviceToHost, context->stream),
                   "download GPU match counts", errorMessage)
        || !checkCuda(cudaMemcpyAsync(&hostPointCount,
                                      compactPointCount.data(),
                                      sizeof(hostPointCount),
                                      cudaMemcpyDeviceToHost,
                                      context->stream),
                      "download compact point-cloud count", errorMessage)
        || !checkCuda(cudaStreamSynchronize(context->stream),
                      "wait for CUDA matching and triangulation stream", errorMessage)
        || !timing.read(output, errorMessage)) {
        output->rightIndexForLeft.clear();
        output->matchCost.clear();
        output->pointCloudCount = 0;
        resetPointCloud(context);
        return false;
    }

    if (hostPointCount > leftPixelCount) {
        setError(errorMessage, "GPU returned an invalid compact point-cloud size.");
        output->rightIndexForLeft.clear();
        output->matchCost.clear();
        resetPointCloud(context);
        return false;
    }
    context->rawPointCloudCount = hostPointCount;
    context->organizedRegion = regions[0];
    context->organizedPointsReady = parameters.retainOrganizedPointMap;
    context->pointCloudReady = true;
    context->filteredPointCloudActive = false;
    output->pointCloudCount = hostPointCount;
    output->coarseMatchedCount = hostMatchCounts[0];
    output->subpixelRefinedCount = hostMatchCounts[1];
    if (experimental) output->subpixelMs = 0.0F;
    return true;
}

bool filterPointCloud(Context* context,
                      const RadiusOutlierParameters& parameters,
                      RadiusOutlierStatistics* statistics,
                      std::string* errorMessage)
{
    if (context == nullptr || statistics == nullptr) {
        setError(errorMessage, "Invalid CUDA context or ROR statistics output.");
        return false;
    }
    if (!context->pointCloudReady) {
        setError(errorMessage, "No reconstructed GPU point cloud is available for filtering.");
        return false;
    }
    if (!std::isfinite(parameters.horizontalPixelRadius)
        || !std::isfinite(parameters.verticalPixelRadius)
        || !std::isfinite(parameters.disparityPixelRadius)
        || parameters.horizontalPixelRadius <= 0.0
        || parameters.verticalPixelRadius <= 0.0
        || parameters.disparityPixelRadius <= 0.0
        || parameters.minimumNeighborCount == 0) {
        setError(errorMessage, "ROR radii and minimum neighbor count must be positive.");
        return false;
    }
    if (context->rectifiedFocalLengthX <= 0.0
        || context->rectifiedFocalLengthY <= 0.0
        || context->focalLengthTimesBaseline <= 0.0) {
        setError(errorMessage,
                 "The rectified focal length or stereo baseline is unavailable.");
        return false;
    }

    statistics->inputPointCount = context->rawPointCloudCount;
    statistics->outputPointCount = 0;
    context->filteredPointCloudActive = false;
    context->filteredPointCloudCount = 0;
    context->filteredPointCloud.reset();

    const std::size_t inputPointCount = context->rawPointCloudCount;
    if (inputPointCount == 0) {
        context->filteredPointCloudActive = true;
        return true;
    }
    if (parameters.minimumNeighborCount >= inputPointCount) {
        // 排除查询点自身，因此最少邻居数不小于总点数时结果必为空。
        context->filteredPointCloudActive = true;
        return true;
    }

    if (inputPointCount > std::numeric_limits<std::size_t>::max() / 2) {
        setError(errorMessage, "The point cloud is too large for the sparse ROR hash table.");
        return false;
    }
    const std::size_t targetTableSize = std::max<std::size_t>(
        2, inputPointCount * 2);
    std::size_t hashTableSize = 1;
    while (hashTableSize < targetTableSize) {
        if (hashTableSize > std::numeric_limits<std::size_t>::max() / 2) {
            setError(errorMessage, "The ROR hash-table size overflowed.");
            return false;
        }
        hashTableSize <<= 1;
    }

    DeviceBuffer<float3> features;
    DeviceBuffer<int3> cells;
    DeviceBuffer<std::uint64_t> hashKeys;
    DeviceBuffer<std::int32_t> hashHeads;
    DeviceBuffer<std::int32_t> nextPoint;
    DeviceBuffer<std::uint32_t> filteredPointCount;
    if (!features.allocate(inputPointCount, errorMessage)
        || !cells.allocate(inputPointCount, errorMessage)
        || !hashKeys.allocate(hashTableSize, errorMessage)
        || !hashHeads.allocate(hashTableSize, errorMessage)
        || !nextPoint.allocate(inputPointCount, errorMessage)
        || !context->filteredPointCloud.allocate(inputPointCount, errorMessage)
        || !filteredPointCount.allocate(1, errorMessage)) {
        context->filteredPointCloud.reset();
        return false;
    }

    const RadiusOutlierDeviceParameters deviceParameters{
        static_cast<float>(parameters.horizontalPixelRadius),
        static_cast<float>(parameters.verticalPixelRadius),
        static_cast<float>(parameters.disparityPixelRadius),
        static_cast<float>(context->rectifiedFocalLengthX),
        static_cast<float>(context->rectifiedFocalLengthY),
        static_cast<float>(context->focalLengthTimesBaseline),
        parameters.minimumNeighborCount
    };
    if (!checkCuda(cudaMemsetAsync(hashKeys.data(), 0xFF,
                                   hashTableSize * sizeof(std::uint64_t),
                                   context->stream),
                   "clear ROR hash keys", errorMessage)
        || !checkCuda(cudaMemsetAsync(hashHeads.data(), 0xFF,
                                      hashTableSize * sizeof(std::int32_t),
                                      context->stream),
                      "clear ROR hash heads", errorMessage)
        || !checkCuda(cudaMemsetAsync(filteredPointCount.data(), 0,
                                      sizeof(std::uint32_t), context->stream),
                      "clear ROR output count", errorMessage)) {
        context->filteredPointCloud.reset();
        return false;
    }

    const int blockCount = static_cast<int>(
        (inputPointCount + kThreadCount - 1) / kThreadCount);
    buildPointCloudHashGridKernel<<<blockCount, kThreadCount, 0, context->stream>>>(
        context->rawPointCloud.data(), inputPointCount, deviceParameters,
        features.data(), cells.data(), hashKeys.data(), hashHeads.data(),
        nextPoint.data(), hashTableSize);
    if (!checkCuda(cudaGetLastError(), "build sparse ROR hash grid", errorMessage)) {
        context->filteredPointCloud.reset();
        return false;
    }

    radiusOutlierFilterKernel<<<blockCount, kThreadCount, 0, context->stream>>>(
        context->rawPointCloud.data(), inputPointCount, deviceParameters,
        features.data(), cells.data(), hashKeys.data(), hashHeads.data(),
        nextPoint.data(), hashTableSize, context->filteredPointCloud.data(),
        filteredPointCount.data());
    std::uint32_t hostFilteredPointCount = 0;
    if (!checkCuda(cudaGetLastError(), "launch ROR point-cloud filter", errorMessage)
        || !checkCuda(cudaMemcpyAsync(&hostFilteredPointCount,
                                      filteredPointCount.data(),
                                      sizeof(hostFilteredPointCount),
                                      cudaMemcpyDeviceToHost,
                                      context->stream),
                      "download ROR output count", errorMessage)
        || !checkCuda(cudaStreamSynchronize(context->stream),
                      "wait for ROR point-cloud filter", errorMessage)) {
        context->filteredPointCloud.reset();
        return false;
    }
    if (hostFilteredPointCount > inputPointCount) {
        context->filteredPointCloud.reset();
        setError(errorMessage, "The GPU ROR filter returned an invalid point count.");
        return false;
    }

    context->filteredPointCloudCount = hostFilteredPointCount;
    context->filteredPointCloudActive = true;
    statistics->outputPointCount = hostFilteredPointCount;
    return true;
}

bool downloadPointCloud(const Context* context,
                        std::vector<Point3D>* points,
                        std::string* errorMessage)
{
    if (context == nullptr || points == nullptr || !context->pointCloudReady) {
        setError(errorMessage, "No reconstructed GPU point cloud is available for download.");
        return false;
    }
    const bool filtered = context->filteredPointCloudActive;
    const std::size_t count = filtered
        ? context->filteredPointCloudCount : context->rawPointCloudCount;
    const Point3D* const devicePoints = filtered
        ? context->filteredPointCloud.data() : context->rawPointCloud.data();

    points->clear();
    points->resize(count);
    if (count == 0) {
        return true;
    }
    if (!checkCuda(cudaMemcpyAsync(points->data(), devicePoints,
                                   count * sizeof(Point3D),
                                   cudaMemcpyDeviceToHost,
                                   context->stream),
                   "download active XYZ point cloud", errorMessage)
        || !checkCuda(cudaStreamSynchronize(context->stream),
                      "wait for active XYZ point-cloud download", errorMessage)) {
        points->clear();
        return false;
    }
    return true;
}

bool computePointCloudResidualMap(Context* context, const PointCloudResidualOptions& options,
    std::vector<float>* residuals, std::vector<std::uint8_t>* statuses, std::string* errorMessage,
    std::vector<Point3D>* normals)
{
    if (!context || !residuals || !statuses || !context->pointCloudReady || !context->organizedPointsReady) {
        setError(errorMessage, "No organized left-pixel XYZ map is available for evaluation."); return false;
    }
    residuals->clear(); statuses->clear();
    return context->pointResidualWorkspace.apply(context->organizedPointMap.data(),
        context->organizedRegion.width, context->organizedRegion.height, options, context->stream,
        residuals, statuses, errorMessage, normals);
}

bool downloadOrganizedPointMap(const Context* context, std::vector<Point3D>* points,
                               std::string* errorMessage)
{
    if (!context || !points || !context->pointCloudReady || !context->organizedPointsReady) {
        setError(errorMessage, "No organized XYZ map is available."); return false;
    }
    const std::size_t count = std::size_t(context->organizedRegion.width) * context->organizedRegion.height;
    points->resize(count);
    if (!checkCuda(cudaMemcpyAsync(points->data(), context->organizedPointMap.data(), count * sizeof(Point3D),
        cudaMemcpyDeviceToHost, context->stream), "download organized XYZ", errorMessage)
        || !checkCuda(cudaStreamSynchronize(context->stream), "wait for organized XYZ", errorMessage)) {
        points->clear(); return false;
    }
    return true;
}

bool hasPointCloud(const Context* context)
{
    return context != nullptr && context->pointCloudReady;
}

std::size_t pointCloudCount(const Context* context)
{
    if (context == nullptr || !context->pointCloudReady) {
        return 0;
    }
    return context->filteredPointCloudActive
        ? context->filteredPointCloudCount : context->rawPointCloudCount;
}

bool computeProjectorCoordinateMaps(
    Context* context,
    const std::array<ImageRegion, 2>& regions,
    const std::uint8_t* hostImages,
    int bytesPerPixel,
    const MatchParameters& parameters,
    ProjectorCoordinateOutput* output,
    std::string* errorMessage)
{
    if (context == nullptr || hostImages == nullptr || output == nullptr) {
        setError(errorMessage,
                 "Invalid CUDA context, image buffer, or projector-coordinate output.");
        return false;
    }
    *output = ProjectorCoordinateOutput{};
    if (parameters.useWrappedPhases ? bytesPerPixel != sizeof(float)
                                    : (bytesPerPixel != 1 && bytesPerPixel != 2)) {
        setError(errorMessage,
                 "The phase kernel supports only 8-bit or 16-bit grayscale images.");
        return false;
    }
    if (!validatePhaseEnhancement(parameters.phaseEnhancement, errorMessage)) return false;

    const int directionCount = parameters.useDualPhase ? kDirectionCount : 1;
    std::array<HeterodyneParameters, kDirectionCount> heterodyneParameters{};
    for (int direction = 0; direction < directionCount; ++direction) {
        if (!buildHeterodyneParameters(parameters, direction,
                                        &heterodyneParameters[direction],
                                        errorMessage)) {
            return false;
        }
    }

    std::array<std::size_t, kCameraCount> pixelCounts{};
    for (int side = 0; side < kCameraCount; ++side) {
        const ImageRegion& region = regions[side];
        if (region.x < 0 || region.y < 0
            || region.width <= 0 || region.height <= 0) {
            setError(errorMessage,
                     "The CUDA image regions must be non-empty and non-negative.");
            return false;
        }
        pixelCounts[side] = static_cast<std::size_t>(region.width) * region.height;
        if (pixelCounts[side]
            > static_cast<std::size_t>(std::numeric_limits<int>::max())) {
            setError(errorMessage,
                     "The pixel count of one camera ROI exceeds INT_MAX.");
            return false;
        }
    }

    const std::size_t leftPixelCount = pixelCounts[0];
    const std::size_t rightPixelCount = pixelCounts[1];
    const std::size_t totalPixelCount = leftPixelCount + rightPixelCount;
    const int planesPerDirection = parameters.useWrappedPhases ? kFrequencyCount : kPlanesPerCamera;
    const int planesPerCamera = directionCount * planesPerDirection;
    if (totalPixelCount == 0
        || totalPixelCount > std::numeric_limits<std::size_t>::max()
                                / (planesPerCamera * bytesPerPixel)
        || totalPixelCount > std::numeric_limits<std::size_t>::max()
                                / directionCount
        || totalPixelCount > std::numeric_limits<std::size_t>::max()
                                / (directionCount * kFrequencyCount)) {
        setError(errorMessage, "The packed phase-map input is too large.");
        return false;
    }
    const std::size_t inputBytes
        = planesPerCamera * totalPixelCount * bytesPerPixel;
    const std::size_t rightInputOffsetBytes
        = planesPerCamera * leftPixelCount * bytesPerPixel;
    const std::size_t leftSecondInputOffsetBytes
        = planesPerDirection * leftPixelCount * bytesPerPixel;
    const std::size_t rightSecondInputOffsetBytes
        = rightInputOffsetBytes
        + planesPerDirection * rightPixelCount * bytesPerPixel;

    int deviceCount = 0;
    if (!checkCuda(cudaGetDeviceCount(&deviceCount), "cudaGetDeviceCount",
                   errorMessage)
        || deviceCount <= 0) {
        if (deviceCount <= 0) {
            setError(errorMessage, "No CUDA-capable device was found.");
        }
        return false;
    }
    if (!ensureExecutionObjects(context, errorMessage)) {
        return false;
    }

    DeviceBuffer<std::uint8_t> deviceImages;
    DeviceBuffer<float> projectorCoordinates;
    DeviceBuffer<float> wrappedPhases;
    DeviceBuffer<float2> phaseComponents;
    DeviceBuffer<std::uint8_t> validMask;
    if (!deviceImages.allocate(inputBytes, errorMessage)
        || !projectorCoordinates.allocate(
            static_cast<std::size_t>(directionCount) * totalPixelCount,
            errorMessage)
        || !wrappedPhases.allocate(
            static_cast<std::size_t>(directionCount) * kFrequencyCount
                * totalPixelCount,
            errorMessage)
        || !phaseComponents.allocate(directionCount * kFrequencyCount * totalPixelCount, errorMessage)
        || !validMask.allocate(totalPixelCount, errorMessage)) {
        return false;
    }

    if (!checkCuda(cudaMemcpyAsync(deviceImages.data(), hostImages, inputBytes,
                                   cudaMemcpyHostToDevice, context->stream),
                   parameters.useDualPhase
                       ? "upload 48 raw images for phase-map output"
                       : "upload 24 raw images for phase-map output",
                   errorMessage)) {
        return false;
    }

    float* const firstCoordinateLeft = projectorCoordinates.data();
    float* const firstCoordinateRight
        = projectorCoordinates.data() + leftPixelCount;
    float* const secondCoordinateLeft = parameters.useDualPhase
        ? projectorCoordinates.data() + totalPixelCount : nullptr;
    float* const secondCoordinateRight = parameters.useDualPhase
        ? projectorCoordinates.data() + totalPixelCount + leftPixelCount
        : nullptr;
    std::uint8_t* const validMaskLeft = validMask.data();
    std::uint8_t* const validMaskRight = validMask.data() + leftPixelCount;
    const int leftBlockCount = static_cast<int>(
        (leftPixelCount + kThreadCount - 1) / kThreadCount);
    const int rightBlockCount = static_cast<int>(
        (rightPixelCount + kThreadCount - 1) / kThreadCount);

    const auto launchDirection = [&](int direction,
                                     bool requirePreviouslyValid,
                                     float* leftOutput, float* rightOutput) {
        float* leftPhases = wrappedPhases.data()
            + static_cast<std::size_t>(direction) * kFrequencyCount * totalPixelCount;
        float* rightPhases = leftPhases + kFrequencyCount * leftPixelCount;
        if (parameters.useWrappedPhases) {
            const std::size_t leftOffset = direction * kFrequencyCount * leftPixelCount * sizeof(float);
            const std::size_t rightOffset = rightInputOffsetBytes
                + direction * kFrequencyCount * rightPixelCount * sizeof(float);
            float2* components = phaseComponents.data()
                + static_cast<std::size_t>(direction) * kFrequencyCount * totalPixelCount;
            if (!enhanceImportedPhases(reinterpret_cast<const float*>(deviceImages.data() + leftOffset),
                    components, leftPhases, regions[0].width, regions[0].height,
                    parameters.phaseEnhancement, context->swtWorkspaces[0], context->tvWorkspaces[0], context->bm3dWorkspaces[0], context->wffWorkspaces[0], context->stream, errorMessage, &context->dtcwtWorkspaces[0])
                || !enhanceImportedPhases(reinterpret_cast<const float*>(deviceImages.data() + rightOffset),
                    components + kFrequencyCount * leftPixelCount, rightPhases, regions[1].width, regions[1].height,
                    parameters.phaseEnhancement, context->swtWorkspaces[1], context->tvWorkspaces[1], context->bm3dWorkspaces[1], context->wffWorkspaces[1], context->stream, errorMessage, &context->dtcwtWorkspaces[1])) return false;
        } else {
            float2* components = phaseComponents.data()
                + static_cast<std::size_t>(direction) * kFrequencyCount * totalPixelCount;
            if (!enhancePhaseComponents(components, leftPhases, regions[0].width, regions[0].height,
                    parameters.phaseEnhancement,
                    context->swtWorkspaces[0], context->tvWorkspaces[0], context->bm3dWorkspaces[0], context->wffWorkspaces[0], context->stream, errorMessage, &context->dtcwtWorkspaces[0])
                || !enhancePhaseComponents(components + kFrequencyCount * leftPixelCount,
                    rightPhases, regions[1].width, regions[1].height,
                    parameters.phaseEnhancement,
                    context->swtWorkspaces[1], context->tvWorkspaces[1], context->bm3dWorkspaces[1], context->wffWorkspaces[1], context->stream, errorMessage, &context->dtcwtWorkspaces[1])) return false;
        }
        launchSolveProjectorCoordinate(leftBlockCount, context->stream, leftPhases,
            leftPixelCount, requirePreviouslyValid, validMaskLeft,
            heterodyneParameters[direction], parameters.enableHeterodyneResidualRejection[direction],
            leftOutput);
        launchSolveProjectorCoordinate(rightBlockCount, context->stream, rightPhases,
            rightPixelCount, requirePreviouslyValid, validMaskRight,
            heterodyneParameters[direction], parameters.enableHeterodyneResidualRejection[direction],
            rightOutput);
        return checkCuda(cudaGetLastError(), "solve enhanced phase maps", errorMessage);
    };

    const auto launchPhaseComponentsDirection = [&](
        int direction, const std::uint8_t* leftInput,
        const std::uint8_t* rightInput) {
        float2* const leftOutput = phaseComponents.data()
            + static_cast<std::size_t>(direction) * kFrequencyCount * totalPixelCount;
        float2* const rightOutput = leftOutput
            + kFrequencyCount * leftPixelCount;
        if (bytesPerPixel == 1) {
            rawPhaseComponentsKernel<<<
                leftBlockCount, kThreadCount, 0, context->stream>>>(
                leftInput, leftPixelCount,
                leftOutput);
            rawPhaseComponentsKernel<<<
                rightBlockCount, kThreadCount, 0, context->stream>>>(
                rightInput, rightPixelCount,
                rightOutput);
        } else {
            const auto* leftInput16
                = reinterpret_cast<const std::uint16_t*>(leftInput);
            const auto* rightInput16
                = reinterpret_cast<const std::uint16_t*>(rightInput);
            rawPhaseComponentsKernel<<<
                leftBlockCount, kThreadCount, 0, context->stream>>>(
                leftInput16, leftPixelCount,
                leftOutput);
            rawPhaseComponentsKernel<<<
                rightBlockCount, kThreadCount, 0, context->stream>>>(
                rightInput16, rightPixelCount,
                rightOutput);
        }
    };

    if (!parameters.useWrappedPhases) launchPhaseComponentsDirection(
        0, deviceImages.data(), deviceImages.data() + rightInputOffsetBytes);
    if (!checkCuda(cudaGetLastError(),
                   "launch first-direction C/S kernels",
                   errorMessage)) {
        return false;
    }
    if (!launchDirection(0, false,
                    firstCoordinateLeft, firstCoordinateRight)) return false;
    if (!checkCuda(cudaGetLastError(),
                   "launch first-direction projector-coordinate kernels",
                   errorMessage)) {
        return false;
    }

    if (parameters.useDualPhase) {
        if (!parameters.useWrappedPhases) launchPhaseComponentsDirection(
            1, deviceImages.data() + leftSecondInputOffsetBytes,
            deviceImages.data() + rightSecondInputOffsetBytes);
        if (!checkCuda(cudaGetLastError(),
                       "launch second-direction C/S kernels",
                       errorMessage)) {
            return false;
        }
        if (!launchDirection(1, true,
                        secondCoordinateLeft, secondCoordinateRight)) return false;
        if (!checkCuda(cudaGetLastError(),
                       "launch second-direction projector-coordinate kernels",
                       errorMessage)) {
            return false;
        }

        // 第二方向更新的是联合有效掩码。将第一方向也同步置NaN，使两张开发者图
        // 直接展示真正能够进入双相位匹配的公共有效像素。
        applyCombinedValidityKernel<<<
            leftBlockCount, kThreadCount, 0, context->stream>>>(
            validMaskLeft, leftPixelCount, firstCoordinateLeft);
        applyCombinedValidityKernel<<<
            rightBlockCount, kThreadCount, 0, context->stream>>>(
            validMaskRight, rightPixelCount, firstCoordinateRight);
        if (!checkCuda(cudaGetLastError(),
                       "apply combined dual-phase validity mask",
                       errorMessage)) {
            return false;
        }
    }


    output->directionCount = directionCount;
    for (int side = 0; side < kCameraCount; ++side) {
        const std::size_t sideOffset = side == 0 ? 0 : leftPixelCount;
        for (int direction = 0; direction < directionCount; ++direction) {
            std::vector<float>& destination = output->maps[side][direction];
            destination.resize(pixelCounts[side]);
            const float* source = projectorCoordinates.data()
                + static_cast<std::size_t>(direction) * totalPixelCount
                + sideOffset;
            if (!checkCuda(cudaMemcpyAsync(
                               destination.data(), source,
                               pixelCounts[side] * sizeof(float),
                               cudaMemcpyDeviceToHost, context->stream),
                           "download absolute projector-coordinate map",
                           errorMessage)) {
                output->directionCount = 0;
                for (auto& cameraMaps : output->maps) {
                    for (auto& map : cameraMaps) {
                        map.clear();
                    }
                }
                for (auto& cameraMaps : output->wrappedPhaseMaps) {
                    for (auto& directionMaps : cameraMaps) {
                        for (auto& map : directionMaps) {
                            map.clear();
                        }
                    }
                }
                return false;
            }
            for (int frequency = 0; frequency < kFrequencyCount; ++frequency) {
                std::vector<float>& phaseDestination
                    = output->wrappedPhaseMaps[side][direction][frequency];
                phaseDestination.resize(pixelCounts[side]);
                const std::size_t phaseSideOffset = side == 0
                    ? 0 : kFrequencyCount * leftPixelCount;
                const float* phaseSource = wrappedPhases.data()
                    + static_cast<std::size_t>(direction) * kFrequencyCount
                        * totalPixelCount
                    + phaseSideOffset
                    + static_cast<std::size_t>(frequency) * pixelCounts[side];
                if (!checkCuda(cudaMemcpyAsync(
                                   phaseDestination.data(), phaseSource,
                                   pixelCounts[side] * sizeof(float),
                                   cudaMemcpyDeviceToHost, context->stream),
                               "download wrapped-phase map", errorMessage)) {
                    output->directionCount = 0;
                    return false;
                }
            }
        }
    }
    std::vector<float2> enhancedComponents(directionCount * kFrequencyCount * totalPixelCount);
    if (!checkCuda(cudaMemcpyAsync(enhancedComponents.data(), phaseComponents.data(),
            enhancedComponents.size() * sizeof(float2), cudaMemcpyDeviceToHost, context->stream),
            "download enhanced C/S components", errorMessage)) {
        output->directionCount = 0;
        return false;
    }
    if (!checkCuda(cudaStreamSynchronize(context->stream),
                   "wait for projector-coordinate map download",
                   errorMessage)) {
        output->directionCount = 0;
        for (auto& cameraMaps : output->maps) {
            for (auto& map : cameraMaps) {
                map.clear();
            }
        }
        for (auto& cameraMaps : output->wrappedPhaseMaps) {
            for (auto& directionMaps : cameraMaps) {
                for (auto& map : directionMaps) {
                    map.clear();
                }
            }
        }
        return false;
    }
    for (int side = 0; side < kCameraCount; ++side)
        for (int direction = 0; direction < directionCount; ++direction)
            for (int frequency = 0; frequency < kFrequencyCount; ++frequency) {
                auto& cosine = output->cosineComponentMaps[side][direction][frequency];
                auto& sine = output->sineComponentMaps[side][direction][frequency];
                cosine.resize(pixelCounts[side]);
                sine.resize(pixelCounts[side]);
                const std::size_t offset = static_cast<std::size_t>(direction) * kFrequencyCount * totalPixelCount
                    + (side == 0 ? 0 : kFrequencyCount * leftPixelCount)
                    + static_cast<std::size_t>(frequency) * pixelCounts[side];
                for (std::size_t p = 0; p < pixelCounts[side]; ++p) {
                    cosine[p] = enhancedComponents[offset + p].x;
                    sine[p] = enhancedComponents[offset + p].y;
                }
            }
    return true;
}

} // namespace three_frequency_four_step_cuda
