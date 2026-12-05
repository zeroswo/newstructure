#include "threefrequencyfourstepreconstructor.h"

#include "wrappedphaseinput.h"

#include "threefrequencyfourstepcuda_p.h"
#include "modulationregionselector.h"

#include <opencv2/calib3d.hpp>
#include <opencv2/core.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <limits>
#include <numeric>
#include <utility>

namespace cuda_backend = three_frequency_four_step_cuda;

namespace {

constexpr int kCameraCount = 2;
constexpr int kDirectionCount = 2;
constexpr int kFrequencyCount = 3;
constexpr int kPhaseStepCount = 4;
constexpr int kImageCountPerDirection = kFrequencyCount * kPhaseStepCount;

void setError(std::string* errorMessage, const std::string& message)
{
    if (errorMessage != nullptr) {
        *errorMessage = message;
    }
}

/**
 * 将3×3的OpenCV矩阵复制到行优先std::array。
 * 这样私有CUDA接口不依赖cv::Mat，也不会把OpenCV对象跨越NVCC边界传递。
 */
void copyMatrix3x3(const cv::Mat& matrix, std::array<double, 9>* destination)
{
    for (int row = 0; row < 3; ++row) {
        for (int column = 0; column < 3; ++column) {
            (*destination)[row * 3 + column] = matrix.at<double>(row, column);
        }
    }
}

void copyMatrix4x4(const cv::Mat& matrix, std::array<double, 16>* destination)
{
    for (int row = 0; row < 4; ++row) {
        for (int column = 0; column < 4; ++column) {
            (*destination)[row * 4 + column] = matrix.at<double>(row, column);
        }
    }
}

/**
 * @brief 读取本分支必需的 Glass 折射组。
 *
 * 本分支仅接受透玻璃双相位重建。Glass 组要求
 * refractiveIndex、thickness 与至少一个法向；normal2 缺省时按 R·normal1 推导，
 * 两者都给时校验一致性。法向以各相机自身坐标系表示，必须指向物方。
 */
bool loadGlassModel(cv::FileStorage& storage, const cv::Mat& stereoR,
                    cuda_backend::Calibration* calibration,
                    std::string* errorMessage)
{
    const cv::FileNode glass = storage["Glass"];
    if (glass.empty() || !glass.isMap()) {
        setError(errorMessage, "本分支仅支持透玻璃双相位重建，标定 XML 必须包含有效的 Glass 组。");
        return false;
    }

    const double refractiveIndex = glass["refractiveIndex"].real();
    const double thickness = glass["thickness"].real();
    if (!std::isfinite(refractiveIndex) || refractiveIndex <= 1.0
        || refractiveIndex > 2.5) {
        setError(errorMessage,
                 "Glass.refractiveIndex 必须是 (1, 2.5] 内的有限值（玻璃相对空气的折射率）。");
        return false;
    }
    if (!std::isfinite(thickness) || thickness <= 0.0) {
        setError(errorMessage,
                 "Glass.thickness 必须是大于 0 的有限值，单位与标定 T 一致。");
        return false;
    }

    // 返回值：1=读到有效单位向量，0=节点不存在，负值=格式错误。
    const auto readAxis = [&glass](const char* name, std::array<double, 3>* axis) {
        const cv::FileNode node = glass[name];
        if (node.empty()) {
            return 0;
        }
        cv::Mat value;
        node >> value;
        if (value.total() != 3) {
            return -1;
        }
        value = value.reshape(1, 3);
        value.convertTo(value, CV_64F);
        if (!cv::checkRange(value)) {
            return -1;
        }
        const double length = std::sqrt(value.at<double>(0) * value.at<double>(0)
                                        + value.at<double>(1) * value.at<double>(1)
                                        + value.at<double>(2) * value.at<double>(2));
        if (!std::isfinite(length) || length <= 1.0e-9
            || std::abs(length - 1.0) > 1.0e-3) {
            return -2;
        }
        for (int index = 0; index < 3; ++index) {
            (*axis)[index] = value.at<double>(index) / length;
        }
        return 1;
    };

    std::array<double, 3> axes[2] = {};
    const int leftState = readAxis("normal1", &axes[0]);
    if (leftState == 0) {
        setError(errorMessage, "Glass 组缺少 normal1：至少需要给出左相机坐标系下的法向。");
        return false;
    }
    if (leftState < 0) {
        setError(errorMessage,
                 leftState == -2
                     ? "Glass.normal1 不是单位向量（长度偏差超过 1e-3）。"
                     : "Glass.normal1 必须是 3 个有限数值。");
        return false;
    }

    // 同一块平板在右相机系下的表达：normal2 = R · normal1。
    std::array<double, 3> propagated = {};
    for (int row = 0; row < 3; ++row) {
        propagated[row] = 0.0;
        for (int column = 0; column < 3; ++column) {
            propagated[row] += stereoR.at<double>(row, column) * axes[0][column];
        }
    }

    const int rightState = readAxis("normal2", &axes[1]);
    if (rightState < 0) {
        setError(errorMessage,
                 rightState == -2
                     ? "Glass.normal2 不是单位向量（长度偏差超过 1e-3）。"
                     : "Glass.normal2 必须是 3 个有限数值。");
        return false;
    }
    if (rightState == 0) {
        axes[1] = propagated;
    } else {
        double dot = 0.0;
        for (int index = 0; index < 3; ++index) {
            dot += propagated[index] * axes[1][index];
        }
        const double angle = std::acos(std::min(1.0, std::max(-1.0, dot)))
            * 180.0 / 3.14159265358979323846;
        if (!std::isfinite(angle) || angle > 10.0) {
            setError(errorMessage,
                     "Glass.normal2 与 R·normal1 相差 "
                         + std::to_string(angle)
                         + " 度；两块法向必须描述同一块平板，请检查 R 的约定或是否混用了不同标定。");
            return false;
        }
    }

    for (int side = 0; side < 2; ++side) {
        if (axes[side][2] <= 0.0) {
            setError(errorMessage,
                     std::string(side == 0 ? "Glass.normal1" : "Glass.normal2")
                         + " 的 z 分量为负：法向必须指向物方，疑似取反。");
            return false;
        }
    }

    calibration->glass.enabled = true;
    calibration->glass.eta = 1.0 / refractiveIndex;
    calibration->glass.thickness = thickness;
    for (int side = 0; side < 2; ++side) {
        calibration->glass.normal[side] = axes[side];
    }
    return true;
}

bool loadCalibration(const std::string& xmlPath,
                     const cv::Size& imageSize,
                     cuda_backend::Calibration* calibration,
                     std::string* errorMessage)
{
    // cv::FileStorage能够直接读取OpenCV生成的XML/YAML矩阵格式。
    cv::FileStorage storage(xmlPath, cv::FileStorage::READ);
    if (!storage.isOpened()) {
        setError(errorMessage, "无法打开标定XML文件：" + xmlPath);
        return false;
    }

    cv::Mat K1;
    cv::Mat D1;
    cv::Mat K2;
    cv::Mat D2;
    cv::Mat stereoR;
    cv::Mat stereoT;
    storage["K1"] >> K1;
    storage["D1"] >> D1;
    storage["K2"] >> K2;
    storage["D2"] >> D2;
    storage["R"] >> stereoR;
    storage["T"] >> stereoT;

    if (K1.rows != 3 || K1.cols != 3
        || K2.rows != 3 || K2.cols != 3
        || D1.total() != 5 || D2.total() != 5
        || stereoR.rows != 3 || stereoR.cols != 3
        || stereoT.total() != 3) {
        setError(errorMessage,
                 "标定XML格式不正确，需要K1、D1、K2、D2、R、T，且D1/D2为5参数模型。");
        return false;
    }

    // 参考XML中的dt=d表示double。这里仍显式转换，兼容用户以后保存为float的XML。
    K1.convertTo(K1, CV_64F);
    D1 = D1.reshape(1, 1);
    D1.convertTo(D1, CV_64F);
    K2.convertTo(K2, CV_64F);
    D2 = D2.reshape(1, 1);
    D2.convertTo(D2, CV_64F);
    stereoR.convertTo(stereoR, CV_64F);
    stereoT = stereoT.reshape(1, 3);
    stereoT.convertTo(stereoT, CV_64F);

    if (!cv::checkRange(K1) || !cv::checkRange(D1)
        || !cv::checkRange(K2) || !cv::checkRange(D2)
        || !cv::checkRange(stereoR) || !cv::checkRange(stereoT)) {
        setError(errorMessage, "标定XML中包含NaN或Inf。");
        return false;
    }

    cv::Mat R1;
    cv::Mat R2;
    cv::Mat P1;
    cv::Mat P2;
    cv::Mat Q;
    try {
        // CALIB_ZERO_DISPARITY令左右矫正坐标系采用对齐的主点，方便后续使用公共yRect。
        // alpha=-1保留OpenCV的默认缩放策略；newImageSize=imageSize保持原图尺寸定义。
        cv::stereoRectify(K1, D1, K2, D2,
                          imageSize, stereoR, stereoT,
                          R1, R2, P1, P2, Q,
                          cv::CALIB_ZERO_DISPARITY,
                          -1.0,
                          imageSize);
    } catch (const cv::Exception& exception) {
        setError(errorMessage,
                 std::string("OpenCV计算双目矫正矩阵失败：") + exception.what());
        return false;
    }

    // 对点坐标做极线矫正时只使用P的左侧3×3新内参部分；P2的平移列用于三角化，
    // 不能加到单个相机射线上，否则会人为改变右图的矫正像素位置。
    const cv::Mat newK1 = P1(cv::Rect(0, 0, 3, 3)).clone();
    const cv::Mat newK2 = P2(cv::Rect(0, 0, 3, 3)).clone();
    const cv::Mat H1 = newK1 * R1;
    const cv::Mat H2 = newK2 * R2;

    calibration->rectifiedFocalLengthX = P1.at<double>(0, 0);
    calibration->rectifiedFocalLengthY = P1.at<double>(1, 1);
    // 当前匹配使用水平视差xLeft-xRight。对OpenCV水平双目P2(0,3)=f*Tx，
    // 取绝对值后即可把Z转换为正的视差像素D=fB/Z。
    calibration->focalLengthTimesBaseline = std::abs(P2.at<double>(0, 3));
    if (!std::isfinite(calibration->rectifiedFocalLengthX)
        || !std::isfinite(calibration->rectifiedFocalLengthY)
        || !std::isfinite(calibration->focalLengthTimesBaseline)
        || calibration->rectifiedFocalLengthX <= 0.0
        || calibration->rectifiedFocalLengthY <= 0.0
        || calibration->focalLengthTimesBaseline <= 0.0) {
        setError(errorMessage,
                 "双目校正结果不是有效的水平双目模型，无法建立像素—视差坐标。");
        return false;
    }

    // 标准相机内参是上三角矩阵：
    //     [fx  skew  cx]
    // K = [ 0   fy   cy]
    //     [ 0    0    1]
    // 因此无需计算完整逆矩阵。GPU可以先由第二行求y，再代回第一行求x。
    const cv::Mat cameraMatrices[] = {K1, K2};
    for (int side = 0; side < kCameraCount; ++side) {
        const cv::Mat& cameraMatrix = cameraMatrices[side];
        cuda_backend::CameraIntrinsics& intrinsics = calibration->intrinsics[side];
        intrinsics.fx = cameraMatrix.at<double>(0, 0);
        intrinsics.fy = cameraMatrix.at<double>(1, 1);
        intrinsics.cx = cameraMatrix.at<double>(0, 2);
        intrinsics.cy = cameraMatrix.at<double>(1, 2);
        intrinsics.skew = cameraMatrix.at<double>(0, 1);
        if (intrinsics.fx == 0.0 || intrinsics.fy == 0.0) {
            setError(errorMessage, "相机内参中的fx和fy不能为0。");
            return false;
        }
    }

    copyMatrix3x3(H1, &calibration->rectificationH[0]);
    copyMatrix3x3(H2, &calibration->rectificationH[1]);
    cv::Mat inverseH1, inverseH2;
    if (cv::invert(H1, inverseH1, cv::DECOMP_LU) == 0.0
        || cv::invert(H2, inverseH2, cv::DECOMP_LU) == 0.0
        || !cv::checkRange(inverseH1) || !cv::checkRange(inverseH2)) {
        setError(errorMessage, "无法建立校正坐标到原图的反向映射。");
        return false;
    }
    copyMatrix3x3(inverseH1, &calibration->inverseRectificationH[0]);
    copyMatrix3x3(inverseH2, &calibration->inverseRectificationH[1]);
    copyMatrix4x4(Q, &calibration->reprojectionQ);
    for (int index = 0; index < 5; ++index) {
        calibration->distortion[0][index] = D1.at<double>(0, index);
        calibration->distortion[1][index] = D2.at<double>(0, index);
    }

    // 折射三角化在左相机系求交，因此保存 Rⁱ(转置)、T 和左矫正旋转 R1。
    for (int row = 0; row < 3; ++row) {
        for (int column = 0; column < 3; ++column) {
            calibration->stereoRotationTranspose[row * 3 + column]
                = stereoR.at<double>(column, row);
        }
    }
    for (int index = 0; index < 3; ++index) {
        calibration->stereoTranslation[index] = stereoT.at<double>(index);
    }
    copyMatrix3x3(R1, &calibration->leftRectificationRotation);

    return loadGlassModel(storage, stereoR, calibration, errorMessage);
}

bool validateImages(const ThreeFrequencyFourStepImages& images,
                    int directionCount,
                    cv::Size* imageSize,
                    int* imageDepth,
                    std::array<cv::Rect, kCameraCount>* regions,
                    std::string* errorMessage)
{
    const bool wrapped = images.inputKind == ThreeFrequencyInputKind::WrappedPhase;
    const int stepCount = wrapped ? 1 : kPhaseStepCount;
    const cv::Mat& firstImage = images.left[0][0][0];
    if (firstImage.empty()) {
        setError(errorMessage, "左相机第一张图像为空。");
        return false;
    }
    if (firstImage.channels() != 1
        || (wrapped ? !wrapped_phase_input::floatingImage(firstImage)
                    : (firstImage.depth() != CV_8U && firstImage.depth() != CV_16U))) {
        setError(errorMessage, wrapped
            ? "包裹相位必须为单通道浮点弧度图，NaN可标记矩形ROI外围。"
            : "原始图像必须是单通道CV_8U或CV_16U灰度图。");
        return false;
    }

    // The GPU LUT uses a common canvas, while each camera retains its own
    // image dimensions, ROI, pixel count, and packed plane stride.
    const std::array<cv::Size, 2> cameraSizes{{firstImage.size(), images.right[0][0][0].size()}};
    *imageSize = cv::Size(std::max(cameraSizes[0].width, cameraSizes[1].width),
                         std::max(cameraSizes[0].height, cameraSizes[1].height));
    *imageDepth = firstImage.depth();
    for (int side = 0; side < kCameraCount; ++side) {
        const auto& cameraImages = side == 0 ? images.left : images.right;
        for (int direction = 0; direction < directionCount; ++direction) {
            for (int frequency = 0; frequency < kFrequencyCount; ++frequency) {
                for (int phaseStep = 0; phaseStep < stepCount; ++phaseStep) {
                    const cv::Mat& image
                        = cameraImages[direction][frequency][phaseStep];
                    if (image.empty()
                        || image.size() != cameraSizes[side]
                        || image.channels() != 1
                        || (wrapped ? !wrapped_phase_input::floatingImage(image)
                                    : image.depth() != *imageDepth)) {
                        setError(errorMessage,
                                 wrapped ? "同侧包裹相位须同尺寸、单通道float32/float64；左右尺寸允许不同。"
                                     : directionCount == 1
                                     ? "每个相机的12张图像须同尺寸；所有图像须同位深、单通道，左右尺寸允许不同。"
                                     : "每个相机的24张图像须同尺寸；所有图像须同位深、单通道，左右尺寸允许不同。");
                        return false;
                    }
                }
            }
        }
    }

    const cv::Rect requestedRegions[] = {images.leftRoi, images.rightRoi};
    for (int side = 0; side < kCameraCount; ++side) {
        const cv::Rect imageBounds(0, 0, cameraSizes[side].width, cameraSizes[side].height);
        const cv::Rect& requested = requestedRegions[side];
        if (requested.width <= 0 || requested.height <= 0) {
            (*regions)[side] = imageBounds;
        } else {
            const cv::Rect clipped = requested & imageBounds;
            if (clipped != requested) {
                setError(errorMessage,
                         side == 0 ? "左相机ROI超出原图范围。" : "右相机ROI超出原图范围。");
                return false;
            }
            (*regions)[side] = requested;
        }
        if (wrapped) {
            std::string error;
            const auto& camera = side == 0 ? images.left : images.right;
            if (!wrapped_phase_input::commonRegion(camera, directionCount, (*regions)[side],
                                                   &(*regions)[side], &error)) {
                setError(errorMessage, std::string(side == 0 ? "左相机：" : "右相机：") + error);
                return false;
            }
        }
    }
    return true;
}

ThreeFrequencyFourStepOptions inputOptions(const ThreeFrequencyFourStepImages& images,
                                           ThreeFrequencyFourStepOptions options)
{
    if (images.inputKind == ThreeFrequencyInputKind::WrappedPhase) {
        options.phaseEnhancement.swtInputSource = SwtInputSource::NormalizedComponents;
        for (auto& direction : options.directions) {
            direction.enableModulationRegionSelection = false;
            direction.modulationRegionThreshold = 0.0;
            direction.minimumComponentRelativeSize = 0.0;
        }
    }
    return options;
}

bool validateOptions(const ThreeFrequencyFourStepOptions& options,
                     std::string* errorMessage)
{
    const int directionCount
        = options.matchingMode == ThreeFrequencyFourStepMatchingMode::DualPhase
            ? kDirectionCount : 1;
    for (int direction = 0; direction < directionCount; ++direction) {
        const auto& directionOptions = options.directions[direction];
        for (int frequency = 0; frequency < kFrequencyCount; ++frequency) {
            const int period = directionOptions.fringePeriods[frequency];
            if (period < 2 || period > 4096) {
                setError(errorMessage, "每个方向的三个投影周期必须是[2, 4096]内的整数。");
                return false;
            }
            for (int other = frequency + 1; other < kFrequencyCount; ++other) {
                if (period == directionOptions.fringePeriods[other]) {
                    setError(errorMessage, "同一方向的三个投影周期必须互不相同。");
                    return false;
                }
            }
        }

        std::int64_t unambiguousRange = 1;
        for (const int period : directionOptions.fringePeriods) {
            const std::int64_t divisor = std::gcd(
                unambiguousRange, static_cast<std::int64_t>(period));
            const std::int64_t factor = period / divisor;
            if (unambiguousRange > 16777216LL / factor) {
                setError(errorMessage,
                         "某一方向三个周期的最小公倍数过大；请选用最小公倍数不超过16777216的周期组合。");
                return false;
            }
            unambiguousRange *= factor;
        }

        const std::int64_t secondDifferenceCycles
            = unambiguousRange / directionOptions.fringePeriods[0]
            - 2 * (unambiguousRange / directionOptions.fringePeriods[1])
            + unambiguousRange / directionOptions.fringePeriods[2];
        if (std::abs(secondDifferenceCycles) != 1) {
            setError(errorMessage,
                     "某一方向的周期组合无法通过相邻一阶差分的二阶差分，在最小公倍范围内形成全局唯一相位；"
                     "要求 L/T1 - 2L/T2 + L/T3 的绝对值等于1。");
            return false;
        }
    }

    if (options.projectorCoordinateBinSizePixels <= 0.0
        || options.epipolarBinSize <= 0.0
        || options.projectorCoordinateSearchRadiusPixels[0] <= 0.0
        || options.projectorCoordinateSearchRadiusPixels[1] <= 0.0
        || options.epipolarSearchRadiusPixels <= 0.0
        || (options.directions[0].enableHeterodyneResidualRejection
            && (options.directions[0].maximumHeterodyneResidualRadians <= 0.0
                || options.directions[0].maximumHeterodyneResidualRadians
                    > 3.14159265358979323846))
        || (options.directions[1].enableHeterodyneResidualRejection
            && (options.directions[1].maximumHeterodyneResidualRadians <= 0.0
                || options.directions[1].maximumHeterodyneResidualRadians
                    > 3.14159265358979323846))
        || options.directions[0].modulationRegionThreshold < 0.0
        || options.directions[1].modulationRegionThreshold < 0.0
        || options.directions[0].minimumComponentRelativeSize < 0.0
        || options.directions[0].minimumComponentRelativeSize > 1.0
        || options.directions[1].minimumComponentRelativeSize < 0.0
        || options.directions[1].minimumComponentRelativeSize > 1.0
        || !std::isfinite(options.projectorCoordinateBinSizePixels)
        || !std::isfinite(options.epipolarBinSize)
        || !std::isfinite(options.projectorCoordinateSearchRadiusPixels[0])
        || !std::isfinite(options.projectorCoordinateSearchRadiusPixels[1])
        || !std::isfinite(options.epipolarSearchRadiusPixels)
        || (options.directions[0].enableHeterodyneResidualRejection
            && !std::isfinite(
                options.directions[0].maximumHeterodyneResidualRadians))
        || (options.directions[1].enableHeterodyneResidualRejection
            && !std::isfinite(
                options.directions[1].maximumHeterodyneResidualRadians))
        || !std::isfinite(options.directions[0].modulationRegionThreshold)
        || !std::isfinite(options.directions[1].modulationRegionThreshold)
        || !std::isfinite(options.directions[0].minimumComponentRelativeSize)
        || !std::isfinite(options.directions[1].minimumComponentRelativeSize)) {
        setError(errorMessage,
                 "网格宽度和搜索半径必须大于0，开启判死时外差残差必须在(0, pi]内，"
                 "调制度阈值必须是大于等于0的有限值，连通域比例必须在[0,1]内。");
        return false;
    }
    if (options.subpixelMethod != SubpixelRefinementMethod::CentralDifference
        && options.subpixelMethod != SubpixelRefinementMethod::EpipolarPlane1D
        && options.subpixelMethod != SubpixelRefinementMethod::RefractedRayDistance
        && options.subpixelMethod != SubpixelRefinementMethod::BidirectionalRayMean
        && options.subpixelMethod != SubpixelRefinementMethod::SymmetricRefractedLM) {
        setError(errorMessage, "未知的亚像素细化方法。");
        return false;
    }
    const auto& o = options.refractiveOptimization;
    const double positive[] = {o.initialDamping, o.differenceStep, o.maximumStep,
        o.stepTolerance, o.maximumPixelOffset, o.maximumPhaseResidual,
        o.maximumInitializationDistance, o.maximumCoordinateJump,
        o.leftPhaseSigma, o.rightPhaseSigma, o.initialSearchRadius};
    for (double value : positive) {
        if (!std::isfinite(value) || value <= 0.0) {
            setError(errorMessage, "折射优化的步长、阻尼、门限和噪声标准差必须为有限正数。");
            return false;
        }
    }
    if (o.maximumIterations < 1 || o.maximumIterations > 200
        || o.reciprocalRadiusPixels < 0 || o.reciprocalRadiusPixels > 8
        || o.initialSearchSamples < 1 || o.initialSearchSamples > 101) {
        setError(errorMessage, "优化迭代次数须为1～200，往返半径为0～8像素，初值搜索采样数为1～101。");
        return false;
    }
    return validatePhaseEnhancement(options.phaseEnhancement, errorMessage);
}

/**
 * 将ROI整理成连续平面；原始强度每方向12平面，导入包裹相位每方向3平面。
 * CUDA内核由此可以通过planeOffset + pixelIndex直接访问任意输入图。
 */
bool packImages(const ThreeFrequencyFourStepImages& images,
                const std::array<cv::Rect, kCameraCount>& regions,
                int directionCount,
                int bytesPerPixel,
                std::vector<std::uint8_t>* packed,
                std::string* errorMessage)
{
    const bool wrapped = images.inputKind == ThreeFrequencyInputKind::WrappedPhase;
    const int stepCount = wrapped ? 1 : kPhaseStepCount;
    const int planeCount = kFrequencyCount * stepCount;
    std::array<std::size_t, kCameraCount> pixelCounts{};
    std::size_t totalBytes = 0;
    for (int side = 0; side < kCameraCount; ++side) {
        const cv::Rect& region = regions[side];
        pixelCounts[side] = static_cast<std::size_t>(region.width) * region.height;
        if (pixelCounts[side] > std::numeric_limits<std::size_t>::max()
                                    / (directionCount * planeCount * bytesPerPixel)
            || totalBytes > std::numeric_limits<std::size_t>::max()
                                - pixelCounts[side] * directionCount
                                    * planeCount * bytesPerPixel) {
            setError(errorMessage, "ROI尺寸过大，无法分配连续输入缓冲区。");
            return false;
        }
        totalBytes += pixelCounts[side] * directionCount
            * planeCount * bytesPerPixel;
    }

    if (totalBytes == 0) {
        setError(errorMessage, "图像尺寸过大，无法分配连续输入缓冲区。");
        return false;
    }

    packed->resize(totalBytes);
    std::size_t sideOffset = 0;
    for (int side = 0; side < kCameraCount; ++side) {
        const auto& cameraImages = side == 0 ? images.left : images.right;
        const cv::Rect& region = regions[side];
        const std::size_t planeBytes = pixelCounts[side] * bytesPerPixel;
        for (int direction = 0; direction < directionCount; ++direction) {
            for (int frequency = 0; frequency < kFrequencyCount; ++frequency) {
                for (int phaseStep = 0; phaseStep < stepCount; ++phaseStep) {
                    const cv::Mat& original = cameraImages[direction][frequency][phaseStep];
                    cv::Mat converted;
                    if (wrapped) {
                        original(region).convertTo(converted, CV_32F);
                        // Normalize the representable endpoint, not arbitrary out-of-range input.
                        converted.setTo(0.0F, converted >= static_cast<float>(wrapped_phase_input::twoPi));
                    }
                    const cv::Mat& image = wrapped ? converted : original;
                    const int plane = direction * planeCount
                        + frequency * stepCount + phaseStep;
                    std::uint8_t* destination = packed->data()
                        + sideOffset + static_cast<std::size_t>(plane) * planeBytes;
                    for (int row = 0; row < region.height; ++row) {
                        std::memcpy(destination + static_cast<std::size_t>(row)
                                        * region.width * bytesPerPixel,
                                    image.ptr((wrapped ? 0 : region.y) + row)
                                        + static_cast<std::size_t>(wrapped ? 0 : region.x) * bytesPerPixel,
                                    static_cast<std::size_t>(region.width) * bytesPerPixel);
                    }
                }
            }
        }
        sideOffset += directionCount * planeCount * planeBytes;
    }
    return true;
}

cuda_backend::MatchParameters makeCudaParameters(
    const ThreeFrequencyFourStepOptions& options)
{
    cuda_backend::MatchParameters parameters;
    parameters.useDualPhase
        = options.matchingMode == ThreeFrequencyFourStepMatchingMode::DualPhase;
    for (int direction = 0; direction < kDirectionCount; ++direction) {
        parameters.fringePeriods[direction]
            = options.directions[direction].fringePeriods;
        parameters.maximumHeterodyneResidualRadians[direction]
            = options.directions[direction].maximumHeterodyneResidualRadians;
        parameters.rejectInconsistentMiddleFrequencyOrder[direction]
            = options.directions[direction].rejectInconsistentMiddleFrequencyOrder;
        parameters.enableHeterodyneResidualRejection[direction]
            = options.directions[direction].enableHeterodyneResidualRejection;
    }
    parameters.projectorCoordinateBinSizePixels
        = options.projectorCoordinateBinSizePixels;
    parameters.epipolarBinSize = options.epipolarBinSize;
    parameters.projectorCoordinateSearchRadiusPixels
        = options.projectorCoordinateSearchRadiusPixels;
    parameters.epipolarSearchRadiusPixels = options.epipolarSearchRadiusPixels;
    // Preserve the selected absolute-phase Gaussian/plane/quadratic method.
    parameters.phaseEnhancement = options.phaseEnhancement;
    parameters.fringeOrientations = options.fringeOrientations;
    parameters.subpixelMethod = options.subpixelMethod;
    parameters.refractiveOptimization = options.refractiveOptimization;
    parameters.retainMatchDiagnostics = options.retainMatchDiagnostics;
    parameters.retainOrganizedPointMap = options.retainOrganizedPointMap;
    return parameters;
}

void clearProjectorCoordinateResult(
    ThreeFrequencyFourStepProjectorCoordinateResult* result)
{
    *result = ThreeFrequencyFourStepProjectorCoordinateResult{};
}

} // namespace

struct ThreeFrequencyFourStepReconstructor::Impl
{
    Impl()
        : cudaContext(cuda_backend::createContext())
    {
    }

    ~Impl()
    {
        cuda_backend::destroyContext(cudaContext);
    }

    cuda_backend::Context* cudaContext = nullptr;
};

std::size_t ThreeFrequencyFourStepResult::matchedCount() const
{
    return coarseMatchedCount;
}

std::size_t ThreeFrequencyFourStepProjectorCoordinateMap::validCount() const
{
    return static_cast<std::size_t>(std::count_if(
        values.begin(), values.end(),
        [](float coordinate) { return std::isfinite(coordinate); }));
}

ThreeFrequencyFourStepReconstructor::ThreeFrequencyFourStepReconstructor()
    : impl_(std::make_unique<Impl>())
{
}

ThreeFrequencyFourStepReconstructor::~ThreeFrequencyFourStepReconstructor() = default;

bool ThreeFrequencyFourStepReconstructor::buildCoordinateLut(
    const cv::Size& imageSize,
    const std::string& calibrationXml,
    std::string* errorMessage)
{
    return buildCoordinateLut(imageSize, imageSize, calibrationXml, errorMessage,
                              nullptr);
}

bool ThreeFrequencyFourStepReconstructor::buildCoordinateLut(
    const cv::Size& leftSize, const cv::Size& rightSize,
    const std::string& calibrationXml, std::string* errorMessage,
    ThreeFrequencyFourStepCalibrationInfo* info)
{
    if (info != nullptr) {
        *info = ThreeFrequencyFourStepCalibrationInfo{};
    }
    if (leftSize.width <= 0 || leftSize.height <= 0 || rightSize.width <= 0
        || rightSize.height <= 0) {
        setError(errorMessage, "左右图像尺寸必须有效，才能建立坐标LUT。");
        return false;
    }
    if (impl_ == nullptr || impl_->cudaContext == nullptr) {
        setError(errorMessage, "无法创建CUDA算法上下文。");
        return false;
    }
    if (calibrationXml.empty()) {
        setError(errorMessage, "建立坐标LUT前必须选择标定XML文件。");
        return false;
    }

    const cv::Size canvas(std::max(leftSize.width, rightSize.width),
                          std::max(leftSize.height, rightSize.height));
    cuda_backend::Calibration calibration;
    if (!loadCalibration(calibrationXml, canvas, &calibration, errorMessage)) {
        return false;
    }
    if (!cuda_backend::buildCoordinateLut(
            impl_->cudaContext, canvas.width, canvas.height, calibration,
            errorMessage)) {
        return false;
    }

    if (info != nullptr) {
        info->leftRectificationRotation = calibration.leftRectificationRotation;
    }
    if (info != nullptr && calibration.glass.enabled) {
        constexpr double radiansToDegrees = 57.2957795130823208768;
        info->glassRefraction = true;
        info->refractiveIndex = 1.0 / calibration.glass.eta;
        info->thickness = calibration.glass.thickness;
        for (int side = 0; side < kCameraCount; ++side) {
            const auto& axis = calibration.glass.normal[side];
            info->glassNormal[side] = axis;
            const double clamped = std::min(1.0, std::max(-1.0, axis[2]));
            info->glassTiltDegrees[side] = std::acos(clamped) * radiansToDegrees;
            double azimuth = std::atan2(axis[1], axis[0]) * radiansToDegrees;
            if (azimuth < 0.0) {
                azimuth += 360.0;
            }
            info->glassAzimuthDegrees[side] = azimuth;
        }
        // 同一块平板：normal2 应等于 R·normal1，这里用保存的 Rᵀ 还原 R。
        std::array<double, 3> rotated{};
        for (int row = 0; row < 3; ++row) {
            for (int column = 0; column < 3; ++column) {
                rotated[row] += calibration.stereoRotationTranspose[column * 3 + row]
                    * calibration.glass.normal[0][column];
            }
        }
        const double dot = std::min(1.0, std::max(-1.0,
            rotated[0] * calibration.glass.normal[1][0]
            + rotated[1] * calibration.glass.normal[1][1]
            + rotated[2] * calibration.glass.normal[1][2]));
        info->axisConsistencyDegrees = std::acos(dot) * radiansToDegrees;
    }
    return true;
}

bool ThreeFrequencyFourStepReconstructor::hasGlassRefraction() const
{
    return impl_ != nullptr && impl_->cudaContext != nullptr
        && cuda_backend::hasGlassRefraction(impl_->cudaContext);
}

bool ThreeFrequencyFourStepReconstructor::hasCoordinateLut(
    const cv::Size& imageSize) const
{
    return impl_ != nullptr && impl_->cudaContext != nullptr
        && cuda_backend::isCoordinateLutReady(
            impl_->cudaContext, imageSize.width, imageSize.height);
}

bool ThreeFrequencyFourStepReconstructor::hasCoordinateLut(
    const cv::Size& leftSize, const cv::Size& rightSize) const
{
    return leftSize.width > 0 && leftSize.height > 0 && rightSize.width > 0 && rightSize.height > 0
        && hasCoordinateLut(cv::Size(std::max(leftSize.width, rightSize.width),
                                    std::max(leftSize.height, rightSize.height)));
}

void ThreeFrequencyFourStepReconstructor::clearCoordinateLut()
{
    if (impl_ != nullptr && impl_->cudaContext != nullptr) {
        cuda_backend::clearCoordinateLut(impl_->cudaContext);
    }
}

ThreeFrequencyFourStepOptions threeFrequencyFourStepPreset(ThreeFrequencyFourStepPreset preset)
{
    ThreeFrequencyFourStepOptions options;
    if (preset == ThreeFrequencyFourStepPreset::Fast) {
        options.enablePixelModulationFilter = true;
        options.phaseEnhancement = PhaseEnhancementOptions{};
        options.subpixelMethod = SubpixelRefinementMethod::CentralDifference;
        options.refractiveOptimization.tryCoarseAlternatives = false;
        for (auto& direction : options.directions) {
            direction.enableModulationRegionSelection = false;
        }
    } else if (preset == ThreeFrequencyFourStepPreset::Optimized) {
        options.phaseEnhancement.swtStrength = 3.0;
    }
    return options;
}

bool ThreeFrequencyFourStepReconstructor::reconstruct(
    const ThreeFrequencyFourStepImages& images,
    const ThreeFrequencyFourStepOptions& requestedOptions,
    ThreeFrequencyFourStepResult* result,
    std::string* errorMessage)
{
    const auto options = inputOptions(images, requestedOptions);
    using Clock = std::chrono::steady_clock;
    const auto start = options.collectTimings ? Clock::now() : Clock::time_point{};
    if (result == nullptr) {
        setError(errorMessage, "重建结果指针不能为空。");
        return false;
    }
    result->width = 0;
    result->height = 0;
    result->rightWidth = 0;
    result->rightHeight = 0;
    result->leftOriginX = 0;
    result->leftOriginY = 0;
    result->rightOriginX = 0;
    result->rightOriginY = 0;
    result->rightIndexForLeft.clear();
    result->matchCost.clear();
    result->pointCloudCount = 0;
    result->coarseMatchedCount = 0;
    result->subpixelRefinedCount = 0;
    result->refractiveDiagnostics.fill(0);
    result->timings = {};

    if (impl_ == nullptr || impl_->cudaContext == nullptr) {
        setError(errorMessage, "无法创建CUDA算法上下文。");
        return false;
    }
    if (options.enablePixelModulationFilter
        && images.inputKind != ThreeFrequencyInputKind::IntensityFourStep) {
        setError(errorMessage, "逐像素调制度过滤需要四步原始条纹图。");
        return false;
    }
    if (!validateOptions(options, errorMessage)) {
        return false;
    }

    // 折射模式下第二匹配坐标就是投影 Y，几何量只出现在三角化，因此只支持双相位；
    // 一阶极线亚像素方法假定极线是直线，同样不成立。
    if (!options.useGlassRefraction
        || !cuda_backend::hasGlassRefraction(impl_->cudaContext)) {
        setError(errorMessage,
                 "本分支仅支持透玻璃双相位重建：请加载含 Glass 组的标定并保持折射模型开启。");
        return false;
    }
    const bool glassRefraction = true;
    if (glassRefraction) {
        if (options.matchingMode != ThreeFrequencyFourStepMatchingMode::DualPhase) {
            setError(errorMessage,
                     "带玻璃折射的标定只支持横竖双相位匹配（每侧 24 张或 6 张 TIFF）；"
                     "请先切换匹配方式。");
            return false;
        }
        if (options.subpixelMethod == SubpixelRefinementMethod::EpipolarPlane1D) {
            setError(errorMessage,
                     "带玻璃折射的标定不支持一阶极线亚像素方法（折射后极线不是直线）；"
                     "请改为一阶雅可比。");
            return false;
        }
    }

    const int directionCount
        = options.matchingMode == ThreeFrequencyFourStepMatchingMode::DualPhase
            ? kDirectionCount : 1;
    cv::Size imageSize;
    int imageDepth = -1;
    std::array<cv::Rect, kCameraCount> regions{};
    const auto roiStart = options.collectTimings ? Clock::now() : Clock::time_point{};
    if (!validateImages(images, directionCount, &imageSize, &imageDepth,
                        &regions, errorMessage)) {
        return false;
    }
    for (int side = 0; images.inputKind != ThreeFrequencyInputKind::WrappedPhase
                           && side < kCameraCount; ++side) {
        const auto& cameraImages = side == 0 ? images.left : images.right;
        if (!modulation_region::selectCalculationRegion(
                cameraImages, regions[side], options.directions, directionCount,
                side == 0 ? "左相机" : "右相机", &regions[side], errorMessage)) {
            return false;
        }
    }
    if (!cuda_backend::isCoordinateLutReady(
            impl_->cudaContext, imageSize.width, imageSize.height)) {
        setError(errorMessage,
                 "当前图像尺寸的左右坐标LUT尚未建立；请先点击“建立坐标 LUT”。");
        return false;
    }

    const int bytesPerPixel = images.inputKind == ThreeFrequencyInputKind::WrappedPhase
        ? sizeof(float) : (imageDepth == CV_8U ? 1 : 2);
    std::vector<std::uint8_t> packedImages;
    if (!packImages(images, regions, directionCount, bytesPerPixel,
                    &packedImages, errorMessage)) {
        return false;
    }

    cuda_backend::MatchParameters cudaParameters
        = makeCudaParameters(options);
    cudaParameters.useWrappedPhases = images.inputKind == ThreeFrequencyInputKind::WrappedPhase;
    cudaParameters.useGlassRefraction = glassRefraction;
    cudaParameters.collectTimings = options.collectTimings;
    if (options.enablePixelModulationFilter) {
        for (int direction = 0; direction < directionCount; ++direction) {
            // At this amplitude all 8-bit and 16-bit four-step inputs fail.
            const double threshold = std::min(options.directions[direction].modulationRegionThreshold,
                                              65535.0);
            cudaParameters.minimumSquaredModulationAmplitude[direction]
                = static_cast<float>(4.0 * threshold * threshold);
        }
    }

    const std::array<cuda_backend::ImageRegion, kCameraCount> cudaRegions{{
        {regions[0].x, regions[0].y, regions[0].width, regions[0].height},
        {regions[1].x, regions[1].y, regions[1].width, regions[1].height}
    }};

    cuda_backend::Output cudaOutput;
    if (options.collectTimings) {
        result->timings.roiAndPackingMs
            = std::chrono::duration<double, std::milli>(Clock::now() - roiStart).count();
    }
    if (!cuda_backend::run(impl_->cudaContext,
                           cudaRegions,
                           packedImages.data(),
                           bytesPerPixel,
                           cudaParameters,
                           &cudaOutput,
                           errorMessage)) {
        return false;
    }

    result->width = regions[0].width;
    result->height = regions[0].height;
    result->rightWidth = regions[1].width;
    result->rightHeight = regions[1].height;
    result->leftOriginX = regions[0].x;
    result->leftOriginY = regions[0].y;
    result->rightOriginX = regions[1].x;
    result->rightOriginY = regions[1].y;
    result->rightIndexForLeft = std::move(cudaOutput.rightIndexForLeft);
    result->matchCost = std::move(cudaOutput.matchCost);
    result->pointCloudCount = cudaOutput.pointCloudCount;
    result->coarseMatchedCount = cudaOutput.coarseMatchedCount;
    result->subpixelRefinedCount = cudaOutput.subpixelRefinedCount;
    result->refractiveDiagnostics = cudaOutput.refractiveDiagnostics;
    if (options.collectTimings) {
        result->timings.uploadMs = cudaOutput.uploadMs;
        result->timings.phaseAndHeterodyneMs = cudaOutput.phaseAndHeterodyneMs;
        result->timings.matchingMs = cudaOutput.matchingMs;
        result->timings.subpixelMs = cudaOutput.subpixelMs;
        result->timings.triangulationMs = cudaOutput.triangulationMs;
        result->timings.totalMs
            = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
    }
    return true;
}

bool ThreeFrequencyFourStepReconstructor::filterPointCloud(
    const ThreeFrequencyFourStepRorOptions& options,
    ThreeFrequencyFourStepRorStatistics* statistics,
    std::string* errorMessage)
{
    if (impl_ == nullptr || impl_->cudaContext == nullptr) {
        setError(errorMessage, "无法创建CUDA算法上下文。");
        return false;
    }
    if (statistics == nullptr) {
        setError(errorMessage, "点云过滤统计结果指针不能为空。");
        return false;
    }

    const cuda_backend::RadiusOutlierParameters cudaOptions{
        options.horizontalPixelRadius,
        options.verticalPixelRadius,
        options.disparityPixelRadius,
        options.minimumNeighborCount
    };
    cuda_backend::RadiusOutlierStatistics cudaStatistics;
    if (!cuda_backend::filterPointCloud(impl_->cudaContext,
                                        cudaOptions,
                                        &cudaStatistics,
                                        errorMessage)) {
        return false;
    }
    statistics->inputPointCount = cudaStatistics.inputPointCount;
    statistics->outputPointCount = cudaStatistics.outputPointCount;
    return true;
}

bool ThreeFrequencyFourStepReconstructor::downloadPointCloud(
    std::vector<ThreeFrequencyFourStepPoint>* points,
    std::string* errorMessage) const
{
    if (impl_ == nullptr || impl_->cudaContext == nullptr || points == nullptr) {
        setError(errorMessage, "点云下载需要有效的CUDA上下文和输出数组。");
        return false;
    }

    std::vector<cuda_backend::Point3D> cudaPoints;
    if (!cuda_backend::downloadPointCloud(impl_->cudaContext,
                                          &cudaPoints,
                                          errorMessage)) {
        return false;
    }
    points->clear();
    points->reserve(cudaPoints.size());
    for (const cuda_backend::Point3D& point : cudaPoints) {
        points->push_back({point.x, point.y, point.z});
    }
    return true;
}

bool ThreeFrequencyFourStepReconstructor::computePointCloudResidualMap(
    const ThreeFrequencyFourStepImages& images, const ThreeFrequencyFourStepOptions& options,
    const PointCloudResidualOptions& residualOptions, PointCloudResidualResult* result,
    std::string* errorMessage)
{
    if (!result) { setError(errorMessage, "点云残差输出不能为空。"); return false; }
    *result = {};
    if (!validatePointCloudResidualOptions(residualOptions, errorMessage)) return false;
    auto evaluationOptions = options;
    evaluationOptions.retainOrganizedPointMap = true;
    ThreeFrequencyFourStepResult reconstruction;
    if (!reconstruct(images, evaluationOptions, &reconstruction, errorMessage)) return false;
    return evaluatePointCloudResidualMap(reconstruction, residualOptions, result, errorMessage);
}

bool ThreeFrequencyFourStepReconstructor::downloadOrganizedPointMap(
    std::vector<ThreeFrequencyFourStepPoint>* points, std::string* errorMessage) const
{
    if (!points) { setError(errorMessage, "Organized point output is null."); return false; }
    std::vector<cuda_backend::Point3D> data;
    if (!cuda_backend::downloadOrganizedPointMap(impl_->cudaContext, &data, errorMessage)) return false;
    points->clear(); points->reserve(data.size());
    for (const auto& p : data) points->push_back({p.x, p.y, p.z});
    return true;
}

bool ThreeFrequencyFourStepReconstructor::evaluatePointCloudResidualMap(
    const ThreeFrequencyFourStepResult& reconstruction, const PointCloudResidualOptions& residualOptions,
    PointCloudResidualResult* result, std::string* errorMessage, bool includeNormals)
{
    if (!result) { setError(errorMessage, "Point residual output is null."); return false; }
    const auto snapshot = reconstruction;
    *result = {};
    if (!validatePointCloudResidualOptions(residualOptions, errorMessage)) return false;
    result->reconstruction = snapshot;
    std::vector<cuda_backend::Point3D> normals;
    if (!cuda_backend::computePointCloudResidualMap(impl_->cudaContext, residualOptions,
        &result->normalResiduals, &result->fitStatus, errorMessage, includeNormals ? &normals : nullptr)) return false;
    if (result->normalResiduals.size() != std::size_t(snapshot.width) * snapshot.height) {
        setError(errorMessage, "Residual map does not match reconstruction dimensions."); return false;
    }
    for (const auto& n : normals) result->normals.push_back({n.x, n.y, n.z});
    result->width = result->reconstruction.width;
    result->height = result->reconstruction.height;
    result->originX = result->reconstruction.leftOriginX;
    result->originY = result->reconstruction.leftOriginY;
    std::vector<float> finiteValues;
    finiteValues.reserve(result->normalResiduals.size());
    double sumSquares = 0.0;
    for (std::size_t p = 0; p < result->normalResiduals.size(); ++p) {
        const auto status = result->fitStatus[p];
        if (status < result->statusCounts.size()) ++result->statusCounts[status];
        const float value = result->normalResiduals[p];
        if (std::isfinite(value)) { finiteValues.push_back(value); sumSquares += double(value) * value; }
    }
    if (!finiteValues.empty()) {
        std::sort(finiteValues.begin(), finiteValues.end());
        const auto percentile = [&finiteValues](double fraction) {
            const double position = fraction * (finiteValues.size() - 1);
            const auto index = static_cast<std::size_t>(position);
            const auto next = std::min(index + 1, finiteValues.size() - 1);
            return finiteValues[index] + (finiteValues[next] - double(finiteValues[index])) * (position - index);
        };
        result->median = percentile(0.5);
        result->percentile95 = percentile(0.95);
        result->maximum = finiteValues.back();
        result->rms = std::sqrt(sumSquares / finiteValues.size());
    }
    return true;
}

bool ThreeFrequencyFourStepReconstructor::hasPointCloud() const
{
    return impl_ != nullptr && impl_->cudaContext != nullptr
        && cuda_backend::hasPointCloud(impl_->cudaContext);
}

std::size_t ThreeFrequencyFourStepReconstructor::pointCloudCount() const
{
    return impl_ != nullptr && impl_->cudaContext != nullptr
        ? cuda_backend::pointCloudCount(impl_->cudaContext) : 0;
}

bool ThreeFrequencyFourStepReconstructor::computeProjectorCoordinateMaps(
    const ThreeFrequencyFourStepImages& images,
    const ThreeFrequencyFourStepOptions& requestedOptions,
    ThreeFrequencyFourStepProjectorCoordinateResult* result,
    std::string* errorMessage)
{
    const auto options = inputOptions(images, requestedOptions);
    if (result == nullptr) {
        setError(errorMessage, "投影坐标图结果指针不能为空。");
        return false;
    }
    clearProjectorCoordinateResult(result);

    if (impl_ == nullptr || impl_->cudaContext == nullptr) {
        setError(errorMessage, "无法创建CUDA算法上下文。");
        return false;
    }
    if (!validateOptions(options, errorMessage)) {
        return false;
    }

    const int directionCount
        = options.matchingMode == ThreeFrequencyFourStepMatchingMode::DualPhase
            ? kDirectionCount : 1;
    cv::Size imageSize;
    int imageDepth = -1;
    std::array<cv::Rect, kCameraCount> regions{};
    if (!validateImages(images, directionCount, &imageSize, &imageDepth,
                        &regions, errorMessage)) {
        return false;
    }

    for (int side = 0; images.inputKind != ThreeFrequencyInputKind::WrappedPhase
                           && side < kCameraCount; ++side) {
        const auto& cameraImages = side == 0 ? images.left : images.right;
        if (!modulation_region::selectCalculationRegion(
                cameraImages, regions[side], options.directions, directionCount,
                side == 0 ? "左相机" : "右相机", &regions[side], errorMessage)) {
            return false;
        }
    }
    const int bytesPerPixel = images.inputKind == ThreeFrequencyInputKind::WrappedPhase
        ? sizeof(float) : (imageDepth == CV_8U ? 1 : 2);
    std::vector<std::uint8_t> packedImages;
    if (!packImages(images, regions, directionCount, bytesPerPixel,
                    &packedImages, errorMessage)) {
        return false;
    }

    const std::array<cuda_backend::ImageRegion, kCameraCount> cudaRegions{{
        {regions[0].x, regions[0].y, regions[0].width, regions[0].height},
        {regions[1].x, regions[1].y, regions[1].width, regions[1].height}
    }};
    cuda_backend::ProjectorCoordinateOutput cudaOutput;
    auto cudaParameters = makeCudaParameters(options);
    cudaParameters.useWrappedPhases = images.inputKind == ThreeFrequencyInputKind::WrappedPhase;
    if (!cuda_backend::computeProjectorCoordinateMaps(
            impl_->cudaContext,
            cudaRegions,
            packedImages.data(),
            bytesPerPixel,
            cudaParameters,
            &cudaOutput,
            errorMessage)) {
        return false;
    }

    result->directionCount = cudaOutput.directionCount;
    for (int side = 0; side < kCameraCount; ++side) {
        for (int direction = 0; direction < directionCount; ++direction) {
            auto& destination = result->maps[side][direction];
            destination.width = regions[side].width;
            destination.height = regions[side].height;
            destination.originX = regions[side].x;
            destination.originY = regions[side].y;
            destination.values = std::move(cudaOutput.maps[side][direction]);
            for (int frequency = 0; frequency < kFrequencyCount; ++frequency) {
                auto& phaseDestination
                    = result->wrappedPhaseMaps[side][direction][frequency];
                phaseDestination.width = regions[side].width;
                phaseDestination.height = regions[side].height;
                phaseDestination.originX = regions[side].x;
                phaseDestination.originY = regions[side].y;
                phaseDestination.values = std::move(
                    cudaOutput.wrappedPhaseMaps[side][direction][frequency]);
                auto& cosine = result->cosineComponentMaps[side][direction][frequency];
                auto& sine = result->sineComponentMaps[side][direction][frequency];
                for (auto* component : {&cosine, &sine}) {
                    component->width = regions[side].width;
                    component->height = regions[side].height;
                    component->originX = regions[side].x;
                    component->originY = regions[side].y;
                }
                cosine.values = std::move(cudaOutput.cosineComponentMaps[side][direction][frequency]);
                sine.values = std::move(cudaOutput.sineComponentMaps[side][direction][frequency]);
            }
        }
    }
    return true;
}
