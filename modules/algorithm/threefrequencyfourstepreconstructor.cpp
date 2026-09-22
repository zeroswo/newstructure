#include "threefrequencyfourstepreconstructor.h"

#include "threefrequencyfourstepcuda_p.h"

#include <opencv2/calib3d.hpp>
#include <opencv2/core.hpp>

#include <algorithm>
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
    copyMatrix4x4(Q, &calibration->reprojectionQ);
    for (int index = 0; index < 5; ++index) {
        calibration->distortion[0][index] = D1.at<double>(0, index);
        calibration->distortion[1][index] = D2.at<double>(0, index);
    }
    return true;
}

bool validateImages(const ThreeFrequencyFourStepImages& images,
                    int directionCount,
                    cv::Size* imageSize,
                    int* imageDepth,
                    std::array<cv::Rect, kCameraCount>* regions,
                    std::string* errorMessage)
{
    const cv::Mat& firstImage = images.left[0][0][0];
    if (firstImage.empty()) {
        setError(errorMessage, "左相机第一张图像为空。");
        return false;
    }
    if (firstImage.channels() != 1
        || (firstImage.depth() != CV_8U && firstImage.depth() != CV_16U)) {
        setError(errorMessage, "原始图像必须是单通道CV_8U或CV_16U灰度图。");
        return false;
    }

    *imageSize = firstImage.size();
    *imageDepth = firstImage.depth();
    for (int side = 0; side < kCameraCount; ++side) {
        const auto& cameraImages = side == 0 ? images.left : images.right;
        for (int direction = 0; direction < directionCount; ++direction) {
            for (int frequency = 0; frequency < kFrequencyCount; ++frequency) {
                for (int phaseStep = 0; phaseStep < kPhaseStepCount; ++phaseStep) {
                    const cv::Mat& image
                        = cameraImages[direction][frequency][phaseStep];
                    if (image.empty()
                        || image.size() != *imageSize
                        || image.channels() != 1
                        || image.depth() != *imageDepth) {
                        setError(errorMessage,
                                 directionCount == 1
                                     ? "左右相机前12张图像必须具有相同尺寸、位深并且都是单通道灰度图。"
                                     : "左右相机各24张图像必须具有相同尺寸、位深并且都是单通道灰度图。");
                        return false;
                    }
                }
            }
        }
    }

    const cv::Rect imageBounds(0, 0, imageSize->width, imageSize->height);
    const cv::Rect requestedRegions[] = {images.leftRoi, images.rightRoi};
    for (int side = 0; side < kCameraCount; ++side) {
        const cv::Rect& requested = requestedRegions[side];
        if (requested.width <= 0 || requested.height <= 0) {
            (*regions)[side] = imageBounds;
            continue;
        }

        const cv::Rect clipped = requested & imageBounds;
        if (clipped.x != requested.x || clipped.y != requested.y
            || clipped.width != requested.width || clipped.height != requested.height) {
            setError(errorMessage,
                     side == 0 ? "左相机ROI超出原图范围。" : "右相机ROI超出原图范围。");
            return false;
        }
        (*regions)[side] = requested;
    }
    return true;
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

    if (options.projectorCoordinateBinSizePixels[0] <= 0.0
        || options.projectorCoordinateBinSizePixels[1] <= 0.0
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
        || options.wrappedPhaseGaussianSigma <= 0.0
        || options.wrappedPhaseGaussianSigma > 10.0
        || options.directions[0].minimumModulationBeforeFilter < 0.0
        || options.directions[0].minimumModulationAfterFilter < 0.0
        || options.directions[1].minimumModulationBeforeFilter < 0.0
        || options.directions[1].minimumModulationAfterFilter < 0.0
        || !std::isfinite(options.projectorCoordinateBinSizePixels[0])
        || !std::isfinite(options.projectorCoordinateBinSizePixels[1])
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
        || !std::isfinite(options.wrappedPhaseGaussianSigma)
        || !std::isfinite(options.directions[0].minimumModulationBeforeFilter)
        || !std::isfinite(options.directions[0].minimumModulationAfterFilter)
        || !std::isfinite(options.directions[1].minimumModulationBeforeFilter)
        || !std::isfinite(options.directions[1].minimumModulationAfterFilter)) {
        setError(errorMessage,
                 "网格宽度和搜索半径必须大于0，开启判死时外差残差必须在(0, pi]内，"
                 "高斯sigma必须在(0, 10]内，滤波前后调制度阈值必须是大于等于0的有限值。");
        return false;
    }
    return true;
}

/**
 * 将可能带有行对齐填充的cv::Mat整理成单模式24个、双相位模式48个紧密图像平面。
 * CUDA内核由此可以通过planeOffset + pixelIndex直接访问任意相移图。
 */
bool packImages(const ThreeFrequencyFourStepImages& images,
                const std::array<cv::Rect, kCameraCount>& regions,
                int directionCount,
                int bytesPerPixel,
                std::vector<std::uint8_t>* packed,
                std::string* errorMessage)
{
    std::array<std::size_t, kCameraCount> pixelCounts{};
    std::size_t totalBytes = 0;
    for (int side = 0; side < kCameraCount; ++side) {
        const cv::Rect& region = regions[side];
        pixelCounts[side] = static_cast<std::size_t>(region.width) * region.height;
        if (pixelCounts[side] > std::numeric_limits<std::size_t>::max()
                                    / (directionCount * kImageCountPerDirection * bytesPerPixel)
            || totalBytes > std::numeric_limits<std::size_t>::max()
                                - pixelCounts[side] * directionCount
                                    * kImageCountPerDirection * bytesPerPixel) {
            setError(errorMessage, "ROI尺寸过大，无法分配连续输入缓冲区。");
            return false;
        }
        totalBytes += pixelCounts[side] * directionCount
            * kImageCountPerDirection * bytesPerPixel;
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
                for (int phaseStep = 0; phaseStep < kPhaseStepCount; ++phaseStep) {
                    const cv::Mat& image
                        = cameraImages[direction][frequency][phaseStep];
                    const int plane = direction * kImageCountPerDirection
                        + frequency * kPhaseStepCount + phaseStep;
                    std::uint8_t* destination = packed->data()
                        + sideOffset + static_cast<std::size_t>(plane) * planeBytes;
                    for (int row = 0; row < region.height; ++row) {
                        std::memcpy(destination + static_cast<std::size_t>(row)
                                        * region.width * bytesPerPixel,
                                    image.ptr(region.y + row)
                                        + static_cast<std::size_t>(region.x) * bytesPerPixel,
                                    static_cast<std::size_t>(region.width) * bytesPerPixel);
                    }
                }
            }
        }
        sideOffset += directionCount * kImageCountPerDirection * planeBytes;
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
        parameters.minimumModulationBeforeFilter[direction]
            = options.directions[direction].minimumModulationBeforeFilter;
        parameters.minimumModulationAfterFilter[direction]
            = options.directions[direction].minimumModulationAfterFilter;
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
    parameters.enableWrappedPhaseGaussianFilter
        = options.enableWrappedPhaseGaussianFilter;
    parameters.wrappedPhaseGaussianSigma = options.wrappedPhaseGaussianSigma;
    return parameters;
}

void clearProjectorCoordinateResult(
    ThreeFrequencyFourStepProjectorCoordinateResult* result)
{
    result->directionCount = 0;
    for (auto& cameraMaps : result->maps) {
        for (auto& map : cameraMaps) {
            map.width = 0;
            map.height = 0;
            map.originX = 0;
            map.originY = 0;
            map.values.clear();
        }
    }
    for (auto& cameraMaps : result->wrappedPhaseMaps) {
        for (auto& directionMaps : cameraMaps) {
            for (auto& map : directionMaps) {
                map.width = 0;
                map.height = 0;
                map.originX = 0;
                map.originY = 0;
                map.values.clear();
            }
        }
    }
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
    return static_cast<std::size_t>(std::count_if(
        rightIndexForLeft.begin(), rightIndexForLeft.end(),
        [](std::int32_t index) { return index >= 0; }));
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
    if (impl_ == nullptr || impl_->cudaContext == nullptr) {
        setError(errorMessage, "无法创建CUDA算法上下文。");
        return false;
    }
    if (imageSize.width <= 0 || imageSize.height <= 0) {
        setError(errorMessage, "建立坐标LUT需要有效的原始图像尺寸。");
        return false;
    }
    if (calibrationXml.empty()) {
        setError(errorMessage, "建立坐标LUT前必须选择标定XML文件。");
        return false;
    }

    cuda_backend::Calibration calibration;
    if (!loadCalibration(calibrationXml, imageSize, &calibration, errorMessage)) {
        return false;
    }
    return cuda_backend::buildCoordinateLut(
        impl_->cudaContext,
        imageSize.width,
        imageSize.height,
        calibration,
        errorMessage);
}

bool ThreeFrequencyFourStepReconstructor::hasCoordinateLut(
    const cv::Size& imageSize) const
{
    return impl_ != nullptr && impl_->cudaContext != nullptr
        && cuda_backend::isCoordinateLutReady(
            impl_->cudaContext, imageSize.width, imageSize.height);
}

void ThreeFrequencyFourStepReconstructor::clearCoordinateLut()
{
    if (impl_ != nullptr && impl_->cudaContext != nullptr) {
        cuda_backend::clearCoordinateLut(impl_->cudaContext);
    }
}

bool ThreeFrequencyFourStepReconstructor::reconstruct(
    const ThreeFrequencyFourStepImages& images,
    const ThreeFrequencyFourStepOptions& options,
    ThreeFrequencyFourStepResult* result,
    std::string* errorMessage)
{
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
    if (!cuda_backend::isCoordinateLutReady(
            impl_->cudaContext, imageSize.width, imageSize.height)) {
        setError(errorMessage,
                 "当前图像尺寸的左右坐标LUT尚未建立；请先点击“建立坐标 LUT”。");
        return false;
    }

    const int bytesPerPixel = imageDepth == CV_8U ? 1 : 2;
    std::vector<std::uint8_t> packedImages;
    if (!packImages(images, regions, directionCount, bytesPerPixel,
                    &packedImages, errorMessage)) {
        return false;
    }

    const cuda_backend::MatchParameters cudaParameters
        = makeCudaParameters(options);

    const std::array<cuda_backend::ImageRegion, kCameraCount> cudaRegions{{
        {regions[0].x, regions[0].y, regions[0].width, regions[0].height},
        {regions[1].x, regions[1].y, regions[1].width, regions[1].height}
    }};

    cuda_backend::Output cudaOutput;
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
    const ThreeFrequencyFourStepOptions& options,
    ThreeFrequencyFourStepProjectorCoordinateResult* result,
    std::string* errorMessage)
{
    if (result == nullptr) {
        setError(errorMessage, "投影坐标图结果指针不能为空。");
        return false;
    }
    clearProjectorCoordinateResult(result);

    if (impl_ == nullptr || impl_->cudaContext == nullptr) {
        setError(errorMessage, "无法创建CUDA算法上下文。");
        return false;
    }
    if (options.enableWrappedPhaseGaussianFilter) {
        setError(errorMessage, "开发者投影坐标图当前只支持与离线页面一致的不滤波快速路径。");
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

    const int bytesPerPixel = imageDepth == CV_8U ? 1 : 2;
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
    if (!cuda_backend::computeProjectorCoordinateMaps(
            impl_->cudaContext,
            cudaRegions,
            packedImages.data(),
            bytesPerPixel,
            makeCudaParameters(options),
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
            }
        }
    }
    return true;
}
