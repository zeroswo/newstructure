#ifndef THREEFREQUENCYFOURSTEPRECONSTRUCTOR_H
#define THREEFREQUENCYFOURSTEPRECONSTRUCTOR_H

#include "phaseenhancement.h"
#include "pointcloudresidual.h"
#include "weightedplanefit.h"
#include <opencv2/core/mat.hpp>

#include <array>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

enum class ThreeFrequencyFourStepMatchingMode
{
    PhaseAndEpipolar,
    DualPhase
};

// UI/file order: single phase has one vertical group; dual phase has horizontal
// then vertical. Internal direction indices remain 0=projector X, 1=projector Y.
inline int threeFrequencyFourStepInputGroup(int projectorDirection, bool dualPhase)
{
    return dualPhase ? 1 - projectorDirection : 0;
}

/**
 * @brief 左右相机的三频四步原始灰度图。
 *
 * 内部方向索引0=ProjectorX竖条纹，1=ProjectorY横条纹；与文件分组顺序独立。
 * UI单相位读取12张竖条纹；双相位将前12张横条纹映射到Y、后12张竖条纹映射到X。
 * 每组第一维顺序与
 * 对应方向的fringePeriods一致，第二维是0、π/2、π、3π/2四个相移步。
 * PhaseAndEpipolar模式只使用ProjectorX；DualPhase模式要求两组都完整。ROI对同侧
 * 所有参与运算的图像统一生效。
 */
enum class ThreeFrequencyInputKind { IntensityFourStep, WrappedPhase };

// WrappedPhase: each [direction][frequency][0] stores a CV_32F/CV_64F radian
// full-size image in [0, 2*pi], with NaN outside a solid rectangular ROI;
// the other three slots are unused. Four-step demodulation and modulation ROI
// are bypassed. Optional enhancement uses unit C/S, with normalized input
// for every stage (including SWT/DTCWT). Keep the legacy name for callers.
struct ThreeFrequencyFourStepImages
{
    using PhaseGroup = std::array<cv::Mat, 4>;
    using DirectionGroup = std::array<PhaseGroup, 3>;
    std::array<DirectionGroup, 2> left;
    std::array<DirectionGroup, 2> right;
    ThreeFrequencyInputKind inputKind = ThreeFrequencyInputKind::IntensityFourStep;
    cv::Rect leftRoi;
    cv::Rect rightRoi;
};

struct ThreeFrequencyFourStepDirectionOptions
{
    std::array<int, 3> fringePeriods{{24, 26, 28}};
    bool rejectInconsistentMiddleFrequencyOrder = true; ///< T2由两组一阶绝对相位解出的级次不同时是否判死。
    bool enableHeterodyneResidualRejection = true; ///< 是否回代三路相位并按最大圆周残差判死。
    double maximumHeterodyneResidualRadians = 0.25;
    bool enableModulationRegionSelection = true; ///< 三频保留8连通域的共同外接矩形取交集。
    double modulationRegionThreshold = 10.0; ///< 四步调制度幅值，供自动 ROI 和逐像素过滤使用。
    double minimumComponentRelativeSize = 0.3; ///< 丢弃点数小于最大连通域该比例的域，[0,1]。
};

enum class ThreeFrequencyFourStepPreset {
    Optimized,
    Fast
};

/**
 * @brief 相位—极线网格、三频外差和连续搜索参数。
 *
 * 网格宽度只控制粗查找范围，搜索半径才是连续投影坐标上的最终判断阈值。
 * 默认值是能够运行的起点，实际项目应根据相位噪声和标定后的极线残差调整。
 */
struct ThreeFrequencyFourStepOptions
{
    ThreeFrequencyFourStepMatchingMode matchingMode
        = ThreeFrequencyFourStepMatchingMode::DualPhase;
    std::array<ThreeFrequencyFourStepDirectionOptions, 2> directions{};
    double projectorCoordinateBinSizePixels = 3.5;
    std::array<double, 2> projectorCoordinateSearchRadiusPixels{{3.5, 3.5}};
    double epipolarBinSize = 1.0;
    double epipolarSearchRadiusPixels = 1.0;
    // Explicit metadata is required when diagnostics put horizontal images in slot 0.
    std::array<FringeOrientation, 2> fringeOrientations{{FringeOrientation::Vertical,
                                                       FringeOrientation::Horizontal}};
    PhaseEnhancementOptions phaseEnhancement = [] {
        PhaseEnhancementOptions options;
        options.enableSwt = true;
        options.swtLevels = 5;
        options.swtStrength = 2.5;
        return options;
    }(); ///< 原始C/S→按选定顺序增强→统一合成包相位，再三频外差。
    SubpixelRefinementMethod subpixelMethod = SubpixelRefinementMethod::SymmetricRefractedLM;
    RefractiveOptimizationOptions refractiveOptimization;
    bool retainMatchDiagnostics = true; ///< 逐像素索引和代价回传；关闭时仍回传匹配计数。
    bool retainOrganizedPointMap = false; ///< Optional diagnostic XYZ indexed by left ROI pixel.
    /**
     * @brief 本分支要求为 true，且标定文件必须含有效 Glass 组。
     *
     * 启用后哈希网格第二轴改为投影 Y，匹配只比较两个投影坐标，三角化在折射
     * 光线上求交；此时只支持横竖双相位（每侧 24 张或 6 张 TIFF），单方向与
     * 一阶极线亚像素方法都会被拒绝。关闭此开关或不含 Glass 组时拒绝重建。
     */
    bool useGlassRefraction = true;
    bool enablePixelModulationFilter = false; ///< 按原始四步条纹调制度筛除像素。
    bool collectTimings = false;
};

/// 预设仅提供初值，重建时按传入参数执行。
ThreeFrequencyFourStepOptions threeFrequencyFourStepPreset(ThreeFrequencyFourStepPreset preset);

struct ThreeFrequencyFourStepTimings
{
    double totalMs = 0.0;
    double roiAndPackingMs = 0.0;
    float uploadMs = 0.0F;
    float phaseAndHeterodyneMs = 0.0F;
    float matchingMs = 0.0F;
    float subpixelMs = 0.0F;
    float triangulationMs = 0.0F; ///< 折射三阶段中，包含优化与三角化的整个 CUDA 内核。
};

/**
 * @brief 标定文件解析出的折射信息，供界面提示、日志与参数校验使用。
 *
 * glassRefraction 为 false 时折射字段无意义。倾角是法向与光轴的夹角，方位角
 * 是法向在图像平面内投影的方向，均以度为单位。
 */
struct ThreeFrequencyFourStepCalibrationInfo
{
    bool glassRefraction = false;
    double refractiveIndex = 0.0;
    double thickness = 0.0;
    std::array<std::array<double, 3>, 2> glassNormal{};
    std::array<double, 2> glassTiltDegrees{};
    std::array<double, 2> glassAzimuthDegrees{};
    double axisConsistencyDegrees = 0.0; ///< ∠(normal2, R·normal1)
    std::array<double, 9> leftRectificationRotation{}; ///< 行优先 R1，物理左相机到矫正左相机。
};

/** @brief 标定坐标系中的一个三维点，长度单位与标定平移向量T一致。 */
struct ThreeFrequencyFourStepPoint
{
    float x = 0.0F;
    float y = 0.0F;
    float z = 0.0F;
};

/** @brief 在像素—视差空间执行半径离群点过滤的参数。 */
struct ThreeFrequencyFourStepRorOptions
{
    double horizontalPixelRadius = 2.5;
    double verticalPixelRadius = 2.5;
    double disparityPixelRadius = 1.0;
    std::uint32_t minimumNeighborCount = 6;
};

struct ThreeFrequencyFourStepRorStatistics
{
    std::size_t inputPointCount = 0;
    std::size_t outputPointCount = 0;
};

/**
 * @brief CUDA投影坐标匹配与三维重建结果。
 *
 * retainMatchDiagnostics开启时，rightIndexForLeft[p]保存左侧像素p选用的右侧整数锚点线性索引；
 * -1表示该像素未通过三频解算检查，或所选二维特征邻域内没有满足阈值的候选。局部整数坐标
 * 可由index%rightWidth和index/rightWidth恢复，再加rightOriginX/rightOriginY得到原图
 * 坐标。极线模式下matchCost保存投影X误差除以投影坐标搜索半径后的值，范围为
 * [0,1]；双相位模式下保存投影X/Y分别按搜索半径归一化后的欧氏距离，范围为
 * [0,sqrt(2)]。细化成功时该值更新为亚像素位置的代价，失败时保留粗匹配代价。
 * 两种模式的极线坐标都用于哈希候选定位和连续硬门限。关闭诊断时两张逐像素图为空。
 * 三维点使用所选方法细化后的右图矫正X坐标完成GPU三角化并压紧，只保留
 * 0 < Z <= 2000且坐标有限的点。点云保留在GPU中，pointCloudCount只报告当前点数；
 * 只有显式调用downloadPointCloud()时才下载XYZ。
 */
struct ThreeFrequencyFourStepResult
{
    int width = 0;
    int height = 0;
    int rightWidth = 0;
    int rightHeight = 0;
    int leftOriginX = 0;
    int leftOriginY = 0;
    int rightOriginX = 0;
    int rightOriginY = 0;
    std::vector<std::int32_t> rightIndexForLeft;
    std::vector<float> matchCost;
    std::size_t pointCloudCount = 0;
    std::size_t coarseMatchedCount = 0;
    /** @brief 三角化前通过全部细化检查、采用亚像素解的粗匹配点数。
     * 成功率为该数/matchedCount()，包含零偏移解；不以最终三维点数为分母。
     */
    std::size_t subpixelRefinedCount = 0;
    std::array<std::uint32_t, kRefractiveDiagnosticCount> refractiveDiagnostics{};
    ThreeFrequencyFourStepTimings timings;

    /** @return 粗匹配成功像素数，含未请求逐像素诊断的情况。 */
    std::size_t matchedCount() const;
};

/** @brief 单个相机、单个条纹方向的浮点图。 */
struct ThreeFrequencyFourStepProjectorCoordinateMap
{
    int width = 0;
    int height = 0;
    int originX = 0;
    int originY = 0;
    std::vector<float> values; ///< 行优先投影仪像素坐标；无效像素为NaN。

    std::size_t validCount() const;
};

struct PointCloudResidualResult
{
    int width = 0, height = 0, originX = 0, originY = 0;
    std::vector<float> normalResiduals; ///< Absolute normal residual, same length unit as calibration T.
    std::vector<std::uint8_t> fitStatus; ///< PointCloudFitStatus for each left ROI pixel.
    std::vector<ThreeFrequencyFourStepPoint> normals; ///< Optional fitted unit normals, indexed by left pixel.
    std::array<std::size_t, 4> statusCounts{};
    double median = 0.0, percentile95 = 0.0, rms = 0.0, maximum = 0.0;
    ThreeFrequencyFourStepResult reconstruction;
};

/**
 * @brief 开发者测试使用的相位与绝对投影坐标输出。
 *
 * maps第一维为相机（0=左，1=右），第二维为条纹方向（0=投影X，1=投影Y）。
 * wrappedPhaseMaps在其后增加频率维（0=T1，1=T2，2=T3），值域为[0, 2pi)。
 * 12张模式directionCount为1，24张模式为2。双相位模式中横竖任一方向无效时，
 * 同一相机该像素的两张坐标图都记为NaN，与进入匹配阶段的联合有效条件一致；
 * 包裹相位图覆盖区域选择后的完整矩形，框内不再逐点按调制度判死。
 */
struct ThreeFrequencyFourStepProjectorCoordinateResult
{
    int directionCount = 0;
    std::array<std::array<ThreeFrequencyFourStepProjectorCoordinateMap, 2>, 2> maps;
    std::array<std::array<std::array<ThreeFrequencyFourStepProjectorCoordinateMap, 3>, 2>, 2>
        wrappedPhaseMaps;
    // Enhanced C/S: original intensity units for four-step input; unit-circle
    // components (dimensionless) constructed from imported wrapped phases.
    std::array<std::array<std::array<ThreeFrequencyFourStepProjectorCoordinateMap, 3>, 2>, 2>
        cosineComponentMaps, sineComponentMaps;
};

/**
 * @brief 基于CUDA的双目三频四步相位计算和匹配器。
 *
 * 坐标LUT必须由buildCoordinateLut()显式建立；reconstruct()不会在重建过程中
 * 退回实时去畸变。主机先按可选调制度阈值和连通域比例生成共同矩形交集，再上传该矩形。
 * 默认不滤波路径由一个CUDA kernel完成三频四步相位、投影坐标解算和残差判死，
 * 再用投影X与矫正Y网格定位候选，双相位模式加入投影Y校验和排序。
 * 最后以中心差分雅可比或沿极线一维迭代细化，完成GPU三角化。
 * 原始C/S按选定的小波(SWT/DTCWT)/TV/BM3D/WFF顺序串联，最后统一合成包相位；各环节独立。
 * CUDA实现被PImpl隐藏，界面层不需要包含cuda_runtime.h，也不需要了解显存管理API。
 */
class ThreeFrequencyFourStepReconstructor
{
public:
    ThreeFrequencyFourStepReconstructor();
    ~ThreeFrequencyFourStepReconstructor();

    ThreeFrequencyFourStepReconstructor(
        const ThreeFrequencyFourStepReconstructor&) = delete;
    ThreeFrequencyFourStepReconstructor& operator=(
        const ThreeFrequencyFourStepReconstructor&) = delete;

    /**
     * @brief 使用标定文件在GPU上建立左右相机整幅图像的去畸变/极线坐标LUT。
     * @param imageSize 原始左右图像尺寸。
     * @param calibrationXml OpenCV FileStorage格式XML，字段为K1、D1、K2、D2、R、T，
     *        必需Glass折射组（refractiveIndex、thickness、normal1、可选normal2）。
     * @param errorMessage 可选错误说明。
     */
    bool buildCoordinateLut(const cv::Size& imageSize,
                            const std::string& calibrationXml,
                            std::string* errorMessage = nullptr);

    /** @brief 支持不同左右尺寸；LUT画布覆盖双方，不缩放或补齐输入图。
     *  @param info 非空时写入解析出的折射信息，文件不含Glass组时glassRefraction为false。
     */
    bool buildCoordinateLut(const cv::Size& leftSize, const cv::Size& rightSize,
                            const std::string& calibrationXml,
                            std::string* errorMessage = nullptr,
                            ThreeFrequencyFourStepCalibrationInfo* info = nullptr);

    /** @return 当前坐标 LUT 是否由含 Glass 折射组的标定建立。 */
    bool hasGlassRefraction() const;

    /** @return 当前GPU上下文是否持有指定图像尺寸的完整左右坐标LUT。 */
    bool hasCoordinateLut(const cv::Size& imageSize) const;
    bool hasCoordinateLut(const cv::Size& leftSize, const cv::Size& rightSize) const;

    /** @brief 清除已建立的坐标LUT；下一次重建前必须重新显式建立。 */
    void clearCoordinateLut();

    /**
     * @brief 计算左右投影坐标、完成网格匹配并在GPU上生成点云。
     * @param images 左右相机各12张或24张原始灰度图。
     * @param options 网格与连续匹配阈值。
     * @param result 输出左到右索引、所选模式对应的归一化匹配代价和有效三维点云。
     * @param errorMessage 可选错误说明；失败时写入适合界面显示的文本。
     * @return 全部CUDA阶段成功完成时返回true。
     */
    bool reconstruct(const ThreeFrequencyFourStepImages& images,
                     const ThreeFrequencyFourStepOptions& options,
                     ThreeFrequencyFourStepResult* result,
                     std::string* errorMessage = nullptr);

    /**
     * @brief 从GPU原始重建点云执行像素—视差空间ROR并保留过滤结果。
     *
     * 坐标转换为U=fx*X/Z、V=fy*Y/Z、D=fB/Z，随后以三个半径为网格尺寸建立
     * 稀疏哈希网格，并在归一化椭球内统计邻居。重复调用始终从原始点云重新过滤。
     */
    bool filterPointCloud(const ThreeFrequencyFourStepRorOptions& options,
                          ThreeFrequencyFourStepRorStatistics* statistics,
                          std::string* errorMessage = nullptr);

    /** @brief 按需把当前GPU点云（原始或过滤结果）下载到CPU。 */
    bool downloadPointCloud(std::vector<ThreeFrequencyFourStepPoint>* points,
                            std::string* errorMessage = nullptr) const;

    /** Reconstruct with the selected complete pipeline, then evaluate left-pixel
     * neighborhoods. Does not filter or replace any reconstructed point. LUT required. */
    bool computePointCloudResidualMap(const ThreeFrequencyFourStepImages& images,
                                     const ThreeFrequencyFourStepOptions& options,
                                     const PointCloudResidualOptions& residualOptions,
                                     PointCloudResidualResult* result,
                                     std::string* errorMessage = nullptr);

    // Evaluate the latest retained organized map without reconstructing again.
    bool evaluatePointCloudResidualMap(const ThreeFrequencyFourStepResult& reconstruction,
                                      const PointCloudResidualOptions& residualOptions,
                                      PointCloudResidualResult* result,
                                      std::string* errorMessage = nullptr, bool includeNormals = false);
    bool downloadOrganizedPointMap(std::vector<ThreeFrequencyFourStepPoint>* points,
                                   std::string* errorMessage = nullptr) const;

    /** @return GPU中是否保留着一次成功重建产生的原始点云。 */
    bool hasPointCloud() const;

    /** @return 当前活动点云的点数；过滤后返回过滤结果点数。 */
    std::size_t pointCloudCount() const;

    /**
     * @brief 仅解算进入匹配前的包裹相位和绝对投影坐标图，供开发者测试与保存使用。
     *
     * 此入口独立上传并处理图像，不需要坐标LUT，不执行匹配或三角化，也不会给
     * reconstruct()的离线测量路径增加任何图像复制或结果下载。
     */
    bool computeProjectorCoordinateMaps(
        const ThreeFrequencyFourStepImages& images,
        const ThreeFrequencyFourStepOptions& options,
        ThreeFrequencyFourStepProjectorCoordinateResult* result,
        std::string* errorMessage = nullptr);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

#endif // THREEFREQUENCYFOURSTEPRECONSTRUCTOR_H
