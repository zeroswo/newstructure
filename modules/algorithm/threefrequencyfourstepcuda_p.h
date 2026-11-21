#ifndef THREEFREQUENCYFOURSTEPCUDA_P_H
#define THREEFREQUENCYFOURSTEPCUDA_P_H

#include "phaseenhancement.h"
#include "pointcloudresidual.h"
#include "weightedplanefit.h"
#include <array>
#include <cstdint>
#include <string>
#include <vector>

namespace three_frequency_four_step_cuda {

/**
 * @brief CUDA坐标映射所需的固定双目标定数据。
 *
 * intrinsics保存标准上三角内参中的fx、fy、cx、cy和skew。GPU线程使用回代直接把
 * 原始整数像素转换到带畸变归一化坐标，不需要保存或乘以完整K逆矩阵。distortion
 * 是OpenCV五参数模型(k1,k2,p1,p2,k3)；rectificationH等于P左侧3×3矩阵乘以
 * 极线矫正旋转矩阵。所有数值均为double，与参考XML中的dt=d保持一致。
 */
struct CameraIntrinsics
{
    double fx = 0.0;
    double fy = 0.0;
    double cx = 0.0;
    double cy = 0.0;
    double skew = 0.0;
};

/** @brief 透玻璃折射参数：单层平板、两侧同介质。 */
struct GlassModel
{
    bool enabled = false;
    double eta = 1.0;          ///< 1 / 玻璃折射率（相对空气）。
    double thickness = 0.0;    ///< 与标定平移向量 T 同单位。
    std::array<std::array<double, 3>, 2> normal{}; ///< 各相机坐标系，指向物方。
};

struct Calibration
{
    std::array<CameraIntrinsics, 2> intrinsics{};
    std::array<std::array<double, 5>, 2> distortion{};
    std::array<std::array<double, 9>, 2> rectificationH{};
    std::array<std::array<double, 9>, 2> inverseRectificationH{};
    std::array<double, 16> reprojectionQ{};
    double rectifiedFocalLengthX = 0.0;
    double rectifiedFocalLengthY = 0.0;
    double focalLengthTimesBaseline = 0.0;
    /** 折射三角化需要的双目外参与左矫正旋转，约定 X_R = R·X_L + T。 */
    GlassModel glass;
    std::array<double, 9> stereoRotationTranspose{};
    std::array<double, 3> stereoTranslation{};
    std::array<double, 9> leftRectificationRotation{};
};

/** @brief 某侧实际上传到GPU的原图矩形。 */
struct ImageRegion
{
    int x = 0;
    int y = 0;
    int width = 0;
    int height = 0;
};

struct MatchParameters
{
    bool useDualPhase = true;
    bool useWrappedPhases = false;
    /**
     * 折射模式：哈希网格第二轴改用投影 Y，匹配只比较两个投影坐标；随后用折射
     * 光线求交三角化。要求 useDualPhase。
     */
    bool useGlassRefraction = true;
    std::array<std::array<int, 3>, 2> fringePeriods{{
        {{24, 26, 28}}, {{24, 26, 28}}
    }};
    double projectorCoordinateBinSizePixels = 3.5;
    std::array<double, 2> projectorCoordinateSearchRadiusPixels{{3.5, 3.5}};
    std::array<double, 2> maximumHeterodyneResidualRadians{{0.2, 0.2}};
    std::array<bool, 2> rejectInconsistentMiddleFrequencyOrder{{true, true}};
    std::array<bool, 2> enableHeterodyneResidualRejection{{true, true}};
    // Threshold on C² + S² for raw four-step input. Zero disables pixel filtering.
    std::array<float, 2> minimumSquaredModulationAmplitude{};
    double epipolarBinSize = 1.0;
    double epipolarSearchRadiusPixels = 1.0;
    std::array<FringeOrientation, 2> fringeOrientations{{FringeOrientation::Vertical,
                                                       FringeOrientation::Horizontal}};
    PhaseEnhancementOptions phaseEnhancement;
    SubpixelRefinementMethod subpixelMethod = SubpixelRefinementMethod::CentralDifference;
    RefractiveOptimizationOptions refractiveOptimization;
    bool retainMatchDiagnostics = true; // Download per-pixel indices and costs on request.
    bool retainOrganizedPointMap = false;
    bool collectTimings = false;
};

struct Point3D
{
    float x;
    float y;
    float z;
};

struct Output
{
    std::vector<std::int32_t> rightIndexForLeft;
    std::vector<float> matchCost;
    std::size_t pointCloudCount = 0;
    std::size_t coarseMatchedCount = 0;
    std::size_t subpixelRefinedCount = 0;
    std::array<std::uint32_t, kRefractiveDiagnosticCount> refractiveDiagnostics{};
    float uploadMs = 0.0F;
    float phaseAndHeterodyneMs = 0.0F;
    float matchingMs = 0.0F;
    float subpixelMs = 0.0F;
    float triangulationMs = 0.0F;
};

struct RadiusOutlierParameters
{
    double horizontalPixelRadius = 2.5;
    double verticalPixelRadius = 2.5;
    double disparityPixelRadius = 1.0;
    std::uint32_t minimumNeighborCount = 6;
};

struct RadiusOutlierStatistics
{
    std::size_t inputPointCount = 0;
    std::size_t outputPointCount = 0;
};

struct ProjectorCoordinateOutput
{
    int directionCount = 0;
    // 第一维为相机（0=左，1=右），第二维为方向（0=X，1=Y）。
    std::array<std::array<std::vector<float>, 2>, 2> maps;
    // 在相机和方向之后增加频率维（0=T1，1=T2，2=T3）。
    std::array<std::array<std::array<std::vector<float>, 3>, 2>, 2>
        wrappedPhaseMaps;
    // C/S after the complete enhancement pipeline, with original amplitude units.
    std::array<std::array<std::array<std::vector<float>, 3>, 2>, 2>
        cosineComponentMaps, sineComponentMaps;
};

// CUDA上下文的定义只存在于.cu文件中，普通C++和Qt代码只持有一个不透明指针。
struct Context;

Context* createContext();
void destroyContext(Context* context);

/**
 * @brief 显式建立左右相机整幅图像的去畸变/极线坐标LUT并缓存到Context。
 */
bool buildCoordinateLut(Context* context,
                        int width,
                        int height,
                        const Calibration& calibration,
                        std::string* errorMessage);

bool isCoordinateLutReady(const Context* context, int width, int height);
/** @return 当前坐标 LUT 是否由含 Glass 折射组的标定建立。 */
bool hasGlassRefraction(const Context* context);
void clearCoordinateLut(Context* context);

/**
 * @brief 执行本次完整GPU流程。
 *
 * 默认不滤波路径在一个kernel中完成相位、三频投影坐标与残差判死，
 * 后续直接查预先建立的整图坐标LUT。滤波路径的实现仍保留。run()不会实时计算
 * 去畸变/极线坐标；LUT不存在或尺寸不匹配时直接失败。
 * hostImages按左X、左Y、右X、右Y的顺序保存参与运算的ROI平面；单相位模式不含Y组。
 * 左右ROI允许尺寸不同。ImageRegion的x/y用于把局部像素还原成原图坐标。
 */
bool run(Context* context,
         const std::array<ImageRegion, 2>& regions,
         const std::uint8_t* hostImages,
         int bytesPerPixel,
         const MatchParameters& parameters,
         Output* output,
         std::string* errorMessage);

bool filterPointCloud(Context* context,
                      const RadiusOutlierParameters& parameters,
                      RadiusOutlierStatistics* statistics,
                      std::string* errorMessage);

bool downloadPointCloud(const Context* context,
                        std::vector<Point3D>* points,
                        std::string* errorMessage);

bool computePointCloudResidualMap(Context* context, const PointCloudResidualOptions& options,
                                 std::vector<float>* residuals, std::vector<std::uint8_t>* statuses,
                                 std::string* errorMessage, std::vector<Point3D>* normals = nullptr);

bool downloadOrganizedPointMap(const Context* context, std::vector<Point3D>* points,
                               std::string* errorMessage);

bool hasPointCloud(const Context* context);
std::size_t pointCloudCount(const Context* context);

/**
 * @brief 只执行三频四步包裹相位与绝对投影坐标解算并下载到主机。
 *
 * 该函数不依赖坐标LUT，也不运行哈希匹配和三角化。开发者输出与重建调用相同的
 * 原始C/S→可选SWT→可选TV→恢复相位。双相位仅保留两个方向都有效的坐标像素。
 */
bool computeProjectorCoordinateMaps(
    Context* context,
    const std::array<ImageRegion, 2>& regions,
    const std::uint8_t* hostImages,
    int bytesPerPixel,
    const MatchParameters& parameters,
    ProjectorCoordinateOutput* output,
    std::string* errorMessage);

} // namespace three_frequency_four_step_cuda

#endif // THREEFREQUENCYFOURSTEPCUDA_P_H
