#ifndef PHASEAUTOTUNING_H
#define PHASEAUTOTUNING_H

#include "threefrequencyfourstepreconstructor.h"
#include <algorithm>
#include <atomic>
#include <chrono>
#include <functional>
#include <iomanip>
#include <limits>
#include <numeric>
#include <random>
#include <sstream>
#include <stdexcept>
#include <locale>

namespace phase_tuning {

// ==================== 测试专用配置区：只需修改这里并重新编译 ====================
// UI 只负责读图、标定、手动 ROI 和匹配设置；增强基线和下面的评价约束均以本文件为准。
// 所有长度/残差/位移的单位与标定文件平移向量 T 相同，覆盖率使用 0～1 的比例。
// 基线每轮首先重新计算（CSV trial_id=0、baseline=1），不读取旧 CSV 或外部点云。
// 基线不是真值，只用于固定评价中心、评分归一化和几何变化比较。
inline constexpr int kBlockRows = 4;       // 左 ROI 固定分块行数，修改后重编译
inline constexpr int kBlockColumns = 4;    // 左 ROI 固定分块列数，不是残差拟合窗口
inline constexpr int kBlockCount = kBlockRows * kBlockColumns;
static_assert(kBlockRows > 0 && kBlockColumns > 0, "Geometry grid must be positive.");
struct Range { double low, high; };
struct Configuration {
    // ---- 1. 基线：SWT开关默认关闭 ----
    // 将enableSwt设为true可使用配置的SWT作为基线。
    // 模块关闭时，其数值仍写入 CSV，但不参与基线计算；基线设置不受搜索范围裁剪。
    PhaseEnhancementOptions baselineEnhancement = [] {
        PhaseEnhancementOptions p;
        p.enableSwt = false;                           // 基线是否执行 SWT
        p.swtInputSource = SwtInputSource::RawComponents; // 或 NormalizedComponents（滤后乘回幅度）
        p.swtWavelet = SwtWavelet::Sym4;                // Db2/Db4/Db6/Db8/Sym2/Sym4/Sym6/Sym8
        p.swtStrength = 100.0;                         // 基线 SWT 总强度，[0,10000]，0 为旁路
        p.swtLayerWeights = {{1, .5, .25, .125, .0625}}; // 基线第1～5层权重
        p.swtLevels = 5;                               // 按本次协议固定5层，不进入搜索
        p.swtNoiseEstimation = SwtNoiseEstimation::Global; // 固定全局估噪
        return p;
    }();

    // ---- 2. 候选搜索范围和首批16种来源/小波基组合的起始值（与基线独立）----
    int samples = 300;                       // 候选次数 [16,10000]，另导出一行配置基线
    unsigned seed = 20261008;                // 随机种子；相同数据、配置、种子可复现搜索
    Range swtStrength{10.0, 200.0};           // SWT 总阈值倍数，不是百分比
    double referenceStrength = 100.0;        // 首批组合的总强度起始值；不是评分基线的强度
    std::array<double, 4> anchorLayerWeights{{.5, .25, .125, .0625}};
    std::array<Range, 4> layerWeights{{{0, 1}, {0, 1}, {0, 1}, {0, 1}}}; // w2、w3、w4、w5
    // 固定搜索：两种 C/S 来源、八种小波基、全局估噪、5层、w1=1。

    // ---- 3. 固定评价器与评分：这些值不从普通残差评价 UI 读取 ----
    std::array<int, 3> windows{{7, 11, 15}};   // 三个像素邻域窗口，奇数 [5,31]，最终等权平均
    std::array<double, 3> residualWeights{{0.50, 0.35, 0.15}}; // Median/P95/RMS 权重，和为1
    double spatialSigmaPerWindow = 2.0 / 7.0;// 拟合高斯权重 σ=窗口边长×此值（像素）
    double minimumNeighborFraction = 20.0 / 48.0; // 最少邻点=ceil((窗口面积-1)×此值)：20/50/94
    bool enableRobustFit = true;             // Huber 稳健二次拟合，排除中心点
    double huberFactor = 1.5;                // 截断倍数；开启时进行2次重加权
    int minimumBaselineCenters = 20;        // 任一窗口基线可评价中心少于此数即停止，避免无效评分
    double minimumEpsilon = 1e-7;            // 评分/几何数值下限，单位同标定 T，不是验收公差
    double floatPrecisionFactor = 2.0;       // ε=max(minimumEpsilon, 此倍数×float精度×最大XYZ幅值)

    // ---- 4. 丢点评分惩罚：影响分数，不直接判约束失败 ----
    bool enableLostPointPenalty = true;      // false：只评分仍可评价的基线中心；覆盖率照常记录
    double lostPointPenalty = 5.0;           // 丢失位置评分=max(原像素残差, 此倍数×基线P95, 基线P99, ε)

    // ---- 5. 硬约束：任一已开启约束不满足，就标记 constraint_failed ----
    // 各开关改 false 只取消该项否决，统计仍写 CSV；当前仅点保留率硬约束开启。
    // 覆盖率门限取 (0,1]，放宽时降低门限；几何变化放宽时提高倍数；关闭请用各自开关。
    // 修改配置只影响下一次运行，不会自动改变已有 CSV 的排名。
    bool enablePointCoverageConstraint = true;
    double minimumCoverage = 0.85;           // 同像素基线三维点保留比例 >=85%，reason: point coverage
    bool enableBlockCoverageConstraint = false;
    double minimumBlockCoverage = 0.8;       // 启用时每个含基线点块保留 >=80%，reason: block coverage
    bool enableFitCoverageConstraint = false;
    double minimumFitCoverage = 0.98;        // 各窗口基线可评价中心仍可评价 >=98%，reason: fit coverage window N
    bool enableNormalDisplacementConstraint = false;
    int geometryWindowIndex = 0;             // 几何参考使用 windows[0]（默认7×7）的基线P95和拟合法向
    double displacementMedianFactor = 1.0;   // 法向位移中位数 <=此倍数×max(基线P95,ε)
    double displacementP95Factor = 3.0;      // 法向位移P95 <=此倍数×max(基线P95,ε)，reason: normal displacement
    bool enableBlockContrastConstraint = false;
    double blockContrastRelativeLimit = 0.02;// 相邻块中位深度差变化限值的相对项：2%×原深度差绝对值
    double blockContrastNoiseFactor = 3.0;   // 实际限值=max(相对项, 此倍数×max(基线P95,ε))
                                            // 超限 reason: block depth contrast；缺失块: missing depth block

    // ---- 6. 搜索策略 ----
    double explorationFraction = 0.60;      // 16组合锚点→分层全局探索→优秀候选附近搜索
};
inline const Configuration kConfiguration{}; // 生产入口实际使用的配置；上面默认成员值即生效值
// ==================== 配置区结束：以下为采样、评价和 CSV 实现 ====================

using Point = ThreeFrequencyFourStepPoint;
constexpr double missing = std::numeric_limits<double>::quiet_NaN();
inline bool finite(Point p) { return std::isfinite(p.x) && std::isfinite(p.y) && std::isfinite(p.z); }
struct Statistics { double median = missing, p95 = missing, rms = missing, p99 = missing; };
inline double quantile(const std::vector<double>& sorted, double fraction)
{
    if (sorted.empty()) return missing;
    double position = fraction * (sorted.size() - 1);
    auto i = std::size_t(position);
    return sorted[i] + (sorted[std::min(i + 1, sorted.size() - 1)] - sorted[i]) * (position - i);
}
inline Statistics statistics(std::vector<double> values)
{
    if (values.empty()) return {};
    double squares = 0; for (double v : values) squares += v * v;
    std::sort(values.begin(), values.end());
    return {quantile(values, .5), quantile(values, .95), std::sqrt(squares / values.size()), quantile(values, .99)};
}
struct WindowScore {
    Statistics raw, penalized;
    std::array<std::size_t, 4> statusCounts{};
    std::size_t baselineCenters = 0, retainedCenters = 0;
    double coverage = missing, score = missing;
};
struct Trial {
    int id = 0;
    PhaseEnhancementOptions parameters;
    bool baseline = false, completed = false, feasible = false, cached = false;
    std::string reason;
    std::array<WindowScore, 3> windows;
    std::size_t pointCount = 0;
    double coverage = missing, blockCoverage = missing, score = missing;
    double displacementMedian = missing, displacementP95 = missing;
    double blockContrastChange = missing, normalAngleP95 = missing;
    double milliseconds = 0;
};
struct RunResult {
    std::vector<Trial> trials;
    std::string error;
    bool cancelled = false;
};
inline PhaseEnhancementOptions fixedParameters()
{
    PhaseEnhancementOptions p;
    p.enableSwt = true;
    p.swtLevels = 5; p.swtNoiseEstimation = SwtNoiseEstimation::Global;
    p.swtLayerWeights[0] = 1.0;
    return p;
}
inline bool validate(const Configuration& c, std::string* error)
{
    const auto bad = [error](const char* m) { if (error) *error = m; return false; };
    const auto range = [](Range r, double lo, double hi) {
        return std::isfinite(r.low) && std::isfinite(r.high) && r.low >= lo && r.high <= hi && r.low <= r.high;
    };
    if (c.samples < 16 || c.samples > 10000) return bad("Sampling budget must be in [16,10000].");
    if (!range(c.swtStrength, 0, kMaximumSwtThresholdMultiplier)) return bad("Invalid tuning ranges.");
    for (auto r : c.layerWeights) if (!range(r, 0, kMaximumSwtLayerWeight)) return bad("Invalid layer weight range.");
    if (!std::isfinite(c.referenceStrength) || c.referenceStrength < 0
        || c.referenceStrength > kMaximumSwtThresholdMultiplier) return bad("Invalid reference strength.");
    auto baseline = c.baselineEnhancement;
    baseline.enableSwt = true;
    if (!validatePhaseEnhancement(baseline, error)) return false;
    if (baseline.swtLevels != 5 || baseline.swtNoiseEstimation != SwtNoiseEstimation::Global
        || baseline.swtLayerWeights[0] != 1) return bad("Baseline must use five levels, global estimation and w1=1.");
    for (double v : c.anchorLayerWeights) if (!std::isfinite(v)) return bad("Anchor layer weights must be finite.");
    if (c.minimumBaselineCenters < 1 || c.geometryWindowIndex < 0 || c.geometryWindowIndex >= int(c.windows.size())
        || !std::isfinite(c.minimumEpsilon) || c.minimumEpsilon <= 0
        || !std::isfinite(c.floatPrecisionFactor) || c.floatPrecisionFactor <= 0) return bad("Invalid baseline evaluation settings.");
    if (!std::isfinite(c.minimumNeighborFraction) || c.minimumNeighborFraction <= 0 || c.minimumNeighborFraction > 1
        || !std::isfinite(c.spatialSigmaPerWindow) || !std::isfinite(c.explorationFraction)) return bad("Invalid evaluation/search fractions.");
    for (int w : c.windows) {
        PointCloudResidualOptions p; p.windowSize = w;
        p.minimumNeighbors = int(std::ceil(c.minimumNeighborFraction * (w * w - 1)));
        p.spatialSigmaPixels = w * c.spatialSigmaPerWindow;
        p.enableRobustFit = c.enableRobustFit; p.huberFactor = c.huberFactor;
        if (!validatePointCloudResidualOptions(p, error)) return false;
    }
    double weightSum = 0; for (double w : c.residualWeights) {
        if (!std::isfinite(w) || w < 0) return bad("Invalid residual scoring weights."); weightSum += w;
    }
    if (std::abs(weightSum - 1) > 1e-8 || c.explorationFraction < 0 || c.explorationFraction > 1)
        return bad("Scoring weights must sum to one; exploration fraction must be in [0,1].");
    for (double v : {c.minimumCoverage, c.minimumBlockCoverage, c.minimumFitCoverage})
        if (!std::isfinite(v) || v <= 0 || v > 1) return bad("Coverage constraints must be in (0,1].");
    for (double v : {c.lostPointPenalty, c.displacementMedianFactor, c.displacementP95Factor,
                     c.blockContrastRelativeLimit, c.blockContrastNoiseFactor})
        if (!std::isfinite(v) || v < 0) return bad("Constraint factors must be finite and nonnegative.");
    return true;
}
inline std::array<double, 5> coordinates(const PhaseEnhancementOptions& p)
{ return {{p.swtStrength, p.swtLayerWeights[1], p.swtLayerWeights[2], p.swtLayerWeights[3], p.swtLayerWeights[4]}}; }
inline std::string parameterKey(const PhaseEnhancementOptions& p)
{
    std::ostringstream out; out << std::setprecision(17) << int(p.swtInputSource) << ',' << int(p.swtWavelet)
        << ',' << p.swtJointFrequencies;
    for (auto v : coordinates(p)) out << ',' << v;
    return out.str();
}
class Sampler {
    Configuration c_;
    std::mt19937 engine_;
    std::array<Range, 5> ranges_;
    std::array<std::vector<int>, 5> strata_;
    std::vector<int> categories_;
    double unit() { return std::generate_canonical<double, 53>(engine_); }
public:
    explicit Sampler(const Configuration& c) : c_(c), engine_(c.seed),
        ranges_{{c.swtStrength, c.layerWeights[0], c.layerWeights[1], c.layerWeights[2], c.layerWeights[3]}}
    {
        const int n = std::max(1, int(c.samples * c.explorationFraction) - 16);
        for (auto& s : strata_) { s.resize(n); std::iota(s.begin(), s.end(), 0); std::shuffle(s.begin(), s.end(), engine_); }
        categories_.resize(n); for (int i = 0; i < n; ++i) categories_[i] = i % 16;
        std::shuffle(categories_.begin(), categories_.end(), engine_);
    }
    PhaseEnhancementOptions next(int index, const std::vector<Trial>& trials)
    {
        auto p = fixedParameters(); int category = index % 16;
        std::array<double, 5> values{{c_.referenceStrength,
            c_.anchorLayerWeights[0], c_.anchorLayerWeights[1], c_.anchorLayerWeights[2], c_.anchorLayerWeights[3]}};
        if (index >= 16) {
            std::vector<const Trial*> best;
            for (const auto& t : trials) if (!t.baseline && t.completed && std::isfinite(t.score)) best.push_back(&t);
            std::stable_sort(best.begin(), best.end(), [](auto a, auto b) {
                if (a->feasible != b->feasible) return a->feasible; return a->score < b->score;
            });
            const int exploration = int(c_.samples * c_.explorationFraction);
            const bool local = index >= exploration && index % 5 != 0 && !best.empty();
            if (local) {
                const auto& parent = *best[std::min(int(unit() * std::min<std::size_t>(8, best.size())), int(best.size() - 1))];
                values = coordinates(parent.parameters);
                category = int(parent.parameters.swtInputSource) * 8 + int(parent.parameters.swtWavelet);
                const double scale = .15 - .11 * double(index - exploration) / std::max(1, c_.samples - exploration);
                std::normal_distribution<double> noise(0, scale);
                for (int d = 0; d < 5; ++d) values[d] += noise(engine_) * (ranges_[d].high - ranges_[d].low);
                if (index % 7 == 0) category = int(unit() * 16); // 保留类别探索
            } else {
                int i = index - 16;
                category = i < int(categories_.size()) ? categories_[i] : int(unit() * 16);
                for (int d = 0; d < 5; ++d) {
                    double u = i < int(strata_[d].size()) ? (strata_[d][i] + unit()) / strata_[d].size() : unit();
                    values[d] = ranges_[d].low + u * (ranges_[d].high - ranges_[d].low);
                }
            }
        }
        for (int d = 0; d < 5; ++d) values[d] = std::clamp(values[d], ranges_[d].low, ranges_[d].high);
        p.swtStrength = values[0]; for (int j = 0; j < 4; ++j) p.swtLayerWeights[j + 1] = values[j + 1];
        p.swtInputSource = SwtInputSource(category / 8); p.swtWavelet = SwtWavelet(category % 8);
        return p;
    }
};
inline WindowScore scoreWindow(const PointCloudResidualResult& base, const PointCloudResidualResult& candidate,
                               const Configuration& c, double epsilon)
{
    WindowScore out; out.statusCounts = candidate.statusCounts;
    std::vector<double> original, raw, penalized;
    for (std::size_t i = 0; i < base.normalResiduals.size(); ++i)
        if (base.fitStatus[i] == 3 && std::isfinite(base.normalResiduals[i])) original.push_back(base.normalResiduals[i]);
    auto b = statistics(original);
    const double penalty = std::max({epsilon, c.lostPointPenalty * b.p95, b.p99});
    for (std::size_t i = 0; i < candidate.normalResiduals.size(); ++i)
        if (candidate.fitStatus[i] == 3 && std::isfinite(candidate.normalResiduals[i])) raw.push_back(candidate.normalResiduals[i]);
    for (std::size_t i = 0; i < base.normalResiduals.size(); ++i) {
        if (base.fitStatus[i] != 3 || !std::isfinite(base.normalResiduals[i])) continue;
        ++out.baselineCenters;
        if (i < candidate.normalResiduals.size() && candidate.fitStatus[i] == 3 && std::isfinite(candidate.normalResiduals[i])) {
            ++out.retainedCenters; penalized.push_back(candidate.normalResiduals[i]);
        } else if (c.enableLostPointPenalty) penalized.push_back(std::max(double(base.normalResiduals[i]), penalty));
    }
    out.raw = statistics(raw); out.penalized = statistics(penalized);
    if (out.baselineCenters) {
        out.coverage = double(out.retainedCenters) / out.baselineCenters;
        out.score = c.residualWeights[0] * (out.penalized.median + epsilon) / (b.median + epsilon)
            + c.residualWeights[1] * (out.penalized.p95 + epsilon) / (b.p95 + epsilon)
            + c.residualWeights[2] * (out.penalized.rms + epsilon) / (b.rms + epsilon);
    }
    return out;
}
struct Blocks {
    std::array<std::size_t, kBlockCount> counts{};
    std::array<double, kBlockCount> depth{};
};
inline Blocks blocks(const std::vector<Point>& points, int width, int height)
{
    Blocks b; std::array<std::vector<double>, kBlockCount> z;
    for (int y = 0; y < height; ++y) for (int x = 0; x < width; ++x) {
        auto p = std::size_t(y) * width + x;
        if (p >= points.size() || !finite(points[p])) continue;
        int i = std::min(kBlockRows - 1, y * kBlockRows / height) * kBlockColumns
            + std::min(kBlockColumns - 1, x * kBlockColumns / width);
        ++b.counts[i]; z[i].push_back(points[p].z);
    }
    for (int i = 0; i < kBlockCount; ++i) b.depth[i] = statistics(std::move(z[i])).median;
    return b;
}
inline void geometry(Trial* t, const std::vector<Point>& base, const std::vector<Point>& points,
                     const std::vector<Point>& normals, const std::vector<Point>& candidateNormals,
                     int width, int height, double scale, const Configuration& c)
{
    const auto fail = [t](const char* why) {
        t->feasible = false;
        if (t->reason.find(why) != std::string::npos) return;
        if (!t->reason.empty()) t->reason += "; "; t->reason += why;
    };
    std::size_t retained = 0, original = 0; std::vector<double> displacements, angles;
    std::array<std::size_t, kBlockCount> retainedBlocks{};
    for (std::size_t i = 0; i < base.size(); ++i) {
        if (!finite(base[i])) continue; ++original;
        if (i >= points.size() || !finite(points[i])) continue; ++retained;
        const int x = int(i % width), y = int(i / width);
        ++retainedBlocks[std::min(kBlockRows - 1, y * kBlockRows / height) * kBlockColumns
            + std::min(kBlockColumns - 1, x * kBlockColumns / width)];
        if (i < normals.size() && finite(normals[i])) {
            const auto n = normals[i];
            displacements.push_back(std::abs((double(points[i].x) - base[i].x) * n.x
                + (double(points[i].y) - base[i].y) * n.y + (double(points[i].z) - base[i].z) * n.z));
            if (i < candidateNormals.size() && finite(candidateNormals[i])) {
                auto v = candidateNormals[i]; double dot = std::abs(double(n.x)*v.x + double(n.y)*v.y + double(n.z)*v.z);
                angles.push_back(std::acos(std::clamp(dot, 0.0, 1.0)) * 180 / 3.141592653589793);
            }
        }
    }
    t->coverage = original ? double(retained) / original : 0;
    if (c.enablePointCoverageConstraint && t->coverage < c.minimumCoverage) fail("point coverage");
    auto s = statistics(std::move(displacements)); t->displacementMedian = s.median; t->displacementP95 = s.p95;
    t->normalAngleP95 = statistics(std::move(angles)).p95;
    if (c.enableNormalDisplacementConstraint && (!std::isfinite(s.p95)
        || s.median > c.displacementMedianFactor * scale || s.p95 > c.displacementP95Factor * scale))
        fail("normal displacement");
    auto b = blocks(base, width, height), v = blocks(points, width, height);
    t->blockCoverage = 1; t->blockContrastChange = 0;
    for (int i = 0; i < kBlockCount; ++i) if (b.counts[i]) {
        // 同像素覆盖，不能用新增三维点抵消基线丢点。
        t->blockCoverage = std::min(t->blockCoverage, double(retainedBlocks[i]) / b.counts[i]);
        for (int j : {i % kBlockColumns < kBlockColumns - 1 ? i + 1 : -1,
                      i < kBlockCount - kBlockColumns ? i + kBlockColumns : -1}) {
            if (j < 0 || !b.counts[j]) continue;
            double delta = b.depth[j] - b.depth[i];
            double change = std::abs((v.depth[j] - v.depth[i]) - delta);
            if (!std::isfinite(change)) { if (c.enableBlockContrastConstraint) fail("missing depth block"); continue; }
            t->blockContrastChange = std::max(t->blockContrastChange, change);
            if (c.enableBlockContrastConstraint && change > std::max(c.blockContrastRelativeLimit * std::abs(delta), c.blockContrastNoiseFactor * scale))
                fail("block depth contrast");
        }
    }
    if (c.enableBlockCoverageConstraint && t->blockCoverage < c.minimumBlockCoverage) fail("block coverage");
}
using Progress = std::function<void(int, int, const Trial&)>;
inline RunResult run(ThreeFrequencyFourStepReconstructor& solver, const ThreeFrequencyFourStepImages& images,
                     ThreeFrequencyFourStepOptions options, const Configuration& c,
                     const std::atomic_bool& cancel, Progress progress = {})
{
    RunResult out;
    if (images.inputKind == ThreeFrequencyInputKind::WrappedPhase) {
        out.error = "SWT tuning requires four-step intensity images, not imported phases."; return out;
    }
    if (!validate(c, &out.error)) return out;
    options.retainOrganizedPointMap = true;
    for (auto& d : options.directions) d.enableModulationRegionSelection = false;
    std::array<PointCloudResidualResult, 3> base;
    std::vector<Point> baselinePoints;
    double epsilon = c.minimumEpsilon;
    Sampler sampler(c);
    for (int index = -1; index < c.samples; ++index) {
        if (cancel.load()) { out.cancelled = true; break; }
        Trial t; t.id = index + 1; t.baseline = index == -1;
        t.parameters = t.baseline ? c.baselineEnhancement : sampler.next(index, out.trials);
        const auto start = std::chrono::steady_clock::now();
        if (!t.baseline) for (const auto& previous : out.trials) {
            if (!previous.baseline && previous.completed && parameterKey(previous.parameters) == parameterKey(t.parameters)) {
                int id = t.id; t = previous; t.id = id; t.cached = true; break;
            }
        }
        if (!t.cached) try {
            ThreeFrequencyFourStepResult reconstruction;
            options.phaseEnhancement = t.parameters;
            std::array<PointCloudResidualResult, 3> maps;
            std::vector<Point> points;
            if (!solver.reconstruct(images, options, &reconstruction, &t.reason)
                || !solver.downloadOrganizedPointMap(&points, &t.reason)) throw std::runtime_error(t.reason);
            t.pointCount = reconstruction.pointCloudCount;
            for (int w = 0; w < 3; ++w) {
                if (cancel.load()) throw std::runtime_error("cancelled during evaluation");
                PointCloudResidualOptions fit;
                fit.windowSize = c.windows[w]; fit.spatialSigmaPixels = c.windows[w] * c.spatialSigmaPerWindow;
                fit.minimumNeighbors = int(std::ceil(c.minimumNeighborFraction * (fit.windowSize * fit.windowSize - 1)));
                fit.enableRobustFit = c.enableRobustFit; fit.huberFactor = c.huberFactor;
                if (!solver.evaluatePointCloudResidualMap(reconstruction, fit, &maps[w], &t.reason, w == c.geometryWindowIndex))
                    throw std::runtime_error(t.reason);
                if (t.baseline && maps[w].statusCounts[3] < std::size_t(c.minimumBaselineCenters))
                    throw std::runtime_error("Baseline has fewer than " + std::to_string(c.minimumBaselineCenters) + " evaluable centers in window " + std::to_string(c.windows[w]) + ".");
            }
            if (t.baseline) {
                base = maps; baselinePoints = points;
                double magnitude = 1; for (auto p : points) if (finite(p)) magnitude = std::max({magnitude, std::abs(double(p.x)), std::abs(double(p.y)), std::abs(double(p.z))});
                epsilon = std::max(c.minimumEpsilon, c.floatPrecisionFactor * std::numeric_limits<float>::epsilon() * magnitude);
            }
            t.completed = t.feasible = true; t.reason.clear(); t.score = 0;
            for (int w = 0; w < 3; ++w) {
                t.windows[w] = scoreWindow(base[w], maps[w], c, epsilon);
                t.score += t.windows[w].score / 3;
                if (!std::isfinite(t.windows[w].score)) throw std::runtime_error("No scoreable centers in window " + std::to_string(c.windows[w]) + ".");
                if (c.enableFitCoverageConstraint && t.windows[w].coverage < c.minimumFitCoverage) { t.feasible = false; t.reason += "fit coverage window " + std::to_string(c.windows[w]) + "; "; }
            }
            geometry(&t, baselinePoints, points, base[c.geometryWindowIndex].normals, maps[c.geometryWindowIndex].normals,
                     reconstruction.width, reconstruction.height, std::max(epsilon, base[c.geometryWindowIndex].percentile95), c);
        } catch (const std::exception& e) { t.completed = t.feasible = false; t.reason = e.what(); }
          catch (...) { t.completed = t.feasible = false; t.reason = "Unknown tuning error."; }
        t.milliseconds = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
        out.trials.push_back(t);
        if (progress) progress(index + 1, c.samples, t);
        if (t.baseline && !t.completed) { out.error = t.reason; break; }
        if (cancel.load()) { out.cancelled = true; break; }
    }
    return out;
}
inline std::vector<Trial> ranked(std::vector<Trial> rows)
{
    std::stable_sort(rows.begin(), rows.end(), [](const Trial& a, const Trial& b) {
        if (a.completed != b.completed) return a.completed;
        if (a.feasible != b.feasible) return a.feasible;
        if (std::isfinite(a.score) != std::isfinite(b.score)) return std::isfinite(a.score);
        if (std::isfinite(a.score) && a.score != b.score) return a.score < b.score;
        return a.id < b.id;
    }); return rows;
}
inline std::string quote(const std::string& value)
{
    std::string s = "\""; for (char ch : value) { s += ch; if (ch == '"') s += '"'; } return s + '"';
}
inline std::string csv(const RunResult& run, const Configuration& c, const std::string& context)
{
    std::ostringstream out; out.imbue(std::locale::classic()); out << std::setprecision(17);
    out << "rank,trial_id,status,baseline,cached,score,swt_enabled,swt_joint_frequencies,swt_source,wavelet,noise_estimation,levels,swt_strength,w1,w2,w3,w4,w5,point_count,retained_coverage,min_block_coverage,normal_displacement_median,normal_displacement_p95,block_depth_contrast_change,normal_angle_p95_deg,elapsed_ms,seed,requested_samples,cancelled,reason";
    for (int w : c.windows) out << ",w" << w << "_score,w" << w << "_fit_coverage,w" << w << "_raw_median,w" << w << "_raw_p95,w" << w << "_raw_rms,w" << w << "_penalized_median,w" << w << "_penalized_p95,w" << w << "_penalized_rms,w" << w << "_base_centers,w" << w << "_retained_centers,w" << w << "_no_point,w" << w << "_insufficient,w" << w << "_degenerate,w" << w << "_evaluated";
    out << ",context\r\n";
    auto number = [&out](double v) { out << ','; if (std::isfinite(v)) out << v; };
    int rank = 0;
    for (const auto& t : ranked(run.trials)) {
        const auto& p = t.parameters;
        out << ++rank << ',' << t.id << ',' << (t.completed ? t.feasible ? "eligible" : "constraint_failed" : "failed")
            << ',' << t.baseline << ',' << t.cached; number(t.score);
        out << ',' << p.enableSwt << ',' << p.swtJointFrequencies << ',' << (int(p.swtInputSource) == 0 ? "raw" : "normalized_restore_amplitude")
            << ',' << swtWaveletName(p.swtWavelet) << ','
            << (p.swtNoiseEstimation == SwtNoiseEstimation::Global ? "global" : "sliding_window")
            << ',' << p.swtLevels << ',' << p.swtStrength;
        for (int j = 0; j < 5; ++j) out << ',' << p.swtLayerWeights[j];
        out << ',' << t.pointCount; for (double v : {t.coverage, t.blockCoverage, t.displacementMedian, t.displacementP95, t.blockContrastChange, t.normalAngleP95, t.milliseconds}) number(v);
        out << ',' << c.seed << ',' << c.samples << ',' << run.cancelled << ',' << quote(t.reason);
        for (const auto& w : t.windows) {
            for (double v : {w.score, w.coverage, w.raw.median, w.raw.p95, w.raw.rms, w.penalized.median, w.penalized.p95, w.penalized.rms}) number(v);
            out << ',' << w.baselineCenters << ',' << w.retainedCenters;
            for (auto n : w.statusCounts) out << ',' << n;
        }
        out << ',' << quote(context) << "\r\n";
    }
    return out.str();
}
} // namespace phase_tuning
#endif
