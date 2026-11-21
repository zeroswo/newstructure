#include "pointcloudstitch.h"

#include <Eigen/Eigenvalues>
#include <Eigen/Geometry>
#include <Eigen/QR>
#include <pcl/kdtree/kdtree_flann.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <map>
#include <numeric>
#include <optional>
#include <stdexcept>

namespace pointcloud_stitch {
namespace {

using Cell = std::array<std::int64_t, 3>;
using Pose = Eigen::Isometry3d;

constexpr double kOverlapMm = 6.0;
constexpr double kMaximumRotationRad = 2.0 * 3.14159265358979323846 / 180.0;
constexpr double kMaximumShiftMm = 10.0;

struct Centroid {
    Eigen::Vector3d sum = Eigen::Vector3d::Zero();
    std::size_t count = 0;

    void add(const Eigen::Vector3d& point) { sum += point; ++count; }
    Eigen::Vector3d mean() const { return sum / static_cast<double>(count); }
};

Cell cellFor(const Eigen::Vector3d& point, double voxelMm)
{
    Cell key{};
    for (int axis = 0; axis < 3; ++axis) {
        const double index = std::floor(point[axis] / voxelMm);
        if (!std::isfinite(index) || std::abs(index) >= 9e18) {
            throw std::out_of_range("Point coordinates exceed the voxel index range.");
        }
        key[axis] = static_cast<std::int64_t>(index);
    }
    return key;
}

std::map<Cell, Centroid> voxelCentroids(const Points& points, double voxelMm)
{
    std::map<Cell, Centroid> cells;
    for (const auto& point : points) {
        cells[cellFor(point, voxelMm)].add(point);
    }
    return cells;
}

Points sample(const Points& points, double voxelMm)
{
    const auto cells = voxelCentroids(points, voxelMm);
    Points sampled;
    sampled.reserve(cells.size());
    for (const auto& entry : cells) {
        sampled.push_back(entry.second.mean());
    }
    return sampled;
}

class NeighborIndex {
public:
    explicit NeighborIndex(const Points& points)
    {
        auto cloud = std::make_shared<pcl::PointCloud<pcl::PointXYZ>>();
        cloud->reserve(points.size());
        for (const auto& point : points) {
            cloud->push_back(asPoint(point));
        }
        tree_.setInputCloud(cloud);
    }

    int query(const Eigen::Vector3d& point, int count)
    {
        return tree_.nearestKSearch(asPoint(point), count, indices, distancesSquared);
    }

    std::vector<int> indices;
    std::vector<float> distancesSquared;

private:
    static pcl::PointXYZ asPoint(const Eigen::Vector3d& point)
    {
        return {static_cast<float>(point.x()), static_cast<float>(point.y()), static_cast<float>(point.z())};
    }

    pcl::KdTreeFLANN<pcl::PointXYZ> tree_;
};

struct Support {
    std::size_t count = 0;
    double sumSquared = 0.0;
};

Support support(const Points& source, NeighborIndex& target)
{
    Support result;
    for (const auto& point : source) {
        if (target.query(point, 1) && target.distancesSquared[0] <= kOverlapMm * kOverlapMm) {
            ++result.count;
            result.sumSquared += target.distancesSquared[0];
        }
    }
    return result;
}

struct Overlap {
    Support forward;
    Support reverse;

    std::size_t matched() const { return std::min(forward.count, reverse.count); }

    double rmse() const
    {
        return matched() ? std::sqrt((forward.sumSquared / forward.count
                        + reverse.sumSquared / reverse.count) * 0.5)
                         : std::numeric_limits<double>::infinity();
    }
};

Overlap overlap(const Points& source, const Points& target, NeighborIndex& targetIndex)
{
    NeighborIndex sourceIndex(source);
    return {support(source, targetIndex), support(target, sourceIndex)};
}

Points surfaceNormals(const Points& points, NeighborIndex& index, double radius)
{
    Points normals(points.size(), Eigen::Vector3d::Zero());
    for (std::size_t i = 0; i < points.size(); ++i) {
        const int found = index.query(points[i], 32);
        Eigen::Vector3d sum = Eigen::Vector3d::Zero();
        Eigen::Matrix3d moments = Eigen::Matrix3d::Zero();
        int usable = 0;
        for (int k = 0; k < found && index.distancesSquared[k] <= radius * radius; ++k) {
            const Eigen::Vector3d delta = points[index.indices[k]] - points[i];
            sum += delta;
            moments.noalias() += delta * delta.transpose();
            ++usable;
        }
        if (usable < 6) {
            continue;
        }
        Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> eigen(moments - sum * sum.transpose() / usable);
        const auto& values = eigen.eigenvalues();
        if (eigen.info() == Eigen::Success && values[1] > 1e-10 && values[0] < 0.65 * values[1]) {
            normals[i] = eigen.eigenvectors().col(0);
        }
    }
    return normals;
}

Pose boundedStep(const Pose& pose, const Eigen::Matrix<double, 6, 1>& step, const Eigen::Vector3d& pivot)
{
    Pose update = Pose::Identity();
    const Eigen::Vector3d rotation = step.head<3>();
    if (rotation.norm() > 0.0) {
        update.linear() = Eigen::AngleAxisd(rotation.norm(), rotation.normalized()).toRotationMatrix();
    }
    update.translation() = step.tail<3>() + pivot - update.linear() * pivot;
    Pose candidate = update * pose;
    const Eigen::AngleAxisd angle(candidate.linear());
    Eigen::Vector3d shift = candidate * pivot - pivot;
    if (shift.norm() > kMaximumShiftMm) {
        shift = shift.normalized() * kMaximumShiftMm;
    }
    if (angle.angle() > kMaximumRotationRad) {
        candidate.linear() = Eigen::AngleAxisd(kMaximumRotationRad, angle.axis()).toRotationMatrix();
    }
    candidate.translation() = pivot + shift - candidate.linear() * pivot;
    return candidate;
}

struct IcpStage {
    double voxelMm;
    double normalRadiusMm;
    double distanceMm;
    double lossScaleMm;
};

constexpr std::array<IcpStage, 2> kStages{{{2.5, 8.0, 6.0, 2.0}, {1.5, 5.0, 3.0, 1.0}}};

std::optional<Pose> fit(const Points& source, const Points& target)
{
    Pose pose = Pose::Identity();
    const Eigen::Vector3d pivotSum = std::accumulate(source.begin(), source.end(),
                                                     Eigen::Vector3d(0.0, 0.0, 0.0));
    const Eigen::Vector3d pivot = pivotSum / static_cast<double>(source.size());
    for (const auto& stage : kStages) {
        const auto sourceSample = sample(source, stage.voxelMm);
        const auto targetSample = sample(target, stage.voxelMm);
        NeighborIndex index(targetSample);
        const auto normals = surfaceNormals(targetSample, index, stage.normalRadiusMm);
        Eigen::Matrix<double, Eigen::Dynamic, 6> jacobian(sourceSample.size(), 6);
        Eigen::VectorXd rhs(sourceSample.size());
        for (int iteration = 0; iteration < 20; ++iteration) {
            Eigen::Index rows = 0;
            for (const auto& point : sourceSample) {
                const Eigen::Vector3d moved = pose * point;
                if (!index.query(moved, 1) || index.distancesSquared[0] > stage.distanceMm * stage.distanceMm) {
                    continue;
                }
                const int match = index.indices[0];
                const auto& normal = normals[match];
                if (normal.isZero()) {
                    continue;
                }
                const double residual = normal.dot(moved - targetSample[match]);
                const double weight = 1.0 / std::hypot(1.0, residual / stage.lossScaleMm);
                jacobian.row(rows) << ((moved - pivot).cross(normal) * weight).transpose(),
                                       (normal * weight).transpose();
                rhs[rows++] = -residual * weight;
            }
            if (rows < 6) {
                return std::nullopt;
            }
            Eigen::ColPivHouseholderQR<Eigen::Matrix<double, Eigen::Dynamic, 6>> solver(jacobian.topRows(rows));
            if (solver.rank() < 6) {
                return std::nullopt;
            }
            const Eigen::Matrix<double, 6, 1> step = solver.solve(rhs.head(rows));
            const Pose candidate = boundedStep(pose, step, pivot);
            if ((candidate.matrix() - pose.matrix()).cwiseAbs().maxCoeff() <= 1e-6) {
                break;
            }
            pose = candidate;
            if (step.head<3>().norm() < 1e-5 && step.tail<3>().norm() < 1e-3) {
                break;
            }
        }
    }
    return pose;
}

void transform(Points& points, const Pose& pose)
{
    for (auto& point : points) {
        point = pose * point;
    }
}

} // namespace

std::size_t refine(std::vector<Points>& clouds, std::size_t reference)
{
    std::vector<bool> accepted(clouds.size());
    std::vector<std::size_t> tested(clouds.size());
    accepted[reference] = true;
    Points target = clouds[reference];
    std::size_t referenceCount = 1;
    std::vector<Points> samples;
    samples.reserve(clouds.size());
    for (const auto& cloud : clouds) {
        samples.push_back(sample(cloud, kStages[0].voxelMm));
    }
    while (referenceCount < clouds.size()) {
        const auto targetSample = sample(target, kStages[0].voxelMm);
        NeighborIndex targetIndex(targetSample);
        std::size_t candidate = clouds.size();
        Overlap before;
        for (std::size_t i = 0; i < clouds.size(); ++i) {
            if (accepted[i] || tested[i] == referenceCount) {
                continue;
            }
            const auto current = overlap(samples[i], targetSample, targetIndex);
            if (candidate == clouds.size() || current.matched() > before.matched()) {
                candidate = i;
                before = current;
            }
        }
        if (candidate == clouds.size()) {
            break;
        }
        tested[candidate] = referenceCount;
        if (before.matched() < 40 || before.forward.count < 0.02 * samples[candidate].size()) {
            continue;
        }
        const auto correction = fit(clouds[candidate], target);
        if (!correction) {
            continue;
        }
        auto moved = samples[candidate];
        transform(moved, *correction);
        const auto after = overlap(moved, targetSample, targetIndex);
        if (after.rmse() >= before.rmse() || after.forward.count < 0.9 * before.forward.count
            || after.reverse.count < 0.9 * before.reverse.count) {
            continue;
        }
        transform(clouds[candidate], *correction);
        target.insert(target.end(), clouds[candidate].begin(), clouds[candidate].end());
        accepted[candidate] = true;
        ++referenceCount;
    }
    return referenceCount - 1;
}

Fusion fuse(const std::vector<Points>& clouds, double voxelMm)
{
    std::map<Cell, Centroid> cells;
    std::size_t inputPoints = 0;
    for (const auto& cloud : clouds) {
        inputPoints += cloud.size();
        for (const auto& entry : voxelCentroids(cloud, voxelMm)) {
            cells[entry.first].add(entry.second.mean());
        }
    }
    Fusion result;
    result.points.reserve(inputPoints);
    for (const auto& cloud : clouds) {
        for (const auto& point : cloud) {
            if (cells.at(cellFor(point, voxelMm)).count == 1) {
                result.points.push_back(point);
            }
        }
    }
    for (const auto& entry : cells) {
        if (entry.second.count >= 2) {
            result.points.push_back(entry.second.mean());
            ++result.sharedVoxels;
        }
    }
    return result;
}

} // namespace pointcloud_stitch
