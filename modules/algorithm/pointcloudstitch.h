#ifndef POINTCLOUDSTITCH_H
#define POINTCLOUDSTITCH_H

#include <Eigen/Core>
#include <cstddef>
#include <vector>

namespace pointcloud_stitch {

using Points = std::vector<Eigen::Vector3d>;

struct Fusion {
    Points points;
    std::size_t sharedVoxels = 0;
};

std::size_t refine(std::vector<Points>& clouds, std::size_t reference);
Fusion fuse(const std::vector<Points>& clouds, double voxelMm);

} // namespace pointcloud_stitch

#endif
