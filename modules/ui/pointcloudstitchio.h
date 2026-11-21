#ifndef POINTCLOUDSTITCHIO_H
#define POINTCLOUDSTITCHIO_H

#include <QStringList>
#include <QVector3D>

#include <functional>
#include <vector>

struct PointCloudStitchRequest {
    QString source;
    QString poses;
    QString output;
    double voxelMm;
    bool icp;
    bool resample = true;
};

struct PointCloudStitchResult {
    QString reference;
    QStringList emptyFiles;
    std::vector<QVector3D> preview;
    std::size_t inputPoints = 0;
    std::size_t outputPoints = 0;
    std::size_t sharedVoxels = 0;
    std::size_t alignedViews = 0;
    std::size_t icpAccepted = 0;
    bool icpRan = false;
};

QString stitchPointClouds(const PointCloudStitchRequest& request, PointCloudStitchResult& result,
                         const std::function<void(int, int, const QString&)>& progress);

#endif
