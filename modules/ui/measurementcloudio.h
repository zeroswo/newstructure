#ifndef MEASUREMENTCLOUDIO_H
#define MEASUREMENTCLOUDIO_H

#include "threefrequencyfourstepreconstructor.h"

#include <QSaveFile>
#include <algorithm>

namespace measurement_cloud {

inline QString writePcd(const QString& path, const std::vector<ThreeFrequencyFourStepPoint>& points)
{
    static_assert(sizeof(ThreeFrequencyFourStepPoint) == 3 * sizeof(float),
                  "Binary PCD points must contain exactly three floats.");
    const QByteArray pointCount = QByteArray::number(
        static_cast<qulonglong>(points.size()));
    QByteArray header;
    header.reserve(256);
    header += "# .PCD v0.7 - Point Cloud Data file format\n";
    header += "VERSION 0.7\n";
    header += "FIELDS x y z\n";
    header += "SIZE 4 4 4\n";
    header += "TYPE F F F\n";
    header += "COUNT 1 1 1\n";
    header += "WIDTH " + pointCount + '\n';
    header += "HEIGHT 1\n";
    header += "VIEWPOINT 0 0 0 1 0 0 0\n";
    header += "POINTS " + pointCount + '\n';
    header += "DATA binary\n";

    QSaveFile outputFile(path);
    if (!outputFile.open(QIODevice::WriteOnly)) {
        return QStringLiteral("无法创建 PCD 文件：%1").arg(outputFile.errorString());
    }

    bool writeSucceeded = outputFile.write(header) == header.size();
    constexpr std::size_t kChunkPointCount = 1024 * 1024;
    for (std::size_t offset = 0;
         writeSucceeded && offset < points.size();
         offset += kChunkPointCount) {
        const std::size_t pointsInChunk = std::min(
            kChunkPointCount, points.size() - offset);
        const qint64 bytesInChunk = static_cast<qint64>(
            pointsInChunk * sizeof(ThreeFrequencyFourStepPoint));
        const char* chunkData = reinterpret_cast<const char*>(
            points.data() + offset);
        writeSucceeded = outputFile.write(chunkData, bytesInChunk) == bytesInChunk;
    }

    if (!writeSucceeded) {
        outputFile.cancelWriting();
        return QStringLiteral("写入 PCD 文件失败：%1").arg(outputFile.errorString());
    }
    if (!outputFile.commit()) {
        return QStringLiteral("提交 PCD 文件失败：%1").arg(outputFile.errorString());
    }
    return {};
}

} // namespace measurement_cloud

#endif // MEASUREMENTCLOUDIO_H
