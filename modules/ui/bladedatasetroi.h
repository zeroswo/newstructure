#ifndef BLADEDATASETROI_H
#define BLADEDATASETROI_H

#include <QDir>
#include <QFile>
#include <QFileInfo>
#include <QJsonArray>
#include <QJsonDocument>
#include <QJsonObject>
#include <QRect>
#include <QResource>
#include <array>

inline void initializeBladeDatasetResource()
{
    Q_INIT_RESOURCE(bladedataset);
}

namespace blade_dataset {

inline const QJsonObject& roiSettings()
{
    static const auto settings = [] {
        initializeBladeDatasetResource();
        QFile file(QStringLiteral(":/measurement/blade_roi.json"));
        return file.open(QIODevice::ReadOnly)
            ? QJsonDocument::fromJson(file.readAll()).object() : QJsonObject();
    }();
    return settings;
}

inline bool isDatasetDirectory(const QDir& directory)
{
    return directory.dirName().compare(QStringLiteral("dataset"), Qt::CaseInsensitive) == 0;
}

inline std::array<QRect, 2> imageRois(const QString& inputPath, const QSize& leftSize,
                                    const QSize& rightSize)
{
    QDir directory(QDir(inputPath).absolutePath());
    const QString capture = directory.dirName();
    const QString prefix = QStringLiteral("patterns_refraction-");
    if (!capture.startsWith(prefix) || !directory.cdUp()) return {};
    const QString temperature = capture.mid(prefix.size());
    if (temperature != QStringLiteral("常温") && temperature != QStringLiteral("250")
        && temperature != QStringLiteral("500") && temperature != QStringLiteral("750")
        && temperature != QStringLiteral("1000")) return {};
    const auto captureRois = roiSettings().value(temperature).toObject();
    const auto station = captureRois.value(directory.dirName().toUpper()).toObject();
    if (station.isEmpty() || !QFileInfo(directory.filePath(QStringLiteral("calibrate/glass_cal_JT.xml"))).isFile()
        || !directory.cdUp() || !isDatasetDirectory(directory)) return {};

    std::array<QRect, 2> result;
    const std::array<QSize, 2> sizes{leftSize, rightSize};
    for (int camera = 0; camera < 2; ++camera) {
        const auto roi = station.value(camera == 0 ? QStringLiteral("L") : QStringLiteral("R")).toArray();
        if (roi.size() != 4) return {};
        result[camera] = QRect(roi[0].toInt(-1), roi[1].toInt(-1), roi[2].toInt(), roi[3].toInt());
        if (!result[camera].isValid() || !QRect(QPoint(), sizes[camera]).contains(result[camera])) return {};
    }
    return result;
}

} // namespace blade_dataset

#endif // BLADEDATASETROI_H
