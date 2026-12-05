#ifndef CALIBRATIONROI_H
#define CALIBRATIONROI_H

#include <QDir>
#include <QFile>
#include <QFileInfo>
#include <QRect>
#include <opencv2/core.hpp>
#include <array>

namespace calibration_roi {

inline QRect readRect(const cv::FileNode& node, const QSize& size)
{
    if (!node.isSeq() || node.size() != 4) return {};
    std::array<int, 4> rect{};
    for (int i = 0; i < static_cast<int>(rect.size()); ++i) {
        const auto value = node[i];
        if (!value.isInt()) return {};
        rect[i] = static_cast<int>(value);
    }
    const auto [x, y, width, height] = rect;
    if (x < 0 || y < 0 || width <= 0 || height <= 0
        || width > size.width() - x || height > size.height() - y) return {};
    return QRect(x, y, width, height);
}

inline std::array<QRect, 2> imageRois(const QString& inputPath, const QString& calibrationPath,
                                      const QSize& leftSize, const QSize& rightSize)
{
    if (inputPath.isEmpty()) return {};
    QDir stationDirectory(QDir(inputPath).absolutePath());
    const auto capture = stationDirectory.dirName();
    const auto prefix = QStringLiteral("patterns_refraction-");
    if (!capture.startsWith(prefix) || !stationDirectory.cdUp()) return {};

    const auto temperature = capture.mid(prefix.size());
    QByteArray key = "ambient";
    if (temperature != QStringLiteral("常温")) {
        bool ok = false;
        const int degrees = temperature.toInt(&ok);
        if (!ok || degrees < 0) return {};
        key = "t" + QByteArray::number(degrees);
    }

    QDir datasetDirectory(stationDirectory);
    const bool inDataset = datasetDirectory.cdUp()
        && datasetDirectory.dirName().compare(QStringLiteral("dataset"), Qt::CaseInsensitive) == 0;
    const auto path = calibrationPath.trimmed();
    if (path.isEmpty() && !inDataset) return {};
    QFile file(path.isEmpty() ? stationDirectory.filePath(QStringLiteral("calibrate/glass_cal_JT.xml")) : path);
    if (!file.open(QIODevice::ReadOnly)) return {};
    try {
        const cv::FileStorage calibration(file.readAll().toStdString(), cv::FileStorage::READ | cv::FileStorage::MEMORY);
        const auto profiles = calibration["ImageRois"];
        if (!profiles.isMap()) return {};
        const auto station = profiles["station"];
        if (inDataset && !station.empty() && (!station.isString()
            || QString::fromStdString(static_cast<std::string>(station)) != stationDirectory.dirName().toUpper())) return {};

        const auto profile = profiles[key.constData()];
        if (!profile.isMap()) return {};
        const auto left = readRect(profile["L"], leftSize);
        const auto right = readRect(profile["R"], rightSize);
        if (left.isValid() && right.isValid()) return {left, right};
    } catch (const cv::Exception&) {
        // 可选 ROI 读取失败时，页面沿用原有的手动或自动选区。
    }
    return {};
}

} // namespace calibration_roi

#endif // CALIBRATIONROI_H
