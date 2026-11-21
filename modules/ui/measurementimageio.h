#ifndef MEASUREMENTIMAGEIO_H
#define MEASUREMENTIMAGEIO_H

#include <QDir>
#include <QImage>
#include <QImageReader>
#include <QVector>
#include <opencv2/core.hpp>
#include <algorithm>
#include <array>

namespace measurement_image {

constexpr int kFrameCount = 24;

inline QString findSideDirectory(const QDir& rootDirectory, const QString& sideName)
{
    const QFileInfoList directories = rootDirectory.entryInfoList(
        QDir::Dirs | QDir::NoDotAndDotDot, QDir::Name);
    for (const QFileInfo& directory : directories) {
        if (directory.fileName().compare(sideName, Qt::CaseInsensitive) == 0) {
            return directory.absoluteFilePath();
        }
    }
    return QString();
}

struct ImageFileCandidate
{
    QString fileName;
    QString filePath;
    QString numericSortKey;
};

inline bool isAsciiNumber(const QString& text)
{
    if (text.isEmpty()) {
        return false;
    }
    for (const QChar character : text) {
        if (character < QLatin1Char('0') || character > QLatin1Char('9')) {
            return false;
        }
    }
    return true;
}

inline QString numericSortKey(QString number)
{
    // 两位编号按用户约定在右侧补零，例如 01 与 010 使用相同排序值。
    number = number.leftJustified(3, QLatin1Char('0'));
    while (number.size() > 1 && number.startsWith(QLatin1Char('0'))) {
        number.remove(0, 1);
    }
    return number;
}

inline bool candidateLessThan(const ImageFileCandidate& left,
                       const ImageFileCandidate& right)
{
    if (left.numericSortKey.size() != right.numericSortKey.size()) {
        return left.numericSortKey.size() < right.numericSortKey.size();
    }
    const int keyOrder = QString::compare(left.numericSortKey,
                                          right.numericSortKey,
                                          Qt::CaseSensitive);
    if (keyOrder != 0) {
        return keyOrder < 0;
    }
    return QString::compare(left.fileName, right.fileName,
                            Qt::CaseInsensitive) < 0;
}

inline bool readCameraImages(const QString& directoryPath,
                      const QString& cameraName,
                      std::array<QImage, kFrameCount>* images,
                      std::array<QString, kFrameCount>* fileNames,
                      int* loadedImageCount,
                      int* ignoredImageCount,
                      QString* errorMessage)
{
    const QDir directory(directoryPath);
    QVector<ImageFileCandidate> candidates;
    const QFileInfoList files = directory.entryInfoList(
        QDir::Files | QDir::Readable, QDir::Name);
    for (const QFileInfo& file : files) {
        if (file.suffix().compare(QStringLiteral("bmp"), Qt::CaseInsensitive) != 0) {
            continue;
        }

        const QString number = file.completeBaseName();
        if (!isAsciiNumber(number)) {
            continue;
        }
        candidates.push_back({file.fileName(), file.absoluteFilePath(),
                              numericSortKey(number)});
    }

    std::sort(candidates.begin(), candidates.end(), candidateLessThan);
    if (candidates.size() < kFrameCount) {
        *errorMessage = QStringLiteral("%1目录中只有 %2 张有效的数字编号 BMP 图像，双相位需要 24 张（先Y后X）。")
                            .arg(cameraName)
                            .arg(candidates.size());
        return false;
    }

    *loadedImageCount = std::min(candidates.size(), kFrameCount);
    *ignoredImageCount = candidates.size() - *loadedImageCount;
    QSize expectedSize;

    for (int index = 0; index < *loadedImageCount; ++index) {
        const ImageFileCandidate& candidate = candidates[index];
        QImageReader reader(candidate.filePath);
        reader.setAutoTransform(true);
        const QImage image = reader.read();
        if (image.isNull()) {
            *errorMessage = QStringLiteral("无法读取%1图像 %2：%3")
                                .arg(cameraName, candidate.fileName, reader.errorString());
            return false;
        }

        if (!expectedSize.isValid()) {
            expectedSize = image.size();
        } else if (image.size() != expectedSize) {
            *errorMessage = QStringLiteral("%1图像尺寸不一致：%2 的尺寸为 %3 × %4。")
                                .arg(cameraName, candidate.fileName)
                                .arg(image.width())
                                .arg(image.height());
            return false;
        }
        (*images)[index] = image;
        (*fileNames)[index] = candidate.fileName;
    }

    return true;
}

inline QImage reconstructionGrayscale(const QImage& image)
{
    if (image.format() == QImage::Format_Grayscale8
        || image.format() == QImage::Format_Grayscale16) {
        return image;
    }
    if (image.format() == QImage::Format_Indexed8) {
        // An identity palette makes the stored BMP indices the actual gray levels.
        const auto palette = image.colorTable();
        int gray = 0;
        for (QRgb color : palette) {
            if (color != qRgb(gray, gray, gray)) break;
            ++gray;
        }
        if (gray == 256) return image;
    }
    return image.convertToFormat(QImage::Format_Grayscale8);
}

// Borrow read-only storage returned by reconstructionGrayscale. The caller
// keeps that QImage alive while the reconstructor packs its ROI.
inline cv::Mat reconstructionImageView(const QImage& grayscale)
{
    const int type = grayscale.format() == QImage::Format_Grayscale16 ? CV_16UC1 : CV_8UC1;
    return cv::Mat(grayscale.height(), grayscale.width(), type,
                   const_cast<uchar*>(grayscale.constBits()),
                   static_cast<std::size_t>(grayscale.bytesPerLine()));
}

} // namespace measurement_image

#endif // MEASUREMENTIMAGEIO_H
