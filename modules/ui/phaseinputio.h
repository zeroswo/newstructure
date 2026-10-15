#ifndef PHASEINPUTIO_H
#define PHASEINPUTIO_H

#include "threefrequencyfourstepreconstructor.h"
#include "wrappedphaseinput.h"
#include <QDir>
#include <QFile>
#include <QSaveFile>
#include <QImage>
#include <QVector>
#include <opencv2/imgcodecs.hpp>
#include <algorithm>

namespace phase_input {
using Camera = std::array<cv::Mat, 6>;
using Regions = std::array<cv::Rect, 6>;
inline int index(int direction, int frequency, int loadedCount)
{
    // With only three images, Y is absent. Use an empty preview slot instead
    // of presenting the X group as Y while dual mode awaits a complete input.
    if (loadedCount < 6 && direction == 1) return 6 + frequency;
    return (loadedCount >= 6 ? 1 - direction : 0) * 3 + frequency;
}

inline void fill(ThreeFrequencyFourStepImages& images, const Camera& left,
                 const Camera& right, int loadedCount, bool dual)
{
    images.inputKind = ThreeFrequencyInputKind::WrappedPhase;
    for (int d = 0; d < (dual ? 2 : 1); ++d)
        for (int f = 0; f < 3; ++f) {
            images.left[d][f][0] = left[index(d, f, loadedCount)];
            images.right[d][f][0] = right[index(d, f, loadedCount)];
        }
}

inline QImage preview(const cv::Mat& phase)
{
    cv::Mat gray;
    phase.convertTo(gray, CV_8U, 255.0 / wrapped_phase_input::twoPi);
    gray.setTo(0, phase != phase);
    return QImage(gray.data, gray.cols, gray.rows, static_cast<int>(gray.step),
                  QImage::Format_Grayscale8).copy();
}

inline bool calculationRegion(const Regions& regions, int loadedCount, bool dual,
                              const cv::Rect& manual, cv::Rect* output, QString* error)
{
    if (loadedCount < (dual ? 6 : 3)) {
        *error = QStringLiteral("当前模式缺少完整的三频TIFF图像。"); return false;
    }
    cv::Rect common = regions[index(0, 0, loadedCount)];
    for (int d = 0; d < (dual ? 2 : 1); ++d) for (int f = 0; f < 3; ++f)
        common &= regions[index(d, f, loadedCount)];
    if (manual.width > 0 && manual.height > 0) common &= manual;
    if (common.empty()) {
        *error = QStringLiteral("三频/双方向TIFF标记ROI与手动ROI没有共同有效矩形。"); return false;
    }
    *output = common; return true;
}

inline bool saveTiff(const cv::Mat& values, const QString& path, QString* error)
{
    try {
        std::vector<uchar> encoded;
        if (!cv::imencode(".tiff", values, encoded)) {
            *error = QStringLiteral("无法编码原始浮点TIFF。"); return false;
        }
        QSaveFile file(path);
        if (!file.open(QIODevice::WriteOnly)
            || file.write(reinterpret_cast<const char*>(encoded.data()), static_cast<qint64>(encoded.size()))
                != static_cast<qint64>(encoded.size()) || !file.commit()) {
            *error = QStringLiteral("无法保存原始TIFF：%1；%2").arg(path, file.errorString()); return false;
        }
        return true;
    } catch (const cv::Exception& exception) {
        *error = QString::fromUtf8(exception.what()); return false;
    }
}

inline bool readCamera(const QString& path, const QString& label, Camera* phases,
                       std::array<QImage, 24>* previews, std::array<QString, 24>* names,
                       int* count, int* ignored, QString* error, Regions* regions = nullptr)
{
    struct Candidate { QFileInfo file; QString key; };
    QVector<Candidate> candidates;
    for (const auto& file : QDir(path).entryInfoList(QDir::Files | QDir::Readable, QDir::Name)) {
        const QString ext = file.suffix().toLower();
        if (ext != QStringLiteral("tif") && ext != QStringLiteral("tiff")) continue;
        QString number = file.completeBaseName();
        if (number.isEmpty() || std::any_of(number.begin(), number.end(), [](QChar c) {
                return c < QLatin1Char('0') || c > QLatin1Char('9'); })) continue;
        number = number.leftJustified(3, QLatin1Char('0'));
        while (number.size() > 1 && number.startsWith(QLatin1Char('0'))) number.remove(0, 1);
        candidates.push_back({file, number});
    }
    std::sort(candidates.begin(), candidates.end(), [](const Candidate& a, const Candidate& b) {
        if (a.key.size() != b.key.size()) return a.key.size() < b.key.size();
        if (a.key != b.key) return a.key < b.key;
        return QString::compare(a.file.fileName(), b.file.fileName(), Qt::CaseInsensitive) < 0;
    });
    if (candidates.size() != 3 && candidates.size() < 6) {
        *error = QStringLiteral("%1需要 3 张或 6 张数字编号 TIFF 包裹相位；当前有 %2 张。")
            .arg(label).arg(candidates.size());
        return false;
    }
    Camera next;
    Regions nextRegions;
    std::array<QImage, 24> nextPreviews;
    std::array<QString, 24> nextNames;
    const int selected = std::min(6, candidates.size());
    try {
        for (int i = 0; i < selected; ++i) {
            QFile file(candidates[i].file.absoluteFilePath());
            if (!file.open(QIODevice::ReadOnly)) {
                *error = QStringLiteral("无法读取 %1：%2").arg(file.fileName(), file.errorString());
                return false;
            }
            const QByteArray bytes = file.readAll();
            // Decode bytes instead of a narrow Windows filename, preserving Unicode paths.
            if (!bytes.isEmpty()) next[i] = cv::imdecode(cv::Mat(1, bytes.size(), CV_8U,
                const_cast<char*>(bytes.constData())), cv::IMREAD_UNCHANGED);
            std::string reason;
            if (!wrapped_phase_input::inferRegion(next[i], &nextRegions[i], &reason)) {
                *error = QStringLiteral("%1 / %2：%3")
                    .arg(label, candidates[i].file.fileName(), QString::fromUtf8(reason.c_str()));
                return false;
            }
            if (i && next[i].size() != next[0].size()) {
                *error = QStringLiteral("%1的 TIFF 尺寸不一致：%2").arg(label, candidates[i].file.fileName());
                return false;
            }
            nextPreviews[i] = preview(next[i]);
            nextNames[i] = candidates[i].file.fileName();
        }
    } catch (const cv::Exception& exception) {
        *error = QStringLiteral("%1 TIFF 解码失败：%2").arg(label, QString::fromUtf8(exception.what()));
        return false;
    }
    *phases = std::move(next); *previews = std::move(nextPreviews); *names = std::move(nextNames);
    if (regions) *regions = nextRegions;
    *count = selected; *ignored = candidates.size() - selected;
    return true;
}
} // namespace phase_input
#endif
