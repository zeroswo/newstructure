#include "pointcloudstitchio.h"

#include "measurementimageio.h"
#include "pointcloudstitch.h"

#include <Eigen/LU>
#include <QDir>
#include <QFile>
#include <QJsonArray>
#include <QJsonDocument>
#include <QJsonObject>
#include <QSet>
#include <QtEndian>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <optional>

namespace {

using pointcloud_stitch::Points;
constexpr char kStitchedOutputComment[] = "comment StructureLight stitched-ply-output 1";

struct PointLayout {
    qint64 count = -1;
    bool binary = false;
    int stride = 0;
    int columns = 0;
    struct Axis { int byteOffset = -1; int bytes = 0; int column = -1; };
    std::array<Axis, 3> xyz{};
};

QString parsePcd(QFile& file, PointLayout& layout)
{
    QMap<QByteArray, QList<QByteArray>> fields;
    for (int row = 0; row < 32 && !file.atEnd(); ++row) {
        const auto line = file.readLine(2048).simplified();
        if (line.isEmpty() || line.startsWith('#')) {
            continue;
        }
        auto parts = line.split(' ');
        const auto key = parts.takeFirst();
        fields.insert(key, parts);
        if (key == "DATA") {
            break;
        }
    }
    if (fields.value("FIELDS") != QList<QByteArray>{"x", "y", "z"}
        || fields.value("SIZE") != QList<QByteArray>{"4", "4", "4"}
        || fields.value("TYPE") != QList<QByteArray>{"F", "F", "F"}
        || fields.value("COUNT", {"1", "1", "1"}) != QList<QByteArray>{"1", "1", "1"}) {
        return QObject::tr("PCD 须包含 float32 XYZ 三列。");
    }
    bool valid = false;
    const auto count = fields.value("POINTS");
    layout.count = count.value(0).toLongLong(&valid);
    if (count.size() != 1 || !valid || layout.count < 0) {
        return QObject::tr("PCD 点数无效。");
    }
    const auto encoding = fields.value("DATA");
    if (encoding != QList<QByteArray>{"binary"} && encoding != QList<QByteArray>{"ascii"}) {
        return QObject::tr("PCD 须使用 ASCII 或 binary 编码。");
    }
    layout.binary = encoding.front() == "binary";
    layout.stride = 12;
    layout.columns = 3;
    for (int axis = 0; axis < 3; ++axis) {
        layout.xyz[axis] = {4 * axis, 4, axis};
    }
    return {};
}

int plySize(const QByteArray& type)
{
    if (type == "char" || type == "uchar" || type == "int8" || type == "uint8") return 1;
    if (type == "short" || type == "ushort" || type == "int16" || type == "uint16") return 2;
    if (type == "int" || type == "uint" || type == "int32" || type == "uint32"
        || type == "float" || type == "float32") return 4;
    if (type == "double" || type == "float64") return 8;
    return 0;
}

QString parsePly(QFile& file, PointLayout& layout)
{
    if (file.readLine(128).trimmed() != "ply") {
        return QObject::tr("PLY 文件头无效。");
    }
    const auto format = file.readLine(128).simplified();
    layout.binary = format == "format binary_little_endian 1.0";
    if (!layout.binary && format != "format ascii 1.0") {
        return QObject::tr("PLY 须使用 ASCII 或小端二进制编码。");
    }
    const std::array<QByteArray, 3> axes{"x", "y", "z"};
    for (int row = 0; row < 128 && !file.atEnd(); ++row) {
        const auto parts = file.readLine(2048).simplified().split(' ');
        if (parts.front() == "end_header") {
            if (layout.count >= 0 && std::all_of(layout.xyz.begin(), layout.xyz.end(),
                    [](const PointLayout::Axis& axis) { return axis.column >= 0; })) {
                return {};
            }
            break;
        }
        if (parts.front() == "element") {
            bool valid = false;
            const qint64 count = parts.value(2).toLongLong(&valid);
            if (parts.size() != 3 || parts[1] != "vertex" || layout.count >= 0 || !valid || count < 0) {
                return QObject::tr("PLY 须为仅含顶点的点云文件。");
            }
            layout.count = count;
        } else if (parts.front() == "property") {
            const auto type = parts.value(1);
            const int bytes = plySize(type);
            if (layout.count < 0 || parts.size() != 3 || !bytes) {
                return QObject::tr("PLY 顶点属性无效。");
            }
            const auto axis = std::find(axes.begin(), axes.end(), parts[2]);
            if (axis != axes.end()) {
                auto& field = layout.xyz[axis - axes.begin()];
                const bool floating = type == "float" || type == "float32" || type == "double" || type == "float64";
                if (field.column >= 0 || (layout.binary && !floating)) {
                    return QObject::tr("PLY 的 XYZ 字段须唯一，二进制坐标须为浮点数。");
                }
                field = {layout.stride, bytes, layout.columns};
            }
            layout.stride += bytes;
            ++layout.columns;
        }
    }
    return QObject::tr("PLY 缺少有效的 XYZ 顶点字段或结束标志。");
}

template<typename Floating, typename Bits>
double readLittleEndian(const char* data)
{
    const Bits bits = qFromLittleEndian<Bits>(data);
    Floating value;
    std::memcpy(&value, &bits, sizeof(value));
    return static_cast<double>(value);
}

QString readPoints(const QString& path, Points& points)
{
    QFile file(path);
    if (!file.open(QIODevice::ReadOnly)) {
        return file.errorString();
    }
    PointLayout layout;
    const QString error = path.endsWith(QStringLiteral(".pcd"), Qt::CaseInsensitive)
        ? parsePcd(file, layout) : parsePly(file, layout);
    if (!error.isEmpty()) {
        return error;
    }
    const qint64 payload = file.size() - file.pos();
    if (layout.count > payload || (layout.binary && (payload / layout.stride != layout.count
                                                     || payload % layout.stride != 0))) {
        return QObject::tr("点数与数据长度不匹配。");
    }
    points.reserve(static_cast<std::size_t>(layout.count));
    if (layout.binary) {
        while (points.size() < static_cast<std::size_t>(layout.count)) {
            const qint64 rows = std::min<qint64>(4096, layout.count - static_cast<qint64>(points.size()));
            const auto data = file.read(rows * layout.stride);
            if (data.size() != rows * layout.stride) {
                return QObject::tr("点云数据读取不完整。");
            }
            for (qint64 row = 0; row < rows; ++row) {
                Eigen::Vector3d point;
                for (int axis = 0; axis < 3; ++axis) {
                    const auto& field = layout.xyz[axis];
                    const char* value = data.constData() + row * layout.stride + field.byteOffset;
                    point[axis] = field.bytes == 4 ? readLittleEndian<float, quint32>(value)
                                                   : readLittleEndian<double, quint64>(value);
                }
                points.push_back(point);
            }
        }
    } else {
        while (!file.atEnd()) {
            const auto line = file.readLine().simplified();
            if (line.isEmpty() || line.startsWith('#')) {
                continue;
            }
            const auto values = line.split(' ');
            if (values.size() != layout.columns || points.size() >= static_cast<std::size_t>(layout.count)) {
                return QObject::tr("点数或坐标列数不匹配。");
            }
            Eigen::Vector3d point;
            for (int axis = 0; axis < 3; ++axis) {
                bool valid = false;
                point[axis] = values.at(layout.xyz[axis].column).toDouble(&valid);
                if (!valid) {
                    return QObject::tr("点坐标须为数值。");
                }
            }
            points.push_back(point);
        }
    }
    if (points.size() != static_cast<std::size_t>(layout.count)) {
        return QObject::tr("点数与头部声明不匹配。");
    }
    return {};
}

QString readPoses(const QJsonObject& object, const QFileInfoList& files, QString& reference,
                  std::vector<Eigen::Matrix4d>& poses)
{
    const auto transforms = object.value(QStringLiteral("transforms")).toArray();
    const auto units = object.value(QStringLiteral("units")).toString();
    reference = object.value(QStringLiteral("reference_cloud")).toString();
    if (object.size() != 4 || object.value(QStringLiteral("schema_version")).toDouble() != 1.0
        || units != QStringLiteral("mm") || transforms.size() != files.size()) {
        return QObject::tr("poses.json 须使用版本 1、毫米单位，并按读取顺序提供每份点云的矩阵。");
    }
    bool foundReference = false;
    for (int index = 0; index < files.size(); ++index) {
        const auto entry = transforms[index].toObject();
        const QString name = files[index].fileName();
        const auto matrix = entry.value(QStringLiteral("matrix")).toArray();
        if (entry.size() != 2 || entry.value(QStringLiteral("file")).toString() != name) {
            return QObject::tr("第 %1 条变换应对应 %2。").arg(index + 1).arg(name);
        }
        Eigen::Matrix4d pose;
        if (matrix.size() != 4) {
            return QObject::tr("%1 的矩阵须为 4×4。").arg(name);
        }
        for (int row = 0; row < 4; ++row) {
            const auto values = matrix.at(row).toArray();
            if (values.size() != 4) {
                return QObject::tr("%1 的矩阵须为 4×4。").arg(name);
            }
            for (int column = 0; column < 4; ++column) {
                pose(row, column) = values.at(column).toDouble(std::numeric_limits<double>::quiet_NaN());
            }
        }
        const Eigen::Matrix3d rotation = pose.topLeftCorner<3, 3>();
        if (!pose.allFinite() || (rotation.transpose() * rotation - Eigen::Matrix3d::Identity()).cwiseAbs().maxCoeff() > 1e-6
            || std::abs(rotation.determinant() - 1.0) > 1e-6
            || (pose.row(3) - Eigen::RowVector4d(0, 0, 0, 1)).cwiseAbs().maxCoeff() > 1e-7) {
            return QObject::tr("%1 的矩阵须为有限的刚体齐次变换。").arg(name);
        }
        if (name == reference) {
            foundReference = true;
            if ((pose - Eigen::Matrix4d::Identity()).cwiseAbs().maxCoeff() > 1e-9) {
                return QObject::tr("参考点云 %1 须使用单位矩阵。").arg(name);
            }
        }
        poses.push_back(pose);
    }
    return foundReference ? QString{} : QObject::tr("reference_cloud 须对应目录中的点云文件。");
}

bool isStitchedOutput(const QString& path)
{
    QFile file(path);
    return file.open(QIODevice::ReadOnly) && file.readLine(128).trimmed() == "ply"
        && file.readLine(128).trimmed() == "format binary_little_endian 1.0"
        && file.readLine(128).trimmed() == kStitchedOutputComment;
}

QString writePoints(const QString& path, const Points& points)
{
    if (!QDir().mkpath(QFileInfo(path).absolutePath())) {
        return QObject::tr("无法创建输出目录。");
    }
    QFile file(path);
    if (!file.open(QIODevice::WriteOnly | QIODevice::NewOnly)) {
        return QObject::tr("无法创建输出 PLY。%1").arg(file.errorString());
    }
    const QByteArray header = QByteArrayLiteral("ply\nformat binary_little_endian 1.0\n")
        + kStitchedOutputComment + "\nelement vertex "
        + QByteArray::number(static_cast<qulonglong>(points.size()))
        + "\nproperty float x\nproperty float y\nproperty float z\nend_header\n";
    bool ok = file.write(header) == header.size();
    QByteArray chunk(4096 * 12, Qt::Uninitialized);
    for (std::size_t start = 0; ok && start < points.size(); start += 4096) {
        const std::size_t count = std::min<std::size_t>(4096, points.size() - start);
        for (std::size_t i = 0; i < count; ++i) {
            for (int axis = 0; axis < 3; ++axis) {
                const float value = static_cast<float>(points[start + i][axis]);
                quint32 bits;
                std::memcpy(&bits, &value, sizeof(bits));
                qToLittleEndian(bits, chunk.data() + i * 12 + axis * 4);
            }
        }
        const auto bytes = static_cast<qint64>(count * 12);
        ok = file.write(chunk.constData(), bytes) == bytes;
    }
    if (!ok || !file.flush()) {
        const QString error = file.errorString();
        file.close();
        file.remove();
        return QObject::tr("写入 PLY 失败。%1").arg(error);
    }
    return {};
}

} // namespace

QString stitchPointClouds(const PointCloudStitchRequest& request, PointCloudStitchResult& result,
                         const std::function<void(int, int, const QString&)>& progress)
{
    const QFileInfo output(request.output);
    if (output.exists()) {
        return QObject::tr("输出文件已存在，请选择另一个路径。");
    }
    if (request.resample && (!std::isfinite(request.voxelMm) || request.voxelMm <= 0.0)) {
        return QObject::tr("体素边长须为有限正数。");
    }
    QFile poseFile(request.poses);
    if (!poseFile.open(QIODevice::ReadOnly)) {
        return poseFile.errorString();
    }
    const auto manifest = QJsonDocument::fromJson(poseFile.readAll()).object();
    QSet<QString> poseFiles;
    for (const auto& entry : manifest.value(QStringLiteral("transforms")).toArray()) {
        poseFiles.insert(entry.toObject().value(QStringLiteral("file")).toString());
    }
    QFileInfoList files;
    for (const auto& file : QDir(request.source).entryInfoList(QDir::Files | QDir::Hidden)) {
        const auto extension = file.suffix().toLower();
        if (extension != QStringLiteral("pcd") && extension != QStringLiteral("ply")) {
            continue;
        }
        if (extension == QStringLiteral("ply") && !poseFiles.contains(file.fileName())
            && isStitchedOutput(file.absoluteFilePath())) {
            continue;
        }
        if (!measurement_image::isAsciiNumber(file.completeBaseName())) {
            return QObject::tr("点云文件名须为数字编号。%1").arg(file.fileName());
        }
        files.append(file);
    }
    if (files.size() < 2) {
        return QObject::tr("至少需要两份编号的 PLY 或 PCD 文件。");
    }
    std::sort(files.begin(), files.end(), [](const QFileInfo& a, const QFileInfo& b) {
        return measurement_image::candidateLessThan(
            {a.fileName(), {}, measurement_image::numericSortKey(a.completeBaseName())},
            {b.fileName(), {}, measurement_image::numericSortKey(b.completeBaseName())});
    });
    std::vector<Eigen::Matrix4d> poses;
    const QString poseError = readPoses(manifest, files, result.reference, poses);
    if (!poseError.isEmpty()) {
        return poseError;
    }
    std::vector<Points> aligned;
    aligned.reserve(files.size());
    std::optional<std::size_t> referenceIndex;
    for (int index = 0; index < files.size(); ++index) {
        const auto& file = files[index];
        progress(index, files.size(), QObject::tr("正在读取并对齐 %1").arg(file.fileName()));
        Points points;
        const QString error = readPoints(file.absoluteFilePath(), points);
        if (!error.isEmpty()) {
            return QObject::tr("%1 · %2").arg(file.fileName(), error);
        }
        if (points.empty()) {
            result.emptyFiles.append(file.fileName());
            continue;
        }
        for (auto& point : points) {
            point = (poses[index].topLeftCorner<3, 3>() * point + poses[index].topRightCorner<3, 1>()).eval();
            if (!point.allFinite() || point.cwiseAbs().maxCoeff() > std::numeric_limits<float>::max()) {
                return QObject::tr("%1 含无效坐标或变换后坐标超出范围。").arg(file.fileName());
            }
        }
        if (file.fileName() == result.reference) {
            referenceIndex = aligned.size();
        }
        result.inputPoints += points.size();
        aligned.push_back(std::move(points));
    }
    if (aligned.size() < 2) {
        return QObject::tr("有效点云不足两份。空文件 %1").arg(result.emptyFiles.join(QStringLiteral("、")));
    }
    result.alignedViews = aligned.size();
    result.icpRan = request.icp && referenceIndex.has_value();
    if (result.icpRan) {
        progress(0, 0, QObject::tr("正在对重叠区执行 ICP 精拼…"));
        result.icpAccepted = pointcloud_stitch::refine(aligned, *referenceIndex);
    }
    pointcloud_stitch::Fusion fused;
    if (request.resample) {
        progress(0, 0, QObject::tr("正在重采样并保存 PLY…"));
        fused = pointcloud_stitch::fuse(aligned, request.voxelMm);
    } else {
        progress(0, 0, QObject::tr("正在保存全部已对齐的点…"));
        fused.points.reserve(result.inputPoints);
        for (const auto& cloud : aligned) {
            fused.points.insert(fused.points.end(), cloud.begin(), cloud.end());
        }
    }
    const QString writeError = writePoints(request.output, fused.points);
    if (!writeError.isEmpty()) {
        return writeError;
    }
    result.outputPoints = fused.points.size();
    result.sharedVoxels = fused.sharedVoxels;
    constexpr std::size_t kMaxPreviewPoints = 100'000;
    const std::size_t previewCount = std::min(fused.points.size(), kMaxPreviewPoints);
    result.preview.reserve(previewCount);
    for (std::size_t index = 0; index < previewCount; ++index) {
        const auto& point = fused.points[index * fused.points.size() / previewCount];
        result.preview.emplace_back(static_cast<float>(point.x()), static_cast<float>(point.y()),
                                    static_cast<float>(point.z()));
    }
    return {};
}
