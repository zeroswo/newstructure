#include "bladedatasetroi.h"
#include "measurementcloudio.h"
#include "measurementimageio.h"
#include "threefrequencyfourstepreconstructor.h"

#include <QCommandLineParser>
#include <QCoreApplication>
#include <QDateTime>
#include <QElapsedTimer>
#include <QFile>
#include <QJsonArray>
#include <QJsonDocument>
#include <QJsonObject>
#include <QTextStream>
#include <cmath>

namespace {

constexpr int kDirections = 2;
constexpr int kFrequencies = 3;
constexpr int kPhaseSteps = 4;
constexpr int kImagesPerDirection = kFrequencies * kPhaseSteps;
const QStringList kStations{QStringLiteral("A"), QStringLiteral("B"), QStringLiteral("C")};
const QStringList kTemperatures{QStringLiteral("常温"), QStringLiteral("250"), QStringLiteral("500"),
                                QStringLiteral("750"), QStringLiteral("1000")};
using StationRois = std::array<cv::Rect, 2>;
using DatasetRois = std::array<StationRois, 3>;

QString cloudName(int index)
{
    return QStringLiteral("%1.pcd").arg(index + 1, 2, 10, QLatin1Char('0'));
}

QString writeJson(const QString& path, const QJsonObject& object)
{
    QSaveFile file(path);
    const QByteArray data = QJsonDocument(object).toJson();
    if (!file.open(QIODevice::WriteOnly) || file.write(data) != data.size() || !file.commit()) {
        return QStringLiteral("%1 · %2").arg(path, file.errorString());
    }
    return {};
}

QString loadStationPoses(const QString& path, QJsonObject* poses)
{
    QFile file(path);
    if (!file.open(QIODevice::ReadOnly)) {
        return file.errorString();
    }
    *poses = QJsonDocument::fromJson(file.readAll()).object();
    const auto transforms = poses->value(QStringLiteral("transforms")).toArray();
    const auto expectedReference = QFileInfo(poses->value(QStringLiteral("reference_cloud")).toString());
    if (poses->value(QStringLiteral("schema_version")).toInt() != 1
        || poses->value(QStringLiteral("units")).toString() != QStringLiteral("mm")
        || transforms.size() != kStations.size()
        || expectedReference.completeBaseName() != QStringLiteral("01")) {
        return QStringLiteral("poses.json 须按 01/02/03 对应 A/B/C，单位 mm，以 01 为参考。");
    }
    QJsonArray converted;
    for (int index = 0; index < transforms.size(); ++index) {
        auto entry = transforms.at(index).toObject();
        const QFileInfo input(entry.value(QStringLiteral("file")).toString());
        if (input.completeBaseName() != QFileInfo(cloudName(index)).completeBaseName()
            || entry.value(QStringLiteral("matrix")).toArray().size() != 4) {
            return QStringLiteral("poses.json 中的点云顺序或矩阵无效。");
        }
        entry.insert(QStringLiteral("file"), cloudName(index));
        converted.append(entry);
    }
    poses->insert(QStringLiteral("reference_cloud"), cloudName(0));
    poses->insert(QStringLiteral("transforms"), converted);
    return {};
}

QString parseFixedRois(const QJsonObject& settings, DatasetRois& rois)
{
    if (settings.size() != kStations.size()) {
        return QStringLiteral("固定 ROI 文件须定义 A、B、C 三站。");
    }
    for (int station = 0; station < kStations.size(); ++station) {
        const auto stationRois = settings.value(kStations[station]).toObject();
        if (stationRois.size() != 2) {
            return QStringLiteral("%1 站须定义 L 和 R 的固定 ROI。").arg(kStations[station]);
        }
        for (int camera = 0; camera < 2; ++camera) {
            const QString side = camera == 0 ? QStringLiteral("L") : QStringLiteral("R");
            const auto coordinates = stationRois.value(side).toArray();
            std::array<int, 4> rect{};
            bool valid = coordinates.size() == 4;
            for (int index = 0; valid && index < 4; ++index) {
                rect[index] = coordinates[index].toInt(-1);
                valid = rect[index] >= (index < 2 ? 0 : 1);
            }
            if (!valid) {
                return QStringLiteral("%1-%2 的 ROI 须为 [x, y, 宽, 高] 的有效整数矩形。")
                    .arg(kStations[station], side);
            }
            rois[station][camera] = cv::Rect(rect[0], rect[1], rect[2], rect[3]);
        }
    }
    return {};
}

QString readStationImages(const QDir& input, ThreeFrequencyFourStepImages* images)
{
    for (const auto& side : {QStringLiteral("L"), QStringLiteral("R")}) {
        const QString path = measurement_image::findSideDirectory(input, side);
        if (path.isEmpty()) {
            return QStringLiteral("%1 缺少 %2 图像目录").arg(input.absolutePath(), side);
        }
        std::array<QImage, measurement_image::kFrameCount> decoded;
        std::array<QString, measurement_image::kFrameCount> names;
        int loaded = 0;
        int ignored = 0;
        QString error;
        if (!measurement_image::readCameraImages(path, side, &decoded, &names, &loaded, &ignored, &error)) {
            return error;
        }
        auto& camera = side == QStringLiteral("L") ? images->left : images->right;
        for (int direction = 0; direction < kDirections; ++direction) {
            const int group = threeFrequencyFourStepInputGroup(direction, true);
            for (int frequency = 0; frequency < kFrequencies; ++frequency) {
                for (int step = 0; step < kPhaseSteps; ++step) {
                    const int index = group * kImagesPerDirection + frequency * kPhaseSteps + step;
                    const auto grayscale = measurement_image::reconstructionGrayscale(decoded[index]);
                    camera[direction][frequency][step] = measurement_image::reconstructionImageView(grayscale).clone();
                }
            }
        }
    }
    return {};
}

QString reconstruct(const QDir& input, const QString& calibrationPath,
                    const ThreeFrequencyFourStepOptions& options, const StationRois& rois, const QString& output,
                    QJsonObject* report)
{
    ThreeFrequencyFourStepImages images;
    const QString imageError = readStationImages(input, &images);
    if (!imageError.isEmpty()) {
        return imageError;
    }
    const cv::Size leftSize = images.left[0][0][0].size();
    const cv::Size rightSize = images.right[0][0][0].size();
    const auto fits = [](const cv::Rect& rect, const cv::Size& size) {
        return rect.empty() || (rect.x <= size.width - rect.width && rect.y <= size.height - rect.height);
    };
    if (!fits(rois[0], leftSize) || !fits(rois[1], rightSize)) {
        return QStringLiteral("固定 ROI 超出当前相机的原图尺寸。");
    }
    images.leftRoi = rois[0];
    images.rightRoi = rois[1];
    ThreeFrequencyFourStepReconstructor reconstructor;
    ThreeFrequencyFourStepCalibrationInfo calibration;
    ThreeFrequencyFourStepResult result;
    std::string error;
    if (!reconstructor.buildCoordinateLut(leftSize, rightSize,
            QFile::encodeName(calibrationPath).constData(), &error, &calibration)
        || !reconstructor.reconstruct(images, options, &result, &error)) {
        return QString::fromUtf8(error.c_str());
    }
    std::vector<ThreeFrequencyFourStepPoint> points;
    if (result.pointCloudCount && !reconstructor.downloadPointCloud(&points, &error)) {
        return QString::fromUtf8(error.c_str());
    }
    const auto& r = calibration.leftRectificationRotation;
    for (auto& point : points) {
        const auto p = point;
        // Undo R1 so the physical left-camera poses apply directly to these coordinates.
        point = {static_cast<float>(r[0] * p.x + r[3] * p.y + r[6] * p.z),
                 static_cast<float>(r[1] * p.x + r[4] * p.y + r[7] * p.z),
                 static_cast<float>(r[2] * p.x + r[5] * p.y + r[8] * p.z)};
    }
    report->insert(QStringLiteral("points"), static_cast<double>(points.size()));
    report->insert(QStringLiteral("coarse_matches"), static_cast<double>(result.coarseMatchedCount));
    const auto& stages = result.refractiveDiagnostics;
    report->insert(QStringLiteral("output_by_stage"), QJsonObject{
        {QStringLiteral("coarse"), static_cast<double>(stages[9] - stages[3])},
        {QStringLiteral("ray"), static_cast<double>(stages[3] - stages[6])},
        {QStringLiteral("symmetric"), static_cast<double>(stages[6])}
    });
    report->insert(QStringLiteral("coarse_candidate_review"), QJsonObject{
        {QStringLiteral("retried"), static_cast<double>(stages[kCoarseCandidateRetries])},
        {QStringLiteral("replaced"), static_cast<double>(stages[kCoarseCandidateReplacements])},
        {QStringLiteral("rescued"), static_cast<double>(stages[kCoarseCandidateRescues])}
    });
    report->insert(QStringLiteral("left_roi"), QJsonArray{result.leftOriginX, result.leftOriginY,
                   result.width, result.height});
    report->insert(QStringLiteral("right_roi"), QJsonArray{result.rightOriginX, result.rightOriginY,
                   result.rightWidth, result.rightHeight});
    return measurement_cloud::writePcd(output, points);
}

QJsonObject effectiveSettings(const ThreeFrequencyFourStepOptions& options)
{
    const auto& x = options.directions[0];
    const auto& lm = options.refractiveOptimization;
    return {
        {QStringLiteral("method"), QStringLiteral("StagedRefractiveLM")},
        {QStringLiteral("fringe_periods_xy"), QJsonArray{x.fringePeriods[0], x.fringePeriods[1], x.fringePeriods[2]}},
        {QStringLiteral("projector_search_radius_xy_px"), lm.enableQualityGates
            ? QJsonValue(QJsonArray{options.projectorCoordinateSearchRadiusPixels[0],
                                    options.projectorCoordinateSearchRadiusPixels[1]})
            : QJsonValue(QJsonValue::Null)},
        {QStringLiteral("reject_inconsistent_order"), x.rejectInconsistentMiddleFrequencyOrder},
        {QStringLiteral("heterodyne_residual_rad"), x.enableHeterodyneResidualRejection
            ? QJsonValue(x.maximumHeterodyneResidualRadians) : QJsonValue(QJsonValue::Null)},
        {QStringLiteral("initial_roi"), QStringLiteral("full_image")},
        {QStringLiteral("automatic_roi"), x.enableModulationRegionSelection},
        {QStringLiteral("modulation_threshold_xy"), x.modulationRegionThreshold},
        {QStringLiteral("minimum_component_relative_size"), x.minimumComponentRelativeSize},
        {QStringLiteral("phase_enhancement"), options.phaseEnhancement.enableSwt},
        {QStringLiteral("swt"), options.phaseEnhancement.enableSwt
            ? QJsonValue(QJsonObject{
                {QStringLiteral("wavelet"), QStringLiteral("Sym4")},
                {QStringLiteral("levels"), options.phaseEnhancement.swtLevels},
                {QStringLiteral("strength"), options.phaseEnhancement.swtStrength},
                {QStringLiteral("input"), QStringLiteral("raw_components")},
                {QStringLiteral("noise_estimation"), QStringLiteral("global")}
            }) : QJsonValue(QJsonValue::Null)},
        {QStringLiteral("ror"), false},
        {QStringLiteral("reciprocal_check"), lm.reciprocalCheck},
        {QStringLiteral("coarse_alternatives"), lm.enableQualityGates && lm.tryCoarseAlternatives},
        {QStringLiteral("limit_output_depth"), lm.enableQualityGates},
        {QStringLiteral("reject_near_parallel_rays"), lm.enableQualityGates},
        {QStringLiteral("reciprocal_radius_px"), lm.reciprocalRadiusPixels},
        {QStringLiteral("lm"), QJsonObject{
            {QStringLiteral("maximum_iterations"), lm.maximumIterations},
            {QStringLiteral("initial_damping"), lm.initialDamping},
            {QStringLiteral("difference_step_mm"), lm.differenceStep},
            {QStringLiteral("maximum_step_mm"), lm.maximumStep},
            {QStringLiteral("step_tolerance_mm"), lm.stepTolerance},
            {QStringLiteral("initial_search_radius_mm"), lm.initialSearchRadius},
            {QStringLiteral("initial_search_samples"), lm.initialSearchSamples}
        }}
    };
}

} // namespace

int main(int argc, char** argv)
{
    QCoreApplication application(argc, argv);
    QCommandLineParser parser;
    parser.setApplicationDescription(QStringLiteral("使用三阶段折射三角化批量重建 A/B/C 各温度点云"));
    parser.addHelpOption();
    const QCommandLineOption fullFrame(QStringLiteral("full-frame"),
        QStringLiteral("关闭调制度自动 ROI，直接在整图上计算。"));
    parser.addOption(fullFrame);
    const QCommandLineOption fixedRoi(QStringLiteral("roi-file"),
        QStringLiteral("固定手动 ROI 文件。支持按温度定义，或为所有工况指定同一套 ROI。"),
        QStringLiteral("json"));
    parser.addOption(fixedRoi);
    const QCommandLineOption overwrite(QStringLiteral("overwrite"),
        QStringLiteral("允许原地更新已有的 01/02/03.pcd 和 run.json。"));
    parser.addOption(overwrite);
    const QCommandLineOption noGates(QStringLiteral("no-gates"),
        QStringLiteral("关闭质量筛选，双相位粗匹配使用无距离上限的最近邻。可与固定 ROI 同用。"));
    parser.addOption(noGates);
    const QCommandLineOption singleCandidate(QStringLiteral("single-candidate"),
        QStringLiteral("只细化相位代价最低的粗匹配，用于对照。"));
    parser.addOption(singleCandidate);
    const QCommandLineOption swtStrength(QStringLiteral("swt-strength"),
        QStringLiteral("设置 Sym4 平稳小波去噪强度，0 关闭。"), QStringLiteral("alpha"));
    parser.addOption(swtStrength);
    const QCommandLineOption heterodyneResidual(QStringLiteral("heterodyne-residual"),
        QStringLiteral("设定三频外差的最大圆周相位残差。"), QStringLiteral("radians"));
    parser.addOption(heterodyneResidual);
    parser.addPositionalArgument(QStringLiteral("dataset"), QStringLiteral("包含 A、B、C 的数据目录"));
    parser.addPositionalArgument(QStringLiteral("output"), QStringLiteral("新建的结果目录"));
    parser.addPositionalArgument(QStringLiteral("poses"), QStringLiteral("A/B/C 物理左相机位姿文件"),
                                 QStringLiteral("[poses]"));
    parser.process(application);
    const auto args = parser.positionalArguments();
    if (args.size() < 2 || args.size() > 3) {
        parser.showHelp(2);
    }
    QTextStream log(stdout);
    log.setCodec("UTF-8");
    if (parser.isSet(fullFrame) && parser.isSet(fixedRoi)) {
        log << QStringLiteral("--full-frame 和 --roi-file 只能选一个。") << Qt::endl;
        return 2;
    }
    ThreeFrequencyFourStepOptions options;
    const bool gateFree = parser.isSet(noGates);
    bool swtValid = true;
    bool residualValid = true;
    const double alpha = parser.isSet(swtStrength) ? parser.value(swtStrength).toDouble(&swtValid)
        : (options.phaseEnhancement.enableSwt && !gateFree ? options.phaseEnhancement.swtStrength : 0.0);
    const double residual = parser.isSet(heterodyneResidual)
        ? parser.value(heterodyneResidual).toDouble(&residualValid)
        : options.directions[0].maximumHeterodyneResidualRadians;
    if (!swtValid || !std::isfinite(alpha) || alpha < 0 || alpha > kMaximumSwtThresholdMultiplier
        || !residualValid || !std::isfinite(residual) || residual <= 0 || residual > std::acos(-1.0)
        || (gateFree && parser.isSet(heterodyneResidual))) {
        log << QStringLiteral("SWT 强度或外差残差无效。--no-gates 不能与 --heterodyne-residual 同用。") << Qt::endl;
        return 2;
    }
    const QDir dataset(args[0]);
    std::array<DatasetRois, 5> rois{};
    QJsonObject roiSettings;
    const bool explicitRoi = parser.isSet(fixedRoi);
    const bool defaultBladeRoi = !gateFree && !parser.isSet(fullFrame)
        && blade_dataset::isDatasetDirectory(dataset);
    if (explicitRoi) {
        QFile file(parser.value(fixedRoi));
        if (!file.open(QIODevice::ReadOnly)) {
            log << file.errorString() << Qt::endl;
            return 2;
        }
        roiSettings = QJsonDocument::fromJson(file.readAll()).object();
    } else if (defaultBladeRoi) {
        roiSettings = blade_dataset::roiSettings();
    }
    const bool fixedByTemperature = (explicitRoi || defaultBladeRoi) && !roiSettings.contains(QStringLiteral("A"));
    if (fixedByTemperature) {
        if (roiSettings.size() != kTemperatures.size()) {
            log << QStringLiteral("按温度定义 ROI 时须包含常温、250、500、750 和 1000。") << Qt::endl;
            return 2;
        }
        for (int index = 0; index < kTemperatures.size(); ++index) {
            const auto& temperature = kTemperatures[index];
            const QString error = parseFixedRois(roiSettings.value(temperature).toObject(), rois[index]);
            if (!error.isEmpty()) {
                log << temperature << QStringLiteral(" · ") << error << Qt::endl;
                return 2;
            }
        }
    } else if (explicitRoi || defaultBladeRoi) {
        DatasetRois shared{};
        const QString error = parseFixedRois(roiSettings, shared);
        if (!error.isEmpty()) {
            log << error << Qt::endl;
            return 2;
        }
        rois.fill(shared);
    }
    QJsonObject poses;
    if (args.size() == 3) {
        const QString error = loadStationPoses(args[2], &poses);
        if (!error.isEmpty()) {
            log << error << Qt::endl;
            return 2;
        }
    }
    const QDir root(args[1]);
    if (!dataset.exists() || (!parser.isSet(overwrite) && QFileInfo::exists(root.absolutePath()))
        || !QDir().mkpath(root.absolutePath())) {
        log << QStringLiteral("数据目录无效、结果目录已存在且未指定 --overwrite，或无法创建结果目录。") << Qt::endl;
        return 2;
    }

    options.retainMatchDiagnostics = false;
    options.phaseEnhancement.enableSwt = alpha > 0;
    if (options.phaseEnhancement.enableSwt) {
        options.phaseEnhancement.swtStrength = alpha;
    }
    options.refractiveOptimization.enableQualityGates = !gateFree;
    options.refractiveOptimization.tryCoarseAlternatives = !parser.isSet(singleCandidate);
    for (auto& direction : options.directions) {
        direction.enableModulationRegionSelection = !gateFree && !parser.isSet(fullFrame) && roiSettings.isEmpty();
        direction.rejectInconsistentMiddleFrequencyOrder = !gateFree;
        direction.enableHeterodyneResidualRejection = !gateFree;
        direction.maximumHeterodyneResidualRadians = residual;
    }
    QJsonObject settings = effectiveSettings(options);
    if (!roiSettings.isEmpty()) {
        settings.insert(QStringLiteral("initial_roi"), fixedByTemperature
            ? QStringLiteral("fixed_per_temperature_and_camera") : QStringLiteral("fixed_per_camera"));
        settings.insert(fixedByTemperature ? QStringLiteral("fixed_roi_by_temperature")
                                           : QStringLiteral("fixed_roi_by_station"), roiSettings);
    }
    QJsonObject run{
        {QStringLiteral("status"), QStringLiteral("running")},
        {QStringLiteral("dataset"), dataset.absolutePath()},
        {QStringLiteral("coordinate_frame"), QStringLiteral("each station's physical left camera")},
        {QStringLiteral("units"), QStringLiteral("mm")},
        {QStringLiteral("settings"), settings}
    };
    if (!poses.isEmpty()) {
        run.insert(QStringLiteral("poses_source"), QFileInfo(args[2]).absoluteFilePath());
        run.insert(QStringLiteral("poses_file"), QStringLiteral("poses.json"));
        const QString error = writeJson(root.filePath(QStringLiteral("poses.json")), poses);
        if (!error.isEmpty()) {
            log << error << Qt::endl;
            return 2;
        }
    } else if (QFileInfo::exists(root.filePath(QStringLiteral("poses.json")))) {
        run.insert(QStringLiteral("poses_file"), QStringLiteral("poses.json"));
    }
    const QString recordPath = root.filePath(QStringLiteral("run.json"));
    QJsonArray cases;
    int failures = 0;
    for (int temperatureIndex = 0; temperatureIndex < kTemperatures.size(); ++temperatureIndex) {
        const auto& temperature = kTemperatures[temperatureIndex];
        if (!root.mkpath(temperature)) {
            log << QStringLiteral("无法创建工况目录 ") << temperature << Qt::endl;
            return 2;
        }
        const QDir group(root.filePath(temperature));
        for (int index = 0; index < kStations.size(); ++index) {
            const auto& station = kStations[index];
            const QDir view(dataset.filePath(station));
            const QDir input(view.filePath(QStringLiteral("patterns_refraction-") + temperature));
            const QString calibration = view.filePath(QStringLiteral("calibrate/glass_cal_JT.xml"));
            const QString filename = cloudName(index);
            QJsonObject item{{QStringLiteral("temperature"), temperature}, {QStringLiteral("station"), station},
                             {QStringLiteral("file"), temperature + QLatin1Char('/') + filename},
                             {QStringLiteral("input"), input.absolutePath()}, {QStringLiteral("calibration"), calibration}};
            run.insert(QStringLiteral("active_case"), QJsonObject{
                {QStringLiteral("temperature"), temperature},
                {QStringLiteral("station"), station},
                {QStringLiteral("started_at"), QDateTime::currentDateTimeUtc().toString(Qt::ISODateWithMs)}
            });
            run.insert(QStringLiteral("cases"), cases);
            const QString startError = writeJson(recordPath, run);
            if (!startError.isEmpty()) {
                log << startError << Qt::endl;
                return 2;
            }
            log << QStringLiteral("正在重建 ") << temperature << ' ' << station << Qt::endl;
            QElapsedTimer timer;
            timer.start();
            QString error;
            try {
                error = reconstruct(input, calibration, options, rois[temperatureIndex][index], group.filePath(filename), &item);
            } catch (const std::exception& failure) {
                error = QString::fromUtf8(failure.what());
            }
            item.insert(QStringLiteral("elapsed_ms"), static_cast<double>(timer.elapsed()));
            const double count = item.value(QStringLiteral("points")).toDouble();
            if (!error.isEmpty()) {
                ++failures;
                item.insert(QStringLiteral("status"), QStringLiteral("failed"));
                item.insert(QStringLiteral("error"), error);
                log << error << Qt::endl;
            } else {
                item.insert(QStringLiteral("status"), count ? QStringLiteral("complete") : QStringLiteral("empty"));
                log << QStringLiteral("点数 ") << static_cast<qulonglong>(count) << Qt::endl;
            }
            cases.append(item);
            run.remove(QStringLiteral("active_case"));
            run.insert(QStringLiteral("cases"), cases);
            const QString recordError = writeJson(recordPath, run);
            if (!recordError.isEmpty()) {
                log << recordError << Qt::endl;
                return 2;
            }
        }
    }
    run.insert(QStringLiteral("status"), failures ? QStringLiteral("completed_with_errors") : QStringLiteral("complete"));
    const QString error = writeJson(recordPath, run);
    if (!error.isEmpty()) {
        log << error << Qt::endl;
        return 2;
    }
    return failures ? 1 : 0;
}
