#include "developertestpage.h"
#include "calibrationroi.h"
#include "phaseinputio.h"
#include "phaseenhancementeditor.h"
#include "refractiveoptimizationeditor.h"
#include "responsivepanels.h"
#include "measurementpagestyle.h"
#include "measurementparameterstack.h"

#include "imageview.h"
#include "threefrequencyfourstepreconstructor.h"
#include "modulationregionselector.h"
#include "phaseautotuning.h"
#include "imagefftdialog.h"

#include <opencv2/imgcodecs.hpp>

#include <QDateTime>
#include <QListWidget>
#include <QStackedWidget>
#include <QTextEdit>
#include <QCheckBox>
#include <QColor>
#include <QComboBox>
#include <QDir>
#include <QDoubleSpinBox>
#include <QFileDialog>
#include <QFileInfo>
#include <QFileInfoList>
#include <QFormLayout>
#include <QFrame>
#include <QGridLayout>
#include <QGroupBox>
#include <QHBoxLayout>
#include <QImageReader>
#include <QJsonDocument>
#include <QJsonObject>
#include <QJsonArray>
#include <QLabel>
#include <QLineEdit>
#include <QMessageBox>
#include <QPushButton>
#include <QSaveFile>
#include <QScrollArea>
#include <QSignalBlocker>
#include <QSpinBox>
#include <QThread>
#include <QVBoxLayout>
#include <QVector>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numeric>
#include <utility>

namespace {

constexpr int kImageCountPerDirection = 12;
constexpr int kMaximumImageCount = 24;
constexpr int kFrequencyCount = 3;
constexpr int kPhaseStepCount = 4;
constexpr std::array<int, kFrequencyCount> kDefaultFringePeriods{{24, 26, 28}};
const std::array<QRgb, 3> kModulationBandColors{{qRgb(220, 53, 69), qRgb(255, 193, 7), qRgb(25, 135, 84)}};

struct ImageFileCandidate
{
    QString fileName;
    QString filePath;
    QString numericSortKey;
};

bool isAsciiNumber(const QString& text)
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

QString numericSortKey(QString number)
{
    number = number.leftJustified(3, QLatin1Char('0'));
    while (number.size() > 1 && number.startsWith(QLatin1Char('0'))) {
        number.remove(0, 1);
    }
    return number;
}

bool candidateLessThan(const ImageFileCandidate& left,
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

QString findSideDirectory(const QDir& rootDirectory, const QString& sideName)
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

bool readCameraImages(const QString& directoryPath,
                      const QString& cameraName,
                      std::array<QImage, kMaximumImageCount>* images,
                      std::array<QString, kMaximumImageCount>* fileNames,
                      int* loadedImageCount,
                      QString* errorMessage)
{
    const QDir directory(directoryPath);
    QVector<ImageFileCandidate> candidates;
    const QFileInfoList files = directory.entryInfoList(
        QDir::Files | QDir::Readable, QDir::Name);
    for (const QFileInfo& file : files) {
        if (file.suffix().compare(QStringLiteral("bmp"), Qt::CaseInsensitive) != 0
            || !isAsciiNumber(file.completeBaseName())) {
            continue;
        }
        candidates.push_back({file.fileName(), file.absoluteFilePath(),
                              numericSortKey(file.completeBaseName())});
    }
    std::sort(candidates.begin(), candidates.end(), candidateLessThan);
    if (candidates.size() < kMaximumImageCount) {
        *errorMessage = QStringLiteral("%1目录中只有 %2 张有效的数字编号 BMP 图像，双相位需要 24 张（先Y后X）。")
                            .arg(cameraName)
                            .arg(candidates.size());
        return false;
    }

    *loadedImageCount = std::min(candidates.size(), kMaximumImageCount);
    QSize expectedSize;
    for (int index = 0; index < *loadedImageCount; ++index) {
        QImageReader reader(candidates[index].filePath);
        reader.setAutoTransform(true);
        const QImage image = reader.read();
        if (image.isNull()) {
            *errorMessage = QStringLiteral("无法读取%1图像 %2：%3")
                                .arg(cameraName,
                                     candidates[index].fileName,
                                     reader.errorString());
            return false;
        }
        if (!expectedSize.isValid()) {
            expectedSize = image.size();
        } else if (image.size() != expectedSize) {
            *errorMessage = QStringLiteral("%1图像尺寸不一致：%2 的尺寸为 %3 × %4。")
                                .arg(cameraName, candidates[index].fileName)
                                .arg(image.width())
                                .arg(image.height());
            return false;
        }
        (*images)[index] = image;
        (*fileNames)[index] = candidates[index].fileName;
    }
    return true;
}

cv::Mat copyToOpenCvGrayscale(const QImage& image)
{
    QImage converted;
    const QImage* source = &image;
    int cvType = CV_8UC1;
    if (image.format() == QImage::Format_Grayscale16) {
        cvType = CV_16UC1;
    } else if (image.format() != QImage::Format_Grayscale8) {
        converted = image.convertToFormat(QImage::Format_Grayscale8);
        source = &converted;
    }
    cv::Mat imageView(source->height(), source->width(), cvType,
                      const_cast<uchar*>(source->constBits()),
                      static_cast<std::size_t>(source->bytesPerLine()));
    return imageView.clone();
}

void configurePathEdit(QLineEdit* edit)
{
    edit->setReadOnly(true);
    edit->setMinimumHeight(36);
    edit->setPlaceholderText(
        QStringLiteral("请选择包含 L 和 R 子文件夹的数据目录"));
}

void copyStereoFrames(ThreeFrequencyFourStepImages& images, bool dual,
                      const std::array<QImage, 24>& left, const std::array<QImage, 24>& right)
{
    for (int direction = 0; direction < (dual ? 2 : 1); ++direction) {
        const int offset = kImageCountPerDirection * threeFrequencyFourStepInputGroup(direction, dual);
        for (int frequency = 0; frequency < kFrequencyCount; ++frequency) {
            for (int step = 0; step < kPhaseStepCount; ++step) {
                const int index = offset + frequency * kPhaseStepCount + step;
                images.left[direction][frequency][step] = copyToOpenCvGrayscale(left[index]);
                images.right[direction][frequency][step] = copyToOpenCvGrayscale(right[index]);
            }
        }
    }
}

} // namespace

DeveloperTestPage::DeveloperTestPage(QWidget* parent)
    : QWidget(parent),
      reconstructor_(std::make_unique<ThreeFrequencyFourStepReconstructor>())
{
    buildUi();
    connectUi();
    updateModeUi();
    updateAvailableActions();
}

DeveloperTestPage::~DeveloperTestPage()
{
    mapTask_.stop();
    if (tuningCancellation_) tuningCancellation_->store(true);
    if (pointWorker_) pointWorker_->wait();
}

void DeveloperTestPage::buildUi()
{
    auto* outerLayout = new QVBoxLayout(this);
    outerLayout->setContentsMargins(0, 0, 0, 0);

    auto* scrollArea = new QScrollArea(this);
    scrollArea->setWidgetResizable(true);
    scrollArea->setFrameShape(QFrame::NoFrame);
    outerLayout->addWidget(scrollArea);

    auto* content = new QWidget(scrollArea);
    content->setObjectName(QStringLiteral("developerContent"));
    auto* rootLayout = new QVBoxLayout(content);
    rootLayout->setSizeConstraint(QLayout::SetMinAndMaxSize);
    rootLayout->setContentsMargins(16, 16, 16, 16);
    rootLayout->setSpacing(12);

    auto* title = new QLabel(QStringLiteral("开发者测试"), content);
    title->setObjectName(QStringLiteral("pageTitle"));
    rootLayout->addWidget(title);

    auto* subtitle = new QLabel(
        QStringLiteral("读取 BMP 条纹或 TIFF 包裹相位，可预览、框选 ROI 和分析频谱；设置标定与匹配参数后，可进行完整重建及点云二次拟合评价。"),
        content);
    subtitle->setObjectName(QStringLiteral("pageSubtitle"));
    subtitle->setWordWrap(true);
    rootLayout->addWidget(subtitle);

    rootLayout->addWidget(createPathPanel(content));
    auto* panels = new ResponsivePanels(scrollArea, content);
    QWidget* parameters = createParameterPanel(panels);
    auto* rightColumn = new QWidget(panels);
    rightColumn->setObjectName(QStringLiteral("activityColumn"));
    auto* rightLayout = new QVBoxLayout(rightColumn);
    rightLayout->setContentsMargins(0, 0, 0, 0);
    rightLayout->setSpacing(12);
    rightLayout->addWidget(createWorkflowPanel(rightColumn));
    rightLayout->addWidget(createDisplayPanel(rightColumn));
    rightLayout->addWidget(createExecutionPanel(rightColumn));
    rightLayout->addStretch();
    panels->setPanels(parameters, rightColumn);
    rootLayout->addWidget(panels, 1);
    auto* statusBox = new QGroupBox(QStringLiteral("运行状态与日志"), content);
    auto* statusLayout = new QVBoxLayout(statusBox);
    statusLayout->setContentsMargins(16, 20, 16, 16);
    statusLayout->setSpacing(10);
    summaryLabel_ = new QLabel(statusBox);
    summaryLabel_->setObjectName(QStringLiteral("summaryLabel"));
    summaryLabel_->setWordWrap(true);
    statusLayout->addWidget(summaryLabel_);
    logBox_ = new QTextEdit(statusBox);
    logBox_->setReadOnly(true);
    logBox_->setMinimumHeight(120);
    logBox_->setMaximumHeight(180);
    statusLayout->addWidget(logBox_);
    rootLayout->addWidget(statusBox);
    setStatus(QStringLiteral("状态：请选择图像目录并设置解算参数。"));
    content->setStyleSheet(measurementPageStyle());

    scrollArea->setWidget(content);
}

QWidget* DeveloperTestPage::createPathPanel(QWidget* parent)
{
    auto* box = new QGroupBox(QStringLiteral("输入数据"), parent);
    auto* grid = new QGridLayout(box);
    grid->setContentsMargins(16, 20, 16, 16);
    grid->setHorizontalSpacing(12);
    grid->setVerticalSpacing(10);
    grid->setColumnStretch(1, 1);
    grid->setColumnStretch(4, 1);
    dataDirectoryEdit_ = new QLineEdit(box);
    configurePathEdit(dataDirectoryEdit_);
    selectDataDirectoryButton_ = new QPushButton(QStringLiteral("选择..."), box);
    calibrationEdit_ = new QLineEdit(box);
    calibrationEdit_->setObjectName(QStringLiteral("pointResidualCalibration"));
    calibrationEdit_->setMinimumHeight(36);
    calibrationEdit_->setPlaceholderText(QStringLiteral("K1 / D1 / K2 / D2 / R / T 标定文件"));
    calibrationBrowseButton_ = new QPushButton(QStringLiteral("选择..."), box);
    inputModeButton_ = new QPushButton(QStringLiteral("输入：BMP 原始条纹"), box);
    inputModeButton_->setObjectName(QStringLiteral("wrappedPhaseInputMode"));
    inputModeButton_->setCheckable(true);
    inputModeButton_->setToolTip(QStringLiteral("切换为单通道浮点 TIFF 包裹相位，单位 rad；保留整图尺寸，NaN标记矩形ROI外围；每侧6张先Y后X，各组T1/T2/T3。切换后需重新读取。"));
    grid->addWidget(new QLabel(QStringLiteral("输入格式"), box), 1, 0);
    grid->addWidget(inputModeButton_, 1, 1, 1, 2);
    grid->addWidget(new QLabel(QStringLiteral("图像目录"), box), 0, 0);
    grid->addWidget(dataDirectoryEdit_, 0, 1);
    grid->addWidget(selectDataDirectoryButton_, 0, 2);
    grid->addWidget(new QLabel(QStringLiteral("标定参数"), box), 0, 3);
    grid->addWidget(calibrationEdit_, 0, 4);
    grid->addWidget(calibrationBrowseButton_, 0, 5);
    return box;
}

QWidget* DeveloperTestPage::createWorkflowPanel(QWidget* parent)
{
    auto* box = new QGroupBox(QStringLiteral("数据与流程"), parent);
    auto* layout = new QVBoxLayout(box);
    layout->setContentsMargins(16, 20, 16, 16);
    layout->setSpacing(10);
    auto* title = new QLabel(QStringLiteral("三频图片组"), box);
    title->setStyleSheet(QStringLiteral("font-weight: 600; color: #334e68;"));
    layout->addWidget(title);
    imageList_ = new QListWidget(box);
    imageList_->setMinimumHeight(140);
    imageList_->setMaximumHeight(210);
    layout->addWidget(imageList_);
    dataStatusLabel_ = new QLabel(QStringLiteral("未读取图像"), box);
    dataStatusLabel_->setWordWrap(true);
    layout->addWidget(dataStatusLabel_);
    return box;
}

void DeveloperTestPage::setStatus(const QString& message)
{
    summaryLabel_->setText(message);
    logBox_->append(QStringLiteral("[%1] %2")
        .arg(QDateTime::currentDateTime().toString(QStringLiteral("HH:mm:ss")), message.toHtmlEscaped()));
}

QWidget* DeveloperTestPage::createParameterPanel(QWidget* parent)
{
    auto* box = new QGroupBox(QStringLiteral("参数设置"), parent);
    box->setObjectName(QStringLiteral("parameterColumn"));
    auto* layout = new QVBoxLayout(box);
    layout->setContentsMargins(12, 18, 12, 12);
    layout->setSpacing(8);
    auto* modeRow = new QHBoxLayout;
    parameterModeCombo_ = new QComboBox(box);
    parameterModeCombo_->addItems({QStringLiteral("三频四步解算与匹配参数"),
        QStringLiteral("图像增强"), QStringLiteral("ROI选择"), QStringLiteral("点云二次拟合评价参数")});
    modeRow->addWidget(new QLabel(QStringLiteral("参数模式"), box));
    modeRow->addWidget(parameterModeCombo_, 1);
    layout->addLayout(modeRow);
    parameterStack_ = new MeasurementParameterStack(box);
    auto* matchingParameters = new QGroupBox(QStringLiteral("解算与匹配参数"), parameterStack_);
    auto* matchingLayout = new QVBoxLayout(matchingParameters);
    matchingLayout->setContentsMargins(12, 18, 12, 12);
    matchingLayout->setSpacing(8);
    phaseModeButton_ = new QPushButton(QStringLiteral("输出方式：前 12 张 / 投影 X"), matchingParameters);
    phaseModeButton_->setCheckable(true);
    phaseModeButton_->setChecked(true);
    phaseModeButton_->setToolTip(QStringLiteral("每侧24张，先Y后X；本分支仅支持横竖双相位。"));
    matchingLayout->addWidget(phaseModeButton_);
    auto createDirectionBox = [this, matchingParameters](int direction, const QString& title) {
        auto* directionBox = new QGroupBox(title, matchingParameters);
        auto* form = new QFormLayout(directionBox);
        form->setContentsMargins(10, 17, 10, 10);
        form->setHorizontalSpacing(6);
        form->setVerticalSpacing(7);
        form->setRowWrapPolicy(QFormLayout::WrapLongRows);

        auto* periodEditor = new QWidget(directionBox);
        auto* periodLayout = new QHBoxLayout(periodEditor);
        periodLayout->setContentsMargins(0, 0, 0, 0);
        periodLayout->setSpacing(3);
        for (int frequency = 0; frequency < kFrequencyCount; ++frequency) {
            auto* spinBox = new QSpinBox(periodEditor);
            spinBox->setRange(2, 4096);
            spinBox->setValue(kDefaultFringePeriods[frequency]);
            spinBox->setPrefix(QStringLiteral("T%1=").arg(frequency + 1));
            spinBox->setAccelerated(true);
            fringePeriodSpinBoxes_[direction][frequency] = spinBox;
            periodLayout->addWidget(spinBox);
        }

        auto* residual = new QDoubleSpinBox(directionBox);
        residual->setDecimals(3);
        residual->setRange(0.001, 3.14159265358979323846);
        residual->setSingleStep(0.01);
        residual->setValue(ThreeFrequencyFourStepDirectionOptions{}.maximumHeterodyneResidualRadians);
        residual->setSuffix(QStringLiteral(" rad"));
        residual->setToolTip(QStringLiteral("回代三个周期后的最大圆周相位残差"));
        residualSpinBoxes_[direction] = residual;

        auto* residualEditor = new QWidget(directionBox);
        auto* residualLayout = new QHBoxLayout(residualEditor);
        residualLayout->setContentsMargins(0, 0, 0, 0);
        residualLayout->setSpacing(6);
        auto* residualEnabled = new QCheckBox(
            QStringLiteral("启用判死"), residualEditor);
        residualEnabled->setChecked(true);
        residualEnabled->setToolTip(QStringLiteral(
            "关闭后选用不计算三频回代残差的CUDA内核版本"));
        residualCheckBoxes_[direction] = residualEnabled;
        residualLayout->addWidget(residualEnabled);
        residualLayout->addWidget(residual, 1);

        auto* middleOrderConsistency = new QCheckBox(
            QStringLiteral("T2 两路级次不一致时判死"), directionBox);
        middleOrderConsistency->setChecked(true);
        middleOrderConsistency->setToolTip(QStringLiteral(
            "分别由T1/T2和T2/T3的一阶绝对相位计算T2级次；开启时结果不同即判死，关闭时固定采用T1/T2结果"));
        middleOrderConsistencyCheckBoxes_[direction] = middleOrderConsistency;

        form->addRow(QStringLiteral("投影周期"), periodEditor);
        form->addRow(QStringLiteral("级次检查"), middleOrderConsistency);
        form->addRow(QStringLiteral("外差残差"), residualEditor);
        return directionBox;
    };

    matchingLayout->addWidget(createDirectionBox(
        0, QStringLiteral("竖条纹 / 投影 X")));
    projectorYParameterBox_ = createDirectionBox(
        1, QStringLiteral("横条纹 / 投影 Y"));
    matchingLayout->addWidget(projectorYParameterBox_);
    auto* matchingForm = new QFormLayout;
    matchingForm->setRowWrapPolicy(QFormLayout::WrapLongRows);
    subpixelMethodCombo_ = new QComboBox(matchingParameters);
    subpixelMethodCombo_->setObjectName(QStringLiteral("pointResidualSubpixelMethod"));
    subpixelMethodCombo_->addItem(QStringLiteral("一阶雅可比"), int(SubpixelRefinementMethod::CentralDifference));
    subpixelMethodCombo_->addItem(QStringLiteral("折射三阶段"), int(SubpixelRefinementMethod::SymmetricRefractedLM));
    subpixelMethodCombo_->setCurrentIndex(subpixelMethodCombo_->findData(int(ThreeFrequencyFourStepOptions{}.subpixelMethod)));
    matchingForm->addRow(QStringLiteral("三角化方式"), subpixelMethodCombo_);
    auto* radiusRow = new QWidget(matchingParameters);
    auto* radiusLayout = new QHBoxLayout(radiusRow);
    radiusLayout->setContentsMargins(0, 0, 0, 0);
    for (int direction = 0; direction < 2; ++direction) {
        radiusLayout->addWidget(new QLabel(direction == 0 ? QStringLiteral("X") : QStringLiteral("Y"), radiusRow));
        auto* spin = new QDoubleSpinBox(radiusRow);
        spin->setRange(0.01, 1000.0);
        spin->setDecimals(2);
        spin->setValue(3.5);
        spin->setSuffix(QStringLiteral(" px"));
        matchingRadiusSpinBoxes_[direction] = spin;
        radiusLayout->addWidget(spin);
    }
    matchingForm->addRow(QStringLiteral("投影坐标搜索半径"), radiusRow);
    epipolarRadiusSpinBox_ = new QDoubleSpinBox(matchingParameters);
    epipolarRadiusSpinBox_->setRange(0.01, 100.0);
    epipolarRadiusSpinBox_->setValue(1.0);
    epipolarRadiusSpinBox_->setSuffix(QStringLiteral(" px"));
    matchingForm->addRow(QStringLiteral("极线搜索半径"), epipolarRadiusSpinBox_);
    matchingLayout->addLayout(matchingForm);
    refractiveOptimizationEditor_ = new RefractiveOptimizationEditor(matchingParameters);
    matchingLayout->addWidget(refractiveOptimizationEditor_);
    matchingLayout->addStretch();
    parameterStack_->addWidget(matchingParameters);
    auto* enhancementBox = new QGroupBox(QStringLiteral("图像增强"), parameterStack_);
    auto* enhancementLayout = new QVBoxLayout(enhancementBox);
    auto* bandsBox = new QGroupBox(QStringLiteral("滤波前 · 调制度三档预览"), enhancementBox);
    bandsBox->setObjectName(QStringLiteral("modulationBandsPanel"));
    auto* bandsForm = new QFormLayout(bandsBox);
    bandsForm->setRowWrapPolicy(QFormLayout::WrapLongRows);
    bandsForm->setFieldGrowthPolicy(QFormLayout::AllNonFixedFieldsGrow);
    for (int i = 0; i < 2; ++i) {
        auto* threshold = new QDoubleSpinBox(bandsBox);
        threshold->setObjectName(i == 0 ? QStringLiteral("modulationBandLowThreshold")
                                       : QStringLiteral("modulationBandHighThreshold"));
        threshold->setDecimals(2);
        threshold->setRange(0, 65535);
        threshold->setSingleStep(1);
        threshold->setValue(i == 0 ? 10 : 30);
        threshold->setSuffix(QStringLiteral(" 灰度级"));
        modulationBandThresholdSpinBoxes_[i] = threshold;
        bandsForm->addRow(i == 0 ? QStringLiteral("低档 / 中档阈值") : QStringLiteral("中档 / 高档阈值"), threshold);
    }
    modulationBandLegendLabel_ = new QLabel(bandsBox);
    modulationBandLegendLabel_->setWordWrap(true);
    modulationBandLegendLabel_->setTextFormat(Qt::RichText);
    bandsForm->addRow(modulationBandLegendLabel_);
    auto* bandsHint = new QLabel(QStringLiteral("各频率独立生成一张图，图内包含三个档位。四步原图计算 B=0.5·hypot(I1−I3,I4−I2)，ROI外为黑色。此步用于确定插值范围，暂不执行插值。"), bandsBox);
    bandsHint->setWordWrap(true);
    bandsForm->addRow(bandsHint);
    enhancementLayout->addWidget(bandsBox);
    // Use the same absolute-phase method selector as offline reconstruction.
    phaseEnhancementEditor_ = new PhaseEnhancementEditor(enhancementBox, PhaseEnhancementEditor::Mode::SwtOnly);
    enhancementLayout->addWidget(phaseEnhancementEditor_);
    enhancementLayout->addStretch();
    parameterStack_->addWidget(enhancementBox);

    auto* roiParameters = new QGroupBox(QStringLiteral("ROI选择"), parameterStack_);
    auto* roiLayout = new QVBoxLayout(roiParameters);
    roiLayout->setContentsMargins(12, 18, 12, 12);
    roiLayout->setSpacing(10);
    selectRoiButton_ = new QPushButton(QStringLiteral("框选当前相机 ROI"), roiParameters);
    selectRoiButton_->setCheckable(true);
    selectRoiButton_->setToolTip(QStringLiteral("在预览图上拖框；ROI应用到该相机的全部方向和频率"));
    clearRoiButton_ = new QPushButton(QStringLiteral("清除当前相机 ROI"), roiParameters);
    auto* roiButtons = new QHBoxLayout;
    roiButtons->addWidget(selectRoiButton_);
    roiButtons->addWidget(clearRoiButton_);
    roiLayout->addLayout(roiButtons);
    auto* roiForm = new QFormLayout;
    roiForm->setRowWrapPolicy(QFormLayout::WrapLongRows);
    for (int direction = 0; direction < 2; ++direction) {
        auto* modulation = new QDoubleSpinBox(roiParameters);
        modulation->setDecimals(2);
        modulation->setRange(0.0, 65535.0);
        modulation->setSingleStep(1.0);
        modulation->setValue(10.0);
        modulation->setSuffix(QStringLiteral(" 灰度级"));
        modulation->setToolTip(QStringLiteral("仅用于生成保留连通域的共同外接矩形；矩形内不逐点调制度判死"));
        modulationSpinBoxes_[direction] = modulation;

        auto* regionEnabled = new QCheckBox(QStringLiteral("启用区域选择"), roiParameters);
        regionEnabled->setChecked(true);
        regionEnabled->setToolTip(QStringLiteral(
            "各频率按最大8连通域点数的比例删除小域，再取保留域的共同外接矩形和三频交集；双相位先求X/Y交集。关闭时使用手动ROI。"));
        modulationRegionCheckBoxes_[direction] = regionEnabled;
        auto* regionEditor = new QWidget(roiParameters);
        auto* regionLayout = new QHBoxLayout(regionEditor);
        regionLayout->setContentsMargins(0, 0, 0, 0);
        regionLayout->addWidget(regionEnabled);
        regionLayout->addWidget(modulation, 1);
        roiForm->addRow(direction == 0 ? QStringLiteral("X 调制度区域") : QStringLiteral("Y 调制度区域"), regionEditor);
    }
    roiLayout->addLayout(roiForm);
    auto* componentForm = new QFormLayout;
    componentForm->setRowWrapPolicy(QFormLayout::WrapLongRows);
    componentRelativeSizeSpinBox_ = new QDoubleSpinBox(roiParameters);
    componentRelativeSizeSpinBox_->setObjectName(QStringLiteral("roiMinimumComponentPercent"));
    componentRelativeSizeSpinBox_->setDecimals(1);
    componentRelativeSizeSpinBox_->setRange(0.0, 100.0);
    componentRelativeSizeSpinBox_->setValue(30.0);
    componentRelativeSizeSpinBox_->setSingleStep(1.0);
    componentRelativeSizeSpinBox_->setSuffix(QStringLiteral(" %"));
    componentRelativeSizeSpinBox_->setToolTip(QStringLiteral("保留点数不少于最大连通域该比例的域，取共同矩形作为ROI。"));
    componentForm->addRow(QStringLiteral("连通域最小相对点数"), componentRelativeSizeSpinBox_);
    roiLayout->addLayout(componentForm);

    roiLayout->addStretch();
    parameterStack_->addWidget(roiParameters);
    pointResidualBox_ = new QGroupBox(QStringLiteral("点云二次拟合评价参数"), parameterStack_);
    auto* pointLayout = new QFormLayout(pointResidualBox_);
    pointLayout->setRowWrapPolicy(QFormLayout::WrapLongRows);
    pointWindowSpinBox_ = new QSpinBox(pointResidualBox_);
    pointWindowSpinBox_->setObjectName(QStringLiteral("pointResidualWindow"));
    pointWindowSpinBox_->setRange(5, 31);
    pointWindowSpinBox_->setSingleStep(2);
    pointWindowSpinBox_->setValue(7);
    pointWindowSpinBox_->setSuffix(QStringLiteral(" × 7 px"));
    pointLayout->addRow(QStringLiteral("左图邻域窗口（奇数）"), pointWindowSpinBox_);
    pointMinimumNeighborsSpinBox_ = new QSpinBox(pointResidualBox_);
    pointMinimumNeighborsSpinBox_->setObjectName(QStringLiteral("pointResidualMinimumNeighbors"));
    pointMinimumNeighborsSpinBox_->setRange(12, 48);
    pointMinimumNeighborsSpinBox_->setValue(20);
    pointLayout->addRow(QStringLiteral("最少有效邻点"), pointMinimumNeighborsSpinBox_);
    pointSpatialSigmaSpinBox_ = new QDoubleSpinBox(pointResidualBox_);
    pointSpatialSigmaSpinBox_->setRange(0.1, 31.0);
    pointSpatialSigmaSpinBox_->setValue(2.0);
    pointSpatialSigmaSpinBox_->setSuffix(QStringLiteral(" px"));
    pointLayout->addRow(QStringLiteral("邻域高斯权重 σ"), pointSpatialSigmaSpinBox_);
    pointRobustCheckBox_ = new QCheckBox(QStringLiteral("Huber 稳健拟合（2 次重加权）"), pointResidualBox_);
    pointRobustCheckBox_->setChecked(true);
    pointLayout->addRow(pointRobustCheckBox_);
    pointHuberFactorSpinBox_ = new QDoubleSpinBox(pointResidualBox_);
    pointHuberFactorSpinBox_->setRange(0.1, 10.0);
    pointHuberFactorSpinBox_->setValue(1.5);
    pointHuberFactorSpinBox_->setToolTip(QStringLiteral("Huber 截断值 = 系数 × 邻域法向残差加权 RMS；中心点不参与估计。"));
    pointLayout->addRow(QStringLiteral("Huber 截断系数"), pointHuberFactorSpinBox_);
    pointColorUpperSpinBox_ = new QDoubleSpinBox(pointResidualBox_);
    pointColorUpperSpinBox_->setObjectName(QStringLiteral("pointResidualColorUpper"));
    pointColorUpperSpinBox_->setDecimals(4);
    pointColorUpperSpinBox_->setRange(0.0001, 10000.0);
    pointColorUpperSpinBox_->setValue(1.0);
    pointLayout->addRow(QStringLiteral("残差色标上限（T 的单位）"), pointColorUpperSpinBox_);
    auto* pointHint = new QLabel(QStringLiteral("左图像素邻域 → 对应 XYZ → 分别拟合二次曲面。排除中心点，计算中心点到预测曲面的法向绝对残差。蓝→红固定范围 0～色标上限，超出显示红色；无效为黑色。\n状态图：黑=无三维点，黄=邻点不足，紫=退化，绿=评价成功。物体边界与大尺度伪影需结合原图判断。"), pointResidualBox_);
    pointHint->setWordWrap(true);
    pointLayout->addRow(pointHint);
    parameterStack_->addWidget(pointResidualBox_);

    layout->addWidget(parameterStack_);
    return box;
}

QWidget* DeveloperTestPage::createExecutionPanel(QWidget* parent)
{
    auto* box = new QGroupBox(QStringLiteral("执行操作"), parent);
    auto* layout = new QVBoxLayout(box);
    layout->setContentsMargins(12, 18, 12, 12);
    layout->setSpacing(8);
    auto* calculationBox = new QGroupBox(QStringLiteral("单图计算"), box);
    auto* calculationLayout = new QGridLayout(calculationBox);
    calculationLayout->setContentsMargins(10, 17, 10, 10);
    calculationLayout->setHorizontalSpacing(6);
    calculationLayout->setVerticalSpacing(7);

    computeButton_ = new QPushButton(QStringLiteral("绝对相位（12 张 → 1 张）"), calculationBox);
    computeButton_->setObjectName(QStringLiteral("primaryAction"));
    wrappedPhaseButton_ = new QPushButton(QStringLiteral("包裹相位 φ(x,y)"), calculationBox);
    averageIntensityButton_ = new QPushButton(QStringLiteral("平均光强 A(x,y)"), calculationBox);
    cosineComponentButton_ = new QPushButton(QStringLiteral("余弦分量 C(x,y)"), calculationBox);
    sineComponentButton_ = new QPushButton(QStringLiteral("正交分量 S(x,y)"), calculationBox);
    modulationButton_ = new QPushButton(QStringLiteral("调制度 B(x,y)"), calculationBox);
    residualButton_ = new QPushButton(QStringLiteral("残差 r(x,y)"), calculationBox);
    normalizedResidualButton_ = new QPushButton(QStringLiteral("归一化残差 r/A"), calculationBox);
    const auto setCalculationHelp = [](QPushButton* button,
                                       const QString& help) {
        button->setProperty("calculationHelp", help);
        button->setToolTip(help);
        button->setWhatsThis(help);
        button->setAccessibleDescription(help);
    };
    setCalculationHelp(
        computeButton_,
        QStringLiteral(
            "<b>绝对相位：</b>先对 T1/T2/T3 各自的四步图计算 "
            "C=I1-I3、S=I4-I2、φ=atan2(S,C)，再用三个投影周期进行外差展开。"
            "启用区域选择时，各频率先按最大8连通域点数的比例删除小域，取保留域共同矩形的三频交集，双相位再取X/Y交集；矩形内不逐点调制度判死。T2级次不一致或回代圆周残差超限时按选项判无效；"
            "最终将投影坐标换算为合成周期 L=lcm(T1,T2,T3) 内的绝对相位。"));
    setCalculationHelp(
        wrappedPhaseButton_,
        QStringLiteral(
            "<b>包裹相位：</b>C=I1-I3，S=I4-I2，"
            "φ(x,y)=atan2(S,C)，并映射到 [0,2π)。"
            "按所选顺序的小波(SWT/DTCWT)/TV/BM3D/WFF增强C/S，最后用atan2合成相位。在最终矩形内计算全部像素，每个频率分别输出一张。"));
    setCalculationHelp(
        averageIntensityButton_,
        QStringLiteral(
            "<b>平均光强：</b>A(x,y)=(I1+I2+I3+I4)/4。"
            "每个频率使用对应的四张相移图，分别输出一张。"));
    setCalculationHelp(
        cosineComponentButton_,
        QStringLiteral(
            "<b>余弦分量：</b>C(x,y)=I1-I3。"
            "原始分量进入所选顺序的小波(SWT/DTCWT)/TV/BM3D/WFF完整增强流程后，展示最终C。归一化滤波后还原输入幅度。每个频率分别输出一张。"));
    setCalculationHelp(
        sineComponentButton_,
        QStringLiteral(
            "<b>正交分量：</b>S(x,y)=I4-I2。"
            "原始分量进入所选顺序的小波(SWT/DTCWT)/TV/BM3D/WFF完整增强流程后，展示最终S。归一化滤波后还原输入幅度。每个频率分别输出一张。"));
    setCalculationHelp(
        modulationButton_,
        QStringLiteral(
            "<b>调制度：</b>B(x,y)=0.5×sqrt(C²+S²)，"
            "其中 C=I1-I3、S=I4-I2，A/B保留原始四步图计算值。每个频率分别输出一张。"));
    setCalculationHelp(
        residualButton_,
        QStringLiteral(
            "<b>四步残差：</b>r(x,y)=(I1+I3)-(I2+I4)。"
            "理想四步相移下该值接近 0，可用于观察亮度漂移或非理想响应。"));
    setCalculationHelp(
        normalizedResidualButton_,
        QStringLiteral(
            "<b>归一化残差：</b>r/A，其中 "
            "r=(I1+I3)-(I2+I4)，A=(I1+I2+I3+I4)/4。"
            "A=0 的像素记为无效。"));
    calculationLayout->addWidget(computeButton_, 0, 0, 1, 2);
    calculationLayout->addWidget(wrappedPhaseButton_, 1, 0);
    calculationLayout->addWidget(averageIntensityButton_, 1, 1);
    calculationLayout->addWidget(cosineComponentButton_, 2, 0);
    calculationLayout->addWidget(sineComponentButton_, 2, 1);
    calculationLayout->addWidget(modulationButton_, 3, 0);
    calculationLayout->addWidget(residualButton_, 3, 1);
    calculationLayout->addWidget(normalizedResidualButton_, 4, 0, 1, 2);
    layout->addWidget(calculationBox);

    modulationBandsButton_ = new QPushButton(QStringLiteral("生成 T1/T2/T3 三色图"), box);
    modulationBandsButton_->setObjectName(QStringLiteral("generateModulationBands"));
    modulationBandsButton_->setToolTip(QStringLiteral("同一张调制度图按两个阈值标注红/黄/绿三个档位。只使用手动ROI；不按调制度裁剪，不滤波，不插值。"));
    layout->addWidget(modulationBandsButton_);
    pointResidualButton_ = new QPushButton(QStringLiteral("计算点云二次拟合残差"), box);
    pointResidualButton_->setObjectName(QStringLiteral("computePointCloudResidual"));
    layout->addWidget(pointResidualButton_);
    automaticTuningButton_ = new QPushButton(QStringLiteral("一键调参并导出排名 CSV"), box);
    automaticTuningButton_->setObjectName(QStringLiteral("automaticPhaseTuning"));
    layout->addWidget(automaticTuningButton_);
    saveCurrentButton_ = new QPushButton(QStringLiteral("保存当前显示图"), box);
    saveCurrentButton_->setToolTip(QStringLiteral("保存当前正在预览的原图或计算结果"));
    saveAllButton_ = new QPushButton(QStringLiteral("保存全部计算结果"), box);
    auto* saveRow = new QHBoxLayout;
    saveRow->addWidget(saveCurrentButton_);
    saveRow->addWidget(saveAllButton_);
    layout->addLayout(saveRow);

    auto* hint = new QLabel(
        QStringLiteral("先显示原图并框选 ROI，再选择相机和方向。绝对相位由 12 张图生成 1 张；C/S展示完整增强流程的输出，包裹相位由增强后C/S合成；A/B保留原始值。其余按钮分别由每个频率的 4 张图生成 1 张，因此一次生成 T1/T2/T3 共 3 张。A=(I1+I2+I3+I4)/4，C=I1-I3，S=I4-I2，B=0.5·sqrt(C²+S²)，r=(I1+I3)-(I2+I4)，归一化残差为 r/A。本页计算不进入离线测量流程。"),
        box);
    hint->setWordWrap(true);
    hint->setStyleSheet(QStringLiteral("color: #52606d; line-height: 1.5;"));
    layout->addWidget(hint);
    return box;
}

QWidget* DeveloperTestPage::createDisplayPanel(QWidget* parent)
{
    auto* box = new QGroupBox(QStringLiteral("原图与计算结果预览"), parent);
    auto* layout = new QVBoxLayout(box);
    layout->setContentsMargins(16, 20, 16, 16);
    layout->setSpacing(12);

    auto* toolbar = new QGridLayout;
    toolbar->setSpacing(8);
    mapCombo_ = new QComboBox(box);
    mapCombo_->setSizeAdjustPolicy(QComboBox::AdjustToMinimumContentsLengthWithIcon);
    mapCombo_->setMinimumContentsLength(12);
    fitButton_ = new QPushButton(QStringLiteral("适应窗口"), box);
    fftButton_ = new QPushButton(QStringLiteral("当前图像 FFT · X/Y"), box);
    fftButton_->setObjectName(QStringLiteral("analyzeCurrentImageFft"));
    fftButton_->setToolTip(QStringLiteral("对当前原图或计算图的原始数值做二维FFT，再沿另一频率轴求和，显示X/Y两张功率谱曲线。框选ROI时分析ROI，否则分析完整数值区域"));
    cameraSideCombo_ = new QComboBox(box);
    cameraSideCombo_->setObjectName(QStringLiteral("diagnosticCameraSide"));
    cameraSideCombo_->addItems({QStringLiteral("左相机 L"), QStringLiteral("右相机 R")});
    directionCombo_ = new QComboBox(box);
    directionCombo_->setObjectName(QStringLiteral("diagnosticDirection"));
    directionCombo_->addItems({QStringLiteral("投影 X / 竖条纹"), QStringLiteral("投影 Y / 横条纹")});
    frequencyCombo_ = new QComboBox(box);
    frequencyCombo_->setObjectName(QStringLiteral("diagnosticFrequency"));
    frequencyCombo_->addItems({QStringLiteral("频率 T1"), QStringLiteral("频率 T2"), QStringLiteral("频率 T3")});
    phaseStepCombo_ = new QComboBox(box);
    phaseStepCombo_->addItems({QStringLiteral("相移步 I1"), QStringLiteral("相移步 I2"), QStringLiteral("相移步 I3"), QStringLiteral("相移步 I4")});
    showSourceButton_ = new QPushButton(QStringLiteral("显示当前原图"), box);
    toolbar->addWidget(cameraSideCombo_, 0, 0);
    toolbar->addWidget(directionCombo_, 0, 1);
    toolbar->addWidget(frequencyCombo_, 1, 0);
    toolbar->addWidget(phaseStepCombo_, 1, 1);
    toolbar->addWidget(showSourceButton_, 2, 0);
    toolbar->addWidget(fitButton_, 2, 1);
    toolbar->addWidget(mapCombo_, 3, 0, 1, 2);
    toolbar->addWidget(fftButton_, 4, 0, 1, 2);
    toolbar->setColumnStretch(0, 1);
    toolbar->setColumnStretch(1, 1);
    layout->addLayout(toolbar);

    imageView_ = new ImageView(box);
    imageView_->setObjectName(QStringLiteral("previewCanvas"));
    imageView_->setPlaceholderText(
        QStringLiteral("生成后在这里显示包裹相位或绝对投影坐标伪彩图\n无效像素显示为黑色"));
    layout->addWidget(imageView_, 1);

    mapInfoLabel_ = new QLabel(
        QStringLiteral("尚未加载图像。"), box);
    mapInfoLabel_->setWordWrap(true);
    mapInfoLabel_->setStyleSheet(QStringLiteral("color: #52606d;"));
    layout->addWidget(mapInfoLabel_);
    return box;
}

void DeveloperTestPage::connectUi()
{
    connect(inputModeButton_, &QPushButton::toggled, this, [this](bool) { switchInputMode(); });
    connect(parameterModeCombo_, qOverload<int>(&QComboBox::currentIndexChanged),
            parameterStack_, &QStackedWidget::setCurrentIndex);
    connect(imageList_, &QListWidget::currentRowChanged, this, [this](int row) {
        if (row < 0 || !imagesLoaded_ || computationRunning_) return;
        const QSignalBlocker directionBlocker(directionCombo_);
        const QSignalBlocker frequencyBlocker(frequencyCombo_);
        const QSignalBlocker stepBlocker(phaseStepCombo_);
        const int groupSize = phaseInputMode() ? 3 : 12;
        directionCombo_->setCurrentIndex(dualPhaseMode() ? (row < groupSize ? 1 : 0) : 0);
        frequencyCombo_->setCurrentIndex((row % groupSize) / (phaseInputMode() ? 1 : 4));
        phaseStepCombo_->setCurrentIndex(phaseInputMode() ? 0 : row % 4);
        showSourceImage();
        updateAvailableActions();
    });
    connect(pointResidualButton_, &QPushButton::clicked, this, &DeveloperTestPage::computePointResidual);
    connect(automaticTuningButton_, &QPushButton::clicked, this, &DeveloperTestPage::runAutomaticTuning);
    connect(fftButton_, &QPushButton::clicked, this, &DeveloperTestPage::analyzeCurrentImageFft);
    connect(calibrationBrowseButton_, &QPushButton::clicked, this, [this]() {
        const QString path = QFileDialog::getOpenFileName(this, QStringLiteral("选择双目标定文件"),
            calibrationEdit_->text(), QStringLiteral("OpenCV 标定 (*.xml *.yml *.yaml);;所有文件 (*)"));
        if (!path.isEmpty()) calibrationEdit_->setText(path);
    });
    const auto invalidatePointResidual = [this]() {
        clearPhaseMaps(QStringLiteral("重建或评价参数已改变，请重新计算点云残差。"), true);
    };
    connect(calibrationEdit_, &QLineEdit::textChanged, this, [this, invalidatePointResidual] {
        const auto previousRois = cameraRois_;
        const auto previousProfile = calibrationRois_;
        refreshCalibrationRois();
        if (previousRois != cameraRois_ || previousProfile[0].isValid() != calibrationRois_[0].isValid()) {
            clearPhaseMaps(QStringLiteral("标定 ROI 已改变，请重新计算。"));
        } else {
            invalidatePointResidual();
        }
    });
    refractiveOptimizationEditor_->onChanged = [this, invalidatePointResidual] { invalidatePointResidual(); };
    connect(subpixelMethodCombo_, QOverload<int>::of(&QComboBox::currentIndexChanged), this,
        [this, invalidatePointResidual](int) { updateAvailableActions(); invalidatePointResidual(); });
    for (auto* spin : matchingRadiusSpinBoxes_)
        connect(spin, QOverload<double>::of(&QDoubleSpinBox::valueChanged), this, invalidatePointResidual);
    for (auto* spin : {epipolarRadiusSpinBox_, pointSpatialSigmaSpinBox_, pointHuberFactorSpinBox_, pointColorUpperSpinBox_})
        connect(spin, QOverload<double>::of(&QDoubleSpinBox::valueChanged), this, invalidatePointResidual);
    connect(pointMinimumNeighborsSpinBox_, QOverload<int>::of(&QSpinBox::valueChanged), this, invalidatePointResidual);
    connect(pointRobustCheckBox_, &QCheckBox::toggled, this, invalidatePointResidual);
    connect(pointWindowSpinBox_, QOverload<int>::of(&QSpinBox::valueChanged), this, [this, invalidatePointResidual](int size) {
        if (size % 2 == 0) { pointWindowSpinBox_->setValue(size + 1); return; }
        pointWindowSpinBox_->setSuffix(QStringLiteral(" × %1 px").arg(size));
        pointMinimumNeighborsSpinBox_->setMaximum(size * size - 1);
        invalidatePointResidual();
    });
    phaseEnhancementEditor_->onChanged([this]() {
        clearPhaseMaps(QStringLiteral("相位增强参数已改变，请重新计算"));
    });
    connect(selectDataDirectoryButton_, &QPushButton::clicked,
            this, &DeveloperTestPage::selectDataDirectory);
    connect(phaseModeButton_, &QPushButton::toggled,
            this, [this](bool) {
                clearPhaseMaps(QStringLiteral("输出方式已改变，请重新生成。"));
                updateModeUi();
            });
    connect(computeButton_, &QPushButton::clicked,
            this, &DeveloperTestPage::computePhaseMaps);
    connect(wrappedPhaseButton_, &QPushButton::clicked,
            this, [this]() {
                computeDiagnosticMap(DiagnosticMapKind::WrappedPhase);
            });
    connect(averageIntensityButton_, &QPushButton::clicked,
            this, [this]() {
                computeDiagnosticMap(DiagnosticMapKind::AverageIntensity);
            });
    connect(cosineComponentButton_, &QPushButton::clicked,
            this, [this]() {
                computeDiagnosticMap(DiagnosticMapKind::CosineComponent);
            });
    connect(sineComponentButton_, &QPushButton::clicked,
            this, [this]() {
                computeDiagnosticMap(DiagnosticMapKind::SineComponent);
            });
    connect(modulationButton_, &QPushButton::clicked,
            this, [this]() {
                computeDiagnosticMap(DiagnosticMapKind::Modulation);
            });
    connect(modulationBandsButton_, &QPushButton::clicked, this, [this]() {
        computeDiagnosticMap(DiagnosticMapKind::ModulationBands);
    });
    for (auto* threshold : modulationBandThresholdSpinBoxes_)
        connect(threshold, qOverload<double>(&QDoubleSpinBox::valueChanged), this,
                [this](double) { updateModulationBandControls(); });
    connect(residualButton_, &QPushButton::clicked,
            this, [this]() {
                computeDiagnosticMap(DiagnosticMapKind::Residual);
            });
    connect(normalizedResidualButton_, &QPushButton::clicked,
            this, [this]() {
                computeDiagnosticMap(DiagnosticMapKind::NormalizedResidual);
            });
    connect(showSourceButton_, &QPushButton::clicked,
            this, &DeveloperTestPage::showSourceImage);
    const auto showSelectedSource = [this](int) {
        if (imagesLoaded_) {
            showSourceImage();
        }
        updateAvailableActions();
    };
    connect(cameraSideCombo_, qOverload<int>(&QComboBox::currentIndexChanged),
            this, showSelectedSource);
    connect(directionCombo_, qOverload<int>(&QComboBox::currentIndexChanged),
            this, showSelectedSource);
    connect(frequencyCombo_, qOverload<int>(&QComboBox::currentIndexChanged),
            this, showSelectedSource);
    connect(phaseStepCombo_, qOverload<int>(&QComboBox::currentIndexChanged),
            this, showSelectedSource);
    connect(mapCombo_, qOverload<int>(&QComboBox::activated),
            this, [this](int) {
                selectRoiButton_->setChecked(false);
                sourcePreviewActive_ = false;
                updateDisplayedMap();
                updateAvailableActions();
            });
    connect(fitButton_, &QPushButton::clicked,
            imageView_, &ImageView::fitToWindow);
    connect(selectRoiButton_, &QPushButton::toggled,
            imageView_, &ImageView::setRoiSelectionEnabled);
    connect(selectRoiButton_, &QPushButton::toggled,
            this, [this](bool enabled) {
                selectRoiButton_->setText(enabled
                    ? QStringLiteral("请在图上拖框...")
                    : QStringLiteral("框选当前相机 ROI"));
            });
    connect(clearRoiButton_, &QPushButton::clicked,
            this, &DeveloperTestPage::clearCurrentRoi);
    connect(imageView_, &ImageView::roiSelected,
            this, &DeveloperTestPage::handleRoiSelected);
    connect(saveCurrentButton_, &QPushButton::clicked,
            this, &DeveloperTestPage::saveCurrentDisplayedImage);
    connect(saveAllButton_, &QPushButton::clicked,
            this, &DeveloperTestPage::saveAllMaps);

    const auto invalidateForParameterChange = [this]() {
        const bool hasPhaseDependentMaps = std::any_of(
            displayMaps_.cbegin(), displayMaps_.cend(),
            [](const DisplayMap& map) {
                return map.phaseDependent;
            });
        if (hasPhaseDependentMaps) {
            clearPhaseMaps(QStringLiteral("解算参数已改变，请重新生成。"));
        }
    };
    connect(componentRelativeSizeSpinBox_, qOverload<double>(&QDoubleSpinBox::valueChanged),
            this, [invalidateForParameterChange](double) { invalidateForParameterChange(); });
    for (int direction = 0; direction < 2; ++direction) {
        connect(middleOrderConsistencyCheckBoxes_[direction],
                &QCheckBox::toggled,
                this, [invalidateForParameterChange](bool) {
                    invalidateForParameterChange();
                });
        connect(residualSpinBoxes_[direction],
                qOverload<double>(&QDoubleSpinBox::valueChanged),
                this, [invalidateForParameterChange](double) {
                    invalidateForParameterChange();
                });
        connect(residualCheckBoxes_[direction],
                &QCheckBox::toggled,
                this, [this, direction,
                       invalidateForParameterChange](bool enabled) {
                    residualSpinBoxes_[direction]->setEnabled(
                        enabled && !computationRunning_
                        && (direction == 0 || dualPhaseMode()));
                    invalidateForParameterChange();
                });
        connect(modulationRegionCheckBoxes_[direction], &QCheckBox::toggled,
                this, [this, direction, invalidateForParameterChange](bool enabled) {
                    modulationSpinBoxes_[direction]->setEnabled(
                        enabled && !computationRunning_ && (direction == 0 || dualPhaseMode()));
                    updateAvailableActions();
                    invalidateForParameterChange();
                });
        connect(modulationSpinBoxes_[direction],
                qOverload<double>(&QDoubleSpinBox::valueChanged),
                this, [invalidateForParameterChange](double) {
                    invalidateForParameterChange();
                });
        for (QSpinBox* spinBox : fringePeriodSpinBoxes_[direction]) {
            connect(spinBox, qOverload<int>(&QSpinBox::valueChanged),
                    this, [invalidateForParameterChange](int) {
                        invalidateForParameterChange();
                    });
        }
    }
}

void DeveloperTestPage::selectDataDirectory()
{
    const QString startPath = dataDirectoryEdit_->text().isEmpty()
        ? QDir::homePath() : dataDirectoryEdit_->text();
    const QString path = QFileDialog::getExistingDirectory(
        this,
        QStringLiteral("选择包含 L 和 R 子文件夹的数据目录"),
        startPath,
        QFileDialog::ShowDirsOnly | QFileDialog::DontResolveSymlinks);
    if (!path.isEmpty()) {
        loadDataDirectory(path);
    }
}

bool DeveloperTestPage::loadDataDirectory(const QString& rootPath)
{
    if (computationRunning_) return false;
    computationRunning_ = true;
    selectRoiButton_->setChecked(false);
    updateAvailableActions();
    setStatus(QStringLiteral("状态：正在读取左右相机图像……"));
    struct Dataset {
        std::array<QImage, kMaximumImageCount> leftImages, rightImages;
        std::array<cv::Mat, 6> leftPhases, rightPhases;
        phase_input::Regions leftRegions{}, rightRegions{};
        int leftCount = 0, rightCount = 0;
        int ignoredLeft = 0, ignoredRight = 0;
    };
    mapTask_.start<Dataset>(this,
        [rootPath, wrapped = phaseInputMode()](Dataset& data, QString& error) {
            const QDir rootDirectory(rootPath);
            const QString leftPath = findSideDirectory(rootDirectory, QStringLiteral("L"));
            const QString rightPath = findSideDirectory(rootDirectory, QStringLiteral("R"));
            if (leftPath.isEmpty() || rightPath.isEmpty()) {
                error = QStringLiteral("所选目录必须同时包含 L 和 R 子文件夹。");
                return;
            }
            std::array<QString, kMaximumImageCount> leftNames, rightNames;
            if (wrapped) {
                if (phase_input::readCamera(leftPath, QStringLiteral("左相机 L"), &data.leftPhases, &data.leftImages,
                                            &leftNames, &data.leftCount, &data.ignoredLeft, &error, &data.leftRegions)
                    && phase_input::readCamera(rightPath, QStringLiteral("右相机 R"), &data.rightPhases, &data.rightImages,
                                               &rightNames, &data.rightCount, &data.ignoredRight, &error, &data.rightRegions)
                    && data.leftCount != data.rightCount) {
                    error = QStringLiteral("左右TIFF必须都有6张，按先Y后X排列。");
                }
            } else if (readCameraImages(leftPath, QStringLiteral("左相机 L"), &data.leftImages, &leftNames, &data.leftCount, &error)) {
                readCameraImages(rightPath, QStringLiteral("右相机 R"), &data.rightImages, &rightNames, &data.rightCount, &error);
            }
        },
        [this, rootPath](Dataset data, const QString& error, qint64) {
            computationRunning_ = false;
            if (!error.isEmpty()) {
                updateAvailableActions();
                setStatus(QStringLiteral("状态：读取失败。%1").arg(error));
                QMessageBox::warning(this, QStringLiteral("无法读取输入"), error);
                return;
            }
            leftPhaseRegions_ = data.leftRegions; rightPhaseRegions_ = data.rightRegions;
            leftPhases_ = std::move(data.leftPhases);
            rightPhases_ = std::move(data.rightPhases);
            leftImages_ = std::move(data.leftImages);
            rightImages_ = std::move(data.rightImages);
            loadedImageCount_ = std::min(data.leftCount, data.rightCount);
            imagesLoaded_ = true;
            selectRoiButton_->setChecked(false);
            dataDirectoryEdit_->setText(
                QDir::toNativeSeparators(QDir(rootPath).absolutePath()));
            const bool hasCalibrationRois = refreshCalibrationRois(true);
            dataStatusLabel_->setText(
                QStringLiteral("每侧共同可用 %1 张，L %2×%3；当前模式需要每侧 %4 张，R %5×%6。")
                    .arg(loadedImageCount_)
                    .arg(leftImages_.front().width())
                    .arg(leftImages_.front().height())
                    .arg(requiredImageCount()).arg(rightImages_.front().width()).arg(rightImages_.front().height()));
            displayMaps_.clear();
            clearPhaseMaps(hasCalibrationRois ? QStringLiteral("已加载标定文件中的左右相机 ROI，可直接计算。")
                                         : QStringLiteral("图像数据已加载，可框选ROI，再计算对应图像。"));
            if (data.ignoredLeft || data.ignoredRight) setStatus(QStringLiteral("已忽略多余TIFF：L %1张，R %2张。").arg(data.ignoredLeft).arg(data.ignoredRight));
            updateModeUi();
            showSourceImage();
            updateAvailableActions();
        });
    return true;
}

bool DeveloperTestPage::refreshCalibrationRois(bool resetRois)
{
    const auto rois = imagesLoaded_ && !phaseInputMode()
        ? calibration_roi::imageRois(dataDirectoryEdit_->text(), calibrationEdit_->text(),
                                    leftImages_.front().size(), rightImages_.front().size())
        : std::array<QRect, 2>{};
    const bool hasProfile = rois[0].isValid();
    const bool hadProfile = calibrationRois_[0].isValid();
    if (resetRois) roiEdited_.fill(false);
    for (std::size_t side = 0; side < cameraRois_.size(); ++side) {
        if (!roiEdited_[side]) cameraRois_[side] = rois[side];
    }
    for (std::size_t direction = 0; direction < modulationRegionCheckBoxes_.size(); ++direction) {
        auto* checkbox = modulationRegionCheckBoxes_[direction];
        const QSignalBlocker blocker(checkbox);
        if (hasProfile && (resetRois || !hadProfile)) {
            if (!hadProfile) priorAutomaticRoi_[direction] = checkbox->isChecked();
            checkbox->setChecked(false);
        } else if (hadProfile && !hasProfile) {
            checkbox->setChecked(priorAutomaticRoi_[direction]);
        }
    }
    calibrationRois_ = rois;
    return hasProfile;
}

struct DeveloperTestPage::RegionInput
{
    std::array<QImage, 24> images;
    std::array<cv::Mat, 6> phases;
    phase_input::Regions phaseRegions;
    std::array<ThreeFrequencyFourStepDirectionOptions, 2> directions;
    QRect manual;
    int cameraSide;
    int imageCount;
    bool wrapped;
    bool dual;
};

DeveloperTestPage::RegionInput DeveloperTestPage::regionInput(int cameraSide) const
{
    RegionInput input;
    input.cameraSide = cameraSide;
    input.imageCount = loadedImageCount_;
    input.wrapped = phaseInputMode();
    input.dual = dualPhaseMode();
    input.images = cameraSide == 0 ? leftImages_ : rightImages_;
    input.phases = cameraSide == 0 ? leftPhases_ : rightPhases_;
    input.phaseRegions = cameraSide == 0 ? leftPhaseRegions_ : rightPhaseRegions_;
    input.manual = cameraRois_[cameraSide].isValid() ? cameraRois_[cameraSide] : input.images.front().rect();
    for (int direction = 0; direction < 2; ++direction) {
        auto& options = input.directions[direction];
        options.fringePeriods = fringePeriods(direction);
        options.enableModulationRegionSelection = modulationRegionCheckBoxes_[direction]->isChecked();
        options.modulationRegionThreshold = modulationSpinBoxes_[direction]->value();
        options.minimumComponentRelativeSize = componentRelativeSizeSpinBox_->value() / 100.0;
        options.rejectInconsistentMiddleFrequencyOrder = middleOrderConsistencyCheckBoxes_[direction]->isChecked();
        options.enableHeterodyneResidualRejection = residualCheckBoxes_[direction]->isChecked();
        options.maximumHeterodyneResidualRadians = residualSpinBoxes_[direction]->value();
    }
    return input;
}

bool DeveloperTestPage::calculationRegion(int cameraSide, QRect* region, QString* error) const
{
    return selectCalculationRegion(regionInput(cameraSide), region, error);
}

bool DeveloperTestPage::selectCalculationRegion(const RegionInput& input, QRect* region, QString* error)
{
    const cv::Rect manual(input.manual.x(), input.manual.y(), input.manual.width(), input.manual.height());
    cv::Rect selected;
    if (input.wrapped) {
        if (!phase_input::calculationRegion(input.phaseRegions, input.imageCount, input.dual, manual, &selected, error)) {
            return false;
        }
    } else {
        const int directionCount = input.dual ? 2 : 1;
        std::array<ThreeFrequencyFourStepImages::DirectionGroup, 2> images;
        for (int direction = 0; direction < directionCount; ++direction) {
            if (!input.directions[direction].enableModulationRegionSelection) continue;
            const int group = threeFrequencyFourStepInputGroup(direction, input.dual);
            for (int frequency = 0; frequency < kFrequencyCount; ++frequency) {
                for (int step = 0; step < kPhaseStepCount; ++step) {
                    const int index = group * kImageCountPerDirection + frequency * kPhaseStepCount + step;
                    images[direction][frequency][step] = copyToOpenCvGrayscale(input.images[index]);
                }
            }
        }
        std::string detail;
        if (!modulation_region::selectCalculationRegion(images, manual, input.directions, directionCount,
                input.cameraSide == 0 ? "左相机" : "右相机", &selected, &detail)) {
            if (error) *error = QString::fromUtf8(detail.c_str());
            return false;
        }
    }
    *region = QRect(selected.x, selected.y, selected.width, selected.height);
    return true;
}

void DeveloperTestPage::computePhaseMaps()
{
    if (!imagesLoaded_ || loadedImageCount_ < requiredImageCount()
        || computationRunning_ || reconstructor_ == nullptr) {
        return;
    }

    const int cameraSide = selectedCameraSide();
    const int sourceDirection = selectedDirection();
    selectRoiButton_->setChecked(false);
    computationRunning_ = true;
    updateAvailableActions();
    setStatus(
        QStringLiteral("状态：CUDA 正在解算各频率包裹相位与绝对投影坐标图……"));
    mapTask_.start<DisplayMap>(this,
        [backend = reconstructor_.get(), inputs = std::array<RegionInput, 2>{{regionInput(0), regionInput(1)}},
         cameraSide, sourceDirection, enhancement = phaseEnhancementEditor_->options()]
        (DisplayMap& display, QString& error) {
            ThreeFrequencyFourStepImages images;
            for (int side = 0; side < 2; ++side) {
                const auto& input = inputs[side];
                QRect region;
                if (!selectCalculationRegion(input, &region, &error)) return;
                (side == 0 ? images.leftRoi : images.rightRoi) = cv::Rect(region.x(), region.y(), region.width(), region.height());
                auto& camera = side == 0 ? images.left : images.right;
                const int group = threeFrequencyFourStepInputGroup(sourceDirection, input.dual);
                for (int frequency = 0; frequency < kFrequencyCount; ++frequency) {
                    if (input.wrapped) {
                        images.inputKind = ThreeFrequencyInputKind::WrappedPhase;
                        camera[0][frequency][0] = input.phases[phase_input::index(sourceDirection, frequency, input.imageCount)];
                    } else {
                        for (int step = 0; step < kPhaseStepCount; ++step) {
                            const int index = group * kImageCountPerDirection + frequency * kPhaseStepCount + step;
                            camera[0][frequency][step] = copyToOpenCvGrayscale(input.images[index]);
                        }
                    }
                }
            }
            ThreeFrequencyFourStepOptions options;
            options.phaseEnhancement = enhancement;
            options.directions[0] = inputs[0].directions[sourceDirection];
            options.directions[0].enableModulationRegionSelection = false;
            options.fringeOrientations[0] = sourceDirection == 0 ? FringeOrientation::Vertical : FringeOrientation::Horizontal;

            ThreeFrequencyFourStepProjectorCoordinateResult result;
            std::string detail;
            if (!backend->computeProjectorCoordinateMaps(images, options, &result, &detail)) {
                error = QString::fromUtf8(detail.c_str());
                return;
            }

            const QString cameraNames[] = {
                QStringLiteral("左相机 L"), QStringLiteral("右相机 R")
            };
            const QString directionNames[] = {
                QStringLiteral("投影 X"), QStringLiteral("投影 Y")
            };
            const QString fileCameraNames[] = {
                QStringLiteral("left"), QStringLiteral("right")
            };
            const QString fileDirectionNames[] = {
                QStringLiteral("projector_x"), QStringLiteral("projector_y")
            };
            const auto& previewImages = inputs[cameraSide].images;
            const int fullWidth = previewImages.front().width();
            const int fullHeight = previewImages.front().height();
            auto& coordinateSource = result.maps[cameraSide][0];
            const auto& periods = options.directions[0].fringePeriods;
            const long long combinedPeriod = std::lcm(
                std::lcm(static_cast<long long>(periods[0]),
                         static_cast<long long>(periods[1])),
                static_cast<long long>(periods[2]));
            constexpr float kTwoPi = 6.28318530717958647692F;
            const float coordinateToAbsolutePhase
                = kTwoPi / static_cast<float>(combinedPeriod);
            for (float& value : coordinateSource.values) {
                if (std::isfinite(value)) {
                    value *= coordinateToAbsolutePhase;
                }
            }
            display = makeDisplayMap(
                QStringLiteral("%1 · %2 · 绝对相位（三频融合，合成周期 %3）")
                    .arg(cameraNames[cameraSide], directionNames[sourceDirection])
                    .arg(combinedPeriod),
                QStringLiteral("%1_%2_absolute_phase")
                    .arg(fileCameraNames[cameraSide], fileDirectionNames[sourceDirection]),
                DisplayMapKind::WrappedPhase,
                QStringLiteral("rad"),
                cameraSide,
                fullWidth,
                fullHeight,
                coordinateSource.originX,
                coordinateSource.originY,
                coordinateSource.width,
                coordinateSource.height,
                std::move(coordinateSource.values));
        },
        [this](DisplayMap display, const QString& error, qint64 elapsed) {
            computationRunning_ = false;
            if (!error.isEmpty()) {
                setStatus(QStringLiteral("状态：相位图生成失败。%1").arg(error));
                showSourceImage();
                QMessageBox::warning(this, QStringLiteral("生成相位图失败"), error);
                return;
            }
            const QString name = display.name;
            storeDisplayMap(std::move(display));
            setStatus(QStringLiteral("状态：已生成 %1，耗时 %2 ms。").arg(name).arg(elapsed));
        });
}

void DeveloperTestPage::runAutomaticTuning()
{
    if (phaseInputMode()) return;
    if (tuningCancellation_) {
        tuningCancellation_->store(true);
        automaticTuningButton_->setEnabled(false);
        setStatus(QStringLiteral("状态：停止请求已提交，当前计算结束后导出全部已采样参数。"));
        return;
    }
    if (computationRunning_ || !imagesLoaded_ || loadedImageCount_ < requiredImageCount()) return;
    const auto config = phase_tuning::kConfiguration;
    std::string error;
    if (!phase_tuning::validate(config, &error)) {
        setStatus(QStringLiteral("状态：调参文件头部配置无效：%1").arg(QString::fromUtf8(error.c_str()))); return;
    }
    const QString calibration = calibrationEdit_->text().trimmed();
    if (!QFileInfo(calibration).isFile() || !cameraRois_[0].isValid() || !cameraRois_[1].isValid()) {
        setStatus(QStringLiteral("状态：请先选择标定文件，并分别手动框选左右相机 ROI。")); return;
    }
    const QString path = QFileDialog::getSaveFileName(this, QStringLiteral("保存全部采样参数排名"),
        QDir(dataDirectoryEdit_->text()).filePath(QStringLiteral("phase_tuning_%1.csv")
            .arg(QDateTime::currentDateTime().toString(QStringLiteral("yyyyMMdd_HHmmss")))), QStringLiteral("CSV (*.csv)"));
    if (path.isEmpty()) return;
    QSaveFile probe(path);
    if (!probe.open(QIODevice::WriteOnly)) { setStatus(QStringLiteral("状态：CSV 路径不可写：%1").arg(probe.errorString())); return; }
    probe.cancelWriting();

    ThreeFrequencyFourStepImages images;
    ThreeFrequencyFourStepOptions options;
    const bool dual = dualPhaseMode();
    options.matchingMode = dual ? ThreeFrequencyFourStepMatchingMode::DualPhase : ThreeFrequencyFourStepMatchingMode::PhaseAndEpipolar;
    options.subpixelMethod = static_cast<SubpixelRefinementMethod>(subpixelMethodCombo_->currentData().toInt());
    options.refractiveOptimization = refractiveOptimizationEditor_->options();
    options.epipolarSearchRadiusPixels = epipolarRadiusSpinBox_->value();
    QJsonObject context{{QStringLiteral("data_directory"), QFileInfo(dataDirectoryEdit_->text()).absoluteFilePath()},
        {QStringLiteral("calibration"), QFileInfo(calibration).absoluteFilePath()},
        {QStringLiteral("matching_mode"), dual ? QStringLiteral("dual_phase") : QStringLiteral("phase_epipolar")},
        {QStringLiteral("subpixel_method"), int(options.subpixelMethod)},
        {QStringLiteral("refractive_optimization"), refractiveOptimizationEditor_->description()},
        {QStringLiteral("epipolar_radius"), options.epipolarSearchRadiusPixels},
        {QStringLiteral("created"), QDateTime::currentDateTime().toString(Qt::ISODate)},
        {QStringLiteral("baseline"), hasPhaseEnhancement(config.baselineEnhancement)
            ? QStringLiteral("configured_enhancement") : QStringLiteral("all_enhancement_disabled")}};
    const auto& baseline = config.baselineEnhancement;
    QJsonArray baselineOrder;
    for (auto stage : baseline.order) baselineOrder.append(static_cast<int>(stage));
    QJsonArray baselineWeights;
    for (int j = 0; j < baseline.swtLevels; ++j) baselineWeights.append(baseline.swtLayerWeights[j]);
    context.insert(QStringLiteral("baseline_enhancement"), QJsonObject{
        {QStringLiteral("stage_order"), baselineOrder},
        {QStringLiteral("bm3d_enabled"), baseline.enableBm3d},
        {QStringLiteral("wff_enabled"), baseline.enableWff},
        {QStringLiteral("swt_enabled"), baseline.enableSwt},
        {QStringLiteral("swt_joint_frequencies"), baseline.swtJointFrequencies},
        {QStringLiteral("swt_source"), int(baseline.swtInputSource)},
        {QStringLiteral("wavelet"), QString::fromLatin1(swtWaveletName(baseline.swtWavelet))},
        {QStringLiteral("swt_strength"), baseline.swtStrength},
        {QStringLiteral("levels"), baseline.swtLevels},
        {QStringLiteral("noise_estimation"), int(baseline.swtNoiseEstimation)},
        {QStringLiteral("tv_enabled"), baseline.enableTv},
        {QStringLiteral("tv_source"), int(baseline.tvInputSource)},
        {QStringLiteral("tv_strength"), baseline.tvStrength},
        {QStringLiteral("tv_iterations"), baseline.tvIterations},
        {QStringLiteral("tv_step"), baseline.tvStep},
        {QStringLiteral("layer_weights"), baselineWeights}});
    QJsonArray directions, rois;
    for (int direction = 0; direction < (dual ? 2 : 1); ++direction) {
        auto& d = options.directions[direction];
        d.fringePeriods = fringePeriods(direction);
        d.rejectInconsistentMiddleFrequencyOrder = middleOrderConsistencyCheckBoxes_[direction]->isChecked();
        d.enableHeterodyneResidualRejection = residualCheckBoxes_[direction]->isChecked();
        d.maximumHeterodyneResidualRadians = residualSpinBoxes_[direction]->value();
        d.enableModulationRegionSelection = false; // 手动ROI固定，不受增强参数或自动区域选项影响
        options.projectorCoordinateSearchRadiusPixels[direction] = matchingRadiusSpinBoxes_[direction]->value();
        QJsonArray periods; for (int p : d.fringePeriods) periods.append(p);
        directions.append(QJsonObject{{QStringLiteral("periods"), periods},
            {QStringLiteral("middle_order_consistency"), d.rejectInconsistentMiddleFrequencyOrder},
            {QStringLiteral("heterodyne_rejection"), d.enableHeterodyneResidualRejection},
            {QStringLiteral("heterodyne_limit"), d.maximumHeterodyneResidualRadians},
            {QStringLiteral("search_radius"), options.projectorCoordinateSearchRadiusPixels[direction]}});
        }
    options.retainMatchDiagnostics = false;
    for (const QRect& r : cameraRois_) rois.append(QJsonArray{r.x(), r.y(), r.width(), r.height()});
    images.leftRoi = cv::Rect(cameraRois_[0].x(), cameraRois_[0].y(), cameraRois_[0].width(), cameraRois_[0].height());
    images.rightRoi = cv::Rect(cameraRois_[1].x(), cameraRois_[1].y(), cameraRois_[1].width(), cameraRois_[1].height());
    context.insert(QStringLiteral("directions"), directions); context.insert(QStringLiteral("left_right_rois"), rois);
    QJsonObject ranges;
    const auto rangeJson = [](phase_tuning::Range r) { return QJsonArray{r.low, r.high}; };
    ranges.insert(QStringLiteral("swt_strength"), rangeJson(config.swtStrength));
    QJsonArray weights; for (auto r : config.layerWeights) weights.append(rangeJson(r));
    ranges.insert(QStringLiteral("w2_w5"), weights); context.insert(QStringLiteral("search_ranges"), ranges);
    context.insert(QStringLiteral("reference_strength"), config.referenceStrength);
    QJsonArray anchorWeights;
    for (double weight : config.anchorLayerWeights) anchorWeights.append(weight);
    context.insert(QStringLiteral("anchor_w2_w5"), anchorWeights);
    context.insert(QStringLiteral("exploration_fraction"), config.explorationFraction);
    context.insert(QStringLiteral("constraint_switches"), QJsonObject{
        {QStringLiteral("point_coverage"), config.enablePointCoverageConstraint},
        {QStringLiteral("block_coverage"), config.enableBlockCoverageConstraint},
        {QStringLiteral("fit_coverage"), config.enableFitCoverageConstraint},
        {QStringLiteral("normal_displacement"), config.enableNormalDisplacementConstraint},
        {QStringLiteral("block_depth_contrast"), config.enableBlockContrastConstraint}});
    context.insert(QStringLiteral("geometry_grid"), QJsonArray{phase_tuning::kBlockRows, phase_tuning::kBlockColumns});
    context.insert(QStringLiteral("geometry_reference_window"), config.windows[config.geometryWindowIndex]);
    context.insert(QStringLiteral("lost_point_penalty_enabled"), config.enableLostPointPenalty);
    context.insert(QStringLiteral("minimum_baseline_centers"), config.minimumBaselineCenters);
    context.insert(QStringLiteral("minimum_epsilon"), config.minimumEpsilon);
    context.insert(QStringLiteral("float_precision_factor"), config.floatPrecisionFactor);
    context.insert(QStringLiteral("minimum_coverage"), config.minimumCoverage);
    context.insert(QStringLiteral("minimum_block_coverage"), config.minimumBlockCoverage);
    context.insert(QStringLiteral("minimum_fit_coverage"), config.minimumFitCoverage);
    context.insert(QStringLiteral("lost_point_penalty"), config.lostPointPenalty);
    context.insert(QStringLiteral("normal_displacement_median_factor"), config.displacementMedianFactor);
    context.insert(QStringLiteral("normal_displacement_p95_factor"), config.displacementP95Factor);
    context.insert(QStringLiteral("block_contrast_relative_limit"), config.blockContrastRelativeLimit);
    context.insert(QStringLiteral("block_contrast_noise_factor"), config.blockContrastNoiseFactor);
    context.insert(QStringLiteral("spatial_sigma_per_window"), config.spatialSigmaPerWindow);
    context.insert(QStringLiteral("minimum_neighbor_fraction"), config.minimumNeighborFraction);
    context.insert(QStringLiteral("huber_factor"), config.huberFactor);
    context.insert(QStringLiteral("robust_fit_enabled"), config.enableRobustFit);
    context.insert(QStringLiteral("residual_weights"), QJsonArray{config.residualWeights[0], config.residualWeights[1], config.residualWeights[2]});
    const std::string metadata = QJsonDocument(context).toJson(QJsonDocument::Compact).toStdString();
    struct Work { phase_tuning::RunResult result; std::string csv; };
    auto work = std::make_shared<Work>();
    auto cancellation = std::make_shared<std::atomic_bool>(false);
    tuningCancellation_ = cancellation;
    computationRunning_ = true;
    selectRoiButton_->setChecked(false);
    setStatus(QStringLiteral("状态：开始自动调参：%1组候选 + 文件头部配置的基线；全局估噪、5层、w1=1；7/11/15窗口等权。可再次点击按钮停止并导出。配置：phaseautotuning.h 文件头部。").arg(config.samples));
    updateAvailableActions();
    const cv::Size leftSize(leftImages_[0].width(), leftImages_[0].height());
    const cv::Size rightSize(rightImages_[0].width(), rightImages_[0].height());
    auto* worker = QThread::create([this, work, cancellation, images = std::move(images), options, config,
                                   left = leftImages_, right = rightImages_, dual, calibration, leftSize, rightSize,
                                   metadata]() mutable {
        try {
            copyStereoFrames(images, dual, left, right);
            ThreeFrequencyFourStepReconstructor solver;
            if (solver.buildCoordinateLut(leftSize, rightSize, calibration.toStdString(), &work->result.error)) {
                work->result = phase_tuning::run(solver, images, options, config, *cancellation,
                    [this](int done, int total, const phase_tuning::Trial& t) {
                        const QString message = QStringLiteral("状态：调参 %1/%2 · %3 · 分数 %4 · %5 ms%6")
                            .arg(done).arg(total).arg(t.baseline ? QStringLiteral("配置基线") : t.completed ? t.feasible ? QStringLiteral("约束通过") : QStringLiteral("约束未通过") : QStringLiteral("计算失败"))
                            .arg(std::isfinite(t.score) ? QString::number(t.score, 'g', 6) : QStringLiteral("—"))
                            .arg(t.milliseconds, 0, 'f', 0).arg(t.reason.empty() ? QString() : QStringLiteral(" · ") + QString::fromUtf8(t.reason.c_str()));
                        QMetaObject::invokeMethod(this, [this, message]() { setStatus(message); }, Qt::QueuedConnection);
                    });
            }
        } catch (const std::exception& e) { work->result.error = e.what(); }
          catch (...) { work->result.error = "Unknown automatic tuning error."; }
        work->csv = phase_tuning::csv(work->result, config, metadata);
    });
    pointWorker_ = worker; worker->setParent(this);
    connect(worker, &QThread::finished, this, [this, work, path]() {
        computationRunning_ = false; tuningCancellation_.reset(); updateAvailableActions();
        if (work->result.trials.empty()) {
            setStatus(QStringLiteral("状态：调参未能开始：%1").arg(QString::fromUtf8(work->result.error.c_str()))); return;
        }
        QSaveFile file(path);
        const QByteArray bytes = QByteArray::fromHex("efbbbf") + QByteArray::fromStdString(work->csv);
        if (!file.open(QIODevice::WriteOnly) || file.write(bytes) != bytes.size() || !file.commit()) {
            setStatus(QStringLiteral("状态：调参结束，但CSV写入失败：%1").arg(file.errorString())); return;
        }
        int eligible = 0; for (const auto& t : work->result.trials) if (t.completed && t.feasible) ++eligible;
        setStatus(QStringLiteral("状态：%1，已按排名导出 %2 行（含基线、未通过约束与失败记录），约束通过 %3 行。CSV：%4%5")
            .arg(work->result.cancelled ? QStringLiteral("调参已停止") : QStringLiteral("调参结束"))
            .arg(work->result.trials.size()).arg(eligible).arg(QFileInfo(path).absoluteFilePath())
            .arg(work->result.error.empty() ? QString() : QStringLiteral(" · ") + QString::fromUtf8(work->result.error.c_str())));
    });
    connect(worker, &QThread::finished, worker, &QObject::deleteLater);
    worker->start();
}

void DeveloperTestPage::computePointResidual()
{
    if (computationRunning_ || !imagesLoaded_ || loadedImageCount_ < requiredImageCount()) return;
    const QString calibrationPath = calibrationEdit_->text().trimmed();
    if (!QFileInfo(calibrationPath).isFile()) {
        setStatus(QStringLiteral("状态：请先选择有效的双目标定文件。"));
        return;
    }
    ThreeFrequencyFourStepImages images;
    ThreeFrequencyFourStepOptions options;
    const bool dual = dualPhaseMode();
    options.matchingMode = dual ? ThreeFrequencyFourStepMatchingMode::DualPhase
                               : ThreeFrequencyFourStepMatchingMode::PhaseAndEpipolar;
    options.phaseEnhancement = phaseEnhancementEditor_->options();
    options.retainMatchDiagnostics = false;
    options.subpixelMethod = static_cast<SubpixelRefinementMethod>(subpixelMethodCombo_->currentData().toInt());
    options.refractiveOptimization = refractiveOptimizationEditor_->options();
    options.epipolarSearchRadiusPixels = epipolarRadiusSpinBox_->value();
    for (int direction = 0; direction < (dual ? 2 : 1); ++direction) {
        auto& d = options.directions[direction];
        d.fringePeriods = fringePeriods(direction);
        d.rejectInconsistentMiddleFrequencyOrder = middleOrderConsistencyCheckBoxes_[direction]->isChecked();
        d.enableHeterodyneResidualRejection = residualCheckBoxes_[direction]->isChecked();
        d.maximumHeterodyneResidualRadians = residualSpinBoxes_[direction]->value();
        d.enableModulationRegionSelection = modulationRegionCheckBoxes_[direction]->isChecked();
        d.modulationRegionThreshold = modulationSpinBoxes_[direction]->value();
        d.minimumComponentRelativeSize = componentRelativeSizeSpinBox_->value() / 100.0;
        options.projectorCoordinateSearchRadiusPixels[direction] = matchingRadiusSpinBoxes_[direction]->value();
        }
    if (phaseInputMode()) phase_input::fill(images, leftPhases_, rightPhases_, loadedImageCount_, dual);
    const auto cvRoi = [](const QRect& roi) {
        return roi.isValid() ? cv::Rect(roi.x(), roi.y(), roi.width(), roi.height()) : cv::Rect();
    };
    images.leftRoi = cvRoi(cameraRois_[0]);
    images.rightRoi = cvRoi(cameraRois_[1]);
    PointCloudResidualOptions fitOptions;
    fitOptions.windowSize = pointWindowSpinBox_->value();
    fitOptions.minimumNeighbors = pointMinimumNeighborsSpinBox_->value();
    fitOptions.spatialSigmaPixels = pointSpatialSigmaSpinBox_->value();
    fitOptions.enableRobustFit = pointRobustCheckBox_->isChecked();
    fitOptions.huberFactor = pointHuberFactorSpinBox_->value();
    const float colorUpper = static_cast<float>(pointColorUpperSpinBox_->value());
    const int fullWidth = leftImages_[0].width(), fullHeight = leftImages_[0].height();
    const cv::Size rightSize(rightImages_[0].width(), rightImages_[0].height());
    QString parameterSummary = QStringLiteral("%1 · %2 · 评价窗口 %3×%3 / 最少邻点 %4 / 空间σ=%5 px / 评价Huber=%6 · 色标 0～%7（T 的单位）")
        .arg(dual ? QStringLiteral("双相位") : QStringLiteral("单相位"), subpixelMethodCombo_->currentText())
        .arg(fitOptions.windowSize).arg(fitOptions.minimumNeighbors).arg(fitOptions.spatialSigmaPixels)
        .arg(fitOptions.enableRobustFit ? QString::number(fitOptions.huberFactor) : QStringLiteral("关闭"))
        .arg(colorUpper);
    struct Work {
        DisplayMap statusMap, residualMap;
        QString statistics;
        bool noEvaluation = false;
    };
    computationRunning_ = true;
    selectRoiButton_->setChecked(false);
    setStatus(QStringLiteral("状态：正在按当前参数执行完整重建与二次拟合评价……"));
    updateAvailableActions();
    mapTask_.start<Work>(this,
        [images = std::move(images), options, fitOptions, calibrationPath, fullWidth, fullHeight, rightSize,
         left = leftImages_, right = rightImages_, dual, colorUpper, parameterSummary](Work& work, QString& error) mutable {
            if (images.inputKind == ThreeFrequencyInputKind::IntensityFourStep) copyStereoFrames(images, dual, left, right);
            ThreeFrequencyFourStepReconstructor solver;
            PointCloudResidualResult result;
            std::string detail;
            if (!solver.buildCoordinateLut(cv::Size(fullWidth, fullHeight), rightSize, calibrationPath.toUtf8().toStdString(), &detail)
                || !solver.computePointCloudResidualMap(images, options, fitOptions, &result, &detail)) {
                error = QString::fromUtf8(detail.c_str());
                return;
            }
            const auto& counts = result.statusCounts;
            const auto evaluated = counts[static_cast<int>(PointCloudFitStatus::Evaluated)];
            const double coverage = result.reconstruction.pointCloudCount == 0 ? 0.0
                : 100.0 * evaluated / result.reconstruction.pointCloudCount;
            work.statistics = QStringLiteral("三维点 %1 · 已评价 %2（点云覆盖率 %3%）· 无三维点 %4 / 邻点不足 %5 / 退化 %6\n中位数 %7 · P95 %8 · RMS %9 · 最大 %10（T 的单位；仅统计评价成功点）")
                .arg(qulonglong(result.reconstruction.pointCloudCount)).arg(qulonglong(evaluated)).arg(coverage, 0, 'f', 2)
                .arg(qulonglong(counts[0])).arg(qulonglong(counts[1])).arg(qulonglong(counts[2]))
                .arg(result.median, 0, 'g', 6).arg(result.percentile95, 0, 'g', 6)
                .arg(result.rms, 0, 'g', 6).arg(result.maximum, 0, 'g', 6);
            if (static_cast<int>(options.subpixelMethod) >= 4) work.statistics += QStringLiteral("\n") + refractiveDiagnosticDescription(result.reconstruction.refractiveDiagnostics);
            std::vector<float> states(result.fitStatus.begin(), result.fitStatus.end());
            work.statusMap = makeDisplayMap(QStringLiteral("左相机 · 点云二次拟合状态"),
                QStringLiteral("left_point_cloud_quadratic_status"), DisplayMapKind::PointCloudFitStatus,
                QStringLiteral("状态码"), 0, fullWidth, fullHeight, result.originX, result.originY,
                result.width, result.height, std::move(states));
            work.statusMap.detail = parameterSummary + QStringLiteral("\n黑=无三维点，黄=邻点不足，紫=退化，绿=评价成功。\n") + work.statistics;
            work.residualMap = makeDisplayMap(QStringLiteral("左相机 · 点云二次拟合法向残差"),
                QStringLiteral("left_point_cloud_quadratic_normal_residual"), DisplayMapKind::PointCloudNormalResidual,
                QStringLiteral("T 的长度单位"), 0, fullWidth, fullHeight, result.originX, result.originY,
                result.width, result.height, std::move(result.normalResiduals), colorUpper);
            work.residualMap.detail = parameterSummary + QStringLiteral("\n") + work.statistics;
            work.noEvaluation = evaluated == 0;
        },
        [this](Work work, const QString& error, qint64 elapsed) {
            computationRunning_ = false;
            if (!error.isEmpty()) {
                setStatus(QStringLiteral("状态：点云残差计算失败。%1").arg(error));
                updateAvailableActions();
                return;
            }
            cameraSideCombo_->setCurrentIndex(0);
            storeDisplayMap(std::move(work.statusMap));
            storeDisplayMap(std::move(work.residualMap));
            setStatus(QStringLiteral("状态：点云二次拟合评价完成，耗时 %1 ms。%2%3")
                .arg(elapsed).arg(work.statistics)
                .arg(work.noEvaluation ? QStringLiteral("\n本次没有可评价点，请检查状态图与匹配参数；零统计值不代表表面平滑。") : QString()));
        });
}

void DeveloperTestPage::computeDiagnosticMap(DiagnosticMapKind diagnosticKind)
{
    if (phaseInputMode() && diagnosticKind != DiagnosticMapKind::WrappedPhase
        && diagnosticKind != DiagnosticMapKind::CosineComponent
        && diagnosticKind != DiagnosticMapKind::SineComponent) return;
    if (!imagesLoaded_ || loadedImageCount_ < requiredImageCount()
        || computationRunning_) {
        return;
    }
    if (diagnosticKind == DiagnosticMapKind::ModulationBands
        && modulationBandThresholdSpinBoxes_[0]->value() >= modulationBandThresholdSpinBoxes_[1]->value()) {
        setStatus(QStringLiteral("状态：低档/中档阈值必须小于中档/高档阈值。"));
        return;
    }

    if (diagnosticKind == DiagnosticMapKind::WrappedPhase
        || diagnosticKind == DiagnosticMapKind::CosineComponent
        || diagnosticKind == DiagnosticMapKind::SineComponent) {
        const int side = selectedCameraSide(), direction = selectedDirection();
        const QString enhancementDescription = phaseEnhancementEditor_->description();
        computationRunning_ = true;
        selectRoiButton_->setChecked(false);
        updateAvailableActions();
        setStatus(QStringLiteral("状态：正在解算三频相位分量……"));
        mapTask_.start<std::vector<DisplayMap>>(this,
            [backend = reconstructor_.get(), inputs = std::array<RegionInput, 2>{{regionInput(0), regionInput(1)}},
             enhancement = phaseEnhancementEditor_->options(), enhancementDescription, side, direction, diagnosticKind]
            (std::vector<DisplayMap>& maps, QString& error) {
                const bool dual = inputs[0].dual;
                const bool wrappedInput = inputs[0].wrapped;
                ThreeFrequencyFourStepImages input;
                for (int cameraSide = 0; cameraSide < 2; ++cameraSide) {
                    const auto& source = inputs[cameraSide];
                    QRect roi;
                    if (!selectCalculationRegion(source, &roi, &error)) return;
                    (cameraSide == 0 ? input.leftRoi : input.rightRoi) = cv::Rect(roi.x(), roi.y(), roi.width(), roi.height());
                    auto& camera = cameraSide == 0 ? input.left : input.right;
                    if (!wrappedInput) {
                        for (int d = 0; d < (dual ? 2 : 1); ++d) {
                            const int group = threeFrequencyFourStepInputGroup(d, dual);
                            for (int f = 0; f < 3; ++f)
                                for (int step = 0; step < 4; ++step)
                                    camera[d][f][step] = copyToOpenCvGrayscale(source.images[group * 12 + f * 4 + step]);
                        }
                    }
                }
                if (wrappedInput) phase_input::fill(input, inputs[0].phases, inputs[1].phases, inputs[0].imageCount, dual);
                ThreeFrequencyFourStepOptions options;
                options.matchingMode = dual ? ThreeFrequencyFourStepMatchingMode::DualPhase
                                            : ThreeFrequencyFourStepMatchingMode::PhaseAndEpipolar;
                options.directions = inputs[0].directions;
                for (auto& d : options.directions) d.enableModulationRegionSelection = false;
                options.phaseEnhancement = enhancement;
                ThreeFrequencyFourStepProjectorCoordinateResult result;
                std::string detail;
                if (!backend->computeProjectorCoordinateMaps(input, options, &result, &detail)) {
                    error = QString::fromUtf8(detail.c_str());
                    return;
                }
                const bool wrapped = diagnosticKind == DiagnosticMapKind::WrappedPhase;
                const bool cosine = diagnosticKind == DiagnosticMapKind::CosineComponent;
                const QString name = wrapped ? QStringLiteral("包裹相位") : cosine ? QStringLiteral("增强后 C") : QStringLiteral("增强后 S");
                const QString fileName = wrapped ? QStringLiteral("wrapped_phase") : cosine ? QStringLiteral("cosine_c") : QStringLiteral("sine_s");
                for (int f = 0; f < 3; ++f) {
                    auto& map = wrapped ? result.wrappedPhaseMaps[side][direction][f]
                        : cosine ? result.cosineComponentMaps[side][direction][f] : result.sineComponentMaps[side][direction][f];
                    DisplayMap display = makeDisplayMap(
                        QStringLiteral("%1相机 · 投影%2 · T%3 · %4（%5）")
                            .arg(side == 0 ? QStringLiteral("左") : QStringLiteral("右"))
                            .arg(direction == 0 ? QStringLiteral("X") : QStringLiteral("Y"))
                            .arg(f + 1).arg(name).arg(enhancementDescription),
                        QStringLiteral("%1_projector_%2_t%3_%4")
                            .arg(side == 0 ? QStringLiteral("left") : QStringLiteral("right"))
                            .arg(direction == 0 ? QStringLiteral("x") : QStringLiteral("y")).arg(f + 1).arg(fileName),
                        wrapped ? DisplayMapKind::WrappedPhase : DisplayMapKind::SignedScalar,
                        wrapped ? QStringLiteral("rad") : wrappedInput ? QStringLiteral("无量纲") : QStringLiteral("灰度级"), side,
                        inputs[side].images.front().width(),
                        inputs[side].images.front().height(),
                        map.originX, map.originY, map.width, map.height, std::move(map.values));
                    display.detail = wrappedInput
                        ? QStringLiteral("TIFF相位构造C=cosφ、S=sinφ；按界面顺序增强：%1。C/S为无量纲分量，不含原始条纹幅度；全部滤波旁路时保留输入相位原值。")
                            .arg(enhancementDescription)
                        : QStringLiteral("完整增强流程：%1；%2")
                        .arg(enhancementDescription, wrapped ? QStringLiteral("由增强后C/S合成相位") : QStringLiteral("输出C/S为灰度幅度单位；每个归一化滤波阶段滤后乘回该阶段输入幅度"));
                    maps.push_back(std::move(display));
                }
            },
            [this](std::vector<DisplayMap> maps, const QString& error, qint64 elapsed) {
                finishDiagnosticMaps(std::move(maps), error, elapsed);
            });
        return;
    }

    const int cameraSide = selectedCameraSide();
    const int direction = selectedDirection();
    const std::array<QImage, 24>& cameraImages
        = cameraSide == 0 ? leftImages_ : rightImages_;
    const int fullWidth = cameraImages.front().width();
    const int fullHeight = cameraImages.front().height();
    QRect region = cameraRois_[cameraSide].isValid()
        ? cameraRois_[cameraSide]
        : QRect(0, 0, fullWidth, fullHeight);
    const QString cameraNames[] = {
        QStringLiteral("左相机 L"), QStringLiteral("右相机 R")
    };
    const QString directionNames[] = {
        QStringLiteral("投影 X"), QStringLiteral("投影 Y")
    };
    const QString fileCameraNames[] = {
        QStringLiteral("left"), QStringLiteral("right")
    };
    const QString fileDirectionNames[] = {
        QStringLiteral("projector_x"), QStringLiteral("projector_y")
    };
    const QString diagnosticNames[] = {
        QStringLiteral("包裹相位 φ(x,y)"),
        QStringLiteral("平均光强 A(x,y)"),
        QStringLiteral("余弦分量 C(x,y)"),
        QStringLiteral("正交分量 S(x,y)"),
        QStringLiteral("调制度 B(x,y)"),
        QStringLiteral("残差 r(x,y)"),
        QStringLiteral("归一化残差 r/A"),
        QStringLiteral("调制度三档分布")
    };
    const QString diagnosticFileNames[] = {
        QStringLiteral("wrapped_phase"),
        QStringLiteral("average_a"),
        QStringLiteral("cosine_c"),
        QStringLiteral("sine_s"),
        QStringLiteral("modulation_b"),
        QStringLiteral("residual_r"),
        QStringLiteral("normalized_residual_r_over_a"),
        QStringLiteral("modulation_bands")
    };
    const int diagnosticIndex = static_cast<int>(diagnosticKind);
    DisplayMapKind displayKind = DisplayMapKind::Scalar;
    QString unit = QStringLiteral("灰度级");
    if (diagnosticKind == DiagnosticMapKind::WrappedPhase) {
        displayKind = DisplayMapKind::WrappedPhase;
        unit = QStringLiteral("rad");
    } else if (diagnosticKind == DiagnosticMapKind::ModulationBands) {
        displayKind = DisplayMapKind::ModulationBands;
    } else if (diagnosticKind == DiagnosticMapKind::AverageIntensity
               || diagnosticKind == DiagnosticMapKind::Modulation) {
        displayKind = DisplayMapKind::GrayscaleScalar;
    } else if (diagnosticKind == DiagnosticMapKind::CosineComponent
               || diagnosticKind == DiagnosticMapKind::SineComponent) {
        displayKind = DisplayMapKind::SignedScalar;
    } else if (diagnosticKind == DiagnosticMapKind::Residual) {
        displayKind = DisplayMapKind::GrayscaleSigned;
    } else if (diagnosticKind == DiagnosticMapKind::NormalizedResidual) {
        displayKind = DisplayMapKind::GrayscaleSigned;
        unit = QStringLiteral("无量纲");
    }

    selectRoiButton_->setChecked(false);
    computationRunning_ = true;
    updateAvailableActions();
    setStatus(
        QStringLiteral("状态：正在分别计算 T1/T2/T3 的 %1……")
            .arg(diagnosticNames[diagnosticIndex]));
    const int group = threeFrequencyFourStepInputGroup(direction, dualPhaseMode());
    const auto periods = fringePeriods(direction);
    const std::array<double, 2> bandThresholds{{modulationBandThresholdSpinBoxes_[0]->value(),
                                                modulationBandThresholdSpinBoxes_[1]->value()}};
    mapTask_.start<std::vector<DisplayMap>>(this,
        [cameraImages, region, fullWidth, fullHeight, group, periods, bandThresholds, diagnosticKind, displayKind, unit,
         cameraSide, direction, cameraName = cameraNames[cameraSide], directionName = directionNames[direction],
         fileCamera = fileCameraNames[cameraSide], fileDirection = fileDirectionNames[direction],
         diagnosticName = diagnosticNames[diagnosticIndex], diagnosticFile = diagnosticFileNames[diagnosticIndex]]
        (std::vector<DisplayMap>& maps, QString&) {
            for (int frequency = 0; frequency < kFrequencyCount; ++frequency) {
                const int firstImageIndex = group * kImageCountPerDirection
                    + frequency * kPhaseStepCount;
                std::array<cv::Mat, kPhaseStepCount> sourceImages;
                for (int phaseStep = 0; phaseStep < kPhaseStepCount; ++phaseStep) {
                    sourceImages[phaseStep] = copyToOpenCvGrayscale(
                        cameraImages[firstImageIndex + phaseStep]);
                }

                std::vector<float> values(
                    static_cast<std::size_t>(region.width()) * region.height());
                const auto intensityAt = [&sourceImages](int phaseStep, int x, int y) {
                    const cv::Mat& image = sourceImages[phaseStep];
                    return image.type() == CV_16UC1
                        ? static_cast<float>(image.at<std::uint16_t>(y, x))
                        : static_cast<float>(image.at<std::uint8_t>(y, x));
                };
                for (int localY = 0; localY < region.height(); ++localY) {
                    const int y = region.y() + localY;
                    for (int localX = 0; localX < region.width(); ++localX) {
                        const int x = region.x() + localX;
                        const float intensity1 = intensityAt(0, x, y);
                        const float intensity2 = intensityAt(1, x, y);
                        const float intensity3 = intensityAt(2, x, y);
                        const float intensity4 = intensityAt(3, x, y);
                        const float average = 0.25F * (
                            intensity1 + intensity2 + intensity3 + intensity4);
                        const float cosine = intensity1 - intensity3;
                        const float sine = intensity4 - intensity2;
                        const float modulation = 0.5F * std::hypot(cosine, sine);
                        const float residual
                            = (intensity1 + intensity3) - (intensity2 + intensity4);
                        float value = 0.0F;
                        switch (diagnosticKind) {
                        case DiagnosticMapKind::WrappedPhase:
                    case DiagnosticMapKind::CosineComponent:
                    case DiagnosticMapKind::SineComponent:
                        break; // These maps are computed by the phase solver above.
                    case DiagnosticMapKind::AverageIntensity:
                            value = average;
                            break;
                        case DiagnosticMapKind::Modulation:
                        case DiagnosticMapKind::ModulationBands:
                            value = modulation;
                            break;
                        case DiagnosticMapKind::Residual:
                            value = residual;
                            break;
                        case DiagnosticMapKind::NormalizedResidual:
                            value = average > std::numeric_limits<float>::epsilon()
                                ? residual / average
                                : std::numeric_limits<float>::quiet_NaN();
                            break;
                        }
                        values[static_cast<std::size_t>(localY) * region.width() + localX]
                            = value;
                    }
                }

                maps.push_back(makeDisplayMap(
                    QStringLiteral("%1 · %2 · T%3=%4 · %5")
                        .arg(cameraName, directionName)
                        .arg(frequency + 1)
                        .arg(periods[frequency])
                        .arg(diagnosticName),
                    QStringLiteral("%1_%2_t%3_%4")
                        .arg(fileCamera, fileDirection)
                        .arg(frequency + 1)
                        .arg(diagnosticFile),
                    displayKind,
                    unit,
                    cameraSide,
                    fullWidth,
                    fullHeight,
                    region.x(),
                    region.y(),
                    region.width(),
                    region.height(),
                    std::move(values), 0.0F, bandThresholds));
            }
        },
        [this](std::vector<DisplayMap> maps, const QString& error, qint64 elapsed) {
            finishDiagnosticMaps(std::move(maps), error, elapsed);
        });
}

void DeveloperTestPage::finishDiagnosticMaps(std::vector<DisplayMap> maps, const QString& error, qint64 elapsed)
{
    computationRunning_ = false;
    if (!error.isEmpty()) {
        setStatus(QStringLiteral("状态：诊断计算失败。%1").arg(error));
        updateAvailableActions();
        QMessageBox::warning(this, QStringLiteral("诊断计算失败"), error);
        return;
    }
    for (auto& map : maps) storeDisplayMap(std::move(map));
    setStatus(QStringLiteral("状态：已生成 %1 张诊断图，耗时 %2 ms。").arg(maps.size()).arg(elapsed));
}

void DeveloperTestPage::updateModulationBandControls()
{
    const double low = modulationBandThresholdSpinBoxes_[0]->value();
    const double high = modulationBandThresholdSpinBoxes_[1]->value();
    const bool ordered = low < high;
    modulationBandLegendLabel_->setText(ordered
        ? QStringLiteral("<span style='color:#dc3545'>■</span> 低：B &lt; %1　"
                         "<span style='color:#ffc107'>■</span> 中：%1 ≤ B &lt; %2　"
                         "<span style='color:#198754'>■</span> 高：B ≥ %2<br>"
                         "调整阈值后点击生成按钮重新生成三张图。")
            .arg(low, 0, 'f', 2).arg(high, 0, 'f', 2)
        : QStringLiteral("低档/中档阈值必须小于中档/高档阈值。"));
    modulationBandsButton_->setEnabled(ordered && !computationRunning_
        && imagesLoaded_ && loadedImageCount_ >= requiredImageCount());
    for (auto* threshold : modulationBandThresholdSpinBoxes_) threshold->setEnabled(!computationRunning_);
}

void DeveloperTestPage::updateModeUi()
{
    const bool dual = dualPhaseMode();
    parameterModeCombo_->setItemText(0, phaseInputMode()
        ? QStringLiteral("三频相位解算与匹配参数") : QStringLiteral("三频四步解算与匹配参数"));
    phaseModeButton_->setText(dual
        ? QStringLiteral("输出方式：24 张 / 投影 X + Y 相位")
        : QStringLiteral("输出方式：前 12 张 / 投影 X 相位"));
    phaseModeButton_->setToolTip(dual
        ? QStringLiteral("输入顺序：1～12张横条纹 / Y，13～24张竖条纹 / X")
        : QStringLiteral("输入12张竖条纹 / X"));
    if (phaseInputMode()) {
        phaseModeButton_->setText(dual ? QStringLiteral("输出方式：6张TIFF / X + Y相位") : QStringLiteral("输出方式：3张TIFF / X相位"));
        phaseModeButton_->setToolTip(QStringLiteral("每侧需6张TIFF，先Y后X，各方向按T1/T2/T3排序。"));
    }
    phaseStepCombo_->setVisible(!phaseInputMode());
    showSourceButton_->setText(phaseInputMode() ? QStringLiteral("显示输入相位") : QStringLiteral("显示原图"));
    wrappedPhaseButton_->setToolTip(phaseInputMode() ? QStringLiteral("显示三频包裹相位（rad）：由TIFF构造单位圆C/S，可选归一化C/S增强后恢复相位；保留NaN标记ROI及手动ROI。") : wrappedPhaseButton_->property("calculationHelp").toString());
    projectorYParameterBox_->setVisible(dual);
    if (!dual && directionCombo_->currentIndex() != 0) {
        directionCombo_->setCurrentIndex(0);
    }
    directionCombo_->setEnabled(dual && !computationRunning_);
    if (imagesLoaded_) {
        dataStatusLabel_->setText(
            QStringLiteral("每侧共同可用 %1 张，L %2×%3；当前模式需要每侧 %4 张，R %5×%6。")
                .arg(loadedImageCount_)
                .arg(leftImages_.front().width())
                .arg(leftImages_.front().height())
                .arg(requiredImageCount()).arg(rightImages_.front().width()).arg(rightImages_.front().height()));
    }
    const QSignalBlocker listBlocker(imageList_);
    imageList_->clear();
    for (int i = 0; i < requiredImageCount(); ++i) {
        const int groupSize = phaseInputMode() ? 3 : 12;
        const QString d = dual && i < groupSize ? QStringLiteral("Y") : QStringLiteral("X");
        const int f = (i % groupSize) / (phaseInputMode() ? 1 : 4);
        imageList_->addItem(phaseInputMode()
            ? QStringLiteral("%1 · 投影%2 · T%3 · TIFF包裹相位%4").arg(i + 1).arg(d).arg(f + 1)
                .arg(imagesLoaded_ && i < loadedImageCount_ ? QStringLiteral(" · 已读取") : QStringLiteral(" · 未读取"))
            : QStringLiteral("%1 · 投影%2 · T%3 · 相移步%4%5").arg(i + 1).arg(d).arg(f + 1).arg(i % 4 + 1)
                .arg(imagesLoaded_ && i < loadedImageCount_ ? QStringLiteral(" · 已读取") : QStringLiteral(" · 未读取")));
    }
    updateAvailableActions();
}

void DeveloperTestPage::updateAvailableActions()
{
    refractiveOptimizationEditor_->setMethod(static_cast<SubpixelRefinementMethod>(subpixelMethodCombo_->currentData().toInt()));
    imageList_->setEnabled(imagesLoaded_ && !computationRunning_);
    inputModeButton_->setEnabled(!computationRunning_);
    phaseEnhancementEditor_->setBusy(computationRunning_);
    phaseEnhancementEditor_->setWrappedPhaseInput(phaseInputMode());
    phaseEnhancementEditor_->setEnabled(!computationRunning_);
    updateModulationBandControls();
    const bool enoughImages = imagesLoaded_
        && loadedImageCount_ >= requiredImageCount();
    pointResidualBox_->setEnabled(!computationRunning_);
    pointResidualButton_->setEnabled(!computationRunning_ && enoughImages
        && QFileInfo(calibrationEdit_->text().trimmed()).isFile());
    pointResidualButton_->setToolTip(QStringLiteral("需要左右图像与标定文件；按当前相位增强、ROI、解算与匹配参数完整重建一次。"));
    const bool tuning = bool(tuningCancellation_);
    automaticTuningButton_->setEnabled(tuning || (!phaseInputMode() && !computationRunning_ && enoughImages
        && QFileInfo(calibrationEdit_->text().trimmed()).isFile()
        && cameraRois_[0].isValid() && cameraRois_[1].isValid()));
    automaticTuningButton_->setText(tuning ? QStringLiteral("停止调参并导出已完成结果")
                                         : QStringLiteral("一键调参并导出排名 CSV"));
    automaticTuningButton_->setToolTip(QStringLiteral("需要标定和左右相机手动ROI。搜索配置位于 phaseautotuning.h 头部；固定全局估噪、5层、首层权重1，7/11/15窗口等权评分。只导出参数、排名与评价统计，不保存点云。"));
    matchingRadiusSpinBoxes_[1]->setEnabled(!computationRunning_ && dualPhaseMode());
    epipolarRadiusSpinBox_->setEnabled(false);
    pointHuberFactorSpinBox_->setEnabled(!computationRunning_ && pointRobustCheckBox_->isChecked());
    selectDataDirectoryButton_->setEnabled(!computationRunning_);
    calibrationEdit_->setEnabled(!computationRunning_);
    calibrationBrowseButton_->setEnabled(!computationRunning_);
    parameterStack_->setEnabled(!computationRunning_);
    phaseModeButton_->setEnabled(false);
    cameraSideCombo_->setEnabled(imagesLoaded_ && !computationRunning_);
    directionCombo_->setEnabled(
        imagesLoaded_ && dualPhaseMode() && !computationRunning_);
    frequencyCombo_->setEnabled(imagesLoaded_ && !computationRunning_);
    phaseStepCombo_->setEnabled(imagesLoaded_ && !computationRunning_ && !phaseInputMode());
    showSourceButton_->setEnabled(imagesLoaded_ && !computationRunning_);
    computeButton_->setEnabled(enoughImages && !computationRunning_);
    const QString calculationHelp = phaseInputMode()
        ? QStringLiteral("导入相位经可选单位圆C/S归一化C/S增强后进行三频外差展开；保留NaN标记ROI、手动ROI和外差一致性判定。")
        : computeButton_->property("calculationHelp").toString();
    const QString availability = computeButton_->isEnabled()
        ? QString()
        : (imagesLoaded_
               ? QStringLiteral("<br><br><b>当前不可用：</b>当前模式需要左右相机各 %1 张图像。")
                     .arg(requiredImageCount())
               : QStringLiteral("<br><br><b>当前不可用：</b>请先选择图像目录。"));
    computeButton_->setToolTip(calculationHelp + availability);
    const std::array<QPushButton*, 7> diagnosticButtons{{
        wrappedPhaseButton_, averageIntensityButton_, cosineComponentButton_,
        sineComponentButton_, modulationButton_, residualButton_,
        normalizedResidualButton_
    }};
    for (QPushButton* button : diagnosticButtons) {
        button->setEnabled(enoughImages && !computationRunning_
            && (!phaseInputMode() || button == wrappedPhaseButton_
                || button == cosineComponentButton_ || button == sineComponentButton_));
    }
    for (auto* button : {cosineComponentButton_, sineComponentButton_})
        button->setToolTip(phaseInputMode()
            ? QStringLiteral("由TIFF相位构造C=cosφ、S=sinφ，显示可选归一化C/S增强后的分量。无量纲，不含原始条纹幅度。")
            : button->property("calculationHelp").toString());
    for (int direction = 0; direction < 2; ++direction) {
        const bool enabled = !computationRunning_
            && (direction == 0 || dualPhaseMode());
        middleOrderConsistencyCheckBoxes_[direction]->setEnabled(enabled);
        residualCheckBoxes_[direction]->setEnabled(enabled);
        residualSpinBoxes_[direction]->setEnabled(
            enabled && residualCheckBoxes_[direction]->isChecked());
        modulationRegionCheckBoxes_[direction]->setEnabled(enabled && !phaseInputMode());
        modulationSpinBoxes_[direction]->setEnabled(
            enabled && !phaseInputMode() && modulationRegionCheckBoxes_[direction]->isChecked());
        for (QSpinBox* spinBox : fringePeriodSpinBoxes_[direction]) {
            spinBox->setEnabled(enabled);
        }
    }
    componentRelativeSizeSpinBox_->setEnabled(!phaseInputMode() && !computationRunning_
        && (modulationRegionCheckBoxes_[0]->isChecked()
            || (dualPhaseMode() && modulationRegionCheckBoxes_[1]->isChecked())));
    mapCombo_->setEnabled(phaseMapsAvailable_ && !computationRunning_);
    const DisplayMap* displayedMap = sourcePreviewActive_
        ? nullptr : currentDisplayMap();
    const bool sourceAvailable = imagesLoaded_ && !selectedSourceImage().isNull();
    const bool hasDisplayedImage = (sourcePreviewActive_ && sourceAvailable)
        || displayedMap != nullptr;
    fitButton_->setEnabled(hasDisplayedImage && !computationRunning_);
    fftButton_->setEnabled(hasDisplayedImage && !computationRunning_);
    const int cameraSide = selectedCameraSide();
    const bool displaySupportsRoi = sourcePreviewActive_
        ? sourceAvailable
        : displayedMap != nullptr && displayedMap->cameraSide >= 0;
    selectRoiButton_->setEnabled(
        displaySupportsRoi && !computationRunning_);
    clearRoiButton_->setEnabled(
        displaySupportsRoi && !computationRunning_
        && cameraRois_[cameraSide].isValid());
    if (!selectRoiButton_->isEnabled()) {
        selectRoiButton_->setChecked(false);
    }
    saveCurrentButton_->setEnabled(
        !computationRunning_
        && hasDisplayedImage);
    saveAllButton_->setEnabled(phaseMapsAvailable_ && !computationRunning_);
    if (phaseInputMode()) {
        modulationBandsButton_->setEnabled(false);
        for (auto* threshold : modulationBandThresholdSpinBoxes_) threshold->setEnabled(false);
    }
}

void DeveloperTestPage::updateDisplayedMap()
{
    if (sourcePreviewActive_ && imagesLoaded_) {
        showSourceImage();
        return;
    }
    const DisplayMap* map = currentDisplayMap();
    if (map == nullptr) {
        if (imagesLoaded_) {
            showSourceImage();
        } else {
            imageView_->clearImage();
            mapInfoLabel_->setText(QStringLiteral("尚未加载图像。"));
        }
        return;
    }
    imageView_->setImage(map->preview);
    const bool hasCameraSide = map->cameraSide >= 0
        && map->cameraSide < static_cast<int>(cameraRois_.size());
    if (hasCameraSide) {
        imageView_->setSelectedImageRoi(cameraRois_[map->cameraSide]);
    } else {
        imageView_->clearSelectedImageRoi();
    }
    const double validPercentage = map->evaluatedPixelCount == 0 ? 0.0
        : 100.0 * static_cast<double>(map->validPixelCount)
            / static_cast<double>(map->evaluatedPixelCount);
    const QRect roi = hasCameraSide
        ? cameraRois_[map->cameraSide] : QRect();
    mapInfoLabel_->setText(
        QStringLiteral("%1 · 原图 %2 × %3 · 有效像素 %4 / 检查区域 %5（%6%）· 数值范围 %7 ～ %8 %9 · %10 · %11")
            .arg(map->name)
            .arg(map->width)
            .arg(map->height)
            .arg(static_cast<qulonglong>(map->validPixelCount))
            .arg(static_cast<qulonglong>(map->evaluatedPixelCount))
            .arg(validPercentage, 0, 'f', 2)
            .arg(map->minimum, 0, 'f', 3)
            .arg(map->maximum, 0, 'f', 3)
            .arg(map->unit)
            .arg(!hasCameraSide
                     ? QStringLiteral("整图差分")
                     : roi.isValid()
                     ? QStringLiteral("当前相机 ROI=(%1, %2, %3 × %4)")
                           .arg(roi.x()).arg(roi.y())
                           .arg(roi.width()).arg(roi.height())
                     : QStringLiteral("当前相机使用整图"))
            .arg(hasCameraSide
                     ? QStringLiteral("黑色为无效或 ROI 外像素")
                     : QStringLiteral("黑色表示零差异，白色表示当前结果中的最大差异")));
    if (!map->detail.isEmpty()) mapInfoLabel_->setText(mapInfoLabel_->text() + QStringLiteral("\n") + map->detail);
    if (map->kind == DisplayMapKind::ModulationBands) {
        QStringList statistics;
        const QString bands[] = {QStringLiteral("红/低"), QStringLiteral("黄/中"), QStringLiteral("绿/高")};
        for (int band = 0; band < 3; ++band)
            statistics.append(QStringLiteral("%1 %2 点（%3%）").arg(bands[band])
                .arg(static_cast<qulonglong>(map->modulationBandCounts[band]))
                .arg(map->evaluatedPixelCount == 0 ? 0.0 : 100.0
                    * static_cast<double>(map->modulationBandCounts[band]) / map->evaluatedPixelCount, 0, 'f', 2));
        mapInfoLabel_->setText(mapInfoLabel_->text()
            + QStringLiteral("\n三档阈值：%1 / %2 灰度级；%3。PNG为三色图，浮点TIFF保存原始调制度B。")
                .arg(map->modulationBandThresholds[0], 0, 'f', 2)
                .arg(map->modulationBandThresholds[1], 0, 'f', 2)
                .arg(statistics.join(QStringLiteral("；"))));
    }
}

bool DeveloperTestPage::currentFftInput(cv::Mat* input, QString* source, QRect* region,
                                      QString* note, QString* error) const
{
    cv::Mat values;
    int side = selectedCameraSide();
    *note = QStringLiteral("当前显示图的数值快照；X 为图像水平方向，Y 为垂直方向。");
    if (sourcePreviewActive_) {
        const QImage& image = selectedSourceImage();
        if (!imagesLoaded_ || image.isNull()) {
            *error = QStringLiteral("当前没有可分析的原图。"); return false;
        }
        if (phaseInputMode()) {
            const int index = phase_input::index(selectedDirection(), selectedFrequency(), loadedImageCount_);
            values = (side == 0 ? leftPhases_ : rightPhases_)[index];
            *note += QStringLiteral(" TIFF浮点弧度原值；2π跳变本身也会产生谐波。");
        } else values = copyToOpenCvGrayscale(image);
        *source = QStringLiteral("原图 · %1 · 投影 %2 · T%3 · I%4")
            .arg(side == 0 ? QStringLiteral("左相机 L") : QStringLiteral("右相机 R"))
            .arg(selectedDirection() == 0 ? QStringLiteral("X") : QStringLiteral("Y"))
            .arg(selectedFrequency() + 1).arg(selectedPhaseStep() + 1);
        if (phaseInputMode()) *source = QStringLiteral("输入包裹相位 · %1 · 投影%2 · T%3 · rad")
            .arg(side == 0 ? QStringLiteral("L") : QStringLiteral("R"))
            .arg(selectedDirection() == 0 ? QStringLiteral("X") : QStringLiteral("Y")).arg(selectedFrequency() + 1);
    } else {
        const DisplayMap* map = currentDisplayMap();
        if (!map || map->width <= 0 || map->height <= 0
            || map->values.size() != static_cast<std::size_t>(map->width) * map->height) {
            *error = QStringLiteral("当前计算图没有可分析的数值。"); return false;
        }
        cv::Mat view(map->height, map->width, CV_32F, const_cast<float*>(map->values.data()));
        values = view; side = map->cameraSide; *source = map->name;
        if (map->kind == DisplayMapKind::WrappedPhase)
            *note += QStringLiteral(" 当前分析包裹角度原值，2π跳变本身也会产生谐波。");
    }
    QRect crop(0, 0, values.cols, values.rows);
    if (sourcePreviewActive_ && phaseInputMode()) {
        QRect imported;
        if (!calculationRegion(side, &imported, error)) return false;
        crop = crop.intersected(imported);
    }
    if (side >= 0 && side < int(cameraRois_.size()) && cameraRois_[side].isValid())
        crop = crop.intersected(cameraRois_[side]);
    if (crop.isEmpty()) { *error = QStringLiteral("ROI 与当前图像没有交集。"); return false; }
    cv::Mat scalar;
    values(cv::Rect(crop.x(), crop.y(), crop.width(), crop.height())).convertTo(scalar, CV_64F);
    // Calculated maps live on the full image grid with NaN outside their
    // calculation rectangle. Crop that empty border without resampling.
    int x0 = scalar.cols, y0 = scalar.rows, x1 = -1, y1 = -1;
    for (int y = 0; y < scalar.rows; ++y) {
        const double* row = scalar.ptr<double>(y);
        for (int x = 0; x < scalar.cols; ++x) if (std::isfinite(row[x])) {
            x0 = std::min(x0, x); y0 = std::min(y0, y);
            x1 = std::max(x1, x); y1 = std::max(y1, y);
        }
    }
    if (x1 < x0 || y1 < y0) { *error = QStringLiteral("当前区域没有有效数值。"); return false; }
    *region = QRect(crop.x() + x0, crop.y() + y0, x1 - x0 + 1, y1 - y0 + 1);
    *input = scalar(cv::Rect(x0, y0, region->width(), region->height())).clone();
    return true;
}

void DeveloperTestPage::analyzeCurrentImageFft()
{
    cv::Mat input;
    QString source, note, error;
    QRect region;
    try {
        if (!currentFftInput(&input, &source, &region, &note, &error)) {
            setStatus(error); return;
        }
        auto* dialog = new ImageFftDialog(std::move(input), source, region, note, this);
        dialog->show();
        setStatus(QStringLiteral("频谱分析：%1，区域 (%2, %3, %4 × %5)，使用当前图的原始数值。")
            .arg(source).arg(region.x()).arg(region.y()).arg(region.width()).arg(region.height()));
    } catch (const std::exception& exception) {
        setStatus(QStringLiteral("无法分析当前图像：%1").arg(QString::fromUtf8(exception.what())));
    }
}

void DeveloperTestPage::showSourceImage()
{
    if (!imagesLoaded_) {
        return;
    }
    sourcePreviewActive_ = true;
    selectRoiButton_->setChecked(false);
    const int cameraSide = selectedCameraSide();
    const int direction = selectedDirection();
    const int frequency = selectedFrequency();
    const int phaseStep = selectedPhaseStep();
    const QSignalBlocker listBlocker(imageList_);
    imageList_->setCurrentRow(phaseInputMode()
        ? threeFrequencyFourStepInputGroup(direction, dualPhaseMode()) * 3 + frequency
        : threeFrequencyFourStepInputGroup(direction, dualPhaseMode()) * kImageCountPerDirection + frequency * kPhaseStepCount + phaseStep);
    const QImage& image = selectedSourceImage();
    imageView_->setImage(image);
    imageView_->setSelectedImageRoi(cameraRois_[cameraSide]);
    const QRect& roi = cameraRois_[cameraSide];
    mapInfoLabel_->setText(
        QStringLiteral("原始条纹图 · %1 · 投影 %2 · T%3 · I%4 · %5 × %6 · %7")
            .arg(cameraSide == 0 ? QStringLiteral("左相机 L")
                                 : QStringLiteral("右相机 R"))
            .arg(direction == 0 ? QStringLiteral("X") : QStringLiteral("Y"))
            .arg(frequency + 1)
            .arg(phaseStep + 1)
            .arg(image.width())
            .arg(image.height())
            .arg(roi.isValid()
                     ? QStringLiteral("ROI=(%1, %2, %3 × %4)")
                           .arg(roi.x()).arg(roi.y())
                           .arg(roi.width()).arg(roi.height())
                     : QStringLiteral("当前相机使用整图")));
    if (phaseInputMode()) mapInfoLabel_->setText(QStringLiteral("输入包裹相位 · %1 · 投影%2 · T%3 · [0, 2π] rad · %4×%5 · %6")
        .arg(cameraSide == 0 ? QStringLiteral("L") : QStringLiteral("R"))
        .arg(direction == 0 ? QStringLiteral("X") : QStringLiteral("Y")).arg(frequency + 1)
        .arg(image.width()).arg(image.height()).arg(roi.isValid() ? QStringLiteral("使用手动ROI") : QStringLiteral("整图")));
    if (phaseInputMode() && !image.isNull()) {
        QRect actual; QString error;
        if (calculationRegion(cameraSide, &actual, &error)) {
            imageView_->setSelectedImageRoi(actual);
            mapInfoLabel_->setText(mapInfoLabel_->text() + QStringLiteral(" · TIFF有效计算ROI=(%1,%2,%3×%4)，保留原图偏移")
                .arg(actual.x()).arg(actual.y()).arg(actual.width()).arg(actual.height()));
        } else mapInfoLabel_->setText(mapInfoLabel_->text() + QStringLiteral(" · ") + error);
    }
    if (phaseInputMode() && image.isNull()) mapInfoLabel_->setText(QStringLiteral("当前输入只有X方向三频相位，尚未读取Y方向图像。"));
    updateAvailableActions();
}

int DeveloperTestPage::storeDisplayMap(DisplayMap map)
{
    int mapIndex = -1;
    for (int index = 0; index < static_cast<int>(displayMaps_.size()); ++index) {
        if (displayMaps_[index].fileBaseName == map.fileBaseName) {
            displayMaps_[index] = std::move(map);
            mapIndex = index;
            break;
        }
    }
    if (mapIndex < 0) {
        displayMaps_.push_back(std::move(map));
        mapIndex = static_cast<int>(displayMaps_.size()) - 1;
    }

    phaseMapsAvailable_ = true;
    sourcePreviewActive_ = false;
    {
        const QSignalBlocker blocker(mapCombo_);
        mapCombo_->clear();
        for (int index = 0; index < static_cast<int>(displayMaps_.size()); ++index) {
            mapCombo_->addItem(displayMaps_[index].name, index);
        }
        mapCombo_->setCurrentIndex(mapIndex);
    }
    updateDisplayedMap();
    updateAvailableActions();
    return mapIndex;
}

void DeveloperTestPage::clearPhaseMaps(const QString& reason, bool onlyPointResidual)
{
    displayMaps_.erase(
        std::remove_if(displayMaps_.begin(), displayMaps_.end(),
                       [onlyPointResidual](const DisplayMap& map) {
                           return onlyPointResidual
                               ? map.kind == DisplayMapKind::PointCloudNormalResidual || map.kind == DisplayMapKind::PointCloudFitStatus
                               : map.phaseDependent;
                       }),
        displayMaps_.end());
    phaseMapsAvailable_ = !displayMaps_.empty();
    sourcePreviewActive_ = imagesLoaded_;
    if (mapCombo_ != nullptr) {
        const QSignalBlocker blocker(mapCombo_);
        mapCombo_->clear();
        for (int index = 0; index < static_cast<int>(displayMaps_.size()); ++index) {
            mapCombo_->addItem(displayMaps_[index].name, index);
        }
        if (!displayMaps_.empty()) {
            mapCombo_->setCurrentIndex(0);
        }
    }
    if (imageView_ != nullptr) {
        imageView_->setRoiSelectionEnabled(false);
        imageView_->clearImage();
    }
    if (mapInfoLabel_ != nullptr) {
        mapInfoLabel_->setText(QStringLiteral("尚未生成相位图。"));
    }
    if (!reason.isEmpty() && summaryLabel_ != nullptr) {
        setStatus(QStringLiteral("状态：%1").arg(reason));
    }
    if (imagesLoaded_ && !computationRunning_) {
        showSourceImage();
    } else if (!displayMaps_.empty()) {
        sourcePreviewActive_ = false;
        updateDisplayedMap();
    }
    updateAvailableActions();
}

void DeveloperTestPage::handleRoiSelected(const QRect& roi)
{
    if (!imagesLoaded_ || !roi.isValid() || computationRunning_) {
        return;
    }

    const int side = selectedCameraSide();
    const QRect clipped = roi.normalized().intersected(
        QRect(QPoint(0, 0), (side == 0 ? leftImages_ : rightImages_).front().size()));
    if (!clipped.isValid()) {
        return;
    }
    cameraRois_[side] = clipped;
    roiEdited_[side] = true;
    selectRoiButton_->setChecked(false);
    clearPhaseMaps();
    showSourceImage();
    setStatus(
        QStringLiteral("状态：已设置%1 ROI=(%2, %3, %4 × %5)，请点击需要的计算按钮。")
            .arg(side == 0 ? QStringLiteral("左相机") : QStringLiteral("右相机"))
            .arg(clipped.x()).arg(clipped.y())
            .arg(clipped.width()).arg(clipped.height()));
}

void DeveloperTestPage::clearCurrentRoi()
{
    const int cameraSide = selectedCameraSide();
    if (!imagesLoaded_ || computationRunning_
        || !cameraRois_[cameraSide].isValid()) {
        return;
    }

    cameraRois_[cameraSide] = QRect();
    roiEdited_[cameraSide] = true;
    selectRoiButton_->setChecked(false);
    clearPhaseMaps();
    showSourceImage();
    setStatus(
        QStringLiteral("状态：已清除%1 ROI，后续计算将使用整图。")
            .arg(cameraSide == 0
                     ? QStringLiteral("左相机") : QStringLiteral("右相机")));
}

void DeveloperTestPage::saveCurrentDisplayedImage()
{
    if (sourcePreviewActive_ && imagesLoaded_) {
        const QString sideName = selectedCameraSide() == 0
            ? QStringLiteral("left") : QStringLiteral("right");
        const QString directionName = selectedDirection() == 0
            ? QStringLiteral("projector_x") : QStringLiteral("projector_y");
        const QString fileName = QStringLiteral("%1_%2_t%3_i%4.png")
            .arg(sideName, directionName)
            .arg(selectedFrequency() + 1)
            .arg(selectedPhaseStep() + 1);
        const QString startPath = dataDirectoryEdit_->text().isEmpty()
            ? QDir::home().filePath(fileName)
            : QDir(dataDirectoryEdit_->text()).filePath(fileName);
        QString selectedFilter;
        QString selectedPath = QFileDialog::getSaveFileName(
            this,
            QStringLiteral("保存当前显示的原图"),
            startPath,
            QStringLiteral("PNG 图像 (*.png);;BMP 图像 (*.bmp);;TIFF 图像 (*.tif *.tiff);;JPEG 图像 (*.jpg *.jpeg)"),
            &selectedFilter);
        if (selectedPath.isEmpty()) {
            return;
        }
        if (QFileInfo(selectedPath).suffix().isEmpty()) {
            if (selectedFilter.startsWith(QStringLiteral("BMP"))) {
                selectedPath += QStringLiteral(".bmp");
            } else if (selectedFilter.startsWith(QStringLiteral("TIFF"))) {
                selectedPath += QStringLiteral(".tiff");
            } else if (selectedFilter.startsWith(QStringLiteral("JPEG"))) {
                selectedPath += QStringLiteral(".jpg");
            } else {
                selectedPath += QStringLiteral(".png");
            }
        }
        QString sourceError;
        const QString extension = QFileInfo(selectedPath).suffix().toLower();
        bool saved = false;
        if (phaseInputMode() && (extension == QStringLiteral("tif") || extension == QStringLiteral("tiff"))) {
            const int index = phase_input::index(selectedDirection(), selectedFrequency(), loadedImageCount_);
            saved = phase_input::saveTiff((selectedCameraSide() == 0 ? leftPhases_ : rightPhases_)[index], selectedPath, &sourceError);
        } else saved = selectedSourceImage().save(selectedPath);
        if (!saved) {
            QMessageBox::warning(
                this,
                QStringLiteral("保存失败"),
                QStringLiteral("无法保存当前显示的原图：%1")
                    .arg(QDir::toNativeSeparators(selectedPath)) + (sourceError.isEmpty() ? QString() : QStringLiteral("\n") + sourceError));
            return;
        }
        setStatus(
            QStringLiteral("状态：已保存当前显示的原图至 %1。")
                .arg(QDir::toNativeSeparators(selectedPath)));
        return;
    }

    const DisplayMap* map = currentDisplayMap();
    if (map == nullptr) {
        return;
    }
    QString outputDirectory = dataDirectoryEdit_->text();
    if (outputDirectory.isEmpty()) {
        outputDirectory = QDir::homePath();
    }
    const QString startPath = QDir(outputDirectory).filePath(
        map->fileBaseName + QStringLiteral(".png"));
    QString selectedPath = QFileDialog::getSaveFileName(
        this,
        QStringLiteral("保存当前显示图（同时生成 PNG 与浮点 TIFF）"),
        startPath,
        QStringLiteral("PNG 图像 (*.png)"));
    if (selectedPath.isEmpty()) {
        return;
    }
    if (QFileInfo(selectedPath).suffix().compare(
            QStringLiteral("png"), Qt::CaseInsensitive) == 0) {
        selectedPath.chop(QFileInfo(selectedPath).suffix().size() + 1);
    }
    QString errorMessage;
    if (!saveMapFiles(*map, selectedPath, &errorMessage)) {
        QMessageBox::warning(this, QStringLiteral("保存失败"), errorMessage);
        return;
    }
    setStatus(
        QStringLiteral("状态：已保存 %1 的预览 PNG 与 整图尺寸的原始浮点 TIFF。")
            .arg(map->name));
}

void DeveloperTestPage::saveAllMaps()
{
    if (!phaseMapsAvailable_) {
        return;
    }
    QString startPath = dataDirectoryEdit_->text();
    if (startPath.isEmpty()) {
        startPath = QDir::homePath();
    }
    const QString directory = QFileDialog::getExistingDirectory(
        this,
        QStringLiteral("选择全部计算结果的保存目录"),
        startPath,
        QFileDialog::ShowDirsOnly | QFileDialog::DontResolveSymlinks);
    if (directory.isEmpty()) {
        return;
    }

    for (const DisplayMap& map : displayMaps_) {
        QString errorMessage;
        if (!saveMapFiles(map,
                          QDir(directory).filePath(map.fileBaseName),
                          &errorMessage)) {
            QMessageBox::warning(this, QStringLiteral("保存失败"), errorMessage);
            return;
        }
    }
    setStatus(
        QStringLiteral("状态：已保存全部 %1 张计算结果的预览 PNG 与 整图尺寸的原始浮点 TIFF。")
            .arg(displayMaps_.size()));
}

bool DeveloperTestPage::saveMapFiles(const DisplayMap& map,
                                     const QString& basePath,
                                     QString* errorMessage) const
{
    const QString pngPath = basePath + QStringLiteral(".png");
    const QString tiffPath = basePath + QStringLiteral(".tiff");
    if (!map.preview.save(pngPath, "PNG")) {
        *errorMessage = QStringLiteral("无法保存伪彩 PNG：%1")
                            .arg(QDir::toNativeSeparators(pngPath));
        return false;
    }

    try {
        const QRect fullRegion(0, 0, map.width, map.height);
        const QRect exportRegion = map.dataRegion.isValid() ? map.dataRegion : fullRegion;
        if (!fullRegion.isValid() || !fullRegion.contains(exportRegion)
            || map.values.size() != static_cast<std::size_t>(map.width) * map.height) {
            *errorMessage = QStringLiteral("计算图的 ROI 或浮点数据尺寸不一致，无法导出 TIFF。");
            return false;
        }
        cv::Mat floatingMap(map.height, map.width, CV_32FC1,
                            const_cast<float*>(map.values.data()));
        // Preserve the original camera grid and its NaN ROI border.
        std::vector<uchar> encoded;
        if (!cv::imencode(".tiff", floatingMap, encoded)) {
            *errorMessage = QStringLiteral("OpenCV 无法编码 32 位浮点 TIFF。") ;
            return false;
        }
        QSaveFile output(tiffPath);
        if (!output.open(QIODevice::WriteOnly)
            || output.write(reinterpret_cast<const char*>(encoded.data()),
                            static_cast<qint64>(encoded.size()))
                   != static_cast<qint64>(encoded.size())
            || !output.commit()) {
            *errorMessage = QStringLiteral("无法保存原始浮点 TIFF：%1")
                                .arg(QDir::toNativeSeparators(tiffPath));
            return false;
        }
    } catch (const cv::Exception& exception) {
        *errorMessage = QStringLiteral("编码原始浮点 TIFF 失败：%1")
                            .arg(QString::fromUtf8(exception.what()));
        return false;
    }
    return true;
}

bool DeveloperTestPage::dualPhaseMode() const
{
    return true;
}

bool DeveloperTestPage::phaseInputMode() const { return inputModeButton_ && inputModeButton_->isChecked(); }

void DeveloperTestPage::switchInputMode()
{
    inputModeButton_->setText(phaseInputMode() ? QStringLiteral("输入：TIFF 包裹相位") : QStringLiteral("输入：BMP 原始条纹"));
    imagesLoaded_ = false; loadedImageCount_ = 0; sourcePreviewActive_ = true;
    leftPhaseRegions_ = {}; rightPhaseRegions_ = {};
    leftPhases_ = {}; rightPhases_ = {}; leftImages_ = {}; rightImages_ = {};
    refreshCalibrationRois(true);
    selectRoiButton_->setChecked(false); imageView_->clearSelectedImageRoi();
    displayMaps_.clear(); clearPhaseMaps(QStringLiteral("输入格式已切换，请重新选择图像目录。"));
    dataStatusLabel_->setText(QStringLiteral("未读取图像"));
    reconstructor_->clearCoordinateLut();
    updateModeUi();
}

int DeveloperTestPage::requiredImageCount() const
{
    return phaseInputMode() ? (dualPhaseMode() ? 6 : 3) : (dualPhaseMode() ? kMaximumImageCount : kImageCountPerDirection);
}

int DeveloperTestPage::selectedCameraSide() const
{
    return cameraSideCombo_ == nullptr
        ? 0 : std::max(0, cameraSideCombo_->currentIndex());
}

int DeveloperTestPage::selectedDirection() const
{
    return directionCombo_ == nullptr
        ? 0 : std::max(0, directionCombo_->currentIndex());
}

int DeveloperTestPage::selectedFrequency() const
{
    return frequencyCombo_ == nullptr
        ? 0 : std::max(0, frequencyCombo_->currentIndex());
}

int DeveloperTestPage::selectedPhaseStep() const
{
    return phaseStepCombo_ == nullptr
        ? 0 : std::max(0, phaseStepCombo_->currentIndex());
}

const QImage& DeveloperTestPage::selectedSourceImage() const
{
    const int imageIndex = phaseInputMode() ? phase_input::index(selectedDirection(), selectedFrequency(), loadedImageCount_)
        : threeFrequencyFourStepInputGroup(selectedDirection(), dualPhaseMode()) * kImageCountPerDirection
        + selectedFrequency() * kPhaseStepCount + selectedPhaseStep();
    return selectedCameraSide() == 0
        ? leftImages_[imageIndex] : rightImages_[imageIndex];
}

std::array<int, 3> DeveloperTestPage::fringePeriods(int direction) const
{
    std::array<int, 3> periods{};
    for (int frequency = 0; frequency < kFrequencyCount; ++frequency) {
        periods[frequency] = fringePeriodSpinBoxes_[direction][frequency]->value();
    }
    return periods;
}

const DeveloperTestPage::DisplayMap* DeveloperTestPage::currentDisplayMap() const
{
    if (!phaseMapsAvailable_ || mapCombo_ == nullptr
        || mapCombo_->currentIndex() < 0) {
        return nullptr;
    }
    const int index = mapCombo_->currentData().toInt();
    if (index < 0 || index >= static_cast<int>(displayMaps_.size())) {
        return nullptr;
    }
    return &displayMaps_[index];
}

DeveloperTestPage::DisplayMap DeveloperTestPage::makeDisplayMap(
    const QString& name,
    const QString& fileBaseName,
    DisplayMapKind kind,
    const QString& unit,
    int cameraSide,
    int fullWidth,
    int fullHeight,
    int originX,
    int originY,
    int regionWidth,
    int regionHeight,
    std::vector<float> values, float displayUpperBound, std::array<double, 2> modulationThresholds)
{
    DisplayMap map;
    map.name = name;
    map.fileBaseName = fileBaseName;
    map.unit = unit;
    map.kind = kind;
    map.cameraSide = cameraSide;
    map.width = fullWidth;
    map.height = fullHeight;
    map.dataRegion = QRect(originX, originY, regionWidth, regionHeight);
    map.evaluatedPixelCount
        = static_cast<std::size_t>(regionWidth) * regionHeight;
    if (originX == 0 && originY == 0
        && regionWidth == fullWidth && regionHeight == fullHeight) {
        map.values = std::move(values);
    } else {
        map.values.assign(static_cast<std::size_t>(fullWidth) * fullHeight,
                          std::numeric_limits<float>::quiet_NaN());
        for (int y = 0; y < regionHeight; ++y) {
            const std::size_t sourceOffset
                = static_cast<std::size_t>(y) * regionWidth;
            const std::size_t destinationOffset
                = static_cast<std::size_t>(originY + y) * fullWidth + originX;
            std::copy_n(values.begin() + static_cast<std::ptrdiff_t>(sourceOffset),
                        regionWidth,
                        map.values.begin()
                            + static_cast<std::ptrdiff_t>(destinationOffset));
        }
    }

    float minimum = std::numeric_limits<float>::infinity();
    float maximum = -std::numeric_limits<float>::infinity();
    for (const float value : map.values) {
        if (!std::isfinite(value)) {
            continue;
        }
        minimum = std::min(minimum, value);
        maximum = std::max(maximum, value);
        ++map.validPixelCount;
    }
    if (map.validPixelCount == 0) {
        minimum = 0.0F;
        maximum = 0.0F;
    }
    map.minimum = minimum;
    map.maximum = maximum;

    if (kind == DisplayMapKind::PointCloudFitStatus) {
        const QRgb colors[] = {qRgb(0, 0, 0), qRgb(255, 193, 7), qRgb(155, 81, 224), qRgb(25, 135, 84)};
        map.preview = QImage(fullWidth, fullHeight, QImage::Format_RGB32);
        map.preview.fill(Qt::black);
        for (int y = 0; y < fullHeight; ++y) {
            auto* row = reinterpret_cast<QRgb*>(map.preview.scanLine(y));
            for (int x = 0; x < fullWidth; ++x) {
                const float value = map.values[static_cast<std::size_t>(y) * fullWidth + x];
                if (std::isfinite(value) && value >= 0 && value <= 3) row[x] = colors[int(value)];
            }
        }
        return map;
    }

    if (kind == DisplayMapKind::ModulationBands) {
        map.modulationBandThresholds = modulationThresholds;
        map.preview = QImage(fullWidth, fullHeight, QImage::Format_RGB32);
        map.preview.fill(Qt::black);
        for (int y = 0; y < fullHeight; ++y) {
            QRgb* row = reinterpret_cast<QRgb*>(map.preview.scanLine(y));
            for (int x = 0; x < fullWidth; ++x) {
                const float value = map.values[static_cast<std::size_t>(y) * fullWidth + x];
                if (!std::isfinite(value)) continue;
                const int band = value < map.modulationBandThresholds[0] ? 0
                    : value < map.modulationBandThresholds[1] ? 1 : 2;
                row[x] = kModulationBandColors[band];
                ++map.modulationBandCounts[band];
            }
        }
        return map;
    }

    std::array<QRgb, 256> colorTable{};
    const bool grayscale
        = kind == DisplayMapKind::GrayscaleScalar
          || kind == DisplayMapKind::GrayscaleZeroBased
          || kind == DisplayMapKind::GrayscaleSigned;
    for (int index = 0; index < static_cast<int>(colorTable.size()); ++index) {
        if (grayscale) {
            colorTable[index] = qRgb(index, index, index);
        } else {
            const int hue = 240 - index * 240 / 255;
            colorTable[index] = QColor::fromHsv(hue, 230, 245).rgb();
        }
    }
    map.preview = QImage(fullWidth, fullHeight, QImage::Format_RGB32);
    map.preview.fill(Qt::black);
    constexpr float kTwoPi = 6.28318530717958647692F;
    const bool signedScale = kind == DisplayMapKind::SignedScalar
        || kind == DisplayMapKind::GrayscaleSigned;
    float displayMinimum = minimum;
    float displayMaximum = maximum;
    if (kind == DisplayMapKind::WrappedPhase) {
        displayMinimum = 0.0F;
        displayMaximum = kTwoPi;
    } else if (kind == DisplayMapKind::PointCloudNormalResidual) {
        displayMinimum = 0.0F;
        displayMaximum = displayUpperBound > 0.0F ? displayUpperBound : 1.0F;
    } else if (kind == DisplayMapKind::GrayscaleZeroBased) {
        displayMinimum = 0.0F;
    } else if (signedScale) {
        displayMaximum = std::max(std::abs(minimum), std::abs(maximum));
        displayMinimum = -displayMaximum;
    }
    const float range = displayMaximum - displayMinimum;
    for (int y = 0; y < fullHeight; ++y) {
        QRgb* row = reinterpret_cast<QRgb*>(map.preview.scanLine(y));
        for (int x = 0; x < fullWidth; ++x) {
            const float value
                = map.values[static_cast<std::size_t>(y) * fullWidth + x];
            if (!std::isfinite(value)) {
                row[x] = qRgb(0, 0, 0);
                continue;
            }
            const float normalized = range > 0.0F
                ? (value - displayMinimum) / range
                : (signedScale ? 0.5F : 0.0F);
            const int colorIndex = static_cast<int>(std::max(0.0F, std::min(1.0F, normalized)) * 255.0F + 0.5F);
            row[x] = colorTable[colorIndex];
        }
    }
    return map;
}
