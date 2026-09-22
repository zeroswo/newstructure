#include "developertestpage.h"

#include "imageview.h"
#include "threefrequencyfourstepreconstructor.h"

#include <opencv2/imgcodecs.hpp>

#include <QApplication>
#include <QCheckBox>
#include <QColor>
#include <QComboBox>
#include <QDir>
#include <QDoubleSpinBox>
#include <QElapsedTimer>
#include <QFileDialog>
#include <QFileInfo>
#include <QFileInfoList>
#include <QFormLayout>
#include <QFrame>
#include <QGridLayout>
#include <QGroupBox>
#include <QHBoxLayout>
#include <QImageReader>
#include <QLabel>
#include <QLineEdit>
#include <QMessageBox>
#include <QPushButton>
#include <QSaveFile>
#include <QScrollArea>
#include <QSignalBlocker>
#include <QSplitter>
#include <QSpinBox>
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
    if (candidates.size() < kImageCountPerDirection) {
        *errorMessage = QStringLiteral("%1目录中只有 %2 张有效的数字编号 BMP 图像，至少需要 12 张。")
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

DeveloperTestPage::~DeveloperTestPage() = default;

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
    content->setMinimumWidth(1280);
    auto* rootLayout = new QVBoxLayout(content);
    rootLayout->setContentsMargins(40, 30, 40, 28);
    rootLayout->setSpacing(16);

    auto* title = new QLabel(QStringLiteral("开发者测试"), content);
    title->setObjectName(QStringLiteral("pageTitle"));
    rootLayout->addWidget(title);

    auto* subtitle = new QLabel(
        QStringLiteral("先预览原始条纹图并框选 ROI，再单独计算绝对相位、包裹相位、A/C/S/B、残差或归一化残差；不执行像素匹配或点云重建。"),
        content);
    subtitle->setObjectName(QStringLiteral("pageSubtitle"));
    subtitle->setWordWrap(true);
    rootLayout->addWidget(subtitle);

    auto* inputBox = new QGroupBox(QStringLiteral("输入数据"), content);
    auto* inputLayout = new QGridLayout(inputBox);
    inputLayout->setContentsMargins(16, 20, 16, 16);
    inputLayout->setHorizontalSpacing(12);
    inputLayout->setVerticalSpacing(10);
    inputLayout->setColumnStretch(1, 1);
    dataDirectoryEdit_ = new QLineEdit(inputBox);
    configurePathEdit(dataDirectoryEdit_);
    selectDataDirectoryButton_ = new QPushButton(QStringLiteral("选择..."), inputBox);
    dataStatusLabel_ = new QLabel(QStringLiteral("未读取图像"), inputBox);
    dataStatusLabel_->setWordWrap(true);
    inputLayout->addWidget(new QLabel(QStringLiteral("图像目录"), inputBox), 0, 0);
    inputLayout->addWidget(dataDirectoryEdit_, 0, 1);
    inputLayout->addWidget(selectDataDirectoryButton_, 0, 2);
    inputLayout->addWidget(new QLabel(QStringLiteral("读取状态"), inputBox), 1, 0);
    inputLayout->addWidget(dataStatusLabel_, 1, 1, 1, 2);
    rootLayout->addWidget(inputBox);

    auto* splitter = new QSplitter(Qt::Horizontal, content);
    splitter->setChildrenCollapsible(false);
    splitter->addWidget(createControlPanel(splitter));
    splitter->addWidget(createDisplayPanel(splitter));
    splitter->setStretchFactor(0, 0);
    splitter->setStretchFactor(1, 1);
    splitter->setSizes({560, 720});
    rootLayout->addWidget(splitter, 1);

    summaryLabel_ = new QLabel(
        QStringLiteral("状态：请选择图像目录并设置解算参数。"), content);
    summaryLabel_->setObjectName(QStringLiteral("summaryLabel"));
    summaryLabel_->setWordWrap(true);
    rootLayout->addWidget(summaryLabel_);

    content->setStyleSheet(QStringLiteral(
        "#developerContent { background: #f8fafc; }"
        "#pageTitle { font-size: 26px; font-weight: 600; color: #1f2933; }"
        "#pageSubtitle { font-size: 15px; color: #52606d; }"
        "#summaryLabel { min-height: 38px; padding: 8px 12px; color: #1f2933; "
        "background: #ffffff; border: 1px solid #d9e2ec; border-radius: 4px; }"
        "QGroupBox { background: #ffffff; border: 1px solid #d9e2ec; "
        "border-radius: 5px; margin-top: 12px; font-size: 16px; "
        "font-weight: 600; color: #1f2933; }"
        "QGroupBox::title { subcontrol-origin: margin; left: 12px; padding: 0 5px; }"
        "QLabel, QCheckBox, QLineEdit, QComboBox, QSpinBox, QDoubleSpinBox { font-size: 15px; }"
        "QLineEdit, QComboBox, QSpinBox, QDoubleSpinBox { border: 1px solid #bcccdc; "
        "border-radius: 4px; background: #ffffff; padding: 5px 8px; }"
        "QPushButton { min-height: 36px; padding: 6px 12px; border: 1px solid #9fb3c8; "
        "border-radius: 4px; background: #ffffff; color: #243b53; font-size: 15px; }"
        "QPushButton:hover { border-color: #2f80ed; color: #1d4ed8; background: #f0f7ff; }"
        "QPushButton:pressed { background: #dbeafe; }"
        "QPushButton:checked { border-color: #e11d48; color: #be123c; background: #fff1f2; }"
        "QPushButton:disabled { color: #9aa5b1; background: #edf1f5; border-color: #d9e2ec; }"
        "QPushButton#primaryAction { min-height: 42px; font-weight: 600; "
        "color: #ffffff; background: #2f80ed; border-color: #2f80ed; }"
        "QPushButton#primaryAction:hover { background: #1d6fd1; }"));

    scrollArea->setWidget(content);
}

QWidget* DeveloperTestPage::createControlPanel(QWidget* parent)
{
    auto* box = new QGroupBox(QStringLiteral("开发者单图计算"), parent);
    box->setMinimumWidth(500);
    box->setMaximumWidth(620);
    auto* layout = new QVBoxLayout(box);
    layout->setContentsMargins(16, 20, 16, 16);
    layout->setSpacing(10);

    phaseModeButton_ = new QPushButton(
        QStringLiteral("输出方式：前 12 张 / 投影 X"), box);
    phaseModeButton_->setCheckable(true);
    phaseModeButton_->setToolTip(
        QStringLiteral("点击切换为 24 张横竖双方向相位图输出"));
    layout->addWidget(phaseModeButton_);

    auto* sourceSelectorBox = new QGroupBox(QStringLiteral("当前计算对象"), box);
    auto* sourceSelectorLayout = new QFormLayout(sourceSelectorBox);
    sourceSelectorLayout->setContentsMargins(10, 17, 10, 10);
    sourceSelectorLayout->setHorizontalSpacing(6);
    sourceSelectorLayout->setVerticalSpacing(7);
    cameraSideCombo_ = new QComboBox(sourceSelectorBox);
    cameraSideCombo_->addItems({QStringLiteral("左相机 L"),
                                QStringLiteral("右相机 R")});
    directionCombo_ = new QComboBox(sourceSelectorBox);
    directionCombo_->addItems({QStringLiteral("投影 X / 竖条纹"),
                               QStringLiteral("投影 Y / 横条纹")});
    frequencyCombo_ = new QComboBox(sourceSelectorBox);
    frequencyCombo_->addItems({QStringLiteral("频率 T1"),
                               QStringLiteral("频率 T2"),
                               QStringLiteral("频率 T3")});
    phaseStepCombo_ = new QComboBox(sourceSelectorBox);
    phaseStepCombo_->addItems({QStringLiteral("相移步 I1"),
                               QStringLiteral("相移步 I2"),
                               QStringLiteral("相移步 I3"),
                               QStringLiteral("相移步 I4")});
    showSourceButton_ = new QPushButton(QStringLiteral("显示当前原图"), sourceSelectorBox);
    sourceSelectorLayout->addRow(QStringLiteral("相机"), cameraSideCombo_);
    sourceSelectorLayout->addRow(QStringLiteral("条纹方向"), directionCombo_);
    sourceSelectorLayout->addRow(QStringLiteral("条纹频率"), frequencyCombo_);
    sourceSelectorLayout->addRow(QStringLiteral("原图帧"), phaseStepCombo_);
    sourceSelectorLayout->addRow(QString(), showSourceButton_);
    layout->addWidget(sourceSelectorBox);

    auto* differenceBox = new QGroupBox(QStringLiteral("图像差分"), box);
    auto* differenceLayout = new QGridLayout(differenceBox);
    differenceLayout->setContentsMargins(10, 17, 10, 10);
    differenceLayout->setHorizontalSpacing(6);
    differenceLayout->setVerticalSpacing(7);
    differenceLayout->setColumnStretch(1, 1);
    const QString differenceLabels[] = {
        QStringLiteral("图像 A"), QStringLiteral("图像 B")
    };
    for (int imageIndex = 0; imageIndex < 2; ++imageIndex) {
        differenceImageEdits_[imageIndex] = new QLineEdit(differenceBox);
        differenceImageEdits_[imageIndex]->setReadOnly(true);
        differenceImageEdits_[imageIndex]->setMinimumHeight(36);
        differenceImageEdits_[imageIndex]->setPlaceholderText(
            QStringLiteral("请选择一张图像"));
        selectDifferenceImageButtons_[imageIndex] = new QPushButton(
            QStringLiteral("选择..."), differenceBox);
        differenceLayout->addWidget(
            new QLabel(differenceLabels[imageIndex], differenceBox),
            imageIndex, 0);
        differenceLayout->addWidget(
            differenceImageEdits_[imageIndex], imageIndex, 1);
        differenceLayout->addWidget(
            selectDifferenceImageButtons_[imageIndex], imageIndex, 2);
    }
    computeDifferenceButton_ = new QPushButton(
        QStringLiteral("计算绝对差分 |A - B|"), differenceBox);
    const QString differenceHelp = QStringLiteral(
        "逐像素转为灰度后计算 D(x,y)=|I_A(x,y)-I_B(x,y)|。"
        "两张图像必须具有相同宽度和高度；两图均为 16 位灰度图时保留 16 位灰度差，"
        "其他情况统一按 8 位灰度计算。");
    computeDifferenceButton_->setToolTip(differenceHelp);
    computeDifferenceButton_->setWhatsThis(differenceHelp);
    computeDifferenceButton_->setAccessibleDescription(differenceHelp);
    differenceLayout->addWidget(computeDifferenceButton_, 2, 0, 1, 3);
    auto* differenceHint = new QLabel(
        QStringLiteral("计算方式：D(x,y)=|I_A(x,y)-I_B(x,y)|；两张图尺寸必须相同。"),
        differenceBox);
    differenceHint->setWordWrap(true);
    differenceHint->setStyleSheet(QStringLiteral("color: #52606d;"));
    differenceLayout->addWidget(differenceHint, 3, 0, 1, 3);
    layout->addWidget(differenceBox);

    auto createDirectionBox = [this, box](int direction, const QString& title) {
        auto* directionBox = new QGroupBox(title, box);
        auto* form = new QFormLayout(directionBox);
        form->setContentsMargins(10, 17, 10, 10);
        form->setHorizontalSpacing(6);
        form->setVerticalSpacing(7);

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
        residual->setValue(0.2);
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

        auto* modulation = new QDoubleSpinBox(directionBox);
        modulation->setDecimals(2);
        modulation->setRange(0.0, 65535.0);
        modulation->setSingleStep(1.0);
        modulation->setValue(10.0);
        modulation->setSuffix(QStringLiteral(" 灰度级"));
        modulation->setToolTip(QStringLiteral("任一频率低于该调制度时将像素判为无效"));
        modulationSpinBoxes_[direction] = modulation;

        form->addRow(QStringLiteral("投影周期"), periodEditor);
        form->addRow(QStringLiteral("级次检查"), middleOrderConsistency);
        form->addRow(QStringLiteral("外差残差"), residualEditor);
        form->addRow(QStringLiteral("调制度"), modulation);
        return directionBox;
    };

    layout->addWidget(createDirectionBox(
        0, QStringLiteral("竖条纹 / 投影 X")));
    projectorYParameterBox_ = createDirectionBox(
        1, QStringLiteral("横条纹 / 投影 Y"));
    layout->addWidget(projectorYParameterBox_);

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
            "调制度不足、T2 级次不一致或回代圆周残差超限的像素会按当前选项判为无效；"
            "最终将投影坐标换算为合成周期 L=lcm(T1,T2,T3) 内的绝对相位。"));
    setCalculationHelp(
        wrappedPhaseButton_,
        QStringLiteral(
            "<b>包裹相位：</b>C=I1-I3，S=I4-I2，"
            "φ(x,y)=atan2(S,C)，并映射到 [0,2π)。"
            "调制度 B 低于当前阈值的像素记为无效。每个频率分别输出一张。"));
    setCalculationHelp(
        averageIntensityButton_,
        QStringLiteral(
            "<b>平均光强：</b>A(x,y)=(I1+I2+I3+I4)/4。"
            "每个频率使用对应的四张相移图，分别输出一张。"));
    setCalculationHelp(
        cosineComponentButton_,
        QStringLiteral(
            "<b>余弦分量：</b>C(x,y)=I1-I3。"
            "它是四步相移相量的余弦轴分量，每个频率分别输出一张。"));
    setCalculationHelp(
        sineComponentButton_,
        QStringLiteral(
            "<b>正交分量：</b>S(x,y)=I4-I2。"
            "它是四步相移相量的正交轴分量，每个频率分别输出一张。"));
    setCalculationHelp(
        modulationButton_,
        QStringLiteral(
            "<b>调制度：</b>B(x,y)=0.5×sqrt(C²+S²)，"
            "其中 C=I1-I3、S=I4-I2。每个频率分别输出一张。"));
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

    auto* hint = new QLabel(
        QStringLiteral("先显示原图并框选 ROI，再选择相机和方向。绝对相位由 12 张图生成 1 张；其余按钮分别由每个频率的 4 张图生成 1 张，因此一次生成 T1/T2/T3 共 3 张。A=(I1+I2+I3+I4)/4，C=I1-I3，S=I4-I2，B=0.5·sqrt(C²+S²)，r=(I1+I3)-(I2+I4)，归一化残差为 r/A。本页计算不进入离线测量流程。"),
        box);
    hint->setWordWrap(true);
    hint->setStyleSheet(QStringLiteral("color: #52606d; line-height: 1.5;"));
    layout->addWidget(hint);
    layout->addStretch();
    return box;
}

QWidget* DeveloperTestPage::createDisplayPanel(QWidget* parent)
{
    auto* box = new QGroupBox(QStringLiteral("原图与计算结果预览"), parent);
    auto* layout = new QVBoxLayout(box);
    layout->setContentsMargins(16, 20, 16, 16);
    layout->setSpacing(12);

    auto* toolbar = new QHBoxLayout;
    toolbar->setSpacing(8);
    mapCombo_ = new QComboBox(box);
    mapCombo_->setMinimumWidth(230);
    fitButton_ = new QPushButton(QStringLiteral("适应窗口"), box);
    selectRoiButton_ = new QPushButton(QStringLiteral("框选当前相机 ROI"), box);
    selectRoiButton_->setCheckable(true);
    selectRoiButton_->setToolTip(
        QStringLiteral("在当前相位图上拖框；ROI 将应用到该相机的全部方向和频率"));
    clearRoiButton_ = new QPushButton(QStringLiteral("清除当前相机 ROI"), box);
    saveCurrentButton_ = new QPushButton(QStringLiteral("保存当前显示图"), box);
    saveCurrentButton_->setToolTip(
        QStringLiteral("保存当前正在预览的原图、计算结果或图像差分结果"));
    saveAllButton_ = new QPushButton(QStringLiteral("保存全部"), box);
    toolbar->addWidget(mapCombo_);
    toolbar->addWidget(fitButton_);
    toolbar->addStretch();
    toolbar->addWidget(selectRoiButton_);
    toolbar->addWidget(clearRoiButton_);
    toolbar->addWidget(saveCurrentButton_);
    toolbar->addWidget(saveAllButton_);
    layout->addLayout(toolbar);

    imageView_ = new ImageView(box);
    imageView_->setPlaceholderText(
        QStringLiteral("生成后在这里显示包裹相位或绝对投影坐标伪彩图\n无效像素显示为黑色"));
    layout->addWidget(imageView_, 1);

    mapInfoLabel_ = new QLabel(
        QStringLiteral("尚未生成相位图。"), box);
    mapInfoLabel_->setWordWrap(true);
    mapInfoLabel_->setStyleSheet(QStringLiteral("color: #52606d;"));
    layout->addWidget(mapInfoLabel_);
    return box;
}

void DeveloperTestPage::connectUi()
{
    connect(selectDataDirectoryButton_, &QPushButton::clicked,
            this, &DeveloperTestPage::selectDataDirectory);
    for (int imageIndex = 0; imageIndex < 2; ++imageIndex) {
        connect(selectDifferenceImageButtons_[imageIndex],
                &QPushButton::clicked,
                this, [this, imageIndex]() {
                    selectDifferenceImage(imageIndex);
                });
    }
    connect(computeDifferenceButton_, &QPushButton::clicked,
            this, &DeveloperTestPage::computeImageDifference);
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

void DeveloperTestPage::selectDifferenceImage(int imageIndex)
{
    if (imageIndex < 0 || imageIndex >= 2 || computationRunning_) {
        return;
    }

    QString startPath = differenceImageEdits_[imageIndex]->text();
    if (startPath.isEmpty()) {
        startPath = differenceImageEdits_[1 - imageIndex]->text();
    }
    if (startPath.isEmpty()) {
        startPath = dataDirectoryEdit_->text();
    }
    if (startPath.isEmpty()) {
        startPath = QDir::homePath();
    } else if (QFileInfo(startPath).isFile()) {
        startPath = QFileInfo(startPath).absolutePath();
    }

    const QString path = QFileDialog::getOpenFileName(
        this,
        imageIndex == 0 ? QStringLiteral("选择差分图像 A")
                        : QStringLiteral("选择差分图像 B"),
        startPath,
        QStringLiteral("图像文件 (*.bmp *.png *.jpg *.jpeg *.tif *.tiff);;所有文件 (*.*)"));
    if (path.isEmpty()) {
        return;
    }

    differenceImageEdits_[imageIndex]->setText(
        QDir::toNativeSeparators(QFileInfo(path).absoluteFilePath()));
    summaryLabel_->setText(
        QStringLiteral("状态：已选择差分图像 %1；选择两张同尺寸图像后点击“计算绝对差分”。")
            .arg(imageIndex == 0 ? QStringLiteral("A") : QStringLiteral("B")));
    updateAvailableActions();
}

void DeveloperTestPage::computeImageDifference()
{
    if (computationRunning_
        || differenceImageEdits_[0]->text().isEmpty()
        || differenceImageEdits_[1]->text().isEmpty()) {
        return;
    }

    const QString firstPath = differenceImageEdits_[0]->text();
    const QString secondPath = differenceImageEdits_[1]->text();
    computationRunning_ = true;
    updateAvailableActions();
    summaryLabel_->setText(QStringLiteral("状态：正在计算两张图像的绝对差分……"));
    QApplication::setOverrideCursor(Qt::WaitCursor);

    QImageReader firstReader(firstPath);
    firstReader.setAutoTransform(true);
    const QImage firstImage = firstReader.read();
    QImageReader secondReader(secondPath);
    secondReader.setAutoTransform(true);
    const QImage secondImage = secondReader.read();

    QString errorMessage;
    if (firstImage.isNull()) {
        errorMessage = QStringLiteral("无法读取图像 A：%1")
                           .arg(firstReader.errorString());
    } else if (secondImage.isNull()) {
        errorMessage = QStringLiteral("无法读取图像 B：%1")
                           .arg(secondReader.errorString());
    } else if (firstImage.size() != secondImage.size()) {
        errorMessage = QStringLiteral(
            "两张图像尺寸不同：A 为 %1 × %2，B 为 %3 × %4。")
                           .arg(firstImage.width())
                           .arg(firstImage.height())
                           .arg(secondImage.width())
                           .arg(secondImage.height());
    }
    if (!errorMessage.isEmpty()) {
        QApplication::restoreOverrideCursor();
        computationRunning_ = false;
        updateAvailableActions();
        summaryLabel_->setText(
            QStringLiteral("状态：图像差分失败。%1").arg(errorMessage));
        QMessageBox::warning(this, QStringLiteral("图像差分失败"), errorMessage);
        return;
    }

    const bool preserve16Bit
        = firstImage.format() == QImage::Format_Grayscale16
          && secondImage.format() == QImage::Format_Grayscale16;
    const QImage::Format grayscaleFormat = preserve16Bit
        ? QImage::Format_Grayscale16 : QImage::Format_Grayscale8;
    const QImage firstGrayscale = firstImage.convertToFormat(grayscaleFormat);
    const QImage secondGrayscale = secondImage.convertToFormat(grayscaleFormat);
    std::vector<float> differenceValues(
        static_cast<std::size_t>(firstImage.width()) * firstImage.height());
    for (int y = 0; y < firstImage.height(); ++y) {
        if (preserve16Bit) {
            const auto* firstRow = reinterpret_cast<const std::uint16_t*>(
                firstGrayscale.constScanLine(y));
            const auto* secondRow = reinterpret_cast<const std::uint16_t*>(
                secondGrayscale.constScanLine(y));
            for (int x = 0; x < firstImage.width(); ++x) {
                differenceValues[static_cast<std::size_t>(y)
                                 * firstImage.width() + x]
                    = static_cast<float>(std::abs(
                        static_cast<int>(firstRow[x])
                        - static_cast<int>(secondRow[x])));
            }
        } else {
            const uchar* firstRow = firstGrayscale.constScanLine(y);
            const uchar* secondRow = secondGrayscale.constScanLine(y);
            for (int x = 0; x < firstImage.width(); ++x) {
                differenceValues[static_cast<std::size_t>(y)
                                 * firstImage.width() + x]
                    = static_cast<float>(std::abs(
                        static_cast<int>(firstRow[x])
                        - static_cast<int>(secondRow[x])));
            }
        }
    }

    const QString firstName = QFileInfo(firstPath).fileName();
    const QString secondName = QFileInfo(secondPath).fileName();
    DisplayMap differenceMap = makeDisplayMap(
        QStringLiteral("图像差分 |A-B| · %1 ↔ %2")
            .arg(firstName, secondName),
        QStringLiteral("image_absolute_difference"),
        DisplayMapKind::GrayscaleZeroBased,
        QStringLiteral("灰度级"),
        -1,
        firstImage.width(),
        firstImage.height(),
        0,
        0,
        firstImage.width(),
        firstImage.height(),
        std::move(differenceValues));
    differenceMap.phaseDependent = false;
    const int displayedMapIndex = storeDisplayMap(std::move(differenceMap));

    QApplication::restoreOverrideCursor();
    computationRunning_ = false;
    updateAvailableActions();
    summaryLabel_->setText(
        QStringLiteral("状态：已生成 %1；可点击“保存当前显示图”导出 PNG 与浮点 TIFF。")
            .arg(displayMaps_[displayedMapIndex].name));
}

bool DeveloperTestPage::loadDataDirectory(const QString& rootPath)
{
    const QDir rootDirectory(rootPath);
    const QString leftPath = findSideDirectory(rootDirectory, QStringLiteral("L"));
    const QString rightPath = findSideDirectory(rootDirectory, QStringLiteral("R"));
    if (leftPath.isEmpty() || rightPath.isEmpty()) {
        QMessageBox::warning(
            this, QStringLiteral("无法读取图像"),
            QStringLiteral("所选目录必须同时包含 L 和 R 子文件夹。未改变已加载的数据。"));
        return false;
    }

    std::array<QImage, kMaximumImageCount> leftImages;
    std::array<QImage, kMaximumImageCount> rightImages;
    std::array<QString, kMaximumImageCount> leftNames;
    std::array<QString, kMaximumImageCount> rightNames;
    int leftCount = 0;
    int rightCount = 0;
    QString errorMessage;
    if (!readCameraImages(leftPath, QStringLiteral("左相机 L"),
                          &leftImages, &leftNames, &leftCount, &errorMessage)
        || !readCameraImages(rightPath, QStringLiteral("右相机 R"),
                             &rightImages, &rightNames, &rightCount,
                             &errorMessage)) {
        QMessageBox::warning(this, QStringLiteral("无法读取图像"), errorMessage);
        return false;
    }
    if (leftImages.front().size() != rightImages.front().size()) {
        QMessageBox::warning(
            this, QStringLiteral("无法读取图像"),
            QStringLiteral("左右相机图像尺寸不一致：L 为 %1 × %2，R 为 %3 × %4。")
                .arg(leftImages.front().width())
                .arg(leftImages.front().height())
                .arg(rightImages.front().width())
                .arg(rightImages.front().height()));
        return false;
    }

    leftImages_ = std::move(leftImages);
    rightImages_ = std::move(rightImages);
    loadedImageCount_ = std::min(leftCount, rightCount);
    imagesLoaded_ = true;
    cameraRois_ = {};
    selectRoiButton_->setChecked(false);
    dataDirectoryEdit_->setText(
        QDir::toNativeSeparators(rootDirectory.absolutePath()));
    dataStatusLabel_->setText(
        QStringLiteral("左右共同可用前 %1 张，尺寸 %2 × %3；当前模式需要每侧 %4 张。")
            .arg(loadedImageCount_)
            .arg(leftImages_.front().width())
            .arg(leftImages_.front().height())
            .arg(requiredImageCount()));
    clearPhaseMaps(QStringLiteral("图像数据已加载，请先在原图上框选 ROI，再点击一个按钮计算对应图像。"));
    showSourceImage();
    updateAvailableActions();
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
    summaryLabel_->setText(
        QStringLiteral("状态：CUDA 正在解算各频率包裹相位与绝对投影坐标图……"));
    QApplication::setOverrideCursor(Qt::WaitCursor);
    QElapsedTimer timer;
    timer.start();

    ThreeFrequencyFourStepImages images;
    for (int frequency = 0; frequency < kFrequencyCount; ++frequency) {
        for (int phaseStep = 0; phaseStep < kPhaseStepCount; ++phaseStep) {
            const int imageIndex = sourceDirection * kImageCountPerDirection
                + frequency * kPhaseStepCount + phaseStep;
            images.left[0][frequency][phaseStep]
                = copyToOpenCvGrayscale(leftImages_[imageIndex]);
            images.right[0][frequency][phaseStep]
                = copyToOpenCvGrayscale(rightImages_[imageIndex]);
        }
    }
    if (cameraRois_[0].isValid()) {
        const QRect& roi = cameraRois_[0];
        images.leftRoi = cv::Rect(roi.x(), roi.y(), roi.width(), roi.height());
    }
    if (cameraRois_[1].isValid()) {
        const QRect& roi = cameraRois_[1];
        images.rightRoi = cv::Rect(roi.x(), roi.y(), roi.width(), roi.height());
    }

    ThreeFrequencyFourStepOptions options;
    options.matchingMode = ThreeFrequencyFourStepMatchingMode::PhaseAndEpipolar;
    options.enableWrappedPhaseGaussianFilter = false;
    options.directions[0].fringePeriods = fringePeriods(sourceDirection);
    options.directions[0].rejectInconsistentMiddleFrequencyOrder
        = middleOrderConsistencyCheckBoxes_[sourceDirection]->isChecked();
    options.directions[0].enableHeterodyneResidualRejection
        = residualCheckBoxes_[sourceDirection]->isChecked();
    options.directions[0].maximumHeterodyneResidualRadians
        = residualSpinBoxes_[sourceDirection]->value();
    options.directions[0].minimumModulationBeforeFilter
        = modulationSpinBoxes_[sourceDirection]->value();
    options.directions[0].minimumModulationAfterFilter
        = modulationSpinBoxes_[sourceDirection]->value();

    ThreeFrequencyFourStepProjectorCoordinateResult result;
    std::string errorMessage;
    const bool succeeded = reconstructor_->computeProjectorCoordinateMaps(
        images, options, &result, &errorMessage);

    QApplication::restoreOverrideCursor();
    computationRunning_ = false;
    if (!succeeded) {
        const QString message = QString::fromUtf8(errorMessage.c_str());
        summaryLabel_->setText(
            QStringLiteral("状态：相位图生成失败。%1").arg(message));
        QMessageBox::warning(
            this, QStringLiteral("生成相位图失败"), message);
        showSourceImage();
        updateAvailableActions();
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
    const int fullWidth = leftImages_.front().width();
    const int fullHeight = leftImages_.front().height();
    auto& coordinateSource = result.maps[cameraSide][0];
    const std::array<int, 3> periods = fringePeriods(sourceDirection);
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
    const int displayedMapIndex = storeDisplayMap(makeDisplayMap(
        QStringLiteral("%1 · %2 · 绝对相位（12 张三频融合，合成周期 %3）")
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
        std::move(coordinateSource.values)));
    summaryLabel_->setText(
        QStringLiteral("状态：已生成 %1，耗时 %2 ms。")
            .arg(displayMaps_[displayedMapIndex].name)
            .arg(timer.elapsed()));
}

void DeveloperTestPage::computeDiagnosticMap(DiagnosticMapKind diagnosticKind)
{
    if (!imagesLoaded_ || loadedImageCount_ < requiredImageCount()
        || computationRunning_) {
        return;
    }

    const int cameraSide = selectedCameraSide();
    const int direction = selectedDirection();
    const std::array<QImage, 24>& cameraImages
        = cameraSide == 0 ? leftImages_ : rightImages_;
    const int fullWidth = cameraImages.front().width();
    const int fullHeight = cameraImages.front().height();
    const QRect region = cameraRois_[cameraSide].isValid()
        ? cameraRois_[cameraSide]
        : QRect(0, 0, fullWidth, fullHeight);
    constexpr float kTwoPi = 6.28318530717958647692F;
    const float minimumModulation = static_cast<float>(
        modulationSpinBoxes_[direction]->value());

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
        QStringLiteral("归一化残差 r/A")
    };
    const QString diagnosticFileNames[] = {
        QStringLiteral("wrapped_phase"),
        QStringLiteral("average_a"),
        QStringLiteral("cosine_c"),
        QStringLiteral("sine_s"),
        QStringLiteral("modulation_b"),
        QStringLiteral("residual_r"),
        QStringLiteral("normalized_residual_r_over_a")
    };
    const int diagnosticIndex = static_cast<int>(diagnosticKind);
    DisplayMapKind displayKind = DisplayMapKind::Scalar;
    QString unit = QStringLiteral("灰度级");
    if (diagnosticKind == DiagnosticMapKind::WrappedPhase) {
        displayKind = DisplayMapKind::WrappedPhase;
        unit = QStringLiteral("rad");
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
    summaryLabel_->setText(
        QStringLiteral("状态：正在分别计算 T1/T2/T3 的 %1……")
            .arg(diagnosticNames[diagnosticIndex]));
    QApplication::setOverrideCursor(Qt::WaitCursor);
    QElapsedTimer timer;
    timer.start();

    for (int frequency = 0; frequency < kFrequencyCount; ++frequency) {
        const int firstImageIndex = direction * kImageCountPerDirection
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
                    if (modulation < minimumModulation) {
                        value = std::numeric_limits<float>::quiet_NaN();
                    } else {
                        value = std::atan2(sine, cosine);
                        if (value < 0.0F) {
                            value += kTwoPi;
                        }
                    }
                    break;
                case DiagnosticMapKind::AverageIntensity:
                    value = average;
                    break;
                case DiagnosticMapKind::CosineComponent:
                    value = cosine;
                    break;
                case DiagnosticMapKind::SineComponent:
                    value = sine;
                    break;
                case DiagnosticMapKind::Modulation:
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

        storeDisplayMap(makeDisplayMap(
            QStringLiteral("%1 · %2 · T%3=%4 · %5")
                .arg(cameraNames[cameraSide], directionNames[direction])
                .arg(frequency + 1)
                .arg(fringePeriodSpinBoxes_[direction][frequency]->value())
                .arg(diagnosticNames[diagnosticIndex]),
            QStringLiteral("%1_%2_t%3_%4")
                .arg(fileCameraNames[cameraSide], fileDirectionNames[direction])
                .arg(frequency + 1)
                .arg(diagnosticFileNames[diagnosticIndex]),
            displayKind,
            unit,
            cameraSide,
            fullWidth,
            fullHeight,
            region.x(),
            region.y(),
            region.width(),
            region.height(),
            std::move(values)));
    }

    QApplication::restoreOverrideCursor();
    computationRunning_ = false;
    updateAvailableActions();
    summaryLabel_->setText(
        QStringLiteral("状态：已分别生成 T1/T2/T3 的 %1，共 3 张，耗时 %2 ms；可在结果下拉框中切换。")
            .arg(diagnosticNames[diagnosticIndex])
            .arg(timer.elapsed()));
}

void DeveloperTestPage::updateModeUi()
{
    const bool dual = dualPhaseMode();
    phaseModeButton_->setText(dual
        ? QStringLiteral("输出方式：24 张 / 投影 X + Y 相位")
        : QStringLiteral("输出方式：前 12 张 / 投影 X 相位"));
    projectorYParameterBox_->setVisible(dual);
    if (!dual && directionCombo_->currentIndex() != 0) {
        directionCombo_->setCurrentIndex(0);
    }
    directionCombo_->setEnabled(dual && !computationRunning_);
    if (imagesLoaded_) {
        dataStatusLabel_->setText(
            QStringLiteral("左右共同可用前 %1 张，尺寸 %2 × %3；当前模式需要每侧 %4 张。")
                .arg(loadedImageCount_)
                .arg(leftImages_.front().width())
                .arg(leftImages_.front().height())
                .arg(requiredImageCount()));
    }
    updateAvailableActions();
}

void DeveloperTestPage::updateAvailableActions()
{
    const bool enoughImages = imagesLoaded_
        && loadedImageCount_ >= requiredImageCount();
    selectDataDirectoryButton_->setEnabled(!computationRunning_);
    for (QPushButton* button : selectDifferenceImageButtons_) {
        button->setEnabled(!computationRunning_);
    }
    computeDifferenceButton_->setEnabled(
        !computationRunning_
        && !differenceImageEdits_[0]->text().isEmpty()
        && !differenceImageEdits_[1]->text().isEmpty());
    phaseModeButton_->setEnabled(!computationRunning_);
    cameraSideCombo_->setEnabled(imagesLoaded_ && !computationRunning_);
    directionCombo_->setEnabled(
        imagesLoaded_ && dualPhaseMode() && !computationRunning_);
    frequencyCombo_->setEnabled(imagesLoaded_ && !computationRunning_);
    phaseStepCombo_->setEnabled(imagesLoaded_ && !computationRunning_);
    showSourceButton_->setEnabled(imagesLoaded_ && !computationRunning_);
    computeButton_->setEnabled(enoughImages && !computationRunning_);
    const QString calculationHelp
        = computeButton_->property("calculationHelp").toString();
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
        button->setEnabled(enoughImages && !computationRunning_);
    }
    for (int direction = 0; direction < 2; ++direction) {
        const bool enabled = !computationRunning_
            && (direction == 0 || dualPhaseMode());
        middleOrderConsistencyCheckBoxes_[direction]->setEnabled(enabled);
        residualCheckBoxes_[direction]->setEnabled(enabled);
        residualSpinBoxes_[direction]->setEnabled(
            enabled && residualCheckBoxes_[direction]->isChecked());
        modulationSpinBoxes_[direction]->setEnabled(enabled);
        for (QSpinBox* spinBox : fringePeriodSpinBoxes_[direction]) {
            spinBox->setEnabled(enabled);
        }
    }
    mapCombo_->setEnabled(phaseMapsAvailable_ && !computationRunning_);
    const DisplayMap* displayedMap = sourcePreviewActive_
        ? nullptr : currentDisplayMap();
    const bool hasDisplayedImage = (sourcePreviewActive_ && imagesLoaded_)
        || displayedMap != nullptr;
    fitButton_->setEnabled(hasDisplayedImage && !computationRunning_);
    const int cameraSide = selectedCameraSide();
    const bool displaySupportsRoi = sourcePreviewActive_
        ? imagesLoaded_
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

void DeveloperTestPage::clearPhaseMaps(const QString& reason)
{
    displayMaps_.erase(
        std::remove_if(displayMaps_.begin(), displayMaps_.end(),
                       [](const DisplayMap& map) {
                           return map.phaseDependent;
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
        summaryLabel_->setText(QStringLiteral("状态：%1").arg(reason));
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
        QRect(QPoint(0, 0), leftImages_.front().size()));
    if (!clipped.isValid()) {
        return;
    }
    cameraRois_[side] = clipped;
    selectRoiButton_->setChecked(false);
    clearPhaseMaps();
    showSourceImage();
    summaryLabel_->setText(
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
    selectRoiButton_->setChecked(false);
    clearPhaseMaps();
    showSourceImage();
    summaryLabel_->setText(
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
        if (!selectedSourceImage().save(selectedPath)) {
            QMessageBox::warning(
                this,
                QStringLiteral("保存失败"),
                QStringLiteral("无法保存当前显示的原图：%1")
                    .arg(QDir::toNativeSeparators(selectedPath)));
            return;
        }
        summaryLabel_->setText(
            QStringLiteral("状态：已保存当前显示的原图至 %1。")
                .arg(QDir::toNativeSeparators(selectedPath)));
        return;
    }

    const DisplayMap* map = currentDisplayMap();
    if (map == nullptr) {
        return;
    }
    QString outputDirectory = dataDirectoryEdit_->text();
    if (outputDirectory.isEmpty()
        && !differenceImageEdits_[0]->text().isEmpty()) {
        outputDirectory = QFileInfo(
            differenceImageEdits_[0]->text()).absolutePath();
    }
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
    summaryLabel_->setText(
        QStringLiteral("状态：已保存 %1 的预览 PNG 与原始浮点 TIFF。")
            .arg(map->name));
}

void DeveloperTestPage::saveAllMaps()
{
    if (!phaseMapsAvailable_) {
        return;
    }
    QString startPath = dataDirectoryEdit_->text();
    if (startPath.isEmpty() && !differenceImageEdits_[0]->text().isEmpty()) {
        startPath = QFileInfo(differenceImageEdits_[0]->text()).absolutePath();
    }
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
    summaryLabel_->setText(
        QStringLiteral("状态：已保存全部 %1 张计算结果的预览 PNG 与原始浮点 TIFF。")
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
        cv::Mat floatingMap(map.height, map.width, CV_32FC1,
                            const_cast<float*>(map.values.data()));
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
    return phaseModeButton_ != nullptr && phaseModeButton_->isChecked();
}

int DeveloperTestPage::requiredImageCount() const
{
    return dualPhaseMode() ? kMaximumImageCount : kImageCountPerDirection;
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
    const int imageIndex = selectedDirection() * kImageCountPerDirection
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
    std::vector<float> values) const
{
    DisplayMap map;
    map.name = name;
    map.fileBaseName = fileBaseName;
    map.unit = unit;
    map.kind = kind;
    map.cameraSide = cameraSide;
    map.width = fullWidth;
    map.height = fullHeight;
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
            const int colorIndex = std::max(
                0, std::min(255, static_cast<int>(normalized * 255.0F + 0.5F)));
            row[x] = colorTable[colorIndex];
        }
    }
    return map;
}
