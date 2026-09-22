#include "offlinepage.h"

#include "imageview.h"
#include "pointcloudviewer.h"
#include "threefrequencyfourstepreconstructor.h"

#include <QAbstractItemView>
#include <QApplication>
#include <QCheckBox>
#include <QComboBox>
#include <QDateTime>
#include <QDir>
#include <QDoubleSpinBox>
#include <QElapsedTimer>
#include <QFile>
#include <QFileDialog>
#include <QFileInfo>
#include <QFormLayout>
#include <QFrame>
#include <QGridLayout>
#include <QGroupBox>
#include <QHBoxLayout>
#include <QImageReader>
#include <QLabel>
#include <QLineEdit>
#include <QListWidget>
#include <QMessageBox>
#include <QPushButton>
#include <QScrollArea>
#include <QSaveFile>
#include <QSignalBlocker>
#include <QSplitter>
#include <QSpinBox>
#include <QStackedWidget>
#include <QTextEdit>
#include <QVBoxLayout>
#include <QVector>

#include <algorithm>
#include <utility>
#include <vector>

namespace {

constexpr int kImageCountPerDirection = 12;
constexpr int kMaximumImageCount = 24;
constexpr int kPhaseStepCount = 4;
constexpr std::array<int, 3> kDefaultFringePeriods{{24, 26, 28}};

void configurePathEdit(QLineEdit* edit, const QString& placeholder)
{
    edit->setReadOnly(true);
    edit->setMinimumHeight(36);
    edit->setPlaceholderText(placeholder);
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
    // 两位编号按用户约定在右侧补零，例如 01 与 010 使用相同排序值。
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

bool readCameraImages(const QString& directoryPath,
                      const QString& cameraName,
                      std::array<QImage, kMaximumImageCount>* images,
                      std::array<QString, kMaximumImageCount>* fileNames,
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
    if (candidates.size() < kImageCountPerDirection) {
        *errorMessage = QStringLiteral("%1目录中只有 %2 张有效的数字编号 BMP 图像，至少需要 12 张。")
                            .arg(cameraName)
                            .arg(candidates.size());
        return false;
    }

    *loadedImageCount = std::min(candidates.size(), kMaximumImageCount);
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

/**
 * 将界面预览所保存的QImage复制为算法使用的单通道cv::Mat。
 *
 * QImage每行可能带有字节对齐填充，因此用bytesPerLine告诉OpenCV真实行跨度；最后的
 * clone()生成由cv::Mat独立拥有的连续数据。这样CUDA上传期间既不会修改QImage，也不会
 * 依赖QImage内部缓冲区的生命周期。16位灰度图保持16位，其他显示格式转为8位灰度。
 */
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

    // cv::Mat的外部内存构造函数历史接口接收void*，所以这里需要const_cast；随后的
    // clone()只读取这些字节，绝不会通过该指针改写原始QImage。
    cv::Mat imageView(source->height(),
                      source->width(),
                      cvType,
                      const_cast<uchar*>(source->constBits()),
                      static_cast<std::size_t>(source->bytesPerLine()));
    return imageView.clone();
}

} // namespace

OfflinePage::OfflinePage(QWidget* parent)
    : QWidget(parent),
      reconstructor_(std::make_unique<ThreeFrequencyFourStepReconstructor>())
{
    buildUi();
    connectUi();
    updateMatchingModeUi();
    populateImageList();
    updateAvailableActions();
    updateImagePreview();
    appendLog(QStringLiteral("页面已就绪，请选择同时包含 L 和 R 子文件夹的数据目录。"));
}

// unique_ptr指向的是前置声明类型，因此析构函数必须放在包含完整算法头文件的.cpp中。
OfflinePage::~OfflinePage() = default;

void OfflinePage::buildUi()
{
    auto* outerLayout = new QVBoxLayout(this);
    outerLayout->setContentsMargins(0, 0, 0, 0);

    auto* scrollArea = new QScrollArea(this);
    scrollArea->setWidgetResizable(true);
    scrollArea->setFrameShape(QFrame::NoFrame);
    outerLayout->addWidget(scrollArea);

    auto* content = new QWidget(scrollArea);
    content->setObjectName(QStringLiteral("offlineContent"));
    content->setMinimumWidth(1280);
    auto* rootLayout = new QVBoxLayout(content);
    rootLayout->setContentsMargins(40, 30, 40, 28);
    rootLayout->setSpacing(16);

    auto* title = new QLabel(QStringLiteral("离线测量"), content);
    title->setObjectName(QStringLiteral("pageTitle"));
    rootLayout->addWidget(title);

    auto* subtitle = new QLabel(
        QStringLiteral("选择一个数据目录，程序自动识别 L、R 子文件夹，并按数字编号升序读取每侧最多 24 张 BMP。"),
        content);
    subtitle->setObjectName(QStringLiteral("pageSubtitle"));
    subtitle->setWordWrap(true);
    rootLayout->addWidget(subtitle);

    rootLayout->addWidget(createPathPanel(content));

    auto* mainSplitter = new QSplitter(Qt::Horizontal, content);
    mainSplitter->setChildrenCollapsible(false);
    mainSplitter->setHandleWidth(6);
    mainSplitter->addWidget(createWorkflowPanel(mainSplitter));
    mainSplitter->addWidget(createImagePanel(mainSplitter));
    mainSplitter->setStretchFactor(0, 3);
    mainSplitter->setStretchFactor(1, 2);
    mainSplitter->setSizes({760, 480});
    rootLayout->addWidget(mainSplitter, 1);

    // PCL uses its own native visualization window. Keep the controller owned by
    // this page without reserving a redundant preview panel in the main layout.
    pointCloudViewer_ = new PointCloudViewer(this);
    pointCloudViewer_->hide();

    auto* statusBox = new QGroupBox(QStringLiteral("运行状态与日志"), content);
    auto* statusLayout = new QVBoxLayout(statusBox);
    statusLayout->setContentsMargins(16, 20, 16, 16);
    statusLayout->setSpacing(10);

    summaryLabel_ = new QLabel(QStringLiteral("状态：等待选择数据目录。"), statusBox);
    summaryLabel_->setObjectName(QStringLiteral("summaryLabel"));
    summaryLabel_->setWordWrap(true);
    statusLayout->addWidget(summaryLabel_);

    logBox_ = new QTextEdit(statusBox);
    logBox_->setReadOnly(true);
    logBox_->setMinimumHeight(120);
    logBox_->setMaximumHeight(180);
    statusLayout->addWidget(logBox_);
    rootLayout->addWidget(statusBox);

    content->setStyleSheet(QStringLiteral(
        "#offlineContent { background: #f8fafc; }"
        "#pageTitle { font-size: 26px; font-weight: 600; color: #1f2933; }"
        "#pageSubtitle { font-size: 15px; color: #52606d; }"
        "#summaryLabel { color: #1f2933; font-weight: 500; }"
        "QGroupBox { background: #ffffff; border: 1px solid #d9e2ec; "
        "border-radius: 5px; margin-top: 12px; font-size: 16px; "
        "font-weight: 600; color: #1f2933; }"
        "QGroupBox::title { subcontrol-origin: margin; left: 12px; padding: 0 5px; }"
        "QLabel, QCheckBox, QLineEdit, QComboBox, QSpinBox, QDoubleSpinBox, QTextEdit, QListWidget { font-size: 15px; }"
        "QLineEdit, QComboBox, QSpinBox, QDoubleSpinBox, QTextEdit, QListWidget { border: 1px solid #bcccdc; "
        "border-radius: 4px; background: #ffffff; }"
        "QLineEdit, QComboBox, QSpinBox, QDoubleSpinBox { padding: 5px 8px; }"
        "QListWidget { outline: 0; padding: 4px; }"
        "QListWidget::item { min-height: 32px; padding: 3px 8px; border-radius: 3px; }"
        "QListWidget::item:selected { background: #dbeafe; color: #1d4ed8; }"
        "QPushButton { min-height: 36px; padding: 6px 12px; border: 1px solid #9fb3c8; "
        "border-radius: 4px; background: #ffffff; color: #243b53; font-size: 15px; }"
        "QPushButton:hover { border-color: #2f80ed; color: #1d4ed8; background: #f0f7ff; }"
        "QPushButton:pressed { background: #dbeafe; }"
        "QPushButton:checked { border-color: #e11d48; color: #be123c; background: #fff1f2; }"
        "QPushButton:disabled { color: #9aa5b1; background: #edf1f5; border-color: #d9e2ec; }"
        "QPushButton#actionButton { text-align: left; min-height: 40px; font-weight: 500; }"));

    scrollArea->setWidget(content);
}

QWidget* OfflinePage::createPathPanel(QWidget* parent)
{
    auto* box = new QGroupBox(QStringLiteral("输入数据"), parent);
    auto* grid = new QGridLayout(box);
    grid->setContentsMargins(16, 20, 16, 16);
    grid->setHorizontalSpacing(12);
    grid->setVerticalSpacing(10);
    grid->setColumnStretch(1, 1);

    dataDirectoryEdit_ = new QLineEdit(box);
    calibrationFileEdit_ = new QLineEdit(box);
    configurePathEdit(dataDirectoryEdit_,
                      QStringLiteral("请选择包含 L 和 R 子文件夹的数据目录"));
    configurePathEdit(calibrationFileEdit_,
                      QStringLiteral("请选择包含 K1、D1、K2、D2、R、T 的 XML 标定文件"));

    selectDataDirectoryButton_ = new QPushButton(QStringLiteral("选择..."), box);
    selectCalibrationButton_ = new QPushButton(QStringLiteral("选择..."), box);

    grid->addWidget(new QLabel(QStringLiteral("图像目录"), box), 0, 0);
    grid->addWidget(dataDirectoryEdit_, 0, 1);
    grid->addWidget(selectDataDirectoryButton_, 0, 2);
    grid->addWidget(new QLabel(QStringLiteral("标定参数"), box), 1, 0);
    grid->addWidget(calibrationFileEdit_, 1, 1);
    grid->addWidget(selectCalibrationButton_, 1, 2);
    return box;
}

QWidget* OfflinePage::createWorkflowPanel(QWidget* parent)
{
    auto* box = new QGroupBox(QStringLiteral("数据与流程"), parent);
    box->setMinimumWidth(700);
    box->setMaximumWidth(840);
    auto* layout = new QVBoxLayout(box);
    layout->setContentsMargins(16, 20, 16, 16);
    layout->setSpacing(10);

    auto* listTitle = new QLabel(QStringLiteral("三频四步图片组"), box);
    listTitle->setStyleSheet(QStringLiteral("font-weight: 600; color: #334e68;"));
    layout->addWidget(listTitle);

    imageList_ = new QListWidget(box);
    imageList_->setSelectionMode(QAbstractItemView::SingleSelection);
    imageList_->setMinimumHeight(230);
    layout->addWidget(imageList_);

    auto* parameterSection = new QGroupBox(QStringLiteral("参数设置"), box);
    auto* parameterSectionLayout = new QVBoxLayout(parameterSection);
    parameterSectionLayout->setContentsMargins(12, 18, 12, 12);
    parameterSectionLayout->setSpacing(8);

    auto* parameterModeRow = new QWidget(parameterSection);
    auto* parameterModeLayout = new QHBoxLayout(parameterModeRow);
    parameterModeLayout->setContentsMargins(0, 0, 0, 0);
    parameterModeLayout->setSpacing(8);
    parameterModeCombo_ = new QComboBox(parameterModeRow);
    parameterModeCombo_->addItem(QStringLiteral("三频四步重建参数"));
    parameterModeCombo_->addItem(QStringLiteral("点云 ROR 过滤参数"));
    parameterModeCombo_->setToolTip(
        QStringLiteral("切换下方参数页；执行按钮统一位于独立的执行操作区域"));
    parameterModeLayout->addWidget(new QLabel(QStringLiteral("参数模式"), parameterModeRow));
    parameterModeLayout->addWidget(parameterModeCombo_, 1);
    parameterSectionLayout->addWidget(parameterModeRow);

    parameterStack_ = new QStackedWidget(parameterSection);
    auto* matchingParameters = new QGroupBox(QStringLiteral("解算与匹配参数"), parameterStack_);
    auto* parameterLayout = new QVBoxLayout(matchingParameters);
    parameterLayout->setContentsMargins(12, 18, 12, 12);
    parameterLayout->setSpacing(8);

    matchingModeButton_ = new QPushButton(
        QStringLiteral("匹配方式：极线约束 + 相位（前 12 张）"), matchingParameters);
    matchingModeButton_->setCheckable(true);
    matchingModeButton_->setToolTip(
        QStringLiteral("点击切换为横竖双相位匹配；再次点击恢复极线约束 + 相位"));
    parameterLayout->addWidget(matchingModeButton_);

    auto createDirectionBox = [this, matchingParameters](
                                  int direction, const QString& title) {
        auto* directionBox = new QGroupBox(title, matchingParameters);
        auto* directionLayout = new QFormLayout(directionBox);
        directionLayout->setContentsMargins(10, 17, 10, 10);
        directionLayout->setHorizontalSpacing(6);
        directionLayout->setVerticalSpacing(6);
        directionLayout->setFieldGrowthPolicy(
            QFormLayout::AllNonFixedFieldsGrow);

        auto* periodEditor = new QWidget(directionBox);
        auto* periodLayout = new QHBoxLayout(periodEditor);
        periodLayout->setContentsMargins(0, 0, 0, 0);
        periodLayout->setSpacing(3);
        for (int frequency = 0; frequency < 3; ++frequency) {
            auto* spinBox = new QSpinBox(periodEditor);
            spinBox->setRange(2, 4096);
            spinBox->setValue(kDefaultFringePeriods[frequency]);
            spinBox->setPrefix(QStringLiteral("T%1=").arg(frequency + 1));
            spinBox->setAccelerated(true);
            spinBox->setMinimumWidth(82);
            spinBox->setToolTip(QStringLiteral(
                "该方向第%1组三频四步图像的投影条纹周期")
                                    .arg(frequency + 1));
            fringePeriodSpinBoxes_[direction][frequency] = spinBox;
            periodLayout->addWidget(spinBox, 1);
        }

        auto* residual = new QDoubleSpinBox(directionBox);
        residual->setDecimals(3);
        residual->setRange(0.001, 3.14159265358979323846);
        residual->setSingleStep(0.01);
        residual->setValue(0.2);
        residual->setSuffix(QStringLiteral(" rad"));
        residual->setToolTip(
            QStringLiteral("该方向投影坐标回代三周期后的最大圆周相位残差"));
        heterodyneResidualThresholdSpinBoxes_[direction] = residual;

        auto* residualEditor = new QWidget(directionBox);
        auto* residualLayout = new QHBoxLayout(residualEditor);
        residualLayout->setContentsMargins(0, 0, 0, 0);
        residualLayout->setSpacing(6);
        auto* residualEnabled = new QCheckBox(
            QStringLiteral("启用判死"), residualEditor);
        residualEnabled->setChecked(true);
        residualEnabled->setToolTip(QStringLiteral(
            "关闭后选用不计算三频回代残差的CUDA内核版本"));
        heterodyneResidualCheckBoxes_[direction] = residualEnabled;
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
        modulation->setToolTip(
            QStringLiteral("该方向任一频率的四步调制度低于此值时判死"));
        modulationThresholdSpinBoxes_[direction] = modulation;

        directionLayout->addRow(QStringLiteral("投影周期"), periodEditor);
        directionLayout->addRow(QStringLiteral("级次检查"), middleOrderConsistency);
        directionLayout->addRow(QStringLiteral("外差残差"), residualEditor);
        directionLayout->addRow(QStringLiteral("调制度"), modulation);
        return directionBox;
    };

    auto* directionBoxes = new QWidget(matchingParameters);
    auto* directionBoxesLayout = new QHBoxLayout(directionBoxes);
    directionBoxesLayout->setContentsMargins(0, 0, 0, 0);
    directionBoxesLayout->setSpacing(8);
    directionBoxesLayout->addWidget(createDirectionBox(
        0, QStringLiteral("竖条纹 / 投影 X 解算")), 1);
    projectorYParameterBox_ = createDirectionBox(
        1, QStringLiteral("横条纹 / 投影 Y 解算"));
    directionBoxesLayout->addWidget(projectorYParameterBox_, 1);
    parameterLayout->addWidget(directionBoxes);

    auto* searchParameters = new QFormLayout;
    searchParameters->setHorizontalSpacing(8);
    searchParameters->setVerticalSpacing(6);

    projectorCoordinateSearchRadiusSpinBoxes_[0]
        = new QDoubleSpinBox(matchingParameters);
    projectorCoordinateSearchRadiusSpinBoxes_[0]->setDecimals(3);
    projectorCoordinateSearchRadiusSpinBoxes_[0]->setRange(0.001, 100.0);
    projectorCoordinateSearchRadiusSpinBoxes_[0]->setSingleStep(0.1);
    projectorCoordinateSearchRadiusSpinBoxes_[0]->setValue(3.5);
    projectorCoordinateSearchRadiusSpinBoxes_[0]->setMinimumWidth(160);
    projectorCoordinateSearchRadiusSpinBoxes_[0]->setSuffix(QStringLiteral(" px"));
    projectorCoordinateSearchRadiusSpinBoxes_[0]->setToolTip(
        QStringLiteral("左右像素解算出的投影仪横坐标允许的最大差值"));

    epipolarSearchRadiusSpinBox_ = new QDoubleSpinBox(matchingParameters);
    epipolarSearchRadiusSpinBox_->setDecimals(3);
    epipolarSearchRadiusSpinBox_->setRange(0.001, 100.0);
    epipolarSearchRadiusSpinBox_->setSingleStep(0.1);
    epipolarSearchRadiusSpinBox_->setValue(1.0);
    epipolarSearchRadiusSpinBox_->setMinimumWidth(160);
    epipolarSearchRadiusSpinBox_->setSuffix(QStringLiteral(" px"));
    epipolarSearchRadiusSpinBox_->setToolTip(
        QStringLiteral("左右矫正纵坐标允许的最大差值"));

    projectorCoordinateSearchRadiusSpinBoxes_[1]
        = new QDoubleSpinBox(matchingParameters);
    projectorCoordinateSearchRadiusSpinBoxes_[1]->setDecimals(3);
    projectorCoordinateSearchRadiusSpinBoxes_[1]->setRange(0.001, 100.0);
    projectorCoordinateSearchRadiusSpinBoxes_[1]->setSingleStep(0.1);
    projectorCoordinateSearchRadiusSpinBoxes_[1]->setValue(3.5);
    projectorCoordinateSearchRadiusSpinBoxes_[1]->setMinimumWidth(160);
    projectorCoordinateSearchRadiusSpinBoxes_[1]->setSuffix(QStringLiteral(" px"));
    projectorCoordinateSearchRadiusSpinBoxes_[1]->setToolTip(
        QStringLiteral("左右像素解算出的投影仪纵坐标允许的最大差值"));

    auto* secondCoordinateEditor = new QWidget(matchingParameters);
    auto* secondCoordinateLayout = new QHBoxLayout(secondCoordinateEditor);
    secondCoordinateLayout->setContentsMargins(0, 0, 0, 0);
    secondCoordinateLayout->addWidget(epipolarSearchRadiusSpinBox_);
    secondCoordinateLayout->addWidget(
        projectorCoordinateSearchRadiusSpinBoxes_[1]);
    secondCoordinateSearchRadiusLabel_ = new QLabel(
        QStringLiteral("极线纵坐标"), matchingParameters);
    searchParameters->addRow(QStringLiteral("投影横坐标"),
                             projectorCoordinateSearchRadiusSpinBoxes_[0]);
    searchParameters->addRow(secondCoordinateSearchRadiusLabel_,
                             secondCoordinateEditor);
    parameterLayout->addLayout(searchParameters);
    parameterStack_->addWidget(matchingParameters);

    auto* rorParameters = new QGroupBox(
        QStringLiteral("像素—视差空间 ROR 参数"), parameterStack_);
    auto* rorLayout = new QFormLayout(rorParameters);
    rorLayout->setContentsMargins(12, 18, 12, 12);
    rorLayout->setHorizontalSpacing(10);
    rorLayout->setVerticalSpacing(8);
    rorLayout->setFieldGrowthPolicy(QFormLayout::AllNonFixedFieldsGrow);

    auto createRorRadiusSpinBox = [rorParameters](double value,
                                                  const QString& toolTip) {
        auto* spinBox = new QDoubleSpinBox(rorParameters);
        spinBox->setDecimals(2);
        spinBox->setRange(0.05, 100.0);
        spinBox->setSingleStep(0.1);
        spinBox->setValue(value);
        spinBox->setSuffix(QStringLiteral(" px"));
        spinBox->setToolTip(toolTip);
        return spinBox;
    };
    rorHorizontalRadiusSpinBox_ = createRorRadiusSpinBox(
        2.5, QStringLiteral("U=fx·X/Z方向的椭球半径，同时作为哈希网格U方向单元尺寸"));
    rorVerticalRadiusSpinBox_ = createRorRadiusSpinBox(
        2.5, QStringLiteral("V=fy·Y/Z方向的椭球半径，同时作为哈希网格V方向单元尺寸"));
    rorDisparityRadiusSpinBox_ = createRorRadiusSpinBox(
        1.0, QStringLiteral("D=fB/Z视差方向的椭球半径，同时作为哈希网格D方向单元尺寸"));
    rorMinimumNeighborSpinBox_ = new QSpinBox(rorParameters);
    rorMinimumNeighborSpinBox_->setRange(1, 1024);
    rorMinimumNeighborSpinBox_->setValue(6);
    rorMinimumNeighborSpinBox_->setToolTip(
        QStringLiteral("归一化椭球内至少需要的其他点数量；不计查询点自身"));

    rorLayout->addRow(QStringLiteral("U 水平半径"), rorHorizontalRadiusSpinBox_);
    rorLayout->addRow(QStringLiteral("V 竖直半径"), rorVerticalRadiusSpinBox_);
    rorLayout->addRow(QStringLiteral("D 视差半径"), rorDisparityRadiusSpinBox_);
    rorLayout->addRow(QStringLiteral("最少邻居数"), rorMinimumNeighborSpinBox_);
    auto* rorHint = new QLabel(
        QStringLiteral("过滤在 GPU 上将 XYZ 转为 U=fx·X/Z、V=fy·Y/Z、D=fB/Z。"
                       "三个半径既定义精确椭球阈值，也定义稀疏哈希网格单元尺寸。"),
        rorParameters);
    rorHint->setWordWrap(true);
    rorHint->setStyleSheet(QStringLiteral("color: #52606d;"));
    rorLayout->addRow(rorHint);
    parameterStack_->addWidget(rorParameters);
    parameterSectionLayout->addWidget(parameterStack_);
    layout->addWidget(parameterSection);

    auto* reconstructionBox = new QGroupBox(QStringLiteral("执行操作"), box);
    auto* reconstructionLayout = new QVBoxLayout(reconstructionBox);
    reconstructionLayout->setContentsMargins(12, 18, 12, 12);
    reconstructionLayout->setSpacing(8);

    auto* lutRow = new QWidget(reconstructionBox);
    auto* lutLayout = new QHBoxLayout(lutRow);
    lutLayout->setContentsMargins(0, 0, 0, 0);
    lutLayout->setSpacing(8);
    auto* lutLabel = new QLabel(QStringLiteral("坐标 LUT"), lutRow);
    coordinateLutStatusLabel_ = new QLabel(
        QStringLiteral("未建立（重建前必须建立）"), lutRow);
    coordinateLutStatusLabel_->setWordWrap(true);
    coordinateLutStatusLabel_->setToolTip(
        QStringLiteral("LUT 包含左右相机整幅图像的去畸变与极线坐标映射"));
    buildCoordinateLutButton_ = new QPushButton(QStringLiteral("建立坐标 LUT"), lutRow);
    buildCoordinateLutButton_->setToolTip(
        QStringLiteral("根据当前标定参数建立左右相机整幅图像的坐标 LUT"));
    lutLayout->addWidget(lutLabel);
    lutLayout->addWidget(coordinateLutStatusLabel_, 1);
    lutLayout->addWidget(buildCoordinateLutButton_);
    reconstructionLayout->addWidget(lutRow);

    reconstructButton_ = new QPushButton(QStringLiteral("执行三频四步重建"), reconstructionBox);
    reconstructButton_->setObjectName(QStringLiteral("actionButton"));
    reconstructButton_->setToolTip(
        QStringLiteral("需要先加载左右图像、选择 XML 标定文件并建立坐标 LUT"));
    filterPointCloudButton_ = new QPushButton(
        QStringLiteral("执行点云 ROR 过滤"), reconstructionBox);
    filterPointCloudButton_->setObjectName(QStringLiteral("actionButton"));
    filterPointCloudButton_->setToolTip(
        QStringLiteral("按ROR参数在GPU上过滤原始重建点云，不下载或显示点云"));
    displayCloudButton_ = new QPushButton(QStringLiteral("显示点云"), reconstructionBox);
    displayCloudButton_->setObjectName(QStringLiteral("actionButton"));
    displayCloudButton_->setToolTip(
        QStringLiteral("只显示当前GPU点云；首次显示时才将XYZ下载到CPU"));
    exportPcdButton_ = new QPushButton(QStringLiteral("导出 PCD 点云文件"), reconstructionBox);
    exportPcdButton_->setObjectName(QStringLiteral("actionButton"));
    exportPcdButton_->setToolTip(QStringLiteral("重建成功后将完整有效 XYZ 点云保存为二进制 PCD"));
    reconstructionLayout->addWidget(reconstructButton_);
    reconstructionLayout->addWidget(filterPointCloudButton_);
    reconstructionLayout->addWidget(displayCloudButton_);
    reconstructionLayout->addWidget(exportPcdButton_);
    layout->addWidget(reconstructionBox);
    layout->addStretch();

    auto* hint = new QLabel(
        QStringLiteral("重建前必须点击建立坐标 LUT。参数模式下拉框用于切换重建与ROR设置；执行按钮保持独立。重建点云常驻GPU，可先过滤再显示，也可直接显示原始点云。首次显示或导出时才下载当前XYZ。"),
        box);
    hint->setWordWrap(true);
    hint->setStyleSheet(QStringLiteral("color: #52606d; line-height: 1.5;"));
    layout->addWidget(hint);
    return box;
}

QWidget* OfflinePage::createImagePanel(QWidget* parent)
{
    auto* box = new QGroupBox(QStringLiteral("原始图像预览（4:3）"), parent);
    box->setMinimumWidth(440);
    auto* layout = new QVBoxLayout(box);
    layout->setContentsMargins(16, 20, 16, 16);
    layout->setSpacing(12);

    auto* selectorToolbar = new QHBoxLayout;
    selectorToolbar->setSpacing(8);
    cameraSideCombo_ = new QComboBox(box);
    cameraSideCombo_->addItems({QStringLiteral("左相机 L"), QStringLiteral("右相机 R")});
    fringeDirectionCombo_ = new QComboBox(box);
    fringeDirectionCombo_->addItems({QStringLiteral("竖条纹 / 投影 X"),
                                     QStringLiteral("横条纹 / 投影 Y")});
    frequencyCombo_ = new QComboBox(box);
    for (const int period : kDefaultFringePeriods) {
        frequencyCombo_->addItem(QStringLiteral("T= %1").arg(period));
    }
    phaseStepCombo_ = new QComboBox(box);
    phaseStepCombo_->addItems({QStringLiteral("相移步 1"), QStringLiteral("相移步 2"),
                               QStringLiteral("相移步 3"), QStringLiteral("相移步 4")});
    previousImageButton_ = new QPushButton(QStringLiteral("上一张"), box);
    nextImageButton_ = new QPushButton(QStringLiteral("下一张"), box);
    fitImageButton_ = new QPushButton(QStringLiteral("适应窗口"), box);
    selectRoiButton_ = new QPushButton(QStringLiteral("框选当前侧 ROI"), box);
    selectRoiButton_->setCheckable(true);
    selectRoiButton_->setToolTip(
        QStringLiteral("启用后在图像上按住左键拖框；ROI 自动应用到当前相机全部参与运算的图像"));
    clearRoiButton_ = new QPushButton(QStringLiteral("清除当前侧 ROI"), box);

    selectorToolbar->addWidget(cameraSideCombo_);
    selectorToolbar->addWidget(fringeDirectionCombo_);
    selectorToolbar->addWidget(frequencyCombo_);
    selectorToolbar->addWidget(phaseStepCombo_);
    selectorToolbar->addStretch();
    layout->addLayout(selectorToolbar);

    auto* navigationToolbar = new QHBoxLayout;
    navigationToolbar->setSpacing(8);
    navigationToolbar->addWidget(previousImageButton_);
    navigationToolbar->addWidget(nextImageButton_);
    navigationToolbar->addWidget(fitImageButton_);
    navigationToolbar->addStretch();
    layout->addLayout(navigationToolbar);

    auto* roiToolbar = new QHBoxLayout;
    roiToolbar->setSpacing(8);
    roiToolbar->addStretch();
    roiToolbar->addWidget(selectRoiButton_);
    roiToolbar->addWidget(clearRoiButton_);
    layout->addLayout(roiToolbar);

    imageView_ = new ImageView(box);
    imageView_->setMinimumWidth(408);
    layout->addWidget(imageView_, 1);

    imageInfoLabel_ = new QLabel(box);
    imageInfoLabel_->setWordWrap(true);
    imageInfoLabel_->setStyleSheet(QStringLiteral("color: #52606d;"));
    layout->addWidget(imageInfoLabel_);
    return box;
}

void OfflinePage::connectUi()
{
    connect(selectDataDirectoryButton_, &QPushButton::clicked,
            this, &OfflinePage::selectDataDirectory);
    connect(selectCalibrationButton_, &QPushButton::clicked,
            this, &OfflinePage::selectCalibrationFile);
    connect(buildCoordinateLutButton_, &QPushButton::clicked,
            this, &OfflinePage::buildCoordinateLut);
    connect(matchingModeButton_, &QPushButton::toggled,
            this, [this](bool) {
                if (pointCloudAvailable_) {
                    invalidatePointCloud(QStringLiteral("匹配方式已改变，请重新执行重建"));
                }
                updateMatchingModeUi();
                appendLog(dualPhaseMode()
                    ? QStringLiteral("已切换为横竖双相位匹配，重建需要左右各 24 张图像。")
                    : QStringLiteral("已切换为极线约束 + 相位匹配，只使用每侧前 12 张图像。"));
            });

    connect(imageList_, &QListWidget::currentRowChanged,
            this, [this](int row) {
                if (row >= 0) {
                    setPreviewIndex(row);
                }
            });
    connect(cameraSideCombo_, qOverload<int>(&QComboBox::currentIndexChanged),
            this, [this](int) {
                selectRoiButton_->setChecked(false);
                updateImagePreview();
                updateAvailableActions();
            });
    connect(fringeDirectionCombo_, qOverload<int>(&QComboBox::currentIndexChanged),
            this, [this](int) {
                updateFrequencyComboItems();
                setPreviewIndex(fringeDirectionCombo_->currentIndex()
                                    * kImageCountPerDirection
                                + frequencyCombo_->currentIndex()
                                    * kPhaseStepCount
                                + phaseStepCombo_->currentIndex());
            });
    connect(frequencyCombo_, qOverload<int>(&QComboBox::currentIndexChanged),
            this, [this](int) {
                setPreviewIndex(fringeDirectionCombo_->currentIndex()
                                    * kImageCountPerDirection
                                + frequencyCombo_->currentIndex() * kPhaseStepCount
                                + phaseStepCombo_->currentIndex());
            });
    connect(phaseStepCombo_, qOverload<int>(&QComboBox::currentIndexChanged),
            this, [this](int) {
                setPreviewIndex(fringeDirectionCombo_->currentIndex()
                                    * kImageCountPerDirection
                                + frequencyCombo_->currentIndex() * kPhaseStepCount
                                + phaseStepCombo_->currentIndex());
            });
    connect(previousImageButton_, &QPushButton::clicked,
            this, [this]() { changePreviewIndex(-1); });
    connect(nextImageButton_, &QPushButton::clicked,
            this, [this]() { changePreviewIndex(1); });
    connect(fitImageButton_, &QPushButton::clicked,
            imageView_, &ImageView::fitToWindow);
    connect(selectRoiButton_, &QPushButton::toggled,
            imageView_, &ImageView::setRoiSelectionEnabled);
    connect(selectRoiButton_, &QPushButton::toggled,
            this, [this](bool enabled) {
                selectRoiButton_->setText(enabled
                    ? QStringLiteral("请在图上拖框...")
                    : QStringLiteral("框选当前侧 ROI"));
            });
    connect(clearRoiButton_, &QPushButton::clicked,
            this, &OfflinePage::clearCurrentRoi);
    connect(imageView_, &ImageView::roiSelected,
            this, &OfflinePage::handleRoiSelected);
    connect(reconstructButton_, &QPushButton::clicked,
            this, &OfflinePage::runReconstruction);
    connect(filterPointCloudButton_, &QPushButton::clicked,
            this, &OfflinePage::filterPointCloud);
    connect(displayCloudButton_, &QPushButton::clicked,
            this, &OfflinePage::showPointCloud);
    connect(exportPcdButton_, &QPushButton::clicked,
            this, &OfflinePage::exportPointCloud);
    connect(parameterModeCombo_, qOverload<int>(&QComboBox::currentIndexChanged),
            parameterStack_, &QStackedWidget::setCurrentIndex);
    const auto invalidatePointCloudForParameterChange = [this]() {
        if (!pointCloudAvailable_) {
            return;
        }
        invalidatePointCloud(QStringLiteral("解算参数已改变，请重新执行重建"));
    };
    connect(epipolarSearchRadiusSpinBox_, qOverload<double>(&QDoubleSpinBox::valueChanged),
            this, [invalidatePointCloudForParameterChange](double) {
                invalidatePointCloudForParameterChange();
            });
    for (QDoubleSpinBox* searchRadius
         : projectorCoordinateSearchRadiusSpinBoxes_) {
        connect(searchRadius, qOverload<double>(&QDoubleSpinBox::valueChanged),
                this, [invalidatePointCloudForParameterChange](double) {
                    invalidatePointCloudForParameterChange();
                });
    }
    for (int direction = 0; direction < 2; ++direction) {
        connect(middleOrderConsistencyCheckBoxes_[direction],
                &QCheckBox::toggled,
                this, [invalidatePointCloudForParameterChange](bool) {
                    invalidatePointCloudForParameterChange();
                });
        connect(heterodyneResidualThresholdSpinBoxes_[direction],
                qOverload<double>(&QDoubleSpinBox::valueChanged),
                this, [invalidatePointCloudForParameterChange](double) {
                    invalidatePointCloudForParameterChange();
                });
        connect(heterodyneResidualCheckBoxes_[direction],
                &QCheckBox::toggled,
                this, [this, direction,
                       invalidatePointCloudForParameterChange](bool enabled) {
                    heterodyneResidualThresholdSpinBoxes_[direction]->setEnabled(
                        enabled && !reconstructionRunning_);
                    invalidatePointCloudForParameterChange();
                });
        connect(modulationThresholdSpinBoxes_[direction],
                qOverload<double>(&QDoubleSpinBox::valueChanged),
                this, [invalidatePointCloudForParameterChange](double) {
                    invalidatePointCloudForParameterChange();
                });
        for (QSpinBox* periodSpinBox : fringePeriodSpinBoxes_[direction]) {
            connect(periodSpinBox, qOverload<int>(&QSpinBox::valueChanged),
                    this, [this, invalidatePointCloudForParameterChange](int) {
                        updateFrequencyComboItems();
                        populateImageList();
                        updateImagePreview();
                        invalidatePointCloudForParameterChange();
                    });
        }
    }
}

void OfflinePage::selectDataDirectory()
{
    const QString startPath = dataDirectoryEdit_->text().isEmpty()
        ? QDir::homePath()
        : dataDirectoryEdit_->text();
    const QString selectedPath = QFileDialog::getExistingDirectory(
        this,
        QStringLiteral("选择包含 L 和 R 子文件夹的数据目录"),
        startPath,
        QFileDialog::ShowDirsOnly | QFileDialog::DontResolveSymlinks);

    if (!selectedPath.isEmpty()) {
        loadDataDirectory(selectedPath);
    }
}

void OfflinePage::selectCalibrationFile()
{
    const QString startPath = calibrationFileEdit_->text().isEmpty()
        ? QDir::homePath()
        : QFileInfo(calibrationFileEdit_->text()).absolutePath();
    const QString selectedPath = QFileDialog::getOpenFileName(
        this,
        QStringLiteral("选择 XML 标定参数"),
        startPath,
        QStringLiteral("XML 文件 (*.xml);;所有文件 (*.*)"));

    if (selectedPath.isEmpty()) {
        return;
    }

    calibrationFileEdit_->setText(QDir::toNativeSeparators(selectedPath));
    invalidateCoordinateLut();
    invalidatePointCloud(QStringLiteral("标定参数已改变，请重新执行重建"));
    appendLog(QStringLiteral("已选择标定参数文件：%1")
                  .arg(QDir::toNativeSeparators(selectedPath)));
    updateAvailableActions();
}

void OfflinePage::buildCoordinateLut()
{
    const bool calibrationReady = !calibrationFileEdit_->text().isEmpty()
        && QFileInfo(calibrationFileEdit_->text()).isFile();
    if (!imagesLoaded_ || !calibrationReady || reconstructor_ == nullptr
        || reconstructionRunning_) {
        return;
    }

    const QSize imageSize = leftImages_.front().size();
    const QByteArray calibrationPath = QFile::encodeName(
        QDir::fromNativeSeparators(calibrationFileEdit_->text()));

    reconstructionRunning_ = true;
    coordinateLutAvailable_ = false;
    coordinateLutStatusLabel_->setText(QStringLiteral("正在建立……"));
    buildCoordinateLutButton_->setText(QStringLiteral("正在建立……"));
    invalidatePointCloud(QStringLiteral("坐标 LUT 正在重新建立"));
    summaryLabel_->setText(QStringLiteral(
        "状态：CUDA 正在为左右相机建立 %1 × %2 整图坐标 LUT……")
                               .arg(imageSize.width())
                               .arg(imageSize.height()));
    appendLog(QStringLiteral("开始建立左右相机整图坐标 LUT：%1 × %2。")
                  .arg(imageSize.width())
                  .arg(imageSize.height()));

    QApplication::setOverrideCursor(Qt::WaitCursor);
    QElapsedTimer timer;
    timer.start();
    std::string errorMessage;
    const bool succeeded = reconstructor_->buildCoordinateLut(
        cv::Size(imageSize.width(), imageSize.height()),
        calibrationPath.constData(),
        &errorMessage);
    const qint64 elapsedMilliseconds = timer.elapsed();
    QApplication::restoreOverrideCursor();
    reconstructionRunning_ = false;
    coordinateLutAvailable_ = succeeded
        && reconstructor_->hasCoordinateLut(
            cv::Size(imageSize.width(), imageSize.height()));

    if (!coordinateLutAvailable_) {
        coordinateLutStatusLabel_->setText(QStringLiteral("建立失败，请重试"));
        buildCoordinateLutButton_->setText(QStringLiteral("建立坐标 LUT"));
        updateAvailableActions();
        const QString message = QString::fromUtf8(errorMessage.c_str());
        summaryLabel_->setText(QStringLiteral("状态：坐标 LUT 建立失败。%1").arg(message));
        appendLog(QStringLiteral("坐标 LUT 建立失败：%1").arg(message));
        QMessageBox::warning(this, QStringLiteral("坐标 LUT 建立失败"), message);
        return;
    }

    coordinateLutStatusLabel_->setText(
        QStringLiteral("已建立（左右相机，%1 × %2）")
            .arg(imageSize.width())
            .arg(imageSize.height()));
    buildCoordinateLutButton_->setText(QStringLiteral("重新建立坐标 LUT"));
    summaryLabel_->setText(
        QStringLiteral("状态：左右相机坐标 LUT 已建立，耗时 %1 ms，可以执行重建。")
            .arg(elapsedMilliseconds));
    appendLog(QStringLiteral("坐标 LUT 建立完成：左右相机整图映射已保存在 GPU，耗时 %1 ms。")
                  .arg(elapsedMilliseconds));
    updateAvailableActions();
}

void OfflinePage::runReconstruction()
{
    if (!imagesLoaded_ || calibrationFileEdit_->text().isEmpty()
        || !coordinateLutAvailable_ || reconstructor_ == nullptr
        || reconstructionRunning_
        || loadedImageCount_ < displayedImageCount()) {
        return;
    }

    // 框选按钮与左键平移共用同一图像控件；开算前退出框选模式，锁定本次ROI。
    selectRoiButton_->setChecked(false);

    ThreeFrequencyFourStepImages algorithmImages;
    const int directionCount = dualPhaseMode() ? 2 : 1;
    for (int direction = 0; direction < directionCount; ++direction) {
        for (int frequency = 0; frequency < 3; ++frequency) {
            for (int phaseStep = 0; phaseStep < kPhaseStepCount; ++phaseStep) {
                const int imageIndex = direction * kImageCountPerDirection
                    + frequency * kPhaseStepCount + phaseStep;
                algorithmImages.left[direction][frequency][phaseStep]
                    = copyToOpenCvGrayscale(leftImages_[imageIndex]);
                algorithmImages.right[direction][frequency][phaseStep]
                    = copyToOpenCvGrayscale(rightImages_[imageIndex]);
            }
        }
    }
    if (leftRoi_.isValid()) {
        algorithmImages.leftRoi = cv::Rect(
            leftRoi_.x(), leftRoi_.y(), leftRoi_.width(), leftRoi_.height());
    }
    if (rightRoi_.isValid()) {
        algorithmImages.rightRoi = cv::Rect(
            rightRoi_.x(), rightRoi_.y(), rightRoi_.width(), rightRoi_.height());
    }
    const std::array<int, 3> xPeriods = fringePeriods(0);
    const std::array<int, 3> yPeriods = fringePeriods(1);

    reconstructionRunning_ = true;
    pointCloudAvailable_ = false;
    pointCloudFiltered_ = false;
    pointCloudHostCacheValid_ = false;
    pointCloudForExport_.clear();
    pointCloudViewer_->clearPointCloud(
        QStringLiteral("CUDA 正在计算匹配与点云……"));
    updateAvailableActions();
    summaryLabel_->setText(dualPhaseMode()
        ? QStringLiteral("状态：CUDA 正在解算横竖双相位，并用相位—相位哈希网格完成匹配和点云……")
        : QStringLiteral("状态：CUDA 正在解算投影相位，并用相位—极线哈希网格完成匹配和点云……"));
    const QString xPeriodText = QStringLiteral("%1/%2/%3")
        .arg(xPeriods[0]).arg(xPeriods[1]).arg(xPeriods[2]);
    const QString yPeriodText = QStringLiteral("%1/%2/%3")
        .arg(yPeriods[0]).arg(yPeriods[1]).arg(yPeriods[2]);
    const auto residualDescription = [this](int direction) {
        return heterodyneResidualCheckBoxes_[direction]->isChecked()
            ? QStringLiteral("启用(%1 rad)")
                  .arg(heterodyneResidualThresholdSpinBoxes_[direction]->value(),
                       0, 'f', 3)
            : QStringLiteral("关闭");
    };
    appendLog(dualPhaseMode()
        ? QStringLiteral(
              "开始双相位重建：X周期 %1，Y周期 %2；X/Y搜索半径 %3/%4 px；X/Y调制度阈值 %5/%6；X/Y外差残差 %7/%8。")
              .arg(xPeriodText, yPeriodText)
              .arg(projectorCoordinateSearchRadiusSpinBoxes_[0]->value(), 0, 'f', 3)
              .arg(projectorCoordinateSearchRadiusSpinBoxes_[1]->value(), 0, 'f', 3)
              .arg(modulationThresholdSpinBoxes_[0]->value(), 0, 'f', 2)
              .arg(modulationThresholdSpinBoxes_[1]->value(), 0, 'f', 2)
              .arg(residualDescription(0), residualDescription(1))
        : QStringLiteral(
              "开始极线 + 相位重建：X周期T= %1；投影/极线搜索半径 %2/%3 px；调制度阈值 %4；外差残差 %5。")
              .arg(xPeriodText)
              .arg(projectorCoordinateSearchRadiusSpinBoxes_[0]->value(), 0, 'f', 3)
              .arg(epipolarSearchRadiusSpinBox_->value(), 0, 'f', 3)
              .arg(modulationThresholdSpinBoxes_[0]->value(), 0, 'f', 2)
              .arg(residualDescription(0)));

    // 当前版本同步执行。等待光标能明确告诉使用者程序正在计算；恢复光标后再统一
    // 刷新按钮状态，避免运行期间重复点击导致两次任务同时占用显存。
    QApplication::setOverrideCursor(Qt::WaitCursor);
    QElapsedTimer timer;
    timer.start();

    ThreeFrequencyFourStepResult result;
    ThreeFrequencyFourStepOptions options;
    options.matchingMode = dualPhaseMode()
        ? ThreeFrequencyFourStepMatchingMode::DualPhase
        : ThreeFrequencyFourStepMatchingMode::PhaseAndEpipolar;
    options.epipolarSearchRadiusPixels = epipolarSearchRadiusSpinBox_->value();
    for (int direction = 0; direction < 2; ++direction) {
        options.directions[direction].fringePeriods = fringePeriods(direction);
        options.directions[direction].rejectInconsistentMiddleFrequencyOrder
            = middleOrderConsistencyCheckBoxes_[direction]->isChecked();
        options.directions[direction].enableHeterodyneResidualRejection
            = heterodyneResidualCheckBoxes_[direction]->isChecked();
        options.directions[direction].maximumHeterodyneResidualRadians
            = heterodyneResidualThresholdSpinBoxes_[direction]->value();
        options.directions[direction].minimumModulationBeforeFilter
            = modulationThresholdSpinBoxes_[direction]->value();
        options.directions[direction].minimumModulationAfterFilter
            = modulationThresholdSpinBoxes_[direction]->value();
        options.projectorCoordinateSearchRadiusPixels[direction]
            = projectorCoordinateSearchRadiusSpinBoxes_[direction]->value();
    }
    options.enableWrappedPhaseGaussianFilter = false;
    std::string errorMessage;
    const bool succeeded = reconstructor_->reconstruct(
        algorithmImages,
        options,
        &result,
        &errorMessage);

    QApplication::restoreOverrideCursor();
    reconstructionRunning_ = false;
    updateAvailableActions();

    if (!succeeded) {
        const QString message = QString::fromUtf8(errorMessage.c_str());
        summaryLabel_->setText(QStringLiteral("状态：重建失败。%1").arg(message));
        pointCloudViewer_->setStatusText(
            QStringLiteral("尚未生成匹配结果\n请检查日志中的错误说明"));
        appendLog(QStringLiteral("重建失败：%1").arg(message));
        QMessageBox::warning(this, QStringLiteral("三频四步重建失败"), message);
        return;
    }

    const qint64 elapsedMilliseconds = timer.elapsed();
    const qulonglong totalPixels = static_cast<qulonglong>(
        result.rightIndexForLeft.size());
    const qulonglong matchedPixels = static_cast<qulonglong>(result.matchedCount());
    const qulonglong reconstructedPoints = static_cast<qulonglong>(
        result.pointCloudCount);
    const double matchedPercentage = totalPixels == 0
        ? 0.0
        : 100.0 * static_cast<double>(matchedPixels)
            / static_cast<double>(totalPixels);

    pointCloudAvailable_ = reconstructor_->hasPointCloud();
    pointCloudFiltered_ = false;
    pointCloudHostCacheValid_ = false;
    pointCloudViewer_->setStatusText(
        QStringLiteral("GPU 点云已生成，共 %1 个点\n可先执行 ROR 过滤，或直接点击“显示点云”")
            .arg(reconstructedPoints));
    updateAvailableActions();

    summaryLabel_->setText(
        QStringLiteral("状态：重建完成，匹配 %1 / %2 个左图像素（%3%），生成 %4 个三维点，耗时 %5 ms。")
            .arg(matchedPixels)
            .arg(totalPixels)
            .arg(matchedPercentage, 0, 'f', 2)
            .arg(reconstructedPoints)
            .arg(elapsedMilliseconds));
    const QString matchingRule = dualPhaseMode()
        ? QStringLiteral("投影 X/Y 归一化距离和局部 Jacobian 亚像素细化")
        : QStringLiteral("投影 X 最小误差、投影/极线双硬门限和局部 Jacobian 亚像素细化");
    appendLog(
        QStringLiteral("重建完成：GPU 已按%1完成像素匹配和三角化；"
                       "匹配 %2 / %3，生成 %4 个有效三维点并保留在GPU；"
                       "点击“显示点云”或导出时才回传CPU，耗时 %5 ms。")
            .arg(matchingRule)
            .arg(matchedPixels)
            .arg(totalPixels)
            .arg(reconstructedPoints)
            .arg(elapsedMilliseconds));
}

void OfflinePage::filterPointCloud()
{
    if (!pointCloudAvailable_ || reconstructionRunning_
        || reconstructor_ == nullptr) {
        return;
    }

    ThreeFrequencyFourStepRorOptions options;
    options.horizontalPixelRadius = rorHorizontalRadiusSpinBox_->value();
    options.verticalPixelRadius = rorVerticalRadiusSpinBox_->value();
    options.disparityPixelRadius = rorDisparityRadiusSpinBox_->value();
    options.minimumNeighborCount = static_cast<std::uint32_t>(
        rorMinimumNeighborSpinBox_->value());

    reconstructionRunning_ = true;
    updateAvailableActions();
    QApplication::setOverrideCursor(Qt::WaitCursor);
    QElapsedTimer timer;
    timer.start();
    ThreeFrequencyFourStepRorStatistics statistics;
    std::string errorMessage;
    const bool succeeded = reconstructor_->filterPointCloud(
        options, &statistics, &errorMessage);
    const qint64 elapsedMilliseconds = timer.elapsed();
    QApplication::restoreOverrideCursor();
    reconstructionRunning_ = false;

    if (!succeeded) {
        // 后端在过滤失败时回退到仍然保留的GPU原始点云；同步丢弃旧过滤结果的
        // CPU缓存和显示，避免界面继续把上一次过滤结果误认为当前活动点云。
        pointCloudFiltered_ = false;
        pointCloudHostCacheValid_ = false;
        pointCloudForExport_.clear();
        pointCloudViewer_->clearPointCloud(
            QStringLiteral("ROR 过滤失败，当前已回退到GPU原始点云"));
        updateAvailableActions();
        const QString message = QString::fromUtf8(errorMessage.c_str());
        summaryLabel_->setText(QStringLiteral("状态：点云 ROR 过滤失败。%1")
                                   .arg(message));
        appendLog(QStringLiteral("点云 ROR 过滤失败：%1").arg(message));
        QMessageBox::warning(this, QStringLiteral("点云 ROR 过滤失败"), message);
        return;
    }

    pointCloudFiltered_ = true;
    pointCloudHostCacheValid_ = false;
    pointCloudForExport_.clear();
    pointCloudViewer_->clearPointCloud(
        QStringLiteral("GPU ROR 过滤完成：%1 → %2 个点\n点击“显示点云”下载并打开窗口")
            .arg(static_cast<qulonglong>(statistics.inputPointCount))
            .arg(static_cast<qulonglong>(statistics.outputPointCount)));
    summaryLabel_->setText(
        QStringLiteral("状态：点云 ROR 过滤完成，%1 → %2 个点，耗时 %3 ms。")
            .arg(static_cast<qulonglong>(statistics.inputPointCount))
            .arg(static_cast<qulonglong>(statistics.outputPointCount))
            .arg(elapsedMilliseconds));
    appendLog(
        QStringLiteral("GPU ROR 完成：U/V/D 半径 %1/%2/%3 px，最少邻居 %4；"
                       "%5 → %6 点，未下载XYZ，耗时 %7 ms。")
            .arg(options.horizontalPixelRadius, 0, 'f', 2)
            .arg(options.verticalPixelRadius, 0, 'f', 2)
            .arg(options.disparityPixelRadius, 0, 'f', 2)
            .arg(options.minimumNeighborCount)
            .arg(static_cast<qulonglong>(statistics.inputPointCount))
            .arg(static_cast<qulonglong>(statistics.outputPointCount))
            .arg(elapsedMilliseconds));
    updateAvailableActions();
}

bool OfflinePage::ensurePointCloudOnCpu(const QString& operationName)
{
    if (!pointCloudAvailable_ || reconstructor_ == nullptr) {
        return false;
    }
    if (pointCloudHostCacheValid_) {
        return true;
    }

    QApplication::setOverrideCursor(Qt::WaitCursor);
    QElapsedTimer timer;
    timer.start();
    std::vector<ThreeFrequencyFourStepPoint> downloadedPoints;
    std::string errorMessage;
    const bool succeeded = reconstructor_->downloadPointCloud(
        &downloadedPoints, &errorMessage);
    const qint64 elapsedMilliseconds = timer.elapsed();
    QApplication::restoreOverrideCursor();
    if (!succeeded) {
        const QString message = QString::fromUtf8(errorMessage.c_str());
        appendLog(QStringLiteral("%1失败：%2").arg(operationName, message));
        QMessageBox::warning(this, operationName + QStringLiteral("失败"), message);
        return false;
    }

    pointCloudForExport_.clear();
    pointCloudForExport_.reserve(downloadedPoints.size());
    for (const ThreeFrequencyFourStepPoint& point : downloadedPoints) {
        pointCloudForExport_.push_back({point.x, point.y, point.z});
    }
    pointCloudHostCacheValid_ = true;
    appendLog(QStringLiteral("%1：从GPU下载 %2 个XYZ点，耗时 %3 ms。")
                  .arg(operationName)
                  .arg(static_cast<qulonglong>(pointCloudForExport_.size()))
                  .arg(elapsedMilliseconds));
    return true;
}

void OfflinePage::showPointCloud()
{
    if (!pointCloudAvailable_ || reconstructionRunning_
        || reconstructor_ == nullptr || reconstructor_->pointCloudCount() == 0
        || !ensurePointCloudOnCpu(QStringLiteral("显示点云"))) {
        return;
    }

    std::vector<QVector3D> displayPoints;
    displayPoints.reserve(pointCloudForExport_.size());
    for (const PcdPoint& point : pointCloudForExport_) {
        displayPoints.emplace_back(point.x, point.y, point.z);
    }
    pointCloudViewer_->setPointCloud(std::move(displayPoints));
    appendLog(pointCloudFiltered_
        ? QStringLiteral("已显示GPU ROR过滤后的点云。")
        : QStringLiteral("已显示GPU原始重建点云。"));
}

void OfflinePage::exportPointCloud()
{
    if (!pointCloudAvailable_ || reconstructionRunning_
        || reconstructor_ == nullptr || reconstructor_->pointCloudCount() == 0
        || !ensurePointCloudOnCpu(QStringLiteral("导出点云"))
        || pointCloudForExport_.empty()) {
        return;
    }

    const QString outputDirectory = dataDirectoryEdit_->text().isEmpty()
        ? QDir::homePath()
        : QDir::fromNativeSeparators(dataDirectoryEdit_->text());
    const QString suggestedName = QDir(outputDirectory).filePath(
        QStringLiteral("pointcloud_%1.pcd")
            .arg(QDateTime::currentDateTime().toString(QStringLiteral("yyyyMMdd_HHmmss"))));
    QString outputPath = QFileDialog::getSaveFileName(
        this,
        QStringLiteral("导出 PCD 点云文件"),
        suggestedName,
        QStringLiteral("PCD 点云文件 (*.pcd)"));
    if (outputPath.isEmpty()) {
        return;
    }
    if (QFileInfo(outputPath).suffix().isEmpty()) {
        outputPath += QStringLiteral(".pcd");
    }

    static_assert(sizeof(PcdPoint) == 3 * sizeof(float),
                  "Binary PCD points must contain exactly three floats.");
    const QByteArray pointCount = QByteArray::number(
        static_cast<qulonglong>(pointCloudForExport_.size()));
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

    QSaveFile outputFile(outputPath);
    if (!outputFile.open(QIODevice::WriteOnly)) {
        const QString message = QStringLiteral("无法创建 PCD 文件：%1")
                                    .arg(outputFile.errorString());
        appendLog(QStringLiteral("PCD 导出失败：%1").arg(message));
        QMessageBox::warning(this, QStringLiteral("PCD 导出失败"), message);
        return;
    }

    bool writeSucceeded = outputFile.write(header) == header.size();
    constexpr std::size_t kChunkPointCount = 1024 * 1024;
    for (std::size_t offset = 0;
         writeSucceeded && offset < pointCloudForExport_.size();
         offset += kChunkPointCount) {
        const std::size_t pointsInChunk = std::min(
            kChunkPointCount, pointCloudForExport_.size() - offset);
        const qint64 bytesInChunk = static_cast<qint64>(
            pointsInChunk * sizeof(PcdPoint));
        const char* chunkData = reinterpret_cast<const char*>(
            pointCloudForExport_.data() + offset);
        writeSucceeded = outputFile.write(chunkData, bytesInChunk) == bytesInChunk;
    }

    if (!writeSucceeded) {
        const QString message = QStringLiteral("写入 PCD 文件失败：%1")
                                    .arg(outputFile.errorString());
        outputFile.cancelWriting();
        appendLog(QStringLiteral("PCD 导出失败：%1").arg(message));
        QMessageBox::warning(this, QStringLiteral("PCD 导出失败"), message);
        return;
    }
    if (!outputFile.commit()) {
        const QString message = QStringLiteral("提交 PCD 文件失败：%1")
                                    .arg(outputFile.errorString());
        appendLog(QStringLiteral("PCD 导出失败：%1").arg(message));
        QMessageBox::warning(this, QStringLiteral("PCD 导出失败"), message);
        return;
    }

    const QString nativePath = QDir::toNativeSeparators(outputPath);
    appendLog(QStringLiteral("PCD 导出完成：%1 个点，文件 %2")
                  .arg(static_cast<qulonglong>(pointCloudForExport_.size()))
                  .arg(nativePath));
    summaryLabel_->setText(QStringLiteral("状态：PCD 点云文件已保存到 %1").arg(nativePath));
    QMessageBox::information(
        this,
        QStringLiteral("PCD 导出完成"),
        QStringLiteral("已保存 %1 个 XYZ 点：\n%2")
            .arg(static_cast<qulonglong>(pointCloudForExport_.size()))
            .arg(nativePath));
}

bool OfflinePage::loadDataDirectory(const QString& rootPath)
{
    const QDir rootDirectory(rootPath);
    const QString leftPath = findSideDirectory(rootDirectory, QStringLiteral("L"));
    const QString rightPath = findSideDirectory(rootDirectory, QStringLiteral("R"));

    if (leftPath.isEmpty() || rightPath.isEmpty()) {
        const QString message = QStringLiteral("所选目录必须同时包含 L 和 R 子文件夹。未改变已加载的数据。");
        appendLog(QStringLiteral("读取失败：") + message);
        QMessageBox::warning(this, QStringLiteral("无法读取图像"), message);
        return false;
    }

    std::array<QImage, kMaximumImageCount> leftImages;
    std::array<QImage, kMaximumImageCount> rightImages;
    std::array<QString, kMaximumImageCount> leftFileNames;
    std::array<QString, kMaximumImageCount> rightFileNames;
    int loadedLeftImageCount = 0;
    int loadedRightImageCount = 0;
    int ignoredLeftImageCount = 0;
    int ignoredRightImageCount = 0;
    QString errorMessage;
    if (!readCameraImages(leftPath, QStringLiteral("左相机 L"),
                          &leftImages, &leftFileNames,
                          &loadedLeftImageCount,
                          &ignoredLeftImageCount, &errorMessage)
        || !readCameraImages(rightPath, QStringLiteral("右相机 R"),
                             &rightImages, &rightFileNames,
                             &loadedRightImageCount,
                             &ignoredRightImageCount, &errorMessage)) {
        appendLog(QStringLiteral("读取失败：") + errorMessage);
        QMessageBox::warning(this, QStringLiteral("无法读取图像"), errorMessage);
        return false;
    }

    if (leftImages.front().size() != rightImages.front().size()) {
        const QString message = QStringLiteral("左右相机图像尺寸不一致：L 为 %1 × %2，R 为 %3 × %4。")
                                    .arg(leftImages.front().width())
                                    .arg(leftImages.front().height())
                                    .arg(rightImages.front().width())
                                    .arg(rightImages.front().height());
        appendLog(QStringLiteral("读取失败：") + message);
        QMessageBox::warning(this, QStringLiteral("无法读取图像"), message);
        return false;
    }

    leftImages_ = std::move(leftImages);
    rightImages_ = std::move(rightImages);
    leftImageFileNames_ = std::move(leftFileNames);
    rightImageFileNames_ = std::move(rightFileNames);
    loadedImageCount_ = std::min(loadedLeftImageCount, loadedRightImageCount);
    leftRoi_ = QRect();
    rightRoi_ = QRect();
    selectRoiButton_->setChecked(false);
    imageView_->clearSelectedImageRoi();
    imagesLoaded_ = true;
    invalidateCoordinateLut();
    pointCloudAvailable_ = false;
    pointCloudFiltered_ = false;
    pointCloudHostCacheValid_ = false;
    pointCloudForExport_.clear();
    pointCloudViewer_->clearPointCloud(
        QStringLiteral("图像数据已改变，请执行重建"));
    dataDirectoryEdit_->setText(QDir::toNativeSeparators(rootDirectory.absolutePath()));
    populateImageList();
    updateAvailableActions();
    setPreviewIndex(0);

    const QSize imageSize = leftImages_.front().size();
    summaryLabel_->setText(
        QStringLiteral("状态：已读取左右相机共同可用的前 %1 张图像，尺寸 %2 × %3。")
            .arg(loadedImageCount_)
            .arg(imageSize.width())
            .arg(imageSize.height()));
    QString completionMessage = QStringLiteral(
        "读取完成：L 加载 %1 张，R 加载 %2 张；当前共同可用 %3 张。")
                                    .arg(loadedLeftImageCount)
                                    .arg(loadedRightImageCount)
                                    .arg(loadedImageCount_);
    if (ignoredLeftImageCount > 0 || ignoredRightImageCount > 0) {
        completionMessage += QStringLiteral(" 已忽略多余图像：L %1 张，R %2 张。")
                                 .arg(ignoredLeftImageCount)
                                 .arg(ignoredRightImageCount);
    }
    appendLog(completionMessage);
    return true;
}

bool OfflinePage::dualPhaseMode() const
{
    return matchingModeButton_ != nullptr && matchingModeButton_->isChecked();
}

int OfflinePage::displayedImageCount() const
{
    return dualPhaseMode() ? kMaximumImageCount : kImageCountPerDirection;
}

std::array<int, 3> OfflinePage::fringePeriods(int direction) const
{
    std::array<int, 3> periods{};
    for (int frequency = 0; frequency < 3; ++frequency) {
        periods[frequency] = fringePeriodSpinBoxes_[direction][frequency]->value();
    }
    return periods;
}

void OfflinePage::updateFrequencyComboItems()
{
    const int direction = fringeDirectionCombo_->currentIndex();
    const std::array<int, 3> periods = fringePeriods(direction);
    const QSignalBlocker blocker(frequencyCombo_);
    for (int frequency = 0; frequency < 3; ++frequency) {
        frequencyCombo_->setItemText(
            frequency, QStringLiteral("T= %1").arg(periods[frequency]));
    }
}

void OfflinePage::updateMatchingModeUi()
{
    const bool dualPhase = dualPhaseMode();
    matchingModeButton_->setText(dualPhase
        ? QStringLiteral("匹配方式：横竖双相位（24 张）")
        : QStringLiteral("匹配方式：极线约束 + 相位（前 12 张）"));
    projectorYParameterBox_->setVisible(dualPhase);
    fringeDirectionCombo_->setVisible(dualPhase);
    epipolarSearchRadiusSpinBox_->setVisible(!dualPhase);
    projectorCoordinateSearchRadiusSpinBoxes_[1]->setVisible(dualPhase);
    secondCoordinateSearchRadiusLabel_->setText(dualPhase
        ? QStringLiteral("投影纵坐标")
        : QStringLiteral("极线纵坐标"));
    if (!dualPhase) {
        const QSignalBlocker blocker(fringeDirectionCombo_);
        fringeDirectionCombo_->setCurrentIndex(0);
    }
    updateFrequencyComboItems();
    populateImageList();
    setPreviewIndex(0);
    updateAvailableActions();
}

void OfflinePage::populateImageList()
{
    const int previousRow = imageList_->currentRow();
    const QSignalBlocker listBlocker(imageList_);
    imageList_->clear();
    for (int index = 0; index < displayedImageCount(); ++index) {
        const int direction = index / kImageCountPerDirection;
        const int indexInDirection = index % kImageCountPerDirection;
        const int frequency = indexInDirection / kPhaseStepCount;
        const std::array<int, 3> periods = fringePeriods(direction);
        QString fileDescription = QStringLiteral("第 %1 张")
                                      .arg(index + 1, 2, 10, QLatin1Char('0'));
        if (imagesLoaded_ && index < loadedImageCount_) {
            fileDescription = leftImageFileNames_[index] == rightImageFileNames_[index]
                ? leftImageFileNames_[index]
                : QStringLiteral("L:%1  R:%2")
                      .arg(leftImageFileNames_[index], rightImageFileNames_[index]);
        }
        const QString directionText = direction == 0
            ? QStringLiteral("X") : QStringLiteral("Y");
        imageList_->addItem(QStringLiteral("%1    %2 / %3 / 相移步 %4")
                                .arg(fileDescription)
                                .arg(directionText)
                                .arg(periods[frequency])
                                .arg(indexInDirection % kPhaseStepCount + 1));
    }
    imageList_->setCurrentRow(
        previousRow >= 0 && previousRow < displayedImageCount()
            ? previousRow : 0);
}

void OfflinePage::setPreviewIndex(int index)
{
    if (index < 0 || index >= displayedImageCount()) {
        return;
    }

    const int direction = index / kImageCountPerDirection;
    const int indexInDirection = index % kImageCountPerDirection;
    const QSignalBlocker directionBlocker(fringeDirectionCombo_);
    const QSignalBlocker frequencyBlocker(frequencyCombo_);
    const QSignalBlocker phaseBlocker(phaseStepCombo_);
    const QSignalBlocker listBlocker(imageList_);
    fringeDirectionCombo_->setCurrentIndex(direction);
    updateFrequencyComboItems();
    frequencyCombo_->setCurrentIndex(indexInDirection / kPhaseStepCount);
    phaseStepCombo_->setCurrentIndex(indexInDirection % kPhaseStepCount);
    imageList_->setCurrentRow(index);
    updateImagePreview();
}

void OfflinePage::changePreviewIndex(int offset)
{
    const int currentIndex = fringeDirectionCombo_->currentIndex()
            * kImageCountPerDirection
        + frequencyCombo_->currentIndex() * kPhaseStepCount
        + phaseStepCombo_->currentIndex();
    int nextIndex = (currentIndex + offset) % displayedImageCount();
    if (nextIndex < 0) {
        nextIndex += displayedImageCount();
    }
    setPreviewIndex(nextIndex);
}

void OfflinePage::updateImagePreview()
{
    const int frequencyIndex = frequencyCombo_->currentIndex();
    const int phaseStepIndex = phaseStepCombo_->currentIndex();
    const int direction = fringeDirectionCombo_->currentIndex();
    const int imageIndex = direction * kImageCountPerDirection
        + frequencyIndex * kPhaseStepCount + phaseStepIndex;
    const QString cameraName = cameraSideCombo_->currentIndex() == 0
        ? QStringLiteral("左相机 L")
        : QStringLiteral("右相机 R");
    const bool imageAvailable = imagesLoaded_ && imageIndex < loadedImageCount_;
    const QString displayedFileName = imageAvailable
        ? (cameraSideCombo_->currentIndex() == 0
               ? leftImageFileNames_[imageIndex]
               : rightImageFileNames_[imageIndex])
        : QStringLiteral("第 %1 张")
              .arg(imageIndex + 1, 2, 10, QLatin1Char('0'));
    const QString description =
        QStringLiteral("%1 · %2 · 周期T= %3 · 相移步 %4 · %5")
            .arg(cameraName)
            .arg(direction == 0
                     ? QStringLiteral("竖条纹 / 投影 X")
                     : QStringLiteral("横条纹 / 投影 Y"))
            .arg(fringePeriodSpinBoxes_[direction][frequencyIndex]->value())
            .arg(phaseStepIndex + 1)
            .arg(displayedFileName);

    if (!imageAvailable) {
        imageView_->clearImage();
        imageView_->setPlaceholderText(description
            + (imagesLoaded_
                   ? QStringLiteral("\n当前数据没有完整的第 13～24 张横条纹图像")
                   : QStringLiteral("\n请选择数据目录后显示图像")));
        imageInfoLabel_->setText(description + QStringLiteral(" · 图像不可用"));
        return;
    }

    const QImage& image = cameraSideCombo_->currentIndex() == 0
        ? leftImages_[imageIndex]
        : rightImages_[imageIndex];
    imageView_->setImage(image);
    const QRect& roi = cameraSideCombo_->currentIndex() == 0 ? leftRoi_ : rightRoi_;
    imageView_->setSelectedImageRoi(roi);
    imageInfoLabel_->setText(
        description + QStringLiteral(" · 图像尺寸：%1 × %2")
                          .arg(image.width())
                          .arg(image.height())
        + (roi.isValid()
               ? QStringLiteral(" · 当前侧 ROI：(%1, %2, %3 × %4)，同侧参与运算的图像共用")
                     .arg(roi.x()).arg(roi.y()).arg(roi.width()).arg(roi.height())
               : QStringLiteral(" · 当前侧未框选 ROI，重建使用整图")));
}

void OfflinePage::handleRoiSelected(const QRect& roi)
{
    if (!imagesLoaded_ || !roi.isValid()) {
        return;
    }

    const bool leftSide = cameraSideCombo_->currentIndex() == 0;
    if (leftSide) {
        leftRoi_ = roi;
    } else {
        rightRoi_ = roi;
    }
    selectRoiButton_->setChecked(false);
    invalidatePointCloud(QStringLiteral("ROI 已改变，请重新执行重建"));
    appendLog(QStringLiteral("已设置%1 ROI：x=%2，y=%3，w=%4，h=%5；将应用到该侧全部参与运算的图像。")
                  .arg(leftSide ? QStringLiteral("左相机") : QStringLiteral("右相机"))
                  .arg(roi.x()).arg(roi.y()).arg(roi.width()).arg(roi.height()));
    updateImagePreview();
}

void OfflinePage::clearCurrentRoi()
{
    if (!imagesLoaded_) {
        return;
    }

    const bool leftSide = cameraSideCombo_->currentIndex() == 0;
    QRect& roi = leftSide ? leftRoi_ : rightRoi_;
    if (!roi.isValid()) {
        return;
    }
    roi = QRect();
    selectRoiButton_->setChecked(false);
    imageView_->clearSelectedImageRoi();
    invalidatePointCloud(QStringLiteral("ROI 已清除，请重新执行重建"));
    appendLog(QStringLiteral("已清除%1 ROI；该侧后续重建恢复使用整图。")
                  .arg(leftSide ? QStringLiteral("左相机") : QStringLiteral("右相机")));
    updateImagePreview();
}

void OfflinePage::invalidatePointCloud(const QString& reason)
{
    pointCloudAvailable_ = false;
    pointCloudFiltered_ = false;
    pointCloudHostCacheValid_ = false;
    pointCloudForExport_.clear();
    pointCloudViewer_->clearPointCloud(reason);
    summaryLabel_->setText(QStringLiteral("状态：%1").arg(reason));
    updateAvailableActions();
}

void OfflinePage::invalidateCoordinateLut()
{
    coordinateLutAvailable_ = false;
    if (reconstructor_ != nullptr) {
        reconstructor_->clearCoordinateLut();
    }
    if (coordinateLutStatusLabel_ != nullptr) {
        coordinateLutStatusLabel_->setText(
            QStringLiteral("未建立（重建前必须建立）"));
    }
    if (buildCoordinateLutButton_ != nullptr) {
        buildCoordinateLutButton_->setText(QStringLiteral("建立坐标 LUT"));
    }
    updateAvailableActions();
}

void OfflinePage::updateAvailableActions()
{
    const bool dualPhase = dualPhaseMode();
    const bool requiredImagesAvailable
        = loadedImageCount_ >= displayedImageCount();
    imageList_->setEnabled(imagesLoaded_);
    cameraSideCombo_->setEnabled(imagesLoaded_);
    fringeDirectionCombo_->setEnabled(imagesLoaded_ && dualPhase);
    frequencyCombo_->setEnabled(imagesLoaded_);
    phaseStepCombo_->setEnabled(imagesLoaded_);
    previousImageButton_->setEnabled(imagesLoaded_);
    nextImageButton_->setEnabled(imagesLoaded_);
    fitImageButton_->setEnabled(imagesLoaded_);
    selectRoiButton_->setEnabled(imagesLoaded_ && !reconstructionRunning_);
    clearRoiButton_->setEnabled(imagesLoaded_ && !reconstructionRunning_
                                && (cameraSideCombo_->currentIndex() == 0
                                        ? leftRoi_.isValid()
                                        : rightRoi_.isValid()));
    matchingModeButton_->setEnabled(!reconstructionRunning_);
    epipolarSearchRadiusSpinBox_->setEnabled(!reconstructionRunning_);
    for (QDoubleSpinBox* searchRadius
         : projectorCoordinateSearchRadiusSpinBoxes_) {
        searchRadius->setEnabled(!reconstructionRunning_);
    }
    for (int direction = 0; direction < 2; ++direction) {
        middleOrderConsistencyCheckBoxes_[direction]->setEnabled(
            !reconstructionRunning_);
        heterodyneResidualCheckBoxes_[direction]->setEnabled(
            !reconstructionRunning_);
        heterodyneResidualThresholdSpinBoxes_[direction]->setEnabled(
            !reconstructionRunning_
            && heterodyneResidualCheckBoxes_[direction]->isChecked());
        modulationThresholdSpinBoxes_[direction]->setEnabled(
            !reconstructionRunning_);
        for (QSpinBox* periodSpinBox : fringePeriodSpinBoxes_[direction]) {
            periodSpinBox->setEnabled(!reconstructionRunning_);
        }
    }

    const bool calibrationReady = calibrationFileEdit_ != nullptr
        && !calibrationFileEdit_->text().isEmpty()
        && QFileInfo(calibrationFileEdit_->text()).isFile();
    selectDataDirectoryButton_->setEnabled(!reconstructionRunning_);
    selectCalibrationButton_->setEnabled(!reconstructionRunning_);
    buildCoordinateLutButton_->setEnabled(imagesLoaded_ && calibrationReady
                                          && !reconstructionRunning_);
    reconstructButton_->setEnabled(imagesLoaded_ && calibrationReady
                                   && coordinateLutAvailable_
                                   && requiredImagesAvailable
                                   && !reconstructionRunning_);
    reconstructButton_->setToolTip(reconstructButton_->isEnabled()
        ? QStringLiteral("使用一体化 CUDA kernel 与已建立坐标 LUT 完成重建")
        : (dualPhase && !requiredImagesAvailable
               ? QStringLiteral("双相位模式需要左右相机各有完整 24 张图像")
               : QStringLiteral("需要先加载所需图像、选择有效 XML 标定文件并点击建立坐标 LUT")));

    parameterModeCombo_->setEnabled(!reconstructionRunning_);
    parameterStack_->setEnabled(!reconstructionRunning_);
    const std::size_t currentPointCount
        = pointCloudAvailable_ && reconstructor_ != nullptr
            ? reconstructor_->pointCloudCount() : 0;
    filterPointCloudButton_->setEnabled(pointCloudAvailable_
                                        && reconstructor_ != nullptr
                                        && reconstructor_->hasPointCloud()
                                        && !reconstructionRunning_);
    displayCloudButton_->setEnabled(currentPointCount > 0
                                    && !reconstructionRunning_);
    exportPcdButton_->setEnabled(currentPointCount > 0
                                 && !reconstructionRunning_);
}

void OfflinePage::appendLog(const QString& message)
{
    if (logBox_ == nullptr) {
        return;
    }
    const QString time = QDateTime::currentDateTime().toString(QStringLiteral("HH:mm:ss"));
    logBox_->append(QStringLiteral("[%1] %2").arg(time, message));
}
