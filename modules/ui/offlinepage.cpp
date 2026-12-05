#include "offlinepage.h"

#include "calibrationroi.h"
#include "measurementimageio.h"
#include "measurementcloudio.h"
#include "phaseinputio.h"
#include "phaseenhancementeditor.h"
#include "refractiveoptimizationeditor.h"

#include "imageview.h"
#include "pointcloudviewer.h"
#include "responsivepanels.h"
#include "measurementpagestyle.h"
#include "measurementparameterstack.h"
#include "threefrequencyfourstepreconstructor.h"

#include <QAbstractItemView>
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
#include <QLabel>
#include <QLineEdit>
#include <QListWidget>
#include <QMessageBox>
#include <QPushButton>
#include <QScrollArea>
#include <QSaveFile>
#include <QSignalBlocker>
#include <QSpinBox>
#include <QStackedWidget>
#include <QStandardItemModel>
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

using measurement_image::findSideDirectory;
using measurement_image::readCameraImages;
using measurement_image::reconstructionGrayscale;
using measurement_image::reconstructionImageView;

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
OfflinePage::~OfflinePage()
{
    backgroundTask_.stop();
}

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
    auto* rootLayout = new QVBoxLayout(content);
    rootLayout->setSizeConstraint(QLayout::SetMinAndMaxSize);
    rootLayout->setContentsMargins(16, 16, 16, 16);
    rootLayout->setSpacing(12);

    auto* title = new QLabel(QStringLiteral("离线测量"), content);
    title->setObjectName(QStringLiteral("pageTitle"));
    rootLayout->addWidget(title);

    auto* subtitle = new QLabel(
        QStringLiteral("先选择输入格式，再读取包含 L、R 子文件夹的数据目录：BMP 原始条纹或 TIFF 包裹相位，按数字编号排序。"),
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
    rightLayout->addWidget(createImagePanel(rightColumn));
    rightLayout->addWidget(createExecutionPanel(rightColumn));
    rightLayout->addStretch();
    panels->setPanels(parameters, rightColumn);
    rootLayout->addWidget(panels, 1);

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

    content->setStyleSheet(measurementPageStyle());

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
    grid->setColumnStretch(4, 1);

    dataDirectoryEdit_ = new QLineEdit(box);
    calibrationFileEdit_ = new QLineEdit(box);
    configurePathEdit(dataDirectoryEdit_,
                      QStringLiteral("请选择包含 L 和 R 子文件夹的数据目录"));
    configurePathEdit(calibrationFileEdit_,
                      QStringLiteral("请选择包含 K1、D1、K2、D2、R、T 的 XML 标定文件"));

    selectDataDirectoryButton_ = new QPushButton(QStringLiteral("选择..."), box);
    selectCalibrationButton_ = new QPushButton(QStringLiteral("选择..."), box);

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
    grid->addWidget(calibrationFileEdit_, 0, 4);
    grid->addWidget(selectCalibrationButton_, 0, 5);
    return box;
}

QWidget* OfflinePage::createParameterPanel(QWidget* parent)
{
    auto* parameterSection = new QGroupBox(QStringLiteral("参数设置"), parent);
    parameterSection->setObjectName(QStringLiteral("parameterColumn"));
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
    parameterModeCombo_->addItem(QStringLiteral("图像增强"));
    parameterModeCombo_->addItem(QStringLiteral("ROI选择"));
    parameterModeCombo_->setToolTip(
        QStringLiteral("切换下方参数页；执行按钮统一位于独立的执行操作区域"));
    parameterModeLayout->addWidget(new QLabel(QStringLiteral("参数模式"), parameterModeRow));
    parameterModeLayout->addWidget(parameterModeCombo_, 1);
    parameterSectionLayout->addWidget(parameterModeRow);

    parameterStack_ = new MeasurementParameterStack(parameterSection);
    auto* matchingParameters = new QGroupBox(QStringLiteral("解算与匹配参数"), parameterStack_);
    auto* parameterLayout = new QVBoxLayout(matchingParameters);
    parameterLayout->setContentsMargins(12, 18, 12, 12);
    parameterLayout->setSpacing(8);

    matchingModeButton_ = new QPushButton(
        QStringLiteral("匹配方式：极线约束 + 相位（前 12 张）"), matchingParameters);
    matchingModeButton_->setCheckable(true);
    matchingModeButton_->setChecked(true);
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
        directionLayout->setRowWrapPolicy(QFormLayout::WrapLongRows);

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
        residual->setValue(ThreeFrequencyFourStepDirectionOptions{}.maximumHeterodyneResidualRadians);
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

        directionLayout->addRow(QStringLiteral("投影周期"), periodEditor);
        directionLayout->addRow(QStringLiteral("级次检查"), middleOrderConsistency);
        directionLayout->addRow(QStringLiteral("外差残差"), residualEditor);
        return directionBox;
    };

    auto* directionBoxes = new QWidget(matchingParameters);
    auto* directionBoxesLayout = new QBoxLayout(QBoxLayout::TopToBottom, directionBoxes);
    directionBoxesLayout_ = directionBoxesLayout;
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
    searchParameters->setRowWrapPolicy(QFormLayout::WrapLongRows);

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

    searchParameters->addRow(QStringLiteral("投影横坐标"), projectorCoordinateSearchRadiusSpinBoxes_[0]);
    searchParameters->addRow(QStringLiteral("极线纵坐标"), epipolarSearchRadiusSpinBox_);
    secondCoordinateSearchRadiusLabel_ = new QLabel(QStringLiteral("投影纵坐标"), matchingParameters);
    searchParameters->addRow(secondCoordinateSearchRadiusLabel_, projectorCoordinateSearchRadiusSpinBoxes_[1]);
    subpixelMethodCombo_ = new QComboBox(matchingParameters);
    subpixelMethodCombo_->setObjectName(QStringLiteral("subpixelRefinementMethod"));
    subpixelMethodCombo_->addItem(QStringLiteral("一阶雅可比"),
        static_cast<int>(SubpixelRefinementMethod::CentralDifference));
    subpixelMethodCombo_->addItem(QStringLiteral("折射三阶段"), int(SubpixelRefinementMethod::SymmetricRefractedLM));
    subpixelMethodCombo_->setCurrentIndex(subpixelMethodCombo_->findData(int(ThreeFrequencyFourStepOptions{}.subpixelMethod)));
    subpixelMethodCombo_->setToolTip(QStringLiteral(
        "一阶雅可比用中心差分和一次局部线性求解。"
        "折射三阶段依次运行粗匹配、射线亚像素、对称亚像素，细化失败时输出上一阶段的有效点。"));
    searchParameters->addRow(QStringLiteral("三角化方式"), subpixelMethodCombo_);
    parameterLayout->addLayout(searchParameters);
    refractiveOptimizationEditor_ = new RefractiveOptimizationEditor(matchingParameters);
    parameterLayout->addWidget(refractiveOptimizationEditor_);
    parameterLayout->addStretch();
    parameterStack_->addWidget(matchingParameters);

    auto* rorParameters = new QGroupBox(
        QStringLiteral("像素—视差空间 ROR 参数"), parameterStack_);
    auto* rorLayout = new QFormLayout(rorParameters);
    rorLayout->setContentsMargins(12, 18, 12, 12);
    rorLayout->setHorizontalSpacing(10);
    rorLayout->setVerticalSpacing(8);
    rorLayout->setFieldGrowthPolicy(QFormLayout::AllNonFixedFieldsGrow);
    rorLayout->setRowWrapPolicy(QFormLayout::WrapLongRows);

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
    auto* enhancementParameters = new QGroupBox(QStringLiteral("图像增强"), parameterStack_);
    auto* enhancementLayout = new QVBoxLayout(enhancementParameters);
    // Shared pre-unwrapping stages and absolute-phase Gaussian/5x5 fit methods.
    phaseEnhancementEditor_ = new PhaseEnhancementEditor(enhancementParameters, PhaseEnhancementEditor::Mode::SwtOnly);
    enhancementLayout->addWidget(phaseEnhancementEditor_);
    enhancementLayout->addStretch();
    parameterStack_->addWidget(enhancementParameters);
    auto* roiParameters = new QGroupBox(QStringLiteral("ROI选择"), parameterStack_);
    roiParameters->setObjectName(QStringLiteral("roiSelectionParameters"));
    auto* roiLayout = new QVBoxLayout(roiParameters);
    roiLayout->setContentsMargins(12, 18, 12, 12);
    roiLayout->setSpacing(10);
    manualRoiCheckBox_ = new QCheckBox(QStringLiteral("启用手动 ROI"), roiParameters);
    manualRoiCheckBox_->setObjectName(QStringLiteral("manualRoiEnabled"));
    manualRoiCheckBox_->setChecked(true);
    manualRoiCheckBox_->setToolTip(QStringLiteral("关闭时使用整图作为初始区域；已框选的左右ROI保留。未框选的一侧使用整图。"));
    roiLayout->addWidget(manualRoiCheckBox_);
    auto* manualButtons = new QHBoxLayout;
    selectRoiButton_ = new QPushButton(QStringLiteral("框选当前侧 ROI"), roiParameters);
    selectRoiButton_->setObjectName(QStringLiteral("selectManualRoi"));
    selectRoiButton_->setCheckable(true);
    selectRoiButton_->setToolTip(QStringLiteral("在图像预览中选择左右相机，然后按住左键拖框；同侧所有参与运算的图像共用ROI。"));
    clearRoiButton_ = new QPushButton(QStringLiteral("清除当前侧 ROI"), roiParameters);
    clearRoiButton_->setObjectName(QStringLiteral("clearManualRoi"));
    manualButtons->addWidget(selectRoiButton_);
    manualButtons->addWidget(clearRoiButton_);
    roiLayout->addLayout(manualButtons);
    manualRoiStatusLabel_ = new QLabel(roiParameters);
    manualRoiStatusLabel_->setWordWrap(true);
    roiLayout->addWidget(manualRoiStatusLabel_);

    modulationRegionCheckBox_ = new QCheckBox(QStringLiteral("启用调制度 ROI 选择"), roiParameters);
    modulationRegionCheckBox_->setObjectName(QStringLiteral("modulationRoiEnabled"));
    modulationRegionCheckBox_->setChecked(true);
    roiLayout->addWidget(modulationRegionCheckBox_);
    pixelModulationCheckBox_ = new QCheckBox(QStringLiteral("启用逐像素调制度过滤"), roiParameters);
    pixelModulationCheckBox_->setObjectName(QStringLiteral("pixelModulationFilter"));
    pixelModulationCheckBox_->setToolTip(QStringLiteral("使用原始条纹筛除低调制度像素。此开关独立于 SWT。"));
    roiLayout->addWidget(pixelModulationCheckBox_);
    auto* regionForm = new QFormLayout;
    regionForm->setFieldGrowthPolicy(QFormLayout::AllNonFixedFieldsGrow);
    regionForm->setRowWrapPolicy(QFormLayout::WrapLongRows);
    for (int direction = 0; direction < 2; ++direction) {
        auto* modulation = new QDoubleSpinBox(roiParameters);
        modulation->setObjectName(QStringLiteral("roiModulationThreshold%1").arg(direction));
        modulation->setDecimals(2);
        modulation->setRange(0.0, 65535.0);
        modulation->setSingleStep(1.0);
        modulation->setValue(10.0);
        modulation->setSuffix(QStringLiteral(" 灰度级"));
        modulation->setToolTip(QStringLiteral("四步调制度幅值，用于逐像素过滤和调制度 ROI。"));
        modulationThresholdSpinBoxes_[direction] = modulation;
        auto* label = new QLabel(direction == 0 ? QStringLiteral("X 调制度阈值") : QStringLiteral("Y 调制度阈值"), roiParameters);
        label->setBuddy(modulation);
        if (direction == 1) projectorYModulationLabel_ = label;
        regionForm->addRow(label, modulation);
    }
    componentRelativeSizeSpinBox_ = new QDoubleSpinBox(roiParameters);
    componentRelativeSizeSpinBox_->setObjectName(QStringLiteral("roiMinimumComponentPercent"));
    componentRelativeSizeSpinBox_->setDecimals(1);
    componentRelativeSizeSpinBox_->setRange(0.0, 100.0);
    componentRelativeSizeSpinBox_->setSingleStep(1.0);
    componentRelativeSizeSpinBox_->setValue(30.0);
    componentRelativeSizeSpinBox_->setSuffix(QStringLiteral(" %"));
    componentRelativeSizeSpinBox_->setToolTip(QStringLiteral("删除点数小于最大8连通域点数乘以该比例的域，等于门限的域保留；0%保留全部，100%仅保留并列最大的域。"));
    regionForm->addRow(QStringLiteral("连通域最小相对点数"), componentRelativeSizeSpinBox_);
    roiLayout->addLayout(regionForm);
    auto* roiHint = new QLabel(QStringLiteral(
        "调制度 ROI 按连通域生成计算矩形。逐像素过滤在计算区域内检查 X/Y 各三频的幅值，与 SWT 互斥。"), roiParameters);
    roiHint->setWordWrap(true);
    roiLayout->addWidget(roiHint);
    roiLayout->addStretch();
    parameterStack_->addWidget(roiParameters);
    parameterSectionLayout->addWidget(parameterStack_);
    parameterSection->setObjectName(QStringLiteral("parameterColumn"));
    return parameterSection;

}

QWidget* OfflinePage::createWorkflowPanel(QWidget* parent)
{
    auto* box = new QGroupBox(QStringLiteral("数据与流程"), parent);
    auto* layout = new QVBoxLayout(box);
    layout->setContentsMargins(16, 20, 16, 16);
    layout->setSpacing(10);

    auto* listTitle = new QLabel(QStringLiteral("三频图片组"), box);
    listTitle->setStyleSheet(QStringLiteral("font-weight: 600; color: #334e68;"));
    layout->addWidget(listTitle);

    imageList_ = new QListWidget(box);
    imageList_->setSelectionMode(QAbstractItemView::SingleSelection);
    imageList_->setMinimumHeight(140);
    imageList_->setMaximumHeight(210);
    layout->addWidget(imageList_);

    return box;
}

QWidget* OfflinePage::createExecutionPanel(QWidget* parent)
{
    auto* reconstructionBox = new QGroupBox(QStringLiteral("执行操作"), parent);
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

    auto* presetLayout = new QFormLayout;
    reconstructionPresetCombo_ = new QComboBox(reconstructionBox);
    reconstructionPresetCombo_->setObjectName(QStringLiteral("reconstructionPreset"));
    reconstructionPresetCombo_->addItem(QStringLiteral("选择预设"));
    reconstructionPresetCombo_->addItem(QStringLiteral("快速"), int(ThreeFrequencyFourStepPreset::Fast));
    reconstructionPresetCombo_->addItem(QStringLiteral("优化"), int(ThreeFrequencyFourStepPreset::Optimized));
    reconstructionPresetCombo_->setToolTip(QStringLiteral("载入一组可继续编辑的重建参数，当前 ROI 保留。"));
    presetLayout->addRow(QStringLiteral("载入参数预设"), reconstructionPresetCombo_);
    reconstructionLayout->addLayout(presetLayout);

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
    auto* actions = new QGridLayout;
    actions->setColumnStretch(0, 1);
    actions->setColumnStretch(1, 1);
    actions->addWidget(reconstructButton_, 0, 0);
    actions->addWidget(filterPointCloudButton_, 0, 1);
    actions->addWidget(displayCloudButton_, 1, 0);
    actions->addWidget(exportPcdButton_, 1, 1);
    reconstructionLayout->addLayout(actions);

    auto* hint = new QLabel(
        QStringLiteral("重建前必须点击建立坐标 LUT。参数模式下拉框用于切换重建、ROI选择、图像增强与ROR设置；执行按钮保持独立。重建点云常驻GPU，可先过滤再显示，也可直接显示原始点云。首次显示或导出时才下载当前XYZ。"),
        reconstructionBox);
    hint->setWordWrap(true);
    hint->setStyleSheet(QStringLiteral("color: #52606d; line-height: 1.5;"));
    reconstructionLayout->addWidget(hint);
    return reconstructionBox;
}

QWidget* OfflinePage::createImagePanel(QWidget* parent)
{
    auto* box = new QGroupBox(QStringLiteral("原图预览（4:3）"), parent);
    auto* layout = new QVBoxLayout(box);
    layout->setContentsMargins(16, 20, 16, 16);
    layout->setSpacing(12);

    auto* selectorToolbar = new QGridLayout;
    selectorToolbar->setSpacing(8);
    cameraSideCombo_ = new QComboBox(box);
    cameraSideCombo_->addItems({QStringLiteral("左相机 L"), QStringLiteral("右相机 R")});
    fringeDirectionCombo_ = new QComboBox(box);
    fringeDirectionCombo_->setObjectName(QStringLiteral("fringeDirectionSelector"));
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

    selectorToolbar->addWidget(cameraSideCombo_, 0, 0);
    selectorToolbar->addWidget(fringeDirectionCombo_, 0, 1);
    selectorToolbar->addWidget(frequencyCombo_, 1, 0);
    selectorToolbar->addWidget(phaseStepCombo_, 1, 1);
    selectorToolbar->setColumnStretch(0, 1);
    selectorToolbar->setColumnStretch(1, 1);
    layout->addLayout(selectorToolbar);

    auto* navigationToolbar = new QHBoxLayout;
    navigationToolbar->setSpacing(8);
    navigationToolbar->addWidget(previousImageButton_);
    navigationToolbar->addWidget(nextImageButton_);
    navigationToolbar->addWidget(fitImageButton_);
    navigationToolbar->addStretch();
    layout->addLayout(navigationToolbar);


    imageView_ = new ImageView(box);
    imageView_->setObjectName(QStringLiteral("previewCanvas"));
    layout->addWidget(imageView_, 1);

    imageInfoLabel_ = new QLabel(box);
    imageInfoLabel_->setWordWrap(true);
    imageInfoLabel_->setStyleSheet(QStringLiteral("color: #52606d;"));
    layout->addWidget(imageInfoLabel_);
    return box;
}

void OfflinePage::connectUi()
{
    refractiveOptimizationEditor_->onChanged = [this] {
        if (rawPointCount_ > 0) invalidatePointCloud(QStringLiteral("折射优化参数已改变，请重新执行重建"));
    };
    connect(inputModeButton_, &QPushButton::toggled, this, [this](bool) { switchInputMode(); });
    connect(selectDataDirectoryButton_, &QPushButton::clicked,
            this, &OfflinePage::selectDataDirectory);
    connect(selectCalibrationButton_, &QPushButton::clicked,
            this, &OfflinePage::selectCalibrationFile);
    connect(calibrationFileEdit_, &QLineEdit::textChanged, this, [this] {
        refreshCalibrationRois();
        invalidateCoordinateLut();
        invalidatePointCloud(QStringLiteral("标定参数已改变，请重新执行重建"));
        updateImagePreview();
    });
    connect(buildCoordinateLutButton_, &QPushButton::clicked,
            this, &OfflinePage::buildCoordinateLut);
    connect(matchingModeButton_, &QPushButton::toggled,
            this, [this](bool) {
                if (rawPointCount_ > 0) {
                    invalidatePointCloud(QStringLiteral("匹配方式已改变，请重新执行重建"));
                }
                updateMatchingModeUi();
                appendLog(phaseInputMode()
                    ? QStringLiteral("TIFF双相位：每侧6张先Y后X，各组按T1/T2/T3排序。")
                    : dualPhaseMode()
                    ? QStringLiteral("已切换为横竖双相位匹配：每侧前12张横条纹 / Y，后12张竖条纹 / X。")
                    : QStringLiteral("已切换为极线约束 + 相位匹配，输入每侧12张竖条纹 / X。"));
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
                setPreviewIndex(logicalPreviewIndex());
            });
    connect(frequencyCombo_, qOverload<int>(&QComboBox::currentIndexChanged),
            this, [this](int) {
                setPreviewIndex(logicalPreviewIndex());
            });
    connect(phaseStepCombo_, qOverload<int>(&QComboBox::currentIndexChanged),
            this, [this](int) {
                setPreviewIndex(logicalPreviewIndex());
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
        if (rawPointCount_ == 0) {
            return;
        }
        invalidatePointCloud(QStringLiteral("解算参数已改变，请重新执行重建"));
    };
    phaseEnhancementEditor_->onChanged(invalidatePointCloudForParameterChange);
    connect(reconstructionPresetCombo_, qOverload<int>(&QComboBox::activated),
            this, [this](int index) {
                if (index == 0) return;
                loadReconstructionPreset(static_cast<ThreeFrequencyFourStepPreset>(
                    reconstructionPresetCombo_->itemData(index).toInt()));
                reconstructionPresetCombo_->setCurrentIndex(0);
            });
    connect(pixelModulationCheckBox_, &QCheckBox::toggled,
            this, [this, invalidatePointCloudForParameterChange] {
                updateAvailableActions();
                invalidatePointCloudForParameterChange();
            });
    connect(manualRoiCheckBox_, &QCheckBox::toggled, this,
            [this, invalidatePointCloudForParameterChange](bool enabled) {
                if (!enabled) selectRoiButton_->setChecked(false);
                updateImagePreview();
                updateAvailableActions();
                invalidatePointCloudForParameterChange();
            });
    connect(modulationRegionCheckBox_, &QCheckBox::toggled, this,
            [this, invalidatePointCloudForParameterChange](bool) {
                updateAvailableActions();
                invalidatePointCloudForParameterChange();
            });
    connect(componentRelativeSizeSpinBox_, qOverload<double>(&QDoubleSpinBox::valueChanged),
            this, [invalidatePointCloudForParameterChange](double) {
                invalidatePointCloudForParameterChange();
            });
    connect(subpixelMethodCombo_, qOverload<int>(&QComboBox::currentIndexChanged),
            this, [this, invalidatePointCloudForParameterChange](int) {
                updateAvailableActions();
                invalidatePointCloudForParameterChange();
            });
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
    appendLog(QStringLiteral("已选择标定参数文件：%1")
                  .arg(QDir::toNativeSeparators(selectedPath)));
}

bool OfflinePage::refreshCalibrationRois(bool resetRois)
{
    const auto rois = imagesLoaded_ && !phaseInputMode()
        ? calibration_roi::imageRois(dataDirectoryEdit_->text(), calibrationFileEdit_->text(),
                                    leftImages_.front().size(), rightImages_.front().size())
        : std::array<QRect, 2>{};
    if (resetRois) roiEdited_.fill(false);
    if (!roiEdited_[0]) leftRoi_ = rois[0];
    if (!roiEdited_[1]) rightRoi_ = rois[1];

    const bool hasProfile = rois[0].isValid();
    const bool hadProfile = calibrationRois_[0].isValid();
    const QSignalBlocker autoRoiSignal(modulationRegionCheckBox_);
    if (hasProfile && (resetRois || !hadProfile)) {
        if (!hadProfile) priorAutomaticRoi_ = modulationRegionCheckBox_->isChecked();
        modulationRegionCheckBox_->setChecked(false);
        const QSignalBlocker manualRoiSignal(manualRoiCheckBox_);
        manualRoiCheckBox_->setChecked(true);
    } else if (hadProfile && !hasProfile) {
        modulationRegionCheckBox_->setChecked(priorAutomaticRoi_);
    }
    calibrationRois_ = rois;
    return hasProfile;
}

void OfflinePage::buildCoordinateLut()
{
    const bool calibrationReady = !calibrationFileEdit_->text().isEmpty()
        && QFileInfo(calibrationFileEdit_->text()).isFile();
    if (!imagesLoaded_ || !calibrationReady || reconstructor_ == nullptr
        || reconstructionRunning_) {
        return;
    }

    refreshCalibrationRois();
    updateImagePreview();
    const QSize leftSize = leftImages_.front().size(), rightSize = rightImages_.front().size();
    const QSize imageSize = leftSize.expandedTo(rightSize);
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

    updateAvailableActions();
    struct LutWork {
        ThreeFrequencyFourStepCalibrationInfo info;
        bool built = false;
    };
    backgroundTask_.start<LutWork>(this,
        [backend = reconstructor_.get(), leftSize, rightSize, calibrationPath](LutWork& work, QString& error) {
            std::string detail;
            work.built = backend->buildCoordinateLut(
                cv::Size(leftSize.width(), leftSize.height()),
                cv::Size(rightSize.width(), rightSize.height()), calibrationPath.constData(),
                &detail, &work.info);
            error = QString::fromUtf8(detail.c_str());
        },
        [this, imageSize](LutWork work, const QString& message, qint64 elapsedMilliseconds) {
            reconstructionRunning_ = false;
            coordinateLutAvailable_ = work.built && message.isEmpty();
            glassRefractionActive_ = coordinateLutAvailable_ && work.info.glassRefraction;
            if (!coordinateLutAvailable_) {
                glassRefractionActive_ = false;
                coordinateLutStatusLabel_->setText(QStringLiteral("建立失败，请重试"));
                buildCoordinateLutButton_->setText(QStringLiteral("建立坐标 LUT"));
                updateAvailableActions();
                summaryLabel_->setText(QStringLiteral("状态：坐标 LUT 建立失败。%1").arg(message));
                appendLog(QStringLiteral("坐标 LUT 建立失败：%1").arg(message));
                QMessageBox::warning(this, QStringLiteral("坐标 LUT 建立失败"), message);
                return;
            }

            if (glassRefractionActive_) {
                // 带玻璃折射：匹配只用两个投影坐标、几何量只在三角化使用，因此锁定双相位。
                if (!dualPhaseMode()) {
                    matchingModeButton_->setChecked(true);
                }
                const auto describe = [](int side, double tilt, double azimuth) {
                    return QStringLiteral("%1 %.2f°/%.2f°")
                        .arg(side == 0 ? QStringLiteral("左") : QStringLiteral("右"))
                        .arg(tilt)
                        .arg(azimuth);
                };
                appendLog(QStringLiteral(
                    "含玻璃折射标定：n=%1，d=%2；法向 %3，%4；两法向一致性 %5°。"
                    "匹配使用投影 X/Y 网格，三角化按折射光线求交。")
                              .arg(work.info.refractiveIndex, 0, 'g', 8)
                              .arg(work.info.thickness, 0, 'g', 8)
                              .arg(describe(0, work.info.glassTiltDegrees[0],
                                            work.info.glassAzimuthDegrees[0]))
                              .arg(describe(1, work.info.glassTiltDegrees[1],
                                            work.info.glassAzimuthDegrees[1]))
                              .arg(work.info.axisConsistencyDegrees, 0, 'f', 4));
                appendLog(QStringLiteral(
                    "带玻璃折射的标定只支持横竖双相位（每侧 24 张或 6 张 TIFF）；"
                    "已锁定匹配方式，并禁用“一阶最小二乘+极线约束”与极线半径。"));
            }

            coordinateLutStatusLabel_->setText(
                QStringLiteral("已建立（左右相机，%1 × %2）%3")
                    .arg(imageSize.width())
                    .arg(imageSize.height())
                    .arg(glassRefractionActive_ ? QStringLiteral("，含玻璃折射") : QString()));
            buildCoordinateLutButton_->setText(QStringLiteral("重新建立坐标 LUT"));
            summaryLabel_->setText(glassRefractionActive_
                ? QStringLiteral("状态：坐标 LUT 已建立（含玻璃折射），耗时 %1 ms，可以执行双相位重建。")
                      .arg(elapsedMilliseconds)
                : QStringLiteral("状态：左右相机坐标 LUT 已建立，耗时 %1 ms，可以执行重建。")
                      .arg(elapsedMilliseconds));
            appendLog(QStringLiteral("坐标 LUT 建立完成：左右相机整图映射已保存在 GPU，耗时 %1 ms。")
                          .arg(elapsedMilliseconds));
            updateAvailableActions();
        });
}

void OfflinePage::loadReconstructionPreset(ThreeFrequencyFourStepPreset preset)
{
    const auto options = threeFrequencyFourStepPreset(preset);
    const bool automaticRoi = options.directions[0].enableModulationRegionSelection;
    const bool hasCalibrationRois = calibrationRois_[0].isValid();
    if (hasCalibrationRois) priorAutomaticRoi_ = automaticRoi;
    manualRoiCheckBox_->setChecked(true);
    modulationRegionCheckBox_->setChecked(automaticRoi && !hasCalibrationRois);
    phaseEnhancementEditor_->setSwtOptions(options.phaseEnhancement);
    pixelModulationCheckBox_->setChecked(options.enablePixelModulationFilter && !phaseInputMode());
    for (int direction = 0; direction < 2; ++direction) {
        const auto& defaults = options.directions[direction];
        for (int frequency = 0; frequency < 3; ++frequency) {
            fringePeriodSpinBoxes_[direction][frequency]->setValue(defaults.fringePeriods[frequency]);
        }
        middleOrderConsistencyCheckBoxes_[direction]->setChecked(defaults.rejectInconsistentMiddleFrequencyOrder);
        heterodyneResidualCheckBoxes_[direction]->setChecked(defaults.enableHeterodyneResidualRejection);
        heterodyneResidualThresholdSpinBoxes_[direction]->setValue(defaults.maximumHeterodyneResidualRadians);
        modulationThresholdSpinBoxes_[direction]->setValue(defaults.modulationRegionThreshold);
        projectorCoordinateSearchRadiusSpinBoxes_[direction]->setValue(
            options.projectorCoordinateSearchRadiusPixels[direction]);
    }
    componentRelativeSizeSpinBox_->setValue(options.directions[0].minimumComponentRelativeSize * 100.0);
    subpixelMethodCombo_->setCurrentIndex(subpixelMethodCombo_->findData(int(options.subpixelMethod)));
    refractiveOptimizationEditor_->setOptions(options.refractiveOptimization);
    updateAvailableActions();
    appendLog(preset == ThreeFrequencyFourStepPreset::Fast
        ? QStringLiteral("已载入快速预设。逐像素调制度过滤使用四步原始条纹。")
        : QStringLiteral("已载入优化预设。"));
}

void OfflinePage::runReconstruction()
{
    if (!imagesLoaded_ || calibrationFileEdit_->text().isEmpty()
        || !coordinateLutAvailable_ || reconstructor_ == nullptr
        || reconstructionRunning_
        || loadedImageCount_ < displayedImageCount()) {
        return;
    }

    const bool wrapped = phaseInputMode();
    const bool dual = dualPhaseMode();

    // 框选按钮与左键平移共用同一图像控件；开算前退出框选模式，锁定本次ROI。
    selectRoiButton_->setChecked(false);

    ThreeFrequencyFourStepImages algorithmImages;
    if (manualRoiCheckBox_->isChecked() && leftRoi_.isValid()) {
        algorithmImages.leftRoi = cv::Rect(
            leftRoi_.x(), leftRoi_.y(), leftRoi_.width(), leftRoi_.height());
    }
    if (manualRoiCheckBox_->isChecked() && rightRoi_.isValid()) {
        algorithmImages.rightRoi = cv::Rect(
            rightRoi_.x(), rightRoi_.y(), rightRoi_.width(), rightRoi_.height());
    }
    const std::array<int, 3> xPeriods = fringePeriods(0);
    const std::array<int, 3> yPeriods = fringePeriods(1);

    reconstructionRunning_ = true;
    rawPointCount_ = currentPointCount_ = 0;
    pointCloudForExport_.reset();
    pointCloudViewer_->clearPointCloud(
        QStringLiteral("CUDA 正在计算匹配与点云……"));
    updateAvailableActions();
    summaryLabel_->setText(dual
        ? QStringLiteral("状态：CUDA 正在解算横竖双相位并重建点云……")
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
    appendLog(wrapped
        ? QStringLiteral("开始TIFF相位重建：X周期 %1；Y周期 %2；%3匹配，使用手动ROI或整图。")
            .arg(xPeriodText, yPeriodText, dualPhaseMode() ? QStringLiteral("双相位") : QStringLiteral("极线+相位"))
        : dualPhaseMode()
        ? QStringLiteral(
              "开始双相位重建：X周期 %1，Y周期 %2；X/Y搜索半径 %3/%4 px；极线半径 %5 px；X/Y调制度阈值 %6/%7；X/Y外差残差 %8/%9。")
              .arg(xPeriodText, yPeriodText)
              .arg(projectorCoordinateSearchRadiusSpinBoxes_[0]->value(), 0, 'f', 3)
              .arg(projectorCoordinateSearchRadiusSpinBoxes_[1]->value(), 0, 'f', 3)
              .arg(epipolarSearchRadiusSpinBox_->value(), 0, 'f', 3)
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
    ThreeFrequencyFourStepOptions options;
    options.enablePixelModulationFilter = !wrapped && pixelModulationCheckBox_->isChecked();
    options.matchingMode = dualPhaseMode()
        ? ThreeFrequencyFourStepMatchingMode::DualPhase
        : ThreeFrequencyFourStepMatchingMode::PhaseAndEpipolar;
    options.epipolarSearchRadiusPixels = epipolarSearchRadiusSpinBox_->value();
    options.useGlassRefraction = glassRefractionActive_;
    for (int direction = 0; direction < 2; ++direction) {
        options.directions[direction].fringePeriods = fringePeriods(direction);
        options.directions[direction].rejectInconsistentMiddleFrequencyOrder
            = middleOrderConsistencyCheckBoxes_[direction]->isChecked();
        options.directions[direction].enableHeterodyneResidualRejection
            = heterodyneResidualCheckBoxes_[direction]->isChecked();
        options.directions[direction].maximumHeterodyneResidualRadians
            = heterodyneResidualThresholdSpinBoxes_[direction]->value();
        options.directions[direction].enableModulationRegionSelection
            = !wrapped && modulationRegionCheckBox_->isChecked();
        options.directions[direction].modulationRegionThreshold
            = modulationThresholdSpinBoxes_[direction]->value();
        options.directions[direction].minimumComponentRelativeSize
            = componentRelativeSizeSpinBox_->value() / 100.0;
        options.projectorCoordinateSearchRadiusPixels[direction]
            = projectorCoordinateSearchRadiusSpinBoxes_[direction]->value();
    }
    options.phaseEnhancement = phaseEnhancementEditor_->options();
    options.retainMatchDiagnostics = false;
    options.collectTimings = true;
    options.subpixelMethod = static_cast<SubpixelRefinementMethod>(subpixelMethodCombo_->currentData().toInt());
    options.refractiveOptimization = refractiveOptimizationEditor_->options();
    appendLog(wrapped ? QStringLiteral("导入TIFF包裹相位：单位圆C/S → 可选SWT → 三频展开（%1）；保留原图ROI偏移。").arg(phaseEnhancementEditor_->description())
        : QStringLiteral("相位增强：%1").arg(phaseEnhancementEditor_->description()));
    appendLog(QStringLiteral("三角化方式：%1").arg(subpixelMethodCombo_->currentText()));
    appendLog(refractiveOptimizationEditor_->description());
    appendLog(QStringLiteral("手动 ROI %1，调制度 ROI %2，逐像素调制度过滤 %3。")
        .arg(manualRoiCheckBox_->isChecked() ? QStringLiteral("开启") : QStringLiteral("关闭"),
             !wrapped && modulationRegionCheckBox_->isChecked() ? QStringLiteral("开启") : QStringLiteral("关闭"),
             options.enablePixelModulationFilter ? QStringLiteral("开启") : QStringLiteral("关闭")));
    struct Work {
        ThreeFrequencyFourStepResult result;
        double imageViewMs = 0.0;
        bool succeeded = false;
    };
    backgroundTask_.start<Work>(this,
        [backend = reconstructor_.get(), algorithmImages = std::move(algorithmImages),
         left = leftGrayscaleImages_, right = rightGrayscaleImages_,
         leftPhases = leftPhases_, rightPhases = rightPhases_, loadedCount = loadedImageCount_,
         wrapped, dual, options]
        (Work& work, QString& error) mutable {
            QElapsedTimer viewTimer;
            viewTimer.start();
            if (wrapped) {
                phase_input::fill(algorithmImages, leftPhases, rightPhases, loadedCount, dual);
            } else {
                for (int direction = 0; direction < (dual ? 2 : 1); ++direction) {
                    const int group = threeFrequencyFourStepInputGroup(direction, dual);
                    for (int frequency = 0; frequency < 3; ++frequency) {
                        for (int step = 0; step < kPhaseStepCount; ++step) {
                            const int i = group * kImageCountPerDirection + frequency * kPhaseStepCount + step;
                            algorithmImages.left[direction][frequency][step] = reconstructionImageView(left[i]);
                            algorithmImages.right[direction][frequency][step] = reconstructionImageView(right[i]);
                        }
                    }
                }
            }
            work.imageViewMs = static_cast<double>(viewTimer.nsecsElapsed()) / 1.0e6;
            std::string detail;
            work.succeeded = backend->reconstruct(algorithmImages, options, &work.result, &detail);
            error = QString::fromUtf8(detail.c_str());
        },
        [this, method = options.subpixelMethod, dual](Work work, const QString& message, qint64 elapsedMilliseconds) {
            reconstructionRunning_ = false;
            const bool succeeded = work.succeeded && message.isEmpty();
            finishReconstruction(work.result, succeeded, message, elapsedMilliseconds, method, dual);
            if (!succeeded) return;

            const auto& timings = work.result.timings;
            const QString geometryTimes = method == SubpixelRefinementMethod::CentralDifference
                ? QStringLiteral("亚像素细化 %1，折射三角化 %2")
                      .arg(timings.subpixelMs, 0, 'f', 3)
                      .arg(timings.triangulationMs, 0, 'f', 3)
                : QStringLiteral("亚像素细化与折射三角化 %1（同一 CUDA 内核）")
                      .arg(timings.triangulationMs, 0, 'f', 3);
            appendLog(QStringLiteral(
                "分阶段耗时（ms）\n"
                "视图准备 %1，ROI 检查与打包 %2，上传 GPU %3\n"
                "相位解算与外差 %4，匹配 %5，%6")
                .arg(work.imageViewMs, 0, 'f', 3)
                .arg(timings.roiAndPackingMs, 0, 'f', 3)
                .arg(timings.uploadMs, 0, 'f', 3)
                .arg(timings.phaseAndHeterodyneMs, 0, 'f', 3)
                .arg(timings.matchingMs, 0, 'f', 3)
                .arg(geometryTimes));
        });
}

void OfflinePage::finishReconstruction(const ThreeFrequencyFourStepResult& result, bool succeeded,
                                       const QString& message, qint64 elapsedMilliseconds,
                                       SubpixelRefinementMethod method, bool dual)
{
    updateAvailableActions();
    if (!succeeded) {
        summaryLabel_->setText(QStringLiteral("状态：重建失败。%1").arg(message));
        pointCloudViewer_->setStatusText(
            QStringLiteral("尚未生成匹配结果\n请检查日志中的错误说明"));
        appendLog(QStringLiteral("重建失败：%1").arg(message));
        QMessageBox::warning(this, QStringLiteral("三频四步重建失败"), message);
        return;
    }

    if (static_cast<int>(method) >= 4) appendLog(refractiveDiagnosticDescription(result.refractiveDiagnostics));

    appendLog(QStringLiteral("实际计算矩形：L=(%1,%2,%3,%4)，R=(%5,%6,%7,%8)，坐标以原图为准。")
        .arg(result.leftOriginX).arg(result.leftOriginY).arg(result.width).arg(result.height)
        .arg(result.rightOriginX).arg(result.rightOriginY).arg(result.rightWidth).arg(result.rightHeight));
    const qulonglong totalPixels = static_cast<qulonglong>(
        static_cast<std::size_t>(result.width) * result.height);
    const qulonglong matchedPixels = static_cast<qulonglong>(result.matchedCount());
    const qulonglong reconstructedPoints = static_cast<qulonglong>(
        result.pointCloudCount);
    const double matchedPercentage = totalPixels == 0
        ? 0.0
        : 100.0 * static_cast<double>(matchedPixels)
            / static_cast<double>(totalPixels);
    const qulonglong refinedPixels = static_cast<qulonglong>(result.subpixelRefinedCount);
    QString subpixelSummary = matchedPixels == 0
        ? QStringLiteral("亚像素细化：无粗匹配点（成功率不适用）")
        : QStringLiteral("亚像素细化成功 %1 / %2（%3%），退回整数匹配 %4")
            .arg(refinedPixels).arg(matchedPixels)
            .arg(100.0 * static_cast<double>(refinedPixels)
                 / static_cast<double>(matchedPixels), 0, 'f', 2)
            .arg(matchedPixels - refinedPixels);
    if (static_cast<int>(method) >= 4) {
        subpixelSummary = QStringLiteral("新方法通过最终验收 %1 / 粗匹配 %2；其余丢弃，不回退整数点").arg(refinedPixels).arg(matchedPixels);
    }
    if (matchedPixels > 0 && method == SubpixelRefinementMethod::EpipolarPlane1D) {
        subpixelSummary += QStringLiteral("；沿极线迭代失败的点保留整数匹配");
    }

    rawPointCount_ = currentPointCount_ = result.pointCloudCount;
    pointCloudViewer_->setStatusText(
        QStringLiteral("GPU 点云已生成，共 %1 个点\n可先执行 ROR 过滤，或直接点击“显示点云”")
            .arg(reconstructedPoints));
    updateAvailableActions();

    summaryLabel_->setText(
        QStringLiteral("状态：重建完成，匹配 %1 / %2 个左图像素（%3%），生成 %4 个三维点，耗时 %5 ms。\n%6。")
            .arg(matchedPixels)
            .arg(totalPixels)
            .arg(matchedPercentage, 0, 'f', 2)
            .arg(reconstructedPoints)
            .arg(elapsedMilliseconds)
            .arg(subpixelSummary));
    const QString matchingRule = dual
        ? QStringLiteral("矫正极线约束下的投影 X/Y 粗匹配和所选亚像素方法")
        : QStringLiteral("投影 X 最小误差、投影/极线双硬门限和所选亚像素方法");
    appendLog(
        QStringLiteral("重建完成：GPU 已按%1完成像素匹配和三角化；"
                       "匹配 %2 / %3，生成 %4 个有效三维点并保留在GPU；"
                       "点击“显示点云”或导出时才回传CPU，耗时 %5 ms。")
            .arg(matchingRule)
            .arg(matchedPixels)
            .arg(totalPixels)
            .arg(reconstructedPoints)
            .arg(elapsedMilliseconds));
    appendLog(QStringLiteral("%1。统计基数为三角化前的全部粗匹配点；成功表示通过全部细化检查并采用亚像素解。")
        .arg(subpixelSummary));
}

void OfflinePage::filterPointCloud()
{
    if (rawPointCount_ == 0 || reconstructionRunning_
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
    struct Work {
        ThreeFrequencyFourStepRorStatistics statistics;
        bool succeeded = false;
    };
    backgroundTask_.start<Work>(this,
        [backend = reconstructor_.get(), options](Work& work, QString& error) {
            std::string detail;
            work.succeeded = backend->filterPointCloud(options, &work.statistics, &detail);
            error = QString::fromUtf8(detail.c_str());
        },
        [this, options](Work work, const QString& message, qint64 elapsedMilliseconds) {
            reconstructionRunning_ = false;
            finishPointCloudFilter(work.statistics, work.succeeded && message.isEmpty(), message,
                                   elapsedMilliseconds, options);
        });
}

void OfflinePage::finishPointCloudFilter(const ThreeFrequencyFourStepRorStatistics& statistics,
                                         bool succeeded, const QString& message,
                                         qint64 elapsedMilliseconds,
                                         const ThreeFrequencyFourStepRorOptions& options)
{
    currentPointCount_ = succeeded ? statistics.outputPointCount : rawPointCount_;
    if (!succeeded) {
        // 后端在过滤失败时回退到仍然保留的GPU原始点云；同步丢弃旧过滤结果的
        // CPU缓存和显示，避免界面继续把上一次过滤结果误认为当前活动点云。
        pointCloudForExport_.reset();
        pointCloudViewer_->clearPointCloud(
            QStringLiteral("ROR 过滤失败，当前已回退到GPU原始点云"));
        updateAvailableActions();
        summaryLabel_->setText(QStringLiteral("状态：点云 ROR 过滤失败。%1")
                                   .arg(message));
        appendLog(QStringLiteral("点云 ROR 过滤失败：%1").arg(message));
        QMessageBox::warning(this, QStringLiteral("点云 ROR 过滤失败"), message);
        return;
    }

    pointCloudForExport_.reset();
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

void OfflinePage::showPointCloud()
{
    if (currentPointCount_ > 0 && !reconstructionRunning_) requestPointCloud({});
}

void OfflinePage::exportPointCloud()
{
    if (currentPointCount_ == 0 || reconstructionRunning_) return;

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

    requestPointCloud(outputPath);
}

void OfflinePage::requestPointCloud(const QString& exportPath)
{
    const bool showing = exportPath.isEmpty();
    const QString action = showing ? QStringLiteral("显示点云") : QStringLiteral("导出点云");
    reconstructionRunning_ = true;
    summaryLabel_->setText(QStringLiteral("状态：正在准备%1……").arg(action));
    updateAvailableActions();
    struct Work {
        std::shared_ptr<const std::vector<ThreeFrequencyFourStepPoint>> points;
        std::shared_ptr<PointCloudViewer::PreparedCloud> display;
    };
    backgroundTask_.start<Work>(this,
        [backend = reconstructor_.get(), cached = pointCloudForExport_, exportPath, showing]
        (Work& work, QString& error) {
            work.points = cached;
            if (!work.points) {
                auto points = std::make_shared<std::vector<ThreeFrequencyFourStepPoint>>();
                std::string detail;
                if (!backend->downloadPointCloud(points.get(), &detail)) {
                    error = QString::fromUtf8(detail.c_str());
                    return;
                }
                work.points = std::move(points);
            }
            if (showing) {
                std::vector<QVector3D> points;
                points.reserve(work.points->size());
                for (const auto& point : *work.points) points.emplace_back(point.x, point.y, point.z);
                work.display = PointCloudViewer::preparePointCloud(points);
            } else {
                error = measurement_cloud::writePcd(exportPath, *work.points);
            }
        },
        [this, action, showing, exportPath](Work work, const QString& error, qint64 elapsed) {
            reconstructionRunning_ = false;
            if (work.points) pointCloudForExport_ = std::move(work.points);
            updateAvailableActions();
            if (!error.isEmpty()) {
                summaryLabel_->setText(QStringLiteral("状态：%1失败。%2").arg(action, error));
                appendLog(QStringLiteral("%1失败：%2").arg(action, error));
                QMessageBox::warning(this, action + QStringLiteral("失败"), error);
                return;
            }
            if (showing) pointCloudViewer_->setPointCloud(std::move(work.display));
            const QString message = QStringLiteral("%1完成，共 %2 个点，准备耗时 %3 ms。")
                .arg(action).arg(static_cast<qulonglong>(pointCloudForExport_->size())).arg(elapsed);
            summaryLabel_->setText(QStringLiteral("状态：%1").arg(message));
            appendLog(showing ? message : message + QDir::toNativeSeparators(exportPath));
        });
}

bool OfflinePage::loadDataDirectory(const QString& rootPath)
{
    if (reconstructionRunning_) return false;
    selectRoiButton_->setChecked(false);
    reconstructionRunning_ = true;
    updateAvailableActions();
    summaryLabel_->setText(QStringLiteral("状态：正在读取左右相机图像……"));
    struct Dataset {
        std::array<QImage, kMaximumImageCount> leftImages, rightImages;
        std::array<QImage, kMaximumImageCount> leftGrayscale, rightGrayscale;
        std::array<QString, kMaximumImageCount> leftFileNames, rightFileNames;
        std::array<cv::Mat, 6> leftPhases, rightPhases;
        phase_input::Regions leftRegions{}, rightRegions{};
        int loadedLeftImageCount = 0, loadedRightImageCount = 0;
        int ignoredLeftImageCount = 0, ignoredRightImageCount = 0;
    };
    backgroundTask_.start<Dataset>(this,
        [rootPath, wrapped = phaseInputMode()](Dataset& data, QString& error) {
            const QDir rootDirectory(rootPath);
            const QString leftPath = findSideDirectory(rootDirectory, QStringLiteral("L"));
            const QString rightPath = findSideDirectory(rootDirectory, QStringLiteral("R"));
            if (leftPath.isEmpty() || rightPath.isEmpty()) {
                error = QStringLiteral("所选目录必须同时包含 L 和 R 子文件夹。");
                return;
            }
            if (wrapped) {
                if (phase_input::readCamera(leftPath, QStringLiteral("左相机 L"), &data.leftPhases, &data.leftImages,
                                            &data.leftFileNames, &data.loadedLeftImageCount, &data.ignoredLeftImageCount,
                                            &error, &data.leftRegions)
                    && phase_input::readCamera(rightPath, QStringLiteral("右相机 R"), &data.rightPhases, &data.rightImages,
                                               &data.rightFileNames, &data.loadedRightImageCount, &data.ignoredRightImageCount,
                                               &error, &data.rightRegions)
                    && data.loadedLeftImageCount != data.loadedRightImageCount) {
                    error = QStringLiteral("左右TIFF必须都有6张，按先Y后X排列。");
                }
            } else if (readCameraImages(leftPath, QStringLiteral("左相机 L"), &data.leftImages, &data.leftFileNames,
                                       &data.loadedLeftImageCount, &data.ignoredLeftImageCount, &error)
                       && readCameraImages(rightPath, QStringLiteral("右相机 R"), &data.rightImages, &data.rightFileNames,
                                           &data.loadedRightImageCount, &data.ignoredRightImageCount, &error)) {
                for (int i = 0; i < kMaximumImageCount; ++i) {
                    data.leftGrayscale[i] = reconstructionGrayscale(data.leftImages[i]);
                    data.rightGrayscale[i] = reconstructionGrayscale(data.rightImages[i]);
                }
            }
        },
        [this, rootPath](Dataset data, const QString& error, qint64) {
            reconstructionRunning_ = false;
            if (!error.isEmpty()) {
                updateAvailableActions();
                summaryLabel_->setText(QStringLiteral("状态：读取失败。%1").arg(error));
                appendLog(QStringLiteral("读取失败：") + error);
                QMessageBox::warning(this, QStringLiteral("无法读取输入"), error);
                return;
            }
            leftPhaseRegions_ = data.leftRegions; rightPhaseRegions_ = data.rightRegions;
            leftPhases_ = std::move(data.leftPhases);
            rightPhases_ = std::move(data.rightPhases);
            leftImages_ = std::move(data.leftImages);
            rightImages_ = std::move(data.rightImages);
            leftGrayscaleImages_ = std::move(data.leftGrayscale);
            rightGrayscaleImages_ = std::move(data.rightGrayscale);
            leftImageFileNames_ = std::move(data.leftFileNames);
            rightImageFileNames_ = std::move(data.rightFileNames);
            loadedImageCount_ = std::min(data.loadedLeftImageCount, data.loadedRightImageCount);
            imagesLoaded_ = true;
            dataDirectoryEdit_->setText(QDir::toNativeSeparators(QDir(rootPath).absolutePath()));
            const bool hasCalibrationRois = refreshCalibrationRois(true);
            selectRoiButton_->setChecked(false);
            imageView_->clearSelectedImageRoi();
            invalidateCoordinateLut();
            rawPointCount_ = currentPointCount_ = 0;
            pointCloudForExport_.reset();
            pointCloudViewer_->clearPointCloud(
                QStringLiteral("图像数据已改变，请执行重建"));
            populateImageList();
            updateAvailableActions();
            setPreviewIndex(0);

            const QSize imageSize = leftImages_.front().size();
            summaryLabel_->setText(
                QStringLiteral("状态：每侧共同可用 %1 张，L %2×%3，R %4×%5。")
                    .arg(loadedImageCount_)
                    .arg(imageSize.width())
                    .arg(imageSize.height()).arg(rightImages_.front().width()).arg(rightImages_.front().height()));
            QString completionMessage = QStringLiteral(
                "读取完成：L 加载 %1 张，R 加载 %2 张；当前共同可用 %3 张。")
                                            .arg(data.loadedLeftImageCount)
                                            .arg(data.loadedRightImageCount)
                                            .arg(loadedImageCount_);
            if (data.ignoredLeftImageCount > 0 || data.ignoredRightImageCount > 0) {
                completionMessage += QStringLiteral(" 已忽略多余图像：L %1 张，R %2 张。")
                                         .arg(data.ignoredLeftImageCount)
                                         .arg(data.ignoredRightImageCount);
            }
            appendLog(completionMessage);
            if (hasCalibrationRois) appendLog(QStringLiteral("已加载标定文件中的左右相机 ROI。"));
        });
    return true;
}

bool OfflinePage::dualPhaseMode() const
{
    return true;
}

int OfflinePage::displayedImageCount() const
{
    return phaseInputMode() ? (dualPhaseMode() ? 6 : 3)
                            : (dualPhaseMode() ? kMaximumImageCount : kImageCountPerDirection);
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
    parameterModeCombo_->setItemText(0, phaseInputMode()
        ? QStringLiteral("三频相位重建参数") : QStringLiteral("三频四步重建参数"));
    matchingModeButton_->setText(QStringLiteral("透玻璃双相位（24 张）"));
    matchingModeButton_->setToolTip(QStringLiteral("输入顺序：1～12张横条纹 / Y，13～24张竖条纹 / X；标定必须含Glass组。"));
    if (phaseInputMode()) {
        matchingModeButton_->setText(QStringLiteral("透玻璃双相位（6张TIFF）"));
        matchingModeButton_->setToolTip(QStringLiteral("每侧需6张TIFF，先Y后X，各方向按T1/T2/T3排序。"));
    }
    phaseStepCombo_->setVisible(!phaseInputMode());
    projectorYParameterBox_->setVisible(dualPhase);
    projectorYModulationLabel_->setVisible(dualPhase);
    modulationThresholdSpinBoxes_[1]->setVisible(dualPhase);
    fringeDirectionCombo_->setVisible(dualPhase);
    projectorCoordinateSearchRadiusSpinBoxes_[1]->setVisible(dualPhase);
    secondCoordinateSearchRadiusLabel_->setVisible(dualPhase);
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
    if (phaseInputMode()) {
        for (int i = 0; i < displayedImageCount(); ++i) {
            const int d = dualPhaseMode() ? 1 - i / 3 : 0, f = i % 3;
            const int actual = phase_input::index(d, f, loadedImageCount_);
            const QString file = imagesLoaded_ && actual < loadedImageCount_
                ? QStringLiteral("L:%1 R:%2").arg(leftImageFileNames_[actual], rightImageFileNames_[actual])
                : QStringLiteral("未读取");
            imageList_->addItem(QStringLiteral("%1 · %2 · T%3=%4 · 包裹相位")
                .arg(file, d == 0 ? QStringLiteral("X") : QStringLiteral("Y")).arg(f + 1).arg(fringePeriods(d)[f]));
        }
        imageList_->setCurrentRow(previousRow >= 0 && previousRow < displayedImageCount() ? previousRow : 0);
        return;
    }
    for (int index = 0; index < displayedImageCount(); ++index) {
        const int direction = threeFrequencyFourStepInputGroup(index / kImageCountPerDirection, dualPhaseMode());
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

    const int direction = threeFrequencyFourStepInputGroup(index / (phaseInputMode() ? 3 : kImageCountPerDirection), dualPhaseMode());
    const int indexInDirection = index % (phaseInputMode() ? 3 : kImageCountPerDirection);
    const QSignalBlocker directionBlocker(fringeDirectionCombo_);
    const QSignalBlocker frequencyBlocker(frequencyCombo_);
    const QSignalBlocker phaseBlocker(phaseStepCombo_);
    const QSignalBlocker listBlocker(imageList_);
    fringeDirectionCombo_->setCurrentIndex(direction);
    updateFrequencyComboItems();
    frequencyCombo_->setCurrentIndex(indexInDirection / (phaseInputMode() ? 1 : kPhaseStepCount));
    phaseStepCombo_->setCurrentIndex(phaseInputMode() ? 0 : indexInDirection % kPhaseStepCount);
    imageList_->setCurrentRow(index);
    updateImagePreview();
}

void OfflinePage::changePreviewIndex(int offset)
{
    const int currentIndex = logicalPreviewIndex();
    int nextIndex = (currentIndex + offset) % displayedImageCount();
    if (nextIndex < 0) {
        nextIndex += displayedImageCount();
    }
    setPreviewIndex(nextIndex);
}

void OfflinePage::updateImagePreview()
{
    const bool manualEnabled = manualRoiCheckBox_->isChecked();
    const auto describeRoi = [](const QRect& roi) {
        return roi.isValid() ? QStringLiteral("(%1, %2, %3 × %4)")
            .arg(roi.x()).arg(roi.y()).arg(roi.width()).arg(roi.height())
            : QStringLiteral("整图");
    };
    manualRoiStatusLabel_->setText(QStringLiteral("手动ROI：L %1；R %2。%3")
        .arg(describeRoi(leftRoi_), describeRoi(rightRoi_))
        .arg(manualEnabled ? QStringLiteral("在预览中选择要框选的相机。")
                           : QStringLiteral("当前关闭，已框选设置保留。")));
    const int frequencyIndex = frequencyCombo_->currentIndex();
    const int phaseStepIndex = phaseStepCombo_->currentIndex();
    const int direction = fringeDirectionCombo_->currentIndex();
    const int imageIndex = phaseInputMode() ? phase_input::index(direction, frequencyIndex, loadedImageCount_)
        : threeFrequencyFourStepInputGroup(direction, dualPhaseMode()) * kImageCountPerDirection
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
    QString description =
        QStringLiteral("%1 · %2 · 周期T= %3 · 相移步 %4 · %5")
            .arg(cameraName)
            .arg(direction == 0
                     ? QStringLiteral("竖条纹 / 投影 X")
                     : QStringLiteral("横条纹 / 投影 Y"))
            .arg(fringePeriodSpinBoxes_[direction][frequencyIndex]->value())
            .arg(phaseStepIndex + 1)
            .arg(displayedFileName);

    if (phaseInputMode()) description.replace(QStringLiteral("相移步 %1").arg(phaseStepIndex + 1), QStringLiteral("包裹相位 [0, 2π] rad"));
    if (!imageAvailable) {
        imageView_->clearImage();
        imageView_->setPlaceholderText(description
            + (imagesLoaded_
                   ? QStringLiteral("\n当前数据缺少所选方向的图像；双相位顺序为先横条纹、后竖条纹")
                   : QStringLiteral("\n请选择数据目录后显示图像")));
        imageInfoLabel_->setText(description + QStringLiteral(" · 图像不可用"));
        return;
    }

    const QImage& image = cameraSideCombo_->currentIndex() == 0
        ? leftImages_[imageIndex]
        : rightImages_[imageIndex];
    imageView_->setImage(image);
    const QRect& roi = cameraSideCombo_->currentIndex() == 0 ? leftRoi_ : rightRoi_;
    imageView_->setSelectedImageRoi(manualEnabled ? roi : QRect());
    QString importedDescription;
    if (phaseInputMode()) {
        cv::Rect actual; QString error;
        const auto& regions = cameraSideCombo_->currentIndex() == 0 ? leftPhaseRegions_ : rightPhaseRegions_;
        const cv::Rect manual = manualEnabled && roi.isValid()
            ? cv::Rect(roi.x(), roi.y(), roi.width(), roi.height()) : cv::Rect();
        if (phase_input::calculationRegion(regions, loadedImageCount_, dualPhaseMode(), manual, &actual, &error)) {
            imageView_->setSelectedImageRoi(QRect(actual.x, actual.y, actual.width, actual.height));
            importedDescription = QStringLiteral(" · TIFF有效计算ROI=(%1,%2,%3×%4)，保留原图偏移")
                .arg(actual.x).arg(actual.y).arg(actual.width).arg(actual.height);
        } else importedDescription = QStringLiteral(" · ") + error;
    }
    imageInfoLabel_->setText(
        description + QStringLiteral(" · 图像尺寸：%1 × %2")
                          .arg(image.width())
                          .arg(image.height())
        + (!manualEnabled
               ? QStringLiteral(" · 手动ROI已关闭，初始区域为整图")
               : roi.isValid()
               ? QStringLiteral(" · 当前侧 ROI：(%1, %2, %3 × %4)，同侧参与运算的图像共用")
                     .arg(roi.x()).arg(roi.y()).arg(roi.width()).arg(roi.height())
               : QStringLiteral(" · 当前侧未框选 ROI，初始区域为整图")) + importedDescription);
}

void OfflinePage::handleRoiSelected(const QRect& roi)
{
    if (!imagesLoaded_ || !manualRoiCheckBox_->isChecked() || !roi.isValid() || reconstructionRunning_) {
        return;
    }

    const bool leftSide = cameraSideCombo_->currentIndex() == 0;
    roiEdited_[leftSide ? 0 : 1] = true;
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
    roiEdited_[leftSide ? 0 : 1] = true;
    selectRoiButton_->setChecked(false);
    imageView_->clearSelectedImageRoi();
    invalidatePointCloud(QStringLiteral("ROI 已清除，请重新执行重建"));
    appendLog(QStringLiteral("已清除%1 ROI，该侧初始区域恢复为整图。")
                  .arg(leftSide ? QStringLiteral("左相机") : QStringLiteral("右相机")));
    updateImagePreview();
}

void OfflinePage::invalidatePointCloud(const QString& reason)
{
    rawPointCount_ = currentPointCount_ = 0;
    pointCloudForExport_.reset();
    pointCloudViewer_->clearPointCloud(reason);
    summaryLabel_->setText(QStringLiteral("状态：%1").arg(reason));
    updateAvailableActions();
}

void OfflinePage::invalidateCoordinateLut()
{
    coordinateLutAvailable_ = false;
    glassRefractionActive_ = false;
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
    const bool wrapped = phaseInputMode();
    const bool manualEnabled = manualRoiCheckBox_->isChecked();
    const bool autoRoiEnabled = !wrapped && modulationRegionCheckBox_->isChecked();
    refractiveOptimizationEditor_->setMethod(static_cast<SubpixelRefinementMethod>(subpixelMethodCombo_->currentData().toInt()));
    const bool dualPhase = dualPhaseMode();
    const bool requiredImagesAvailable
        = loadedImageCount_ >= displayedImageCount();
    imageList_->setEnabled(imagesLoaded_);
    cameraSideCombo_->setEnabled(imagesLoaded_);
    fringeDirectionCombo_->setEnabled(imagesLoaded_ && dualPhase);
    frequencyCombo_->setEnabled(imagesLoaded_);
    phaseStepCombo_->setEnabled(imagesLoaded_ && !phaseInputMode());
    previousImageButton_->setEnabled(imagesLoaded_);
    nextImageButton_->setEnabled(imagesLoaded_);
    fitImageButton_->setEnabled(imagesLoaded_);
    manualRoiCheckBox_->setEnabled(!reconstructionRunning_);
    modulationRegionCheckBox_->setEnabled(!reconstructionRunning_ && !wrapped);
    pixelModulationCheckBox_->setEnabled(!reconstructionRunning_ && !wrapped);
    componentRelativeSizeSpinBox_->setEnabled(!reconstructionRunning_ && autoRoiEnabled);
    selectRoiButton_->setEnabled(imagesLoaded_ && !reconstructionRunning_ && manualEnabled);
    clearRoiButton_->setEnabled(imagesLoaded_ && !reconstructionRunning_ && manualEnabled
                                && (cameraSideCombo_->currentIndex() == 0 ? leftRoi_ : rightRoi_).isValid());
    matchingModeButton_->setEnabled(false);
    inputModeButton_->setEnabled(!reconstructionRunning_);
    phaseEnhancementEditor_->setBusy(reconstructionRunning_);
    phaseEnhancementEditor_->setWrappedPhaseInput(phaseInputMode());
    phaseEnhancementEditor_->setEnabled(!reconstructionRunning_);
    subpixelMethodCombo_->setEnabled(!reconstructionRunning_);
    refractiveOptimizationEditor_->setEnabled(!reconstructionRunning_);
    epipolarSearchRadiusSpinBox_->setEnabled(false);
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
            !reconstructionRunning_ && !wrapped && (pixelModulationCheckBox_->isChecked() || autoRoiEnabled)
            && (direction == 0 || dualPhase));
        for (QSpinBox* periodSpinBox : fringePeriodSpinBoxes_[direction]) {
            periodSpinBox->setEnabled(!reconstructionRunning_);
        }
    }

    const bool calibrationReady = calibrationFileEdit_ != nullptr
        && !calibrationFileEdit_->text().isEmpty()
        && QFileInfo(calibrationFileEdit_->text()).isFile();
    selectDataDirectoryButton_->setEnabled(!reconstructionRunning_);
    selectCalibrationButton_->setEnabled(!reconstructionRunning_);
    calibrationFileEdit_->setEnabled(!reconstructionRunning_);
    buildCoordinateLutButton_->setEnabled(imagesLoaded_ && calibrationReady
                                          && !reconstructionRunning_);
    reconstructButton_->setEnabled(imagesLoaded_ && calibrationReady
                                   && coordinateLutAvailable_
                                   && requiredImagesAvailable
                                   && !reconstructionRunning_);
    reconstructButton_->setToolTip(reconstructButton_->isEnabled()
        ? QStringLiteral("使用 CUDA 相位解算与已建立坐标 LUT 完成重建")
        : (dualPhase && !requiredImagesAvailable
               ? QStringLiteral("双相位模式需要左右相机各有完整 %1 张图像").arg(displayedImageCount())
               : QStringLiteral("需要先加载所需图像、选择有效 XML 标定文件并点击建立坐标 LUT")));

    reconstructionPresetCombo_->setEnabled(!reconstructionRunning_);
    parameterModeCombo_->setEnabled(!reconstructionRunning_);
    parameterStack_->setEnabled(!reconstructionRunning_);
    filterPointCloudButton_->setEnabled(rawPointCount_ > 0 && !reconstructionRunning_);
    displayCloudButton_->setEnabled(currentPointCount_ > 0
                                    && !reconstructionRunning_);
    exportPcdButton_->setEnabled(currentPointCount_ > 0
                                 && !reconstructionRunning_);
}

bool OfflinePage::phaseInputMode() const { return inputModeButton_ && inputModeButton_->isChecked(); }

int OfflinePage::logicalPreviewIndex() const
{
    const int group = threeFrequencyFourStepInputGroup(fringeDirectionCombo_->currentIndex(), dualPhaseMode());
    return phaseInputMode() ? group * 3 + frequencyCombo_->currentIndex()
        : group * 12 + frequencyCombo_->currentIndex() * 4 + phaseStepCombo_->currentIndex();
}

void OfflinePage::switchInputMode()
{
    inputModeButton_->setText(phaseInputMode() ? QStringLiteral("输入：TIFF 包裹相位") : QStringLiteral("输入：BMP 原始条纹"));
    imagesLoaded_ = false; loadedImageCount_ = 0;
    leftPhaseRegions_ = {}; rightPhaseRegions_ = {};
    leftPhases_ = {}; rightPhases_ = {}; leftImages_ = {}; rightImages_ = {};
    leftGrayscaleImages_ = {}; rightGrayscaleImages_ = {};
    leftImageFileNames_ = {}; rightImageFileNames_ = {};
    refreshCalibrationRois(true);
    if (phaseInputMode()) pixelModulationCheckBox_->setChecked(false);
    selectRoiButton_->setChecked(false); imageView_->clearSelectedImageRoi();
    invalidateCoordinateLut(); invalidatePointCloud(QStringLiteral("输入格式已切换，请重新读取图像并建立坐标LUT。"));
    updateMatchingModeUi();
    summaryLabel_->setText(QStringLiteral("状态：输入格式已切换，请重新选择图像目录。"));
}

void OfflinePage::appendLog(const QString& message)
{
    if (logBox_ == nullptr) {
        return;
    }
    const QString time = QDateTime::currentDateTime().toString(QStringLiteral("HH:mm:ss"));
    logBox_->append(QStringLiteral("[%1] %2").arg(time, message));
}
