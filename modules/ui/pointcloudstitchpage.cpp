#include "pointcloudstitchpage.h"

#include "measurementpagestyle.h"
#include "pointcloudviewer.h"
#include "pointcloudstitchio.h"

#include <QCheckBox>
#include <QDesktopServices>
#include <QDir>
#include <QDoubleSpinBox>
#include <QFileDialog>
#include <QFileInfo>
#include <QFormLayout>
#include <QGridLayout>
#include <QGroupBox>
#include <QHBoxLayout>
#include <QLabel>
#include <QLineEdit>
#include <QLocale>
#include <QProgressBar>
#include <QPushButton>
#include <QScrollArea>
#include <QUrl>
#include <QVBoxLayout>


namespace {

void addPathRow(QGridLayout* layout, const QString& labelText, const QString& placeholder,
                QLineEdit* edit, QPushButton* browse)
{
    edit->setReadOnly(true);
    edit->setMinimumHeight(36);
    edit->setPlaceholderText(placeholder);
    auto* label = new QLabel(labelText, edit->parentWidget());
    label->setBuddy(edit);
    const int row = layout->rowCount();
    layout->addWidget(label, row, 0);
    layout->addWidget(edit, row, 1);
    layout->addWidget(browse, row, 2);
}

QString defaultPosePath(const QString& source)
{
    const QDir directory(source);
    QDir parent(directory);
    const QString name = QStringLiteral("poses.json");
    if (parent.cdUp() && QFileInfo(parent.filePath(QStringLiteral("run.json"))).isFile()) {
        const QString sharedPath = parent.filePath(name);
        if (QFileInfo(sharedPath).isFile()) {
            return sharedPath;
        }
    }
    return directory.filePath(name);
}

} // namespace

PointCloudStitchPage::PointCloudStitchPage(QWidget* parent)
    : QWidget(parent)
{
    buildUi();
}

PointCloudStitchPage::~PointCloudStitchPage()
{
    task_.stop();
}

void PointCloudStitchPage::buildUi()
{
    auto* outer = new QVBoxLayout(this);
    outer->setContentsMargins(0, 0, 0, 0);
    auto* scroll = new QScrollArea(this);
    scroll->setWidgetResizable(true);
    scroll->setFrameShape(QFrame::NoFrame);
    outer->addWidget(scroll);

    auto* content = new QWidget(scroll);
    content->setObjectName(QStringLiteral("stitchContent"));
    auto* layout = new QVBoxLayout(content);
    layout->setSizeConstraint(QLayout::SetMinAndMaxSize);
    layout->setContentsMargins(16, 16, 16, 16);
    layout->setSpacing(12);
    auto* title = new QLabel(tr("点云拼接"), content);
    title->setObjectName(QStringLiteral("pageTitle"));
    layout->addWidget(title);

    auto* hint = new QLabel(tr("按图片编号规则读取目录内的 PLY / PCD，"
                               "变换矩阵须按相同顺序填写。"), content);
    hint->setObjectName(QStringLiteral("pageSubtitle"));
    hint->setWordWrap(true);
    layout->addWidget(hint);

    inputs_ = new QWidget(content);
    auto* controls = new QVBoxLayout(inputs_);
    controls->setContentsMargins(0, 0, 0, 0);
    controls->setSpacing(12);
    layout->addWidget(inputs_);

    auto* inputBox = new QGroupBox(tr("输入与输出"), inputs_);
    auto* paths = new QGridLayout(inputBox);
    paths->setContentsMargins(16, 20, 16, 16);
    paths->setHorizontalSpacing(12);
    paths->setVerticalSpacing(10);
    paths->setColumnStretch(1, 1);
    controls->addWidget(inputBox);

    source_ = new QLineEdit(inputBox);
    auto* chooseSource = new QPushButton(tr("选择..."), inputBox);
    addPathRow(paths, tr("点云目录"), tr("请选择包含编号点云的数据目录"), source_, chooseSource);

    poses_ = new QLineEdit(inputBox);
    auto* choosePoses = new QPushButton(tr("选择..."), inputBox);
    addPathRow(paths, tr("变换矩阵"), tr("默认读取点云目录或批处理根目录中的 poses.json"), poses_, choosePoses);

    output_ = new QLineEdit(inputBox);
    auto* chooseOutput = new QPushButton(tr("选择..."), inputBox);
    addPathRow(paths, tr("输出 PLY"), tr("请选择拼接点云的保存位置"), output_, chooseOutput);

    auto* parameters = new QGroupBox(tr("参数设置"), inputs_);
    parameters->setObjectName(QStringLiteral("parameterColumn"));
    auto* form = new QFormLayout(parameters);
    form->setContentsMargins(16, 20, 16, 16);
    form->setFieldGrowthPolicy(QFormLayout::AllNonFixedFieldsGrow);
    form->setRowWrapPolicy(QFormLayout::WrapLongRows);
    voxel_ = new QDoubleSpinBox(parameters);
    voxel_->setDecimals(3);
    voxel_->setRange(0.001, 1000.0);
    voxel_->setSingleStep(0.1);
    voxel_->setValue(1.0);
    voxel_->setSuffix(tr(" mm"));
    form->addRow(tr("体素边长"), voxel_);
    refine_ = new QCheckBox(tr("对重叠区执行 ICP 精拼"), parameters);
    refine_->setChecked(true);
    form->addRow(QString(), refine_);
    controls->addWidget(parameters);

    auto* execution = new QGroupBox(tr("执行操作"), inputs_);
    auto* executionLayout = new QVBoxLayout(execution);
    executionLayout->setContentsMargins(16, 20, 16, 16);
    auto* start = new QPushButton(tr("执行点云拼接"), execution);
    start->setObjectName(QStringLiteral("actionButton"));
    executionLayout->addWidget(start);
    controls->addWidget(execution);

    auto* resultBox = new QGroupBox(tr("运行状态"), content);
    auto* resultLayout = new QVBoxLayout(resultBox);
    resultLayout->setContentsMargins(16, 20, 16, 16);
    resultLayout->setSpacing(10);
    status_ = new QLabel(tr("等待选择点云目录。"), resultBox);
    status_->setObjectName(QStringLiteral("summaryLabel"));
    status_->setTextFormat(Qt::PlainText);
    status_->setWordWrap(true);
    status_->setTextInteractionFlags(Qt::TextSelectableByMouse);
    resultLayout->addWidget(status_);
    progress_ = new QProgressBar(resultBox);
    progress_->hide();
    resultLayout->addWidget(progress_);
    summary_ = new QLabel(resultBox);
    summary_->setTextFormat(Qt::PlainText);
    summary_->setWordWrap(true);
    summary_->setTextInteractionFlags(Qt::TextSelectableByMouse);
    summary_->hide();
    resultLayout->addWidget(summary_);
    auto* actions = new QHBoxLayout;
    previewButton_ = new QPushButton(tr("查看三维点云"), resultBox);
    folderButton_ = new QPushButton(tr("打开所在目录"), resultBox);
    actions->addWidget(previewButton_);
    actions->addWidget(folderButton_);
    actions->addStretch();
    resultLayout->addLayout(actions);
    layout->addWidget(resultBox);
    layout->addStretch();

    viewer_ = new PointCloudViewer(this);
    viewer_->hide();
    updateActions(false, false);
    content->setStyleSheet(measurementPageStyle());
    scroll->setWidget(content);

    connect(chooseSource, &QPushButton::clicked, this, [this]() {
        const QString path = QFileDialog::getExistingDirectory(this, tr("选择点云文件夹"), source_->text());
        if (!path.isEmpty()) {
            source_->setText(QDir::toNativeSeparators(path));
        }
    });
    connect(choosePoses, &QPushButton::clicked, this, [this]() {
        const QString path = QFileDialog::getOpenFileName(this, tr("选择变换矩阵文件"),
            poses_->text().isEmpty() && !source_->text().isEmpty() ? defaultPosePath(source_->text()) : poses_->text(),
            tr("JSON 文件 (*.json)"));
        if (!path.isEmpty()) {
            poses_->setText(QDir::toNativeSeparators(path));
        }
    });
    connect(chooseOutput, &QPushButton::clicked, this, [this]() {
        const QString initialPath = output_->text().isEmpty() && !source_->text().isEmpty()
            ? QDir(source_->text()).filePath(QStringLiteral("fused.ply"))
            : output_->text();
        const QString path = QFileDialog::getSaveFileName(this, tr("选择拼接点云保存位置"),
            initialPath, tr("PLY 点云 (*.ply)"), nullptr, QFileDialog::DontConfirmOverwrite);
        if (!path.isEmpty()) {
            output_->setText(QDir::toNativeSeparators(path));
        }
    });
    connect(start, &QPushButton::clicked, this, &PointCloudStitchPage::startStitching);
    connect(previewButton_, &QPushButton::clicked, this, &PointCloudStitchPage::openPreview);
    connect(folderButton_, &QPushButton::clicked, this, [this]() {
        if (!QDesktopServices::openUrl(QUrl::fromLocalFile(QFileInfo(resultPath_).absolutePath()))) {
            status_->setText(tr("无法打开所在目录，请复制下方路径。"));
        }
    });
}

void PointCloudStitchPage::startStitching()
{
    if (!inputs_->isEnabled()) {
        return;
    }
    const QFileInfo source(source_->text().trimmed());
    if (!source.isDir()) {
        status_->setText(tr("请选择点云目录。"));
        return;
    }
    const QString poseInput = poses_->text().trimmed();
    const QFileInfo poses(poseInput.isEmpty()
        ? defaultPosePath(source.absoluteFilePath()) : poseInput);
    if (!poses.isFile()) {
        status_->setText(tr("请选择变换矩阵文件，或在点云目录或批处理根目录放入 poses.json。"));
        return;
    }
    const QString output = output_->text().trimmed();
    if (output.isEmpty()) {
        status_->setText(tr("请选择输出 PLY 路径。"));
        return;
    }
    const QString outputPath = QFileInfo(output.endsWith(QStringLiteral(".ply"), Qt::CaseInsensitive)
        ? output : output + QStringLiteral(".ply")).absoluteFilePath();
    const PointCloudStitchRequest request{
        source.absoluteFilePath(), poses.absoluteFilePath(), outputPath, voxel_->value(), refine_->isChecked()
    };
    resultPath_.clear();
    preview_.clear();
    viewerLoaded_ = false;
    viewer_->clearPointCloud();
    updateActions(true, false);
    summary_->hide();
    progress_->setRange(0, 0);
    progress_->show();
    status_->setText(tr("正在准备点云拼接…"));

    task_.start<PointCloudStitchResult>(this,
        [this, request](PointCloudStitchResult& result, QString& error) {
            error = stitchPointClouds(request, result, [this](int done, int total, const QString& status) {
                QMetaObject::invokeMethod(this, [this, done, total, status]() {
                    progress_->setRange(0, total);
                    progress_->setValue(done);
                    status_->setText(status);
                }, Qt::QueuedConnection);
            });
        },
        [this, request](PointCloudStitchResult result, const QString& error, qint64) {
            finishStitching(std::move(result), request.output, error, request.icp);
        });
}

void PointCloudStitchPage::finishStitching(PointCloudStitchResult result, const QString& output,
                                           const QString& error, bool icpRequested)
{
    progress_->hide();
    if (!error.isEmpty()) {
        updateActions(false, false);
        status_->setText(tr("拼接失败\n%1").arg(error));
        return;
    }

    resultPath_ = output;
    preview_ = std::move(result.preview);
    updateActions(false, true);
    status_->setText(tr("拼接完成"));
    const QLocale locale;
    const auto count = [&locale](std::size_t value) { return locale.toString(static_cast<qulonglong>(value)); };
    QString summary = tr("%1 份点云 · 参考 %2 · 输入 %3 点 · 输出 %4 点\n共同覆盖 %5 个体素")
        .arg(count(result.alignedViews), result.reference, count(result.inputPoints),
             count(result.outputPoints), count(result.sharedVoxels));
    if (result.icpRan) {
        summary += tr(" · ICP 通过 %1 / %2").arg(count(result.icpAccepted), count(result.alignedViews - 1));
    } else if (icpRequested) {
        summary += tr(" · 参考点云为空，跳过 ICP");
    }
    if (!result.emptyFiles.isEmpty()) {
        summary += tr("\n已跳过空点云 %1").arg(result.emptyFiles.join(QStringLiteral("、")));
    }
    summary += QLatin1Char('\n') + QDir::toNativeSeparators(resultPath_);
    summary_->setText(summary);
    summary_->show();
}

void PointCloudStitchPage::updateActions(bool running, bool hasResult)
{
    inputs_->setEnabled(!running);
    folderButton_->setEnabled(hasResult);
    previewButton_->setEnabled(hasResult && !preview_.empty());
}

void PointCloudStitchPage::openPreview()
{
    if (viewerLoaded_) {
        viewer_->fitToView();
        return;
    }
    viewerLoaded_ = true;
    viewer_->setPointCloud(PointCloudViewer::preparePointCloud(preview_, PointCloudViewer::DepthRange::Unrestricted));
}
