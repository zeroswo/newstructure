#include "pointcloudviewer.h"

#include <QMouseEvent>
#include <QPainter>
#include <QTimer>

#include <pcl/point_cloud.h>
#include <pcl/point_types.h>
#include <pcl/visualization/pcl_visualizer.h>
#include <pcl/visualization/point_cloud_color_handlers.h>

#include <cmath>
#include <cstdint>
#include <utility>

namespace {

constexpr float kMinimumDisplayDepth = 0.0F;
constexpr float kMaximumDisplayDepth = 2000.0F;
constexpr int kVisualizerRefreshIntervalMilliseconds = 16;
constexpr char kCloudIdentifier[] = "reconstructed-cloud";
constexpr char kCoordinateSystemIdentifier[] = "reference";

} // namespace

class PointCloudViewer::Impl
{
public:
    pcl::PointCloud<pcl::PointXYZ>::Ptr cloud{
        new pcl::PointCloud<pcl::PointXYZ>};
    std::unique_ptr<pcl::visualization::PCLVisualizer> visualizer;
};

struct PointCloudViewer::PreparedCloud
{
    pcl::PointCloud<pcl::PointXYZ>::Ptr cloud{new pcl::PointCloud<pcl::PointXYZ>};
    std::size_t inputPointCount = 0;
    DepthRange depthRange = DepthRange::Reconstruction;
};

PointCloudViewer::PointCloudViewer(QWidget* parent)
    : QWidget(parent),
      impl_(std::make_unique<Impl>()),
      visualizerTimer_(new QTimer(this)),
      statusText_(QStringLiteral(
            "尚未生成点云\n完成三维重建后将在 PCL/VTK 窗口中显示"))
{
    setMinimumSize(minimumSizeHint());
    setSizePolicy(QSizePolicy::Expanding, QSizePolicy::Preferred);
    setToolTip(QStringLiteral(
        "点云使用 PCL/VTK 独立窗口显示；双击此区域可打开窗口并恢复视角"));

    visualizerTimer_->setInterval(kVisualizerRefreshIntervalMilliseconds);
    connect(visualizerTimer_, &QTimer::timeout,
            this, &PointCloudViewer::processVisualizerEvents);
}

PointCloudViewer::~PointCloudViewer()
{
    closeVisualizer();
}

QSize PointCloudViewer::sizeHint() const
{
    return QSize(800, 600);
}

QSize PointCloudViewer::minimumSizeHint() const
{
    return QSize(560, 420);
}

void PointCloudViewer::setStatusText(const QString& text)
{
    statusText_ = text;
    update();
}

std::shared_ptr<PointCloudViewer::PreparedCloud> PointCloudViewer::preparePointCloud(
    const std::vector<QVector3D>& points, DepthRange depthRange)
{
    auto prepared = std::make_shared<PreparedCloud>();
    prepared->inputPointCount = points.size();
    prepared->depthRange = depthRange;
    auto& cloud = *prepared->cloud;
    cloud.reserve(points.size());

    for (const QVector3D& point : points) {
        if (!std::isfinite(point.x()) || !std::isfinite(point.y())
            || !std::isfinite(point.z())) {
            continue;
        }

        // Keep the viewer's depth gate aligned with the reconstruction kernel.
        // This copy is filtered for display without modifying the stored result.
        if (depthRange == DepthRange::Reconstruction
            && (point.z() <= kMinimumDisplayDepth || point.z() > kMaximumDisplayDepth)) {
            continue;
        }

        cloud.emplace_back(point.x(), point.y(), point.z());
    }

    cloud.width = static_cast<std::uint32_t>(cloud.size());
    cloud.height = 1;
    cloud.is_dense = true;
    return prepared;
}

void PointCloudViewer::setPointCloud(std::shared_ptr<PreparedCloud> points)
{
    inputPointCount_ = points->inputPointCount;
    impl_->cloud = std::move(points->cloud);
    displayPointCount_ = impl_->cloud->size();

    if (points->depthRange == DepthRange::Unrestricted) {
        statusText_ = tr("显示 %1 个点，按物体坐标系 Z 值着色").arg(displayPointCount_);
        fitToView();
        update();
        return;
    }

    if (displayPointCount_ == 0) {
        closeVisualizer();
        statusText_ = QStringLiteral(
            "原始点数：%1\n参考深度范围 0 < Z ≤ 2000 内没有可显示点\n"
            "请检查视差符号、标定单位和匹配质量")
                          .arg(inputPointCount_);
        update();
        return;
    }

    statusText_ = QStringLiteral(
        "原始点数：%1\n显示点数：%2（0 < Z ≤ 2000）\n"
        "已在独立 PCL/VTK 窗口中按 Z 深度着色")
                      .arg(inputPointCount_)
                      .arg(displayPointCount_);
    ensureVisualizer();
    publishPointCloud();
    update();
}

void PointCloudViewer::clearPointCloud(const QString& statusText)
{
    closeVisualizer();
    impl_->cloud->clear();
    inputPointCount_ = 0;
    displayPointCount_ = 0;
    statusText_ = statusText.isEmpty()
        ? QStringLiteral("尚未生成点云")
        : statusText;
    update();
}

void PointCloudViewer::fitToView()
{
    if (impl_->cloud->empty()) {
        return;
    }

    ensureVisualizer();
    publishPointCloud();
}

void PointCloudViewer::paintEvent(QPaintEvent* event)
{
    Q_UNUSED(event)

    QPainter painter(this);
    painter.fillRect(rect(), QColor(QStringLiteral("#111827")));
    painter.setRenderHint(QPainter::Antialiasing);

    QFont titleFont = painter.font();
    titleFont.setPointSize(14);
    titleFont.setBold(true);
    painter.setFont(titleFont);
    painter.setPen(QColor(QStringLiteral("#e2e8f0")));
    painter.drawText(rect().adjusted(24, 24, -24, -24),
                     Qt::AlignTop | Qt::AlignHCenter,
                     QStringLiteral("PCL / VTK 三维点云窗口"));

    QFont bodyFont = painter.font();
    bodyFont.setPointSize(11);
    bodyFont.setBold(false);
    painter.setFont(bodyFont);
    painter.setPen(QColor(QStringLiteral("#cbd5e1")));
    painter.drawText(rect().adjusted(36, 72, -36, -72),
                     Qt::AlignCenter | Qt::TextWordWrap,
                     statusText_);

    if (!impl_->cloud->empty()) {
        painter.setPen(QColor(QStringLiteral("#94a3b8")));
        painter.drawText(rect().adjusted(24, 24, -24, -24),
                         Qt::AlignBottom | Qt::AlignHCenter,
                         QStringLiteral(
                             "独立窗口支持旋转、平移和缩放 · 双击此处重新打开/复位"));
    }
}

void PointCloudViewer::mouseDoubleClickEvent(QMouseEvent* event)
{
    if (event->button() == Qt::LeftButton && !impl_->cloud->empty()) {
        fitToView();
        event->accept();
        return;
    }
    QWidget::mouseDoubleClickEvent(event);
}

void PointCloudViewer::ensureVisualizer()
{
    if (impl_->visualizer && !impl_->visualizer->wasStopped()) {
        return;
    }

    impl_->visualizer.reset();
    impl_->visualizer =
        std::make_unique<pcl::visualization::PCLVisualizer>(
            "Structured Light Point Cloud", true);
    impl_->visualizer->setBackgroundColor(0.035, 0.055, 0.085);
    impl_->visualizer->addCoordinateSystem(
        10.0, kCoordinateSystemIdentifier);
    visualizerTimer_->start();
}

void PointCloudViewer::publishPointCloud()
{
    if (!impl_->visualizer || impl_->cloud->empty()) {
        return;
    }

    impl_->visualizer->removePointCloud(kCloudIdentifier);
    pcl::visualization::PointCloudColorHandlerGenericField<pcl::PointXYZ>
        depthColor(impl_->cloud, "z");
    impl_->visualizer->addPointCloud<pcl::PointXYZ>(
        impl_->cloud, depthColor, kCloudIdentifier);
    impl_->visualizer->setPointCloudRenderingProperties(
        pcl::visualization::PCL_VISUALIZER_POINT_SIZE,
        1.0,
        kCloudIdentifier);
    impl_->visualizer->resetCameraViewpoint(kCloudIdentifier);
    impl_->visualizer->resetCamera();
    impl_->visualizer->spinOnce(1, true);
}

void PointCloudViewer::processVisualizerEvents()
{
    if (!impl_->visualizer) {
        visualizerTimer_->stop();
        return;
    }

    if (impl_->visualizer->wasStopped()) {
        visualizerTimer_->stop();
        impl_->visualizer.reset();
        update();
        return;
    }

    impl_->visualizer->spinOnce(1, false);
}

void PointCloudViewer::closeVisualizer()
{
    visualizerTimer_->stop();
    if (impl_->visualizer) {
        impl_->visualizer->close();
        impl_->visualizer.reset();
    }
}
