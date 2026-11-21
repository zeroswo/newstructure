#ifndef POINTCLOUDVIEWER_H
#define POINTCLOUDVIEWER_H

#include <QString>
#include <QVector3D>
#include <QWidget>

#include <memory>
#include <vector>

class QMouseEvent;
class QTimer;

class PointCloudViewer : public QWidget
{
    Q_OBJECT

public:
    explicit PointCloudViewer(QWidget* parent = nullptr);
    ~PointCloudViewer() override;

    void setStatusText(const QString& text);
    struct PreparedCloud;
    enum class DepthRange { Reconstruction, Unrestricted };
    static std::shared_ptr<PreparedCloud> preparePointCloud(
        const std::vector<QVector3D>& points, DepthRange depthRange = DepthRange::Reconstruction);
    void setPointCloud(std::shared_ptr<PreparedCloud> points);
    void clearPointCloud(const QString& statusText = QString());
    void fitToView();
    QSize sizeHint() const override;
    QSize minimumSizeHint() const override;

protected:
    void paintEvent(QPaintEvent* event) override;
    void mouseDoubleClickEvent(QMouseEvent* event) override;

private:
    class Impl;

    void ensureVisualizer();
    void publishPointCloud();
    void processVisualizerEvents();
    void closeVisualizer();

    std::unique_ptr<Impl> impl_;
    QTimer* visualizerTimer_ = nullptr;
    QString statusText_;
    std::size_t inputPointCount_ = 0;
    std::size_t displayPointCount_ = 0;
};

#endif // POINTCLOUDVIEWER_H
