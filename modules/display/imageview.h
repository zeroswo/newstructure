#ifndef IMAGEVIEW_H
#define IMAGEVIEW_H

#include <QImage>
#include <QPoint>
#include <QRect>
#include <QString>
#include <QWidget>

class ImageView : public QWidget
{
    Q_OBJECT

public:
    explicit ImageView(QWidget* parent = nullptr);

    void setImage(const QImage& image);
    void clearImage();
    void setPlaceholderText(const QString& text);
    void fitToWindow();
    void setRoiSelectionEnabled(bool enabled);
    bool isRoiSelectionEnabled() const;
    void setSelectedImageRoi(const QRect& roi);
    QRect selectedImageRoi() const;
    void clearSelectedImageRoi();
    QSize sizeHint() const override;
    QSize minimumSizeHint() const override;

signals:
    /** ROI始终使用原始图像像素坐标，而不是控件坐标。 */
    void roiSelected(const QRect& roi);

protected:
    void paintEvent(QPaintEvent* event) override;
    void wheelEvent(QWheelEvent* event) override;
    void mousePressEvent(QMouseEvent* event) override;
    void mouseMoveEvent(QMouseEvent* event) override;
    void mouseReleaseEvent(QMouseEvent* event) override;

private:
    QRectF canvasRect() const;
    QRectF imageTargetRect() const;
    QRectF visibleImageRect() const;
    QPointF clampToVisibleImage(const QPointF& point) const;
    QRect widgetRectToImageRect(const QRectF& rect) const;
    QRectF imageRectToWidgetRect(const QRect& rect) const;

    QImage image_;
    QString placeholderText_;
    double zoomFactor_ = 1.0;
    QPoint panOffset_;
    QPoint dragStart_;
    QPoint panAtDragStart_;
    bool dragging_ = false;
    QRect selectedImageRoi_;
    QRect roiAtDragStart_;
    QRectF roiDragWidgetRect_;
    QPointF roiDragStart_;
    bool roiDragging_ = false;
    bool roiSelectionEnabled_ = false;
};

#endif // IMAGEVIEW_H
