#include "imageview.h"

#include <QMouseEvent>
#include <QPainter>
#include <QPen>
#include <QWheelEvent>

#include <algorithm>
#include <cmath>

ImageView::ImageView(QWidget* parent)
    : QWidget(parent),
      placeholderText_(QStringLiteral("尚未加载原始图像"))
{
    setMinimumSize(minimumSizeHint());
    setSizePolicy(QSizePolicy::Expanding, QSizePolicy::Preferred);
    setMouseTracking(true);
    setFocusPolicy(Qt::StrongFocus);
}

QSize ImageView::sizeHint() const
{
    return QSize(800, 600);
}

QSize ImageView::minimumSizeHint() const
{
    return QSize(560, 420);
}

void ImageView::setImage(const QImage& image)
{
    image_ = image;
    if (image_.isNull()) {
        selectedImageRoi_ = QRect();
    } else if (selectedImageRoi_.isValid()) {
        selectedImageRoi_ = selectedImageRoi_.intersected(
            QRect(QPoint(0, 0), image_.size()));
    }
    fitToWindow();
}

void ImageView::clearImage()
{
    image_ = QImage();
    selectedImageRoi_ = QRect();
    roiAtDragStart_ = QRect();
    roiDragWidgetRect_ = QRectF();
    roiDragging_ = false;
    fitToWindow();
}

void ImageView::setPlaceholderText(const QString& text)
{
    placeholderText_ = text;
    update();
}

void ImageView::fitToWindow()
{
    zoomFactor_ = 1.0;
    panOffset_ = QPoint();
    update();
}

void ImageView::setRoiSelectionEnabled(bool enabled)
{
    if (roiDragging_) {
        selectedImageRoi_ = roiAtDragStart_;
        roiAtDragStart_ = QRect();
        roiDragWidgetRect_ = QRectF();
        roiDragging_ = false;
    }
    roiSelectionEnabled_ = enabled;
    setCursor(enabled ? Qt::CrossCursor : Qt::ArrowCursor);
    update();
}

bool ImageView::isRoiSelectionEnabled() const
{
    return roiSelectionEnabled_;
}

void ImageView::setSelectedImageRoi(const QRect& roi)
{
    selectedImageRoi_ = roi.normalized();
    if (!image_.isNull() && selectedImageRoi_.isValid()) {
        selectedImageRoi_ = selectedImageRoi_.intersected(
            QRect(QPoint(0, 0), image_.size()));
    }
    roiAtDragStart_ = QRect();
    roiDragWidgetRect_ = QRectF();
    roiDragging_ = false;
    update();
}

QRect ImageView::selectedImageRoi() const
{
    return selectedImageRoi_;
}

void ImageView::clearSelectedImageRoi()
{
    setSelectedImageRoi(QRect());
}

void ImageView::paintEvent(QPaintEvent* event)
{
    Q_UNUSED(event)

    QPainter painter(this);
    painter.fillRect(rect(), QColor(QStringLiteral("#dfe6ee")));
    painter.setRenderHint(QPainter::Antialiasing);

    const QRectF canvas = canvasRect();
    painter.fillRect(canvas, QColor(QStringLiteral("#eef2f7")));
    painter.save();
    painter.setClipRect(canvas);

    if (image_.isNull()) {
        painter.setPen(QColor(QStringLiteral("#9fb3c8")));
        constexpr int gridStep = 32;
        for (qreal x = canvas.left() + gridStep; x < canvas.right(); x += gridStep) {
            painter.drawLine(QPointF(x, canvas.top()), QPointF(x, canvas.bottom()));
        }
        for (qreal y = canvas.top() + gridStep; y < canvas.bottom(); y += gridStep) {
            painter.drawLine(QPointF(canvas.left(), y), QPointF(canvas.right(), y));
        }
        painter.setPen(QColor(QStringLiteral("#52606d")));
        QFont placeholderFont = painter.font();
        placeholderFont.setPointSize(12);
        painter.setFont(placeholderFont);
        painter.drawText(canvas.adjusted(24, 24, -24, -24),
                         Qt::AlignCenter | Qt::TextWordWrap,
                         placeholderText_);
        painter.restore();
        return;
    }

    painter.drawImage(imageTargetRect(), image_);

    const QRectF roiRect = roiDragging_
        ? roiDragWidgetRect_
        : imageRectToWidgetRect(selectedImageRoi_);
    if (!roiRect.isEmpty()) {
        QPen pen(QColor(QStringLiteral("#e11d48")));
        pen.setWidth(2);
        painter.setPen(pen);
        painter.setBrush(QColor(225, 29, 72, 40));
        painter.drawRect(roiRect);
    }
    painter.restore();
}

void ImageView::wheelEvent(QWheelEvent* event)
{
    const double factor = event->angleDelta().y() > 0 ? 1.15 : 1.0 / 1.15;
    zoomFactor_ = std::max(0.2, std::min(12.0, zoomFactor_ * factor));
    update();
    event->accept();
}

void ImageView::mousePressEvent(QMouseEvent* event)
{
    if (image_.isNull() || event->button() != Qt::LeftButton) {
        return;
    }

    if (roiSelectionEnabled_) {
        const QRectF visibleRect = visibleImageRect();
        if (!visibleRect.contains(event->localPos())) {
            return;
        }
        roiDragging_ = true;
        roiDragStart_ = event->localPos();
        roiDragWidgetRect_ = QRectF(roiDragStart_, roiDragStart_);
        roiAtDragStart_ = selectedImageRoi_;
        selectedImageRoi_ = QRect();
        update();
        event->accept();
        return;
    }

    if (!image_.isNull()) {
        dragging_ = true;
        dragStart_ = event->pos();
        panAtDragStart_ = panOffset_;
        setCursor(Qt::ClosedHandCursor);
        event->accept();
    }
}

void ImageView::mouseMoveEvent(QMouseEvent* event)
{
    if (roiDragging_) {
        roiDragWidgetRect_ = QRectF(
            roiDragStart_, clampToVisibleImage(event->localPos())).normalized();
        update();
        event->accept();
        return;
    }

    if (dragging_) {
        panOffset_ = panAtDragStart_ + event->pos() - dragStart_;
        update();
        event->accept();
    }
}

void ImageView::mouseReleaseEvent(QMouseEvent* event)
{
    if (roiDragging_ && event->button() == Qt::LeftButton) {
        roiDragging_ = false;
        if (roiDragWidgetRect_.width() < 4.0 || roiDragWidgetRect_.height() < 4.0) {
            selectedImageRoi_ = roiAtDragStart_;
        } else {
            selectedImageRoi_ = widgetRectToImageRect(roiDragWidgetRect_);
        }
        roiAtDragStart_ = QRect();
        roiDragWidgetRect_ = QRectF();
        update();
        event->accept();
        if (selectedImageRoi_.isValid()) {
            emit roiSelected(selectedImageRoi_);
        }
        return;
    }

    if (dragging_ && event->button() == Qt::LeftButton) {
        dragging_ = false;
        setCursor(roiSelectionEnabled_ ? Qt::CrossCursor : Qt::ArrowCursor);
        event->accept();
    }
}

QRectF ImageView::imageTargetRect() const
{
    if (image_.isNull()) {
        return QRectF();
    }

    const QRectF canvas = canvasRect();
    QSizeF targetSize = image_.size();
    targetSize.scale(canvas.size(), Qt::KeepAspectRatio);
    targetSize *= zoomFactor_;
    const QPointF topLeft(canvas.center().x() - targetSize.width() / 2.0 + panOffset_.x(),
                          canvas.center().y() - targetSize.height() / 2.0 + panOffset_.y());
    return QRectF(topLeft, targetSize);
}

QRectF ImageView::visibleImageRect() const
{
    return imageTargetRect().intersected(canvasRect());
}

QPointF ImageView::clampToVisibleImage(const QPointF& point) const
{
    const QRectF visibleRect = visibleImageRect();
    return QPointF(std::max(visibleRect.left(), std::min(point.x(), visibleRect.right())),
                   std::max(visibleRect.top(), std::min(point.y(), visibleRect.bottom())));
}

QRect ImageView::widgetRectToImageRect(const QRectF& rect) const
{
    const QRectF target = imageTargetRect();
    if (image_.isNull() || target.isEmpty() || rect.isEmpty()) {
        return QRect();
    }

    const QRectF normalized = rect.normalized().intersected(target);
    const int left = std::max(0, std::min(image_.width(), static_cast<int>(std::floor(
        (normalized.left() - target.left()) * image_.width() / target.width()))));
    const int top = std::max(0, std::min(image_.height(), static_cast<int>(std::floor(
        (normalized.top() - target.top()) * image_.height() / target.height()))));
    const int right = std::max(0, std::min(image_.width(), static_cast<int>(std::ceil(
        (normalized.right() - target.left()) * image_.width() / target.width()))));
    const int bottom = std::max(0, std::min(image_.height(), static_cast<int>(std::ceil(
        (normalized.bottom() - target.top()) * image_.height() / target.height()))));
    return QRect(left, top, right - left, bottom - top);
}

QRectF ImageView::imageRectToWidgetRect(const QRect& rect) const
{
    const QRectF target = imageTargetRect();
    if (image_.isNull() || target.isEmpty() || !rect.isValid()) {
        return QRectF();
    }

    const qreal xScale = target.width() / image_.width();
    const qreal yScale = target.height() / image_.height();
    return QRectF(target.left() + rect.x() * xScale,
                  target.top() + rect.y() * yScale,
                  rect.width() * xScale,
                  rect.height() * yScale);
}

QRectF ImageView::canvasRect() const
{
    constexpr qreal aspectRatio = 4.0 / 3.0;
    qreal canvasWidth = width();
    qreal canvasHeight = height();

    if (canvasWidth / canvasHeight > aspectRatio) {
        canvasWidth = canvasHeight * aspectRatio;
    } else {
        canvasHeight = canvasWidth / aspectRatio;
    }

    return QRectF((width() - canvasWidth) / 2.0,
                  (height() - canvasHeight) / 2.0,
                  canvasWidth,
                  canvasHeight);
}
