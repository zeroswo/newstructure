#ifndef RESPONSIVEPANELS_H
#define RESPONSIVEPANELS_H

#include <QBoxLayout>
#include <QEvent>
#include <QScrollArea>
#include <QTimer>
#include <QWidget>

#include <algorithm>

// Use the viewport width, not the scrollable content width: the latter can
// remain wide because of its old horizontal layout's minimum size.
class ResponsivePanels : public QWidget
{
public:
    explicit ResponsivePanels(QScrollArea* scrollArea, QWidget* parent)
        : QWidget(parent), viewport_(scrollArea->viewport()),
          layout_(new QBoxLayout(QBoxLayout::TopToBottom, this))
    {
        layout_->setContentsMargins(0, 0, 0, 0);
        layout_->setSpacing(12);
        viewport_->installEventFilter(this);
    }

    void setPanels(QWidget* controls, QWidget* preview,
                   QBoxLayout* directionLayout = nullptr)
    {
        controls_ = controls;
        preview_ = preview;
        directionLayout_ = directionLayout;
        layout_->addWidget(controls_);
        layout_->addWidget(preview_);
        updateLayout();
    }

protected:
    bool eventFilter(QObject* watched, QEvent* event) override
    {
        if (watched == viewport_ &&
            (event->type() == QEvent::Resize || event->type() == QEvent::Show)) {
            // Let QScrollArea finish updating its viewport before reflowing.
            QTimer::singleShot(0, this, [this]() { updateLayout(); });
        }
        return QWidget::eventFilter(watched, event);
    }

private:
    void updateLayout()
    {
        if (!controls_ || !preview_) {
            return;
        }
        const int width = viewport_->width();
        if (auto* canvas = preview_->findChild<QWidget*>(QStringLiteral("previewCanvas"))) {
            // Avoid a desktop-sized preview pushing the image itself below
            // the laptop viewport. The canvas still draws at a 4:3 ratio.
            canvas->setFixedHeight(qBound(240, viewport_->height() - 460, 480));
        }
        if (directionLayout_) {
            directionLayout_->setDirection(width >= 1450
                ? QBoxLayout::LeftToRight : QBoxLayout::TopToBottom);
        }
        const int requiredWidth = std::max(1000,
            controls_->minimumSizeHint().width()
                + preview_->minimumSizeHint().width() + 48);
        const bool horizontal = width >= requiredWidth;
        const auto direction = horizontal
            ? QBoxLayout::LeftToRight : QBoxLayout::TopToBottom;
        if (layout_->direction() != direction) {
            layout_->setDirection(direction);
            layout_->removeWidget(controls_);
            layout_->removeWidget(preview_);
            // Keep parameters first and the data/preview/actions column second.
            layout_->addWidget(controls_);
            layout_->addWidget(preview_);
        }
        layout_->setStretch(0, horizontal ? 1 : 0);
        layout_->setStretch(1, horizontal ? 1 : 0);
        layout_->setAlignment(controls_, Qt::AlignTop);
        layout_->setAlignment(preview_, Qt::AlignTop);
    }

    QWidget* viewport_;
    QBoxLayout* layout_;
    QWidget* controls_ = nullptr;
    QWidget* preview_ = nullptr;
    QBoxLayout* directionLayout_ = nullptr;
};

#endif // RESPONSIVEPANELS_H
