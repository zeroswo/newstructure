#ifndef MEASUREMENTPARAMETERSTACK_H
#define MEASUREMENTPARAMETERSTACK_H

#include <QLayout>
#include <QStackedWidget>
#include <QTimer>

// Size the parameter column to its selected page, rather than reserving space
// for every hidden enhancement/diagnostic editor.
class MeasurementParameterStack : public QStackedWidget
{
public:
    explicit MeasurementParameterStack(QWidget* parent) : QStackedWidget(parent)
    {
        layout()->setSizeConstraint(QLayout::SetNoConstraint);
        connect(this, &QStackedWidget::currentChanged, this, [this](int) { scheduleSizeUpdate(); });
    }
    QSize sizeHint() const override
    {
        return currentWidget() ? currentWidget()->sizeHint() : QStackedWidget::sizeHint();
    }
    QSize minimumSizeHint() const override
    {
        return currentWidget() ? currentWidget()->minimumSizeHint() : QStackedWidget::minimumSizeHint();
    }
protected:
    bool event(QEvent* event) override
    {
        const bool result = QStackedWidget::event(event);
        if (event->type() == QEvent::LayoutRequest || event->type() == QEvent::Resize)
            scheduleSizeUpdate();
        return result;
    }
private:
    void scheduleSizeUpdate()
    {
        if (sizeUpdatePending_) return;
        sizeUpdatePending_ = true;
        QTimer::singleShot(0, this, [this]() {
            sizeUpdatePending_ = false;
            if (!currentWidget()) return;
            int height = currentWidget()->sizeHint().height();
            if (auto* pageLayout = currentWidget()->layout())
                if (pageLayout->hasHeightForWidth())
                    height = qMax(height, pageLayout->totalHeightForWidth(width()));
            if (minimumHeight() != height || maximumHeight() != height)
                setFixedHeight(height);
            updateGeometry();
        });
    }
    bool sizeUpdatePending_ = false;
};

#endif // MEASUREMENTPARAMETERSTACK_H
