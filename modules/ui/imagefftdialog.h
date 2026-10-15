#ifndef IMAGEFFTDIALOG_H
#define IMAGEFFTDIALOG_H

#include "imagefftanalysis.h"
#include <QApplication>
#include <QCheckBox>
#include <QDialog>
#include <QDialogButtonBox>
#include <QFileDialog>
#include <QHBoxLayout>
#include <QLabel>
#include <QKeyEvent>
#include <QLocale>
#include <QMouseEvent>
#include <QPainter>
#include <QPainterPath>
#include <QPointer>
#include <QPushButton>
#include <QSaveFile>
#include <QScreen>
#include <QThread>
#include <QVBoxLayout>
#include <memory>

class ImageFftPlot : public QWidget
{
public:
    explicit ImageFftPlot(QString axis, QWidget* parent) : QWidget(parent), axis_(std::move(axis))
    {
        setMinimumSize(320, 155);
        setMouseTracking(true);
        setFocusPolicy(Qt::StrongFocus);
        setAccessibleName(QStringLiteral("%1 方向频谱").arg(axis_));
        setToolTip(QStringLiteral("移动鼠标查看频率与功率；也可聚焦后用左右方向键逐频率格查看"));
        setSizePolicy(QSizePolicy::Expanding, QSizePolicy::Expanding);
    }
    void setSpectrum(image_fft::AxisSpectrum spectrum, double reference, bool logarithmic)
    {
        spectrum_ = std::move(spectrum); reference_ = reference; logarithmic_ = logarithmic;
        hover_ = -1; update();
    }
protected:
    void paintEvent(QPaintEvent*) override
    {
        QPainter painter(this);
        painter.setRenderHint(QPainter::Antialiasing);
        painter.fillRect(rect(), palette().base());
        if (hasFocus()) {
            painter.setPen(QPen(palette().highlight().color(), 1, Qt::DashLine));
            painter.drawRect(rect().adjusted(1,1,-2,-2));
        }
        const QRectF area = plotArea();
        if (area.width() <= 0 || area.height() <= 0) return;
        painter.setPen(palette().text().color());
        painter.drawText(QRectF(8, 4, width() - 16, 24), Qt::AlignCenter,
                         QStringLiteral("%1 方向频谱").arg(axis_));
        for (int i = 0; i <= 4; ++i) {
            const double frequency = -.5 + .25 * i;
            const double x = area.left() + area.width() * i / 4;
            painter.setPen(palette().mid().color());
            painter.drawLine(QPointF(x, area.top()), QPointF(x, area.bottom()));
            painter.setPen(palette().text().color());
            painter.drawText(QRectF(x - 25, area.bottom() + 3, 50, 20), Qt::AlignCenter,
                             QString::number(frequency, 'g', 3));
            const double value = logarithmic_ ? -30.0 * i : reference_ * (1 - i / 4.0);
            const double y = area.top() + area.height() * i / 4;
            painter.setPen(palette().mid().color());
            painter.drawLine(QPointF(area.left(), y), QPointF(area.right(), y));
            painter.setPen(palette().text().color());
            painter.drawText(QRectF(2, y - 10, area.left() - 8, 20), Qt::AlignRight | Qt::AlignVCenter,
                             QString::number(value, 'g', 4));
        }
        painter.drawRect(area);
        painter.drawText(QRectF(area.left(), height() - 24, area.width(), 20), Qt::AlignCenter,
                         QStringLiteral("%1 空间频率（cycles/pixel）").arg(axis_));
        painter.save();
        painter.translate(13, area.center().y()); painter.rotate(-90);
        painter.drawText(QRectF(-area.height()/2, -10, area.height(), 20), Qt::AlignCenter,
                         logarithmic_ ? QStringLiteral("相对功率（dB）") : QStringLiteral("频率格功率（原值²）"));
        painter.restore();
        if (spectrum_.powers.empty() || reference_ <= 0) {
            painter.drawText(area, Qt::AlignCenter, spectrum_.powers.empty()
                ? QStringLiteral("正在计算…") : QStringLiteral("无非零频谱能量"));
            return;
        }
        const auto position = [&](int i) {
            const double value = logarithmic_ ? image_fft::relativeDb(spectrum_.powers[i], reference_)
                                              : spectrum_.powers[i];
            const double fraction = logarithmic_ ? -value / 120 : 1 - value / reference_;
            return QPointF(area.left() + (spectrum_.frequencies[i] + .5) * area.width(),
                           area.top() + std::clamp(fraction, 0.0, 1.0) * area.height());
        };
        painter.save(); painter.setClipRect(area.adjusted(-1, -1, 1, 1));
        QPainterPath path;
        path.moveTo(position(0));
        for (int i = 1; i < int(spectrum_.powers.size()); ++i) path.lineTo(position(i));
        painter.setPen(QPen(palette().highlight().color(), 1.5)); painter.drawPath(path);
        if (hover_ >= 0) {
            const QPointF point = position(hover_);
            painter.setPen(QPen(palette().text().color(), 1, Qt::DashLine));
            painter.drawLine(QPointF(point.x(), area.top()), QPointF(point.x(), area.bottom()));
            painter.drawEllipse(point, 3, 3);
        }
        painter.restore();
        if (hover_ >= 0) {
            painter.setPen(palette().text().color());
            painter.drawText(QRectF(area.left() + 5, area.top() + 5, area.width() - 10, 20), Qt::AlignLeft,
                QStringLiteral("f=%1  功率=%2  %3 dB")
                    .arg(spectrum_.frequencies[hover_], 0, 'g', 7)
                    .arg(spectrum_.powers[hover_], 0, 'g', 6)
                    .arg(image_fft::relativeDb(spectrum_.powers[hover_], reference_), 0, 'f', 2));
        }
    }
    void mouseMoveEvent(QMouseEvent* event) override
    {
        const QRectF area = plotArea();
        hover_ = -1;
        if (area.contains(event->pos()) && !spectrum_.powers.empty()) {
            const double f = (event->pos().x() - area.left()) / area.width() - .5;
            const auto it = std::lower_bound(spectrum_.frequencies.begin(), spectrum_.frequencies.end(), f);
            int index = int(it - spectrum_.frequencies.begin());
            if (index == int(spectrum_.powers.size())) --index;
            if (index > 0 && std::abs(spectrum_.frequencies[index-1] - f) < std::abs(spectrum_.frequencies[index] - f)) --index;
            hover_ = index;
        }
        update();
    }
    void leaveEvent(QEvent*) override { hover_ = -1; update(); }
    void keyPressEvent(QKeyEvent* event) override
    {
        if (!spectrum_.powers.empty() && (event->key() == Qt::Key_Left || event->key() == Qt::Key_Right)) {
            if (hover_ < 0) hover_ = int(spectrum_.powers.size()) / 2;
            else hover_ = std::clamp(hover_ + (event->key() == Qt::Key_Left ? -1 : 1),
                                    0, int(spectrum_.powers.size()) - 1);
            update(); event->accept(); return;
        }
        QWidget::keyPressEvent(event);
    }
private:
    QRectF plotArea() const { return QRectF(92, 32, width() - 114, height() - 87); }
    QString axis_;
    image_fft::AxisSpectrum spectrum_;
    double reference_ = 0;
    bool logarithmic_ = true;
    int hover_ = -1;
};

class ImageFftDialog : public QDialog
{
public:
    ImageFftDialog(cv::Mat input, QString source, QRect roi, QString note, QWidget* parent)
        : QDialog(parent), input_(std::move(input)), source_(std::move(source)), roi_(roi)
    {
        setObjectName(QStringLiteral("imageFftDialog"));
        setAttribute(Qt::WA_DeleteOnClose);
        setWindowTitle(QStringLiteral("当前图像二维 FFT · X/Y 方向频谱"));
        auto* layout = new QVBoxLayout(this);
        auto* description = new QLabel(QStringLiteral("%1 · 区域 (%2, %3)，%4 × %5 px\n%6")
            .arg(source_).arg(roi.x()).arg(roi.y()).arg(roi.width()).arg(roi.height()).arg(note), this);
        description->setWordWrap(true); layout->addWidget(description);
        auto* controls = new QHBoxLayout;
        mean_ = new QCheckBox(QStringLiteral("去均值"), this);
        mean_->setObjectName(QStringLiteral("fftRemoveMean")); mean_->setChecked(true);
        hann_ = new QCheckBox(QStringLiteral("Hann 窗"), this);
        hann_->setObjectName(QStringLiteral("fftHannWindow")); hann_->setChecked(true);
        logarithmic_ = new QCheckBox(QStringLiteral("对数功率（dB）"), this);
        logarithmic_->setObjectName(QStringLiteral("fftLogarithmic")); logarithmic_->setChecked(true);
        for (auto* box : {mean_, hann_, logarithmic_}) controls->addWidget(box);
        controls->addStretch(); layout->addLayout(controls);
        status_ = new QLabel(this); status_->setObjectName(QStringLiteral("fftStatus"));
        status_->setWordWrap(true); layout->addWidget(status_);
        xPlot_ = new ImageFftPlot(QStringLiteral("X"), this);
        xPlot_->setObjectName(QStringLiteral("fftXPlot"));
        yPlot_ = new ImageFftPlot(QStringLiteral("Y"), this);
        yPlot_->setObjectName(QStringLiteral("fftYPlot"));
        layout->addWidget(xPlot_, 1); layout->addWidget(yPlot_, 1);
        auto* buttons = new QDialogButtonBox(QDialogButtonBox::Close, this);
        buttons->button(QDialogButtonBox::Close)->setText(QStringLiteral("关闭"));
        save_ = buttons->addButton(QStringLiteral("导出频谱 CSV"), QDialogButtonBox::ActionRole);
        save_->setObjectName(QStringLiteral("fftExportCsv")); save_->setEnabled(false);
        layout->addWidget(buttons);
        connect(buttons, &QDialogButtonBox::rejected, this, &QDialog::close);
        connect(mean_, &QCheckBox::toggled, this, [this] { recompute(); });
        connect(hann_, &QCheckBox::toggled, this, [this] { recompute(); });
        connect(logarithmic_, &QCheckBox::toggled, this, [this] { updatePlots(); });
        connect(save_, &QPushButton::clicked, this, [this] {
            const QString path = QFileDialog::getSaveFileName(this, QStringLiteral("导出 X/Y 频谱"),
                QStringLiteral("image_fft.csv"), QStringLiteral("CSV (*.csv)"));
            if (!path.isEmpty() && !saveCsv(path)) status_->setText(QStringLiteral("保存频谱失败：%1").arg(path));
        });
        const QRect available = QApplication::primaryScreen() ? QApplication::primaryScreen()->availableGeometry() : QRect(0,0,1200,900);
        resize(std::min(1000, available.width() * 9 / 10), std::min(820, available.height() * 9 / 10));
        recompute();
    }
    ~ImageFftDialog() override
    {
        if (worker_ && worker_->isRunning()) worker_->wait();
    }
    const image_fft::Result& result() const { return result_; }
    bool isBusy() const { return busy_; }
    bool saveCsv(const QString& path) const
    {
        if (busy_ || result_.width == 0) return false;
        QSaveFile file(path);
        if (!file.open(QIODevice::WriteOnly)) return false;
        QString escapedSource = source_; escapedSource.replace('"', QStringLiteral("\"\""));
        QString text = QStringLiteral("source,roi_x,roi_y,width,height,remove_mean,hann_window,axis,frequency_cycles_per_pixel,power_per_bin,relative_power_db\n");
        for (int axis = 0; axis < 2; ++axis) {
            const auto& data = axis == 0 ? result_.x : result_.y;
            for (std::size_t i = 0; i < data.powers.size(); ++i)
                text += QStringLiteral("\"%1\",%2,%3,%4,%5,%6,%7,%8,%9,%10,%11\n")
                    .arg(escapedSource).arg(roi_.x()).arg(roi_.y()).arg(result_.width).arg(result_.height)
                    .arg(mean_->isChecked() ? 1 : 0).arg(hann_->isChecked() ? 1 : 0)
                    .arg(axis == 0 ? QStringLiteral("X") : QStringLiteral("Y"))
                    .arg(data.frequencies[i], 0, 'g', 17).arg(data.powers[i], 0, 'g', 17)
                    .arg(image_fft::relativeDb(data.powers[i], result_.referencePower), 0, 'g', 17);
        }
        const QByteArray bytes = text.toUtf8();
        return file.write(bytes) == bytes.size() && file.commit();
    }
private:
    void recompute()
    {
        if (busy_) return;
        busy_ = true; mean_->setEnabled(false); hann_->setEnabled(false); save_->setEnabled(false);
        status_->setText(QStringLiteral("正在计算当前图像快照的二维 FFT…"));
        struct Work { image_fft::Result result; QString error; };
        const auto work = std::make_shared<Work>();
        const auto options = image_fft::Options{mean_->isChecked(), hann_->isChecked()};
        const cv::Mat snapshot = input_;
        auto* thread = QThread::create([snapshot, options, work] {
            try { work->result = image_fft::analyze(snapshot, options); }
            catch (const std::exception& error) { work->error = QString::fromUtf8(error.what()); }
        });
        thread->setParent(this); worker_ = thread;
        // Keep the numerical work off the GUI thread. The dialog joins any
        // outstanding transform on destruction before releasing its worker.
        connect(thread, &QThread::finished, this, [this, work] {
            busy_ = false; mean_->setEnabled(true); hann_->setEnabled(true);
            result_ = std::move(work->result);
            if (!work->error.isEmpty()) {
                status_->setText(QStringLiteral("频谱计算失败：%1").arg(work->error));
                updatePlots(); return;
            }
            const double coverage = 100.0 * result_.finiteCount / (double(result_.width) * result_.height);
            status_->setText(QStringLiteral("有效像素 %1% · X/Y 是二维功率谱沿另一轴的求和；两图共用 dB 参考。%2")
                .arg(coverage, 0, 'f', 2).arg(coverage < 100 ? QStringLiteral("无效像素作为零权重，掩膜边界也会影响频谱。") : QString()));
            save_->setEnabled(true); updatePlots();
        });
        connect(thread, &QThread::finished, thread, &QObject::deleteLater);
        thread->start();
    }
    void updatePlots()
    {
        xPlot_->setSpectrum(result_.x, result_.referencePower, logarithmic_->isChecked());
        yPlot_->setSpectrum(result_.y, result_.referencePower, logarithmic_->isChecked());
    }
    cv::Mat input_;
    QString source_;
    QRect roi_;
    image_fft::Result result_;
    bool busy_ = false;
    QPointer<QThread> worker_;
    QCheckBox *mean_, *hann_, *logarithmic_;
    QLabel* status_;
    QPushButton* save_;
    ImageFftPlot *xPlot_, *yPlot_;
};
#endif
