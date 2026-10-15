#ifndef DISPARITYPLANEEDITOR_H
#define DISPARITYPLANEEDITOR_H

#include "disparityplanematching.h"
#include <QCheckBox>
#include <QComboBox>
#include <QDoubleSpinBox>
#include <QFormLayout>
#include <QGroupBox>
#include <QHBoxLayout>
#include <QLabel>
#include <QSpinBox>
#include <functional>
#include <utility>

// Shared by measurement, residual evaluation and automatic-tuning snapshots.
class DisparityPlaneEditor : public QGroupBox {
public:
    explicit DisparityPlaneEditor(QWidget* parent = nullptr)
        : QGroupBox(QStringLiteral("邻域视差平面联合匹配"), parent) {
        setObjectName(QStringLiteral("disparityPlaneEditor"));
        auto* form = new QFormLayout(this);
        form->setRowWrapPolicy(QFormLayout::WrapLongRows);
        form->setFieldGrowthPolicy(QFormLayout::AllNonFixedFieldsGrow);
        window_ = new QSpinBox(this); window_->setObjectName("jointWindowSize");
        window_->setRange(5, 11); window_->setSingleStep(2); window_->setValue(7);
        window_->setSuffix(QStringLiteral(" × 7 px"));
        window_->setToolTip(QStringLiteral("左侧原图整数窗口；视差平面定义在矫正坐标中。较大窗口可抑制随机波动，但可能削弱曲面细节。"));
        form->addRow(QStringLiteral("邻域窗口"), window_);
        minimum_ = new QSpinBox(this); minimum_->setObjectName("jointMinimumSupport");
        minimum_->setRange(9, 49); minimum_->setValue(25);
        form->addRow(QStringLiteral("最少有效邻点"), minimum_);
        sigma_ = spin("jointSpatialSigma", .1, 10, 2, 2);
        sigma_->setSuffix(QStringLiteral(" px"));
        form->addRow(QStringLiteral("高斯窗 σ"), sigma_);
        interpolation_ = new QComboBox(this); interpolation_->setObjectName("jointInterpolation");
        interpolation_->addItem(QStringLiteral("双线性"), int(PhaseInterpolation::Bilinear));
        interpolation_->addItem(QStringLiteral("双三次（Keys）"), int(PhaseInterpolation::Bicubic));
        interpolation_->setToolTip(QStringLiteral("插值右侧连续投影坐标。双三次使用4×4支撑，可能在深度边缘过冲。"));
        form->addRow(QStringLiteral("右侧插值"), interpolation_);
        huber_ = new QCheckBox(QStringLiteral("启用 Huber 稳健代价"), this);
        huber_->setObjectName("jointHuberEnabled"); huber_->setChecked(true);
        huber_->setToolTip(QStringLiteral("小残差平方、大残差线性，降低异常观测影响；关闭后使用高斯加权平方误差。"));
        form->addRow(huber_);
        delta_ = spin("jointHuberDelta", .01, 100, 1.5, 3);
        delta_->setToolTip(QStringLiteral("作用于左右投影坐标差除以X/Y残差尺度后的归一化残差。"));
        form->addRow(QStringLiteral("Huber 门限 δ"), delta_);
        auto* scales = new QWidget(this); auto* row = new QHBoxLayout(scales);
        row->setContentsMargins(0, 0, 0, 0);
        row->addWidget(new QLabel(QStringLiteral("X"), scales));
        scale_[0] = spin("jointResidualScaleX", .0001, 10000, 1, 4); row->addWidget(scale_[0]);
        scaleYLabel_ = new QLabel(QStringLiteral("Y"), scales); row->addWidget(scaleYLabel_);
        scale_[1] = spin("jointResidualScaleY", .0001, 10000, 1, 4); row->addWidget(scale_[1]);
        scales->setToolTip(QStringLiteral("归一化残差的分母，单位为投影像素；默认1表示不缩放，可按测量噪声设置。较大尺度会降低该方向影响。"));
        form->addRow(QStringLiteral("残差尺度（投影px）"), scales);
        iterations_ = new QSpinBox(this); iterations_->setObjectName("jointMaximumIterations");
        iterations_->setRange(1, 50); iterations_->setValue(20);
        form->addRow(QStringLiteral("LM 最大迭代"), iterations_);
        offset_ = spin("jointMaximumCenterOffset", .05, 3, 1, 2);
        offset_->setSuffix(QStringLiteral(" px"));
        offset_->setToolTip(QStringLiteral("右侧中心相对整数粗匹配点的原图X/Y每轴最大偏移。失败回退沿极线方法，再保留整数候选。"));
        form->addRow(QStringLiteral("中心最大偏移"), offset_);
        connect(window_, qOverload<int>(&QSpinBox::valueChanged), this, [this](int n) {
            if (n % 2 == 0) { window_->setValue(n + 1); return; }
            window_->setSuffix(QStringLiteral(" × %1 px").arg(n));
            minimum_->setMaximum(n * n); changed();
        });
        connect(minimum_, qOverload<int>(&QSpinBox::valueChanged), this, [this](int) { changed(); });
        connect(iterations_, qOverload<int>(&QSpinBox::valueChanged), this, [this](int) { changed(); });
        connect(interpolation_, qOverload<int>(&QComboBox::currentIndexChanged), this, [this](int) { changed(); });
        connect(huber_, &QCheckBox::toggled, this, [this](bool) { updateEnabled(); changed(); });
        for (auto* s : {sigma_, delta_, scale_[0], scale_[1], offset_})
            connect(s, qOverload<double>(&QDoubleSpinBox::valueChanged), this, [this](double) { changed(); });
        setActive(false);
    }
    DisparityPlaneOptions options() const {
        DisparityPlaneOptions o;
        o.windowSize = window_->value(); o.minimumSupport = minimum_->value();
        o.spatialSigmaPixels = sigma_->value(); o.interpolation = PhaseInterpolation(interpolation_->currentData().toInt());
        o.enableHuber = huber_->isChecked(); o.huberDelta = delta_->value();
        for (int c = 0; c < 2; ++c) o.residualScale[c] = scale_[c]->value();
        o.maximumIterations = iterations_->value(); o.maximumCenterOffsetPixels = offset_->value();
        return o;
    }
    QString description() const {
        const auto o = options();
        return QStringLiteral("窗口%1×%1 / 最少%2点 / 高斯σ=%3 px / %4 / Huber=%5 / X尺度=%6、Y尺度=%7投影px / LM最多%8次 / 每轴偏移≤%9 px")
            .arg(o.windowSize).arg(o.minimumSupport).arg(o.spatialSigmaPixels).arg(interpolation_->currentText())
            .arg(o.enableHuber ? QString::number(o.huberDelta) : QStringLiteral("关闭"))
            .arg(o.residualScale[0]).arg(o.residualScale[1]).arg(o.maximumIterations).arg(o.maximumCenterOffsetPixels);
    }
    void onChanged(std::function<void()> callback) { callback_ = std::move(callback); }
    void setActive(bool active) { active_ = active; setVisible(active); updateEnabled(); }
    void setBusy(bool busy) { busy_ = busy; updateEnabled(); }
    void setDual(bool dual) { dual_ = dual; updateEnabled(); }
private:
    QDoubleSpinBox* spin(const char* name, double min, double max, double value, int decimals) {
        auto* s = new QDoubleSpinBox(this); s->setObjectName(QString::fromLatin1(name));
        s->setDecimals(decimals); s->setRange(min, max); s->setValue(value); return s;
    }
    void changed() { if (callback_) callback_(); }
    void updateEnabled() {
        setEnabled(active_ && !busy_);
        delta_->setEnabled(active_ && !busy_ && huber_->isChecked());
        scale_[1]->setEnabled(active_ && !busy_ && dual_);
        scaleYLabel_->setEnabled(active_ && !busy_ && dual_);
    }
    QSpinBox *window_ = nullptr, *minimum_ = nullptr, *iterations_ = nullptr;
    QDoubleSpinBox *sigma_ = nullptr, *delta_ = nullptr, *scale_[2]{}, *offset_ = nullptr;
    QComboBox* interpolation_ = nullptr;
    QCheckBox* huber_ = nullptr;
    QLabel* scaleYLabel_ = nullptr;
    std::function<void()> callback_;
    bool active_ = false, busy_ = false, dual_ = false;
};
#endif
