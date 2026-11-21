#ifndef REFRACTIVEOPTIMIZATIONEDITOR_H
#define REFRACTIVEOPTIMIZATIONEDITOR_H

#include "weightedplanefit.h"
#include <QCheckBox>
#include <QDoubleSpinBox>
#include <QFormLayout>
#include <QGroupBox>
#include <QSpinBox>
#include <functional>
#include <array>

inline QString refractiveDiagnosticDescription(const std::array<std::uint32_t, kRefractiveDiagnosticCount>& d)
{
    return QStringLiteral("粗匹配候选 %1，输出 %2 个点（粗匹配 %3，射线亚像素 %4，对称亚像素 %5），无有效三维点 %6。")
        .arg(d[0]).arg(d[9]).arg(d[9]-d[3]).arg(d[3]-d[6]).arg(d[6]).arg(d[0]-d[9])
        + QStringLiteral("\n多候选复核 %1 点，替换首选 %2 点，其中找回原本无有效解的 %3 点。")
              .arg(d[kCoarseCandidateRetries]).arg(d[kCoarseCandidateReplacements]).arg(d[kCoarseCandidateRescues])
        + QStringLiteral("\n求解失败次数　距离无效 %1，初值无法采样 %2，差分无效 %3，退化 %4，线性求解失败 %5，阻尼超限 %6，迭代超限 %7。")
              .arg(d[10]).arg(d[11]).arg(d[12]).arg(d[13]).arg(d[14]).arg(d[15]).arg(d[16]);
}

class RefractiveOptimizationEditor : public QGroupBox
{
public:
    explicit RefractiveOptimizationEditor(QWidget* parent = nullptr)
        : QGroupBox(QStringLiteral("往返检查与折射优化"), parent)
    {
        auto* form = new QFormLayout(this);
        form->setRowWrapPolicy(QFormLayout::WrapLongRows);
        const RefractiveOptimizationOptions defaults;
        alternatives_ = new QCheckBox(QStringLiteral("启用多候选粗匹配"), this);
        alternatives_->setObjectName(QStringLiteral("refractiveCoarseAlternatives"));
        alternatives_->setChecked(defaults.tryCoarseAlternatives);
        alternatives_->setToolTip(QStringLiteral("复核可疑首选，最多尝试 3 个位于不同右图位置的备选。"));
        form->addRow(alternatives_);
        reciprocal_ = new QCheckBox(QStringLiteral("启用粗匹配往返检查"), this);
        reciprocal_->setObjectName(QStringLiteral("refractiveReciprocalCheck"));
        form->addRow(reciprocal_);
        radius_ = new QSpinBox(this); radius_->setRange(1, 2); radius_->setValue(1);
        radius_->setObjectName(QStringLiteral("refractiveReciprocalRadius"));
        radius_->setToolTip(QStringLiteral("半径 1 允许原像素和八邻域，半径 2 允许 5×5 窗口。"));
        form->addRow(QStringLiteral("往返邻域半径 / 相机px"), radius_);
        iterations_ = new QSpinBox(this); iterations_->setRange(1, 200); iterations_->setValue(RefractiveOptimizationOptions{}.maximumIterations);
        iterations_->setObjectName(QStringLiteral("refractiveMaximumIterations"));
        form->addRow(QStringLiteral("最大迭代次数"), iterations_);
        damping_ = add(form, "initialDamping", QStringLiteral("LM初始阻尼"), defaults.initialDamping, 1e-9, 1e6, 9);
        difference_ = add(form, "differenceStep", QStringLiteral("数值差分步长 / T单位"), defaults.differenceStep, 1e-6, 10, 6);
        step_ = add(form, "maximumStep", QStringLiteral("最大单步 / T单位"), defaults.maximumStep, 1e-5, 100, 5);
        tolerance_ = add(form, "stepTolerance", QStringLiteral("收敛步长 / T单位"), defaults.stepTolerance, 1e-8, 1, 8);
        initialRadius_ = add(form, "initialSearchRadius", QStringLiteral("初值搜索半径 / T单位"), defaults.initialSearchRadius, .001, 100, 3);
        initialSamples_ = new QSpinBox(this); initialSamples_->setRange(1, 101); initialSamples_->setValue(defaults.initialSearchSamples);
        initialSamples_->setObjectName(QStringLiteral("initialSearchSamples"));
        form->addRow(QStringLiteral("初值搜索采样数"), initialSamples_);
        setToolTip(QStringLiteral("T 的单位来自标定平移，通常为 mm。"
            "先沿左折射射线优化距离，再用两个整数匹配点的平均编码做对称三维优化。"
            "细化失败时保留上一阶段的有效点。"));
        connect(reciprocal_, &QCheckBox::toggled, this, [this] { changed(); });
        connect(alternatives_, &QCheckBox::toggled, this, [this] { changed(); });
        connect(radius_, qOverload<int>(&QSpinBox::valueChanged), this, [this] { changed(); });
        connect(iterations_, qOverload<int>(&QSpinBox::valueChanged), this, [this] { changed(); });
        connect(initialSamples_, qOverload<int>(&QSpinBox::valueChanged), this, [this] { changed(); });
        setMethod(SubpixelRefinementMethod::CentralDifference);
    }
    std::function<void()> onChanged;
    void setMethod(SubpixelRefinementMethod method)
    {
        method_ = method;
        const bool staged = method == SubpixelRefinementMethod::SymmetricRefractedLM;
        alternatives_->setEnabled(staged);
        radius_->setEnabled(reciprocal_->isChecked());
        for (auto* box : {damping_, difference_, step_, tolerance_, initialRadius_})
            box->setEnabled(staged);
        iterations_->setEnabled(staged);
        initialSamples_->setEnabled(staged);
    }
    RefractiveOptimizationOptions options() const
    {
        RefractiveOptimizationOptions o;
        o.tryCoarseAlternatives = alternatives_->isChecked();
        o.reciprocalCheck = reciprocal_->isChecked(); o.reciprocalRadiusPixels = radius_->value();
        o.maximumIterations = iterations_->value(); o.initialDamping = damping_->value();
        o.differenceStep = difference_->value(); o.maximumStep = step_->value();
        o.stepTolerance = tolerance_->value();
        o.initialSearchRadius = initialRadius_->value(); o.initialSearchSamples = initialSamples_->value();
        return o;
    }
    void setOptions(const RefractiveOptimizationOptions& options)
    {
        alternatives_->setChecked(options.tryCoarseAlternatives);
        reciprocal_->setChecked(options.reciprocalCheck);
        radius_->setValue(options.reciprocalRadiusPixels);
        iterations_->setValue(options.maximumIterations);
        damping_->setValue(options.initialDamping);
        difference_->setValue(options.differenceStep);
        step_->setValue(options.maximumStep);
        tolerance_->setValue(options.stepTolerance);
        initialRadius_->setValue(options.initialSearchRadius);
        initialSamples_->setValue(options.initialSearchSamples);
    }
    QString description() const
    {
        const auto o = options();
        QString description = o.reciprocalCheck
            ? QStringLiteral("往返检查已开启，半径=%1").arg(o.reciprocalRadiusPixels)
            : QStringLiteral("往返检查已关闭");
        if (method_ == SubpixelRefinementMethod::SymmetricRefractedLM) {
            description += o.tryCoarseAlternatives ? QStringLiteral("。多候选粗匹配已开启")
                                                    : QStringLiteral("。多候选粗匹配已关闭");
            description += QStringLiteral("。每阶段迭代=%1，阻尼=%2，差分=%3，单步=%4，收敛步长=%5，初值搜索半径=%6，采样=%7")
                .arg(o.maximumIterations).arg(o.initialDamping).arg(o.differenceStep)
                .arg(o.maximumStep).arg(o.stepTolerance).arg(o.initialSearchRadius).arg(o.initialSearchSamples);
        }
        return description;
    }
private:
    void changed() { setMethod(method_); if (onChanged) onChanged(); }
    QDoubleSpinBox* add(QFormLayout* form, const char* name, const QString& label,
                       double value, double low, double high, int decimals)
    {
        auto* box = new QDoubleSpinBox(this); box->setDecimals(decimals); box->setRange(low, high);
        box->setValue(value); box->setObjectName(QString::fromLatin1(name));
        form->addRow(label, box);
        connect(box, qOverload<double>(&QDoubleSpinBox::valueChanged), this, [this] { changed(); });
        return box;
    }
    QCheckBox* reciprocal_;
    QCheckBox* alternatives_;
    QSpinBox *radius_, *iterations_, *initialSamples_;
    QDoubleSpinBox *damping_, *difference_, *step_, *tolerance_, *initialRadius_;
    SubpixelRefinementMethod method_ = SubpixelRefinementMethod::CentralDifference;
};
#endif
