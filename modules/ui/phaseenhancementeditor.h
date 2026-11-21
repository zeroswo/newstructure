#ifndef PHASEENHANCEMENTEDITOR_H
#define PHASEENHANCEMENTEDITOR_H

#include "threefrequencyfourstepreconstructor.h"
#include <QCheckBox>
#include <QComboBox>
#include <QDoubleSpinBox>
#include <QFormLayout>
#include <QLabel>
#include <QSpinBox>
#include <QSignalBlocker>
#include <QStringList>
#include <QWidget>
#include <QVBoxLayout>
#include <QHBoxLayout>
#include <QPushButton>
#include <QStackedWidget>
#include <QTableWidget>
#include <QHeaderView>
#include <QScrollBar>
#include <QEvent>
#include <QFontMetrics>
#include <algorithm>
#include <functional>
#include <utility>
#include <vector>

// Both measurement and diagnostics use this editor and the same algorithm options.
class PhaseEnhancementEditor : public QWidget
{
public:
    enum class Mode { SwtOnly, Research };

    explicit PhaseEnhancementEditor(QWidget* parent = nullptr, Mode mode = Mode::Research)
        : QWidget(parent), research_(mode == Mode::Research)
    {
        const auto defaults = research_ ? PhaseEnhancementOptions{} : ThreeFrequencyFourStepOptions{}.phaseEnhancement;
        auto* outer = new QVBoxLayout(this);
        auto* swtParameters = new QWidget(this);
        if (research_) {
            auto* title = new QLabel(QStringLiteral("从上到下处理 C/S；勾选启用，选择模块参数后可上移或下移。"), this);
            title->setWordWrap(true); outer->addWidget(title);
            orderLayout_ = new QVBoxLayout; outer->addLayout(orderLayout_);
            auto* moves = new QHBoxLayout;
            up_ = new QPushButton(QStringLiteral("上移所选模块"), this); up_->setObjectName("phaseStageUp");
            down_ = new QPushButton(QStringLiteral("下移所选模块"), this); down_->setObjectName("phaseStageDown");
            moves->addWidget(up_); moves->addWidget(down_); outer->addLayout(moves);
            stack_ = new QStackedWidget(this); stack_->setObjectName("phaseStageParameters"); outer->addWidget(stack_);
            panels_[0] = swtParameters;
            for (int i = 0; i < 4; ++i) {
                if (i != 0) panels_[i] = new QWidget(stack_);
                stack_->addWidget(panels_[i]);
                forms_[i] = new QFormLayout(panels_[i]); forms_[i]->setRowWrapPolicy(QFormLayout::WrapLongRows);
            }
        } else {
            forms_[0] = new QFormLayout(swtParameters);
        }
        auto* form = forms_[0];
        form->setRowWrapPolicy(QFormLayout::WrapLongRows);
        swtEnabled_ = new QCheckBox(research_ ? QStringLiteral("小波滤波") : QStringLiteral("启用 SWT 平稳小波"), this);
        swtEnabled_->setObjectName(QStringLiteral("phaseSwtEnabled"));
        swtEnabled_->setChecked(defaults.enableSwt);
        swtEnabled_->setToolTip(QStringLiteral("直接处理原始C/S分量。可选择原生幅度或逐像素归一化；归一化模式滤后乘回输入幅度，最后统一合成相位"));

        method_ = new QComboBox(this); method_->setObjectName("phaseWaveletMethod");
        method_->addItem(QStringLiteral("SWT 平稳小波"), int(WaveletMethod::Swt));
        if (research_) {
            method_->addItem(QStringLiteral("DTCWT 双树复小波"), int(WaveletMethod::Dtcwt));
            form->addRow(QStringLiteral("小波方法"), method_);
        } else {
            method_->hide();
            outer->addWidget(swtEnabled_);
            outer->addWidget(swtParameters);
        }
        waveletStack_ = new QStackedWidget(this); form->addRow(waveletStack_);
        auto* swtPanel = new QWidget(waveletStack_); waveletStack_->addWidget(swtPanel);
        form = new QFormLayout(swtPanel); form->setContentsMargins(0,0,0,0);
        form->setRowWrapPolicy(QFormLayout::WrapLongRows);

        swtJoint_ = new QCheckBox(QStringLiteral("三频联合滤波"), this);
        swtJoint_->setObjectName(QStringLiteral("phaseSwtJointFrequencies"));
        swtJoint_->setToolTip(QStringLiteral("将同一相机、同一方向的三频C/S作为六通道：按各频率噪声标准化，同层同方向系数共用收缩系数；仍输出三张包裹相位图。关闭时逐频滤波"));
        form->addRow(swtJoint_);
        source_ = new QComboBox(this);
        source_->setObjectName(QStringLiteral("phaseSwtInputSource"));
        source_->addItem(QStringLiteral("原生 C/S（保留幅度）"), static_cast<int>(SwtInputSource::RawComponents));
        source_->addItem(QStringLiteral("归一化 C/S（滤后还原幅度）"), static_cast<int>(SwtInputSource::NormalizedComponents));
        source_->setCurrentIndex(source_->findData(static_cast<int>(defaults.swtInputSource)));
        source_->setToolTip(QStringLiteral("原生指进入SWT时带幅度的C/S。归一化时保存r=hypot(C,S)，以(C/r,S/r)滤波，结果直接乘回原r，不再次单位化。开发者C/S显示还原结果"));
        form->addRow(QStringLiteral("SWT 输入来源"), source_);
        wavelet_ = new QComboBox(this);
        wavelet_->setObjectName(QStringLiteral("phaseSwtWavelet"));
        for (const auto wavelet : {SwtWavelet::Db2, SwtWavelet::Db4, SwtWavelet::Db6, SwtWavelet::Db8,
                                  SwtWavelet::Sym2, SwtWavelet::Sym4, SwtWavelet::Sym6, SwtWavelet::Sym8})
            wavelet_->addItem(QString::fromLatin1(swtWaveletName(wavelet)), static_cast<int>(wavelet));
        wavelet_->setCurrentIndex(wavelet_->findData(static_cast<int>(defaults.swtWavelet)));
        wavelet_->setToolTip(QStringLiteral("正交db/sym滤波组，滤波器长度为4/8/12/16；镜像边界支撑随小波基和分解层数调整"));
        form->addRow(QStringLiteral("SWT 小波基"), wavelet_);
        levels_ = new QSpinBox(this);
        levels_->setObjectName(QStringLiteral("phaseSwtLevels"));
        levels_->setRange(1, kMaximumSwtLevels);
        levels_->setValue(defaults.swtLevels);
        form->addRow(QStringLiteral("SWT 分解层数"), levels_);
        strength_ = makeDouble("phaseSwtStrength", 0.0, kMaximumSwtThresholdMultiplier, defaults.swtStrength);
        strength_->setToolTip(QStringLiteral("逐频模式阈值 = α × 层权重 × MAD噪声；三频联合模式在噪声标准化后以 α × 层权重 × √3 收缩六通道系数。0为不收缩，切换模式后可重新调整强度"));
        form->addRow(QStringLiteral("SWT 去噪强度 α"), strength_);
        noiseEstimation_ = new QComboBox(this);
        noiseEstimation_->setObjectName(QStringLiteral("phaseSwtNoiseEstimation"));
        noiseEstimation_->addItem(QStringLiteral("全局估计"), static_cast<int>(SwtNoiseEstimation::Global));
        noiseEstimation_->addItem(QStringLiteral("滑窗估计"), static_cast<int>(SwtNoiseEstimation::SlidingWindow));
        noiseEstimation_->setCurrentIndex(noiseEstimation_->findData(static_cast<int>(defaults.swtNoiseEstimation)));
        noiseEstimation_->setToolTip(QStringLiteral("全局：每层估计一个噪声水平；滑窗：每层在HH细节图中逐点估计局部噪声，共同控制三个方向的收缩"));
        form->addRow(QStringLiteral("SWT 噪声估计方式"), noiseEstimation_);
        noiseWindow_ = new QSpinBox(this);
        noiseWindow_->setObjectName(QStringLiteral("phaseSwtNoiseWindowSize"));
        noiseWindow_->setRange(kMinimumSwtNoiseWindowSize, kMaximumSwtNoiseWindowSize);
        noiseWindow_->setSingleStep(2);
        noiseWindow_->setValue(defaults.swtNoiseWindowSize);
        noiseWindow_->setSuffix(QStringLiteral(" px"));
        noiseWindow_->setToolTip(QStringLiteral("HH细节图上正方形窗口的边长，使用奇数；越大估计越稳定、计算越慢，窗口内真实细节也可能影响噪声估计"));
        form->addRow(QStringLiteral("SWT 滑窗边长"), noiseWindow_);
        for (int j = 0; j < kMaximumSwtLevels; ++j) {
            const auto name = QStringLiteral("phaseSwtWeight%1").arg(j + 1).toLatin1();
            weights_[j] = makeDouble(name.constData(), 0.0, kMaximumSwtLayerWeight, defaults.swtLayerWeights[j]);
            weights_[j]->setDecimals(4);
            weights_[j]->setValue(defaults.swtLayerWeights[j]);
            weights_[j]->setToolTip(QStringLiteral("只处理LH/HL/HH，保留低频近似；0为保留该层细节"));
            form->addRow(QStringLiteral("SWT 第%1层阈值权重").arg(j + 1), weights_[j]);
        }
        connect(swtEnabled_, &QCheckBox::toggled, this,
                [this](bool) { updateControls(); changed(); });
        connect(swtJoint_, &QCheckBox::toggled, this, [this](bool) { changed(); });
        connect(levels_, qOverload<int>(&QSpinBox::valueChanged), this,
                [this](int) { updateControls(); changed(); });
        connect(noiseEstimation_, qOverload<int>(&QComboBox::currentIndexChanged), this,
                [this](int) { updateControls(); changed(); });
        for (auto* combo : {source_, wavelet_})
            connect(combo, qOverload<int>(&QComboBox::currentIndexChanged), this,
                    [this](int) { changed(); });
        connect(noiseWindow_, qOverload<int>(&QSpinBox::valueChanged), this,
                [this](int value) { if (value % 2 == 0) { noiseWindow_->setValue(value + 1); return; } changed(); });
        connect(strength_, qOverload<double>(&QDoubleSpinBox::valueChanged), this,
                [this](double) { changed(); });
        for (auto* spin : weights_)
            connect(spin, qOverload<double>(&QDoubleSpinBox::valueChanged), this,
                    [this](double) { changed(); });
        if (!research_) {
            updateControls();
            return;
        }
        buildDtcwtControls();
        form = forms_[1];
        tvEnabled_ = new QCheckBox(QStringLiteral("TV 总变分"), this);
        tvEnabled_->setObjectName(QStringLiteral("phaseTvEnabled"));
        tvEnabled_->setToolTip(QStringLiteral("TV用GPU PDHG求解，每个频率的C/S成对滤波；执行位置由上方顺序决定"));

        tvSource_ = new QComboBox(this);
        tvSource_->setObjectName(QStringLiteral("phaseTvInputSource"));
        tvSource_->addItem(QStringLiteral("原生 C/S（保留幅度）"), static_cast<int>(TvInputSource::RawComponents));
        tvSource_->addItem(QStringLiteral("归一化 C/S（滤后还原幅度）"), static_cast<int>(TvInputSource::NormalizedComponents));
        tvSource_->setCurrentIndex(tvSource_->findData(static_cast<int>(defaults.tvInputSource)));
        tvSource_->setToolTip(QStringLiteral("归一化保存进入TV时的每像素r=hypot(C,S)，滤波(C/r,S/r)后直接乘回此r，不再次单位化。原生与归一化的λ需要分别调节"));
        form->addRow(QStringLiteral("TV 输入来源"), tvSource_);
        tvStrength_ = makeDouble("phaseTvStrength", 0.0, kMaximumTvStrength, defaults.tvStrength);
        tvStrength_->setDecimals(6);
        tvStrength_->setSingleStep(0.01);
        tvStrength_->setToolTip(QStringLiteral("目标：0.5×C/S改动平方和 + λ×四分量空间梯度模长之和。λ使用所选C/S单位，不是弧度；0精确旁路。越大越平滑，也可能产生阶梯和形状偏差"));
        form->addRow(QStringLiteral("TV 去噪强度 λ"), tvStrength_);
        tvIterations_ = new QSpinBox(this);
        tvIterations_->setObjectName(QStringLiteral("phaseTvIterations"));
        tvIterations_->setRange(1, kMaximumTvIterations);
        tvIterations_->setValue(defaults.tvIterations);
        tvIterations_->setToolTip(QStringLiteral("固定PDHG迭代次数，不是自动收敛上限。每轮两个GPU核，无逐轮CPU同步；增加次数改善求解精度并增加耗时"));
        form->addRow(QStringLiteral("TV 迭代次数"), tvIterations_);
        tvStep_ = makeDouble("phaseTvStep", 0.001, kMaximumTvStep, defaults.tvStep);
        tvStep_->setDecimals(3);
        tvStep_->setSingleStep(0.01);
        tvStep_->setToolTip(QStringLiteral("原始/对偶共用步长τ=σ，外推系数固定1。二维单位像素差分||D||²≤8，步长≤0.35满足τ×σ×||D||²<1；影响收敛速度，不是去噪强度"));
        form->addRow(QStringLiteral("TV 步长 τ=σ"), tvStep_);
        buildComplexControls();
        checks_ = {{swtEnabled_, tvEnabled_, bmEnabled_, wffEnabled_}};
        const QStringList names{QStringLiteral("小波"), QStringLiteral("TV"), QStringLiteral("BM3D"), QStringLiteral("WFF")};
        for (int i = 0; i < 4; ++i) {
            rows_[i] = new QWidget(this); auto* row = new QHBoxLayout(rows_[i]); row->setContentsMargins(0, 0, 0, 0);
            numbers_[i] = new QLabel(QString::number(i + 1), rows_[i]); row->addWidget(numbers_[i]); row->addWidget(checks_[i], 1);
            selectors_[i] = new QPushButton(names[i] + QStringLiteral(" 参数"), rows_[i]);
            selectors_[i]->setObjectName(QStringLiteral("phaseStageSelect%1").arg(i));
            selectors_[i]->setCheckable(true); row->addWidget(selectors_[i]); orderLayout_->addWidget(rows_[i]);
            connect(selectors_[i], &QPushButton::clicked, this, [this, i]() { selected_ = i; updateControls(); });
        }
        connect(up_, &QPushButton::clicked, this, [this]() { moveStage(-1); });
        connect(down_, &QPushButton::clicked, this, [this]() { moveStage(1); });
        help_ = new QLabel(this); help_->setWordWrap(true); outer->addWidget(help_);
        connect(tvEnabled_, &QCheckBox::toggled, this, [this](bool) { updateControls(); changed(); });
        connect(tvSource_, qOverload<int>(&QComboBox::currentIndexChanged), this, [this](int) { changed(); });
        for (auto* spin : {tvStrength_, tvStep_})
            connect(spin, qOverload<double>(&QDoubleSpinBox::valueChanged), this, [this](double) { changed(); });
        connect(tvIterations_, qOverload<int>(&QSpinBox::valueChanged), this, [this](int) { changed(); });
        updateControls();
    }

    PhaseEnhancementOptions options() const
    {
        PhaseEnhancementOptions value;
        value.enableSwt = swtEnabled_->isChecked();
        value.waveletMethod = static_cast<WaveletMethod>(method_->currentData().toInt());
        value.swtJointFrequencies = swtJoint_->isChecked();
        value.swtLevels = levels_->value();
        value.swtInputSource = wrappedPhaseInput_ ? SwtInputSource::NormalizedComponents
            : static_cast<SwtInputSource>(source_->currentData().toInt());
        value.swtWavelet = static_cast<SwtWavelet>(wavelet_->currentData().toInt());
        value.swtStrength = strength_->value();
        for (int j = 0; j < kMaximumSwtLevels; ++j) value.swtLayerWeights[j] = weights_[j]->value();
        value.swtNoiseEstimation = static_cast<SwtNoiseEstimation>(noiseEstimation_->currentData().toInt());
        value.swtNoiseWindowSize = noiseWindow_->value();
        if (!research_) return value;
        auto& d = value.dtcwt;
        d.levels = dtLevels_->value(); d.strength = dtStrength_->value();
        d.filterBank = static_cast<DtcwtFilterBank>(dtBank_->currentData().toInt());
        d.inputSource = wrappedPhaseInput_ ? SwtInputSource::NormalizedComponents
            : static_cast<SwtInputSource>(dtSource_->currentData().toInt());
        d.automaticNoise = dtAuto_->isChecked(); d.noiseSigma = dtSigma_->value(); d.noiseFloor = dtFloor_->value();
        for (int j=0;j<kMaximumDtcwtLevels;++j) d.layerWeights[j]=dtWeights_[j]->value();
        value.enableTv = tvEnabled_->isChecked();
        value.tvInputSource = wrappedPhaseInput_ ? TvInputSource::NormalizedComponents
            : static_cast<TvInputSource>(tvSource_->currentData().toInt());
        value.tvStrength = tvStrength_->value();
        value.tvIterations = tvIterations_->value();
        value.tvStep = tvStep_->value();
        for (int i = 0; i < 4; ++i) value.order[i] = static_cast<PhaseEnhancementStage>(order_[i]);
        value.enableBm3d = bmEnabled_->isChecked(); value.enableWff = wffEnabled_->isChecked();
        auto& b = value.bm3d;
        b.inputSource = static_cast<ComplexInputSource>(bmSource_->currentData().toInt());
        b.automaticNoise = bmAuto_->isChecked(); b.noiseSigma = bmSigma_->value(); b.noiseFloor = bmFloor_->value();
        b.blockSize = bmBlock_->currentData().toInt(); b.blockStep = bmStep_->value(); b.searchStep = bmSearchStep_->value();
        b.searchWindow = bmSearch_->value(); b.maxGroupSizeHard = bmHardGroup_->currentData().toInt();
        b.maxGroupSizeWiener = bmWienerGroup_->currentData().toInt(); b.hardThreshold = bmHard_->value();
        b.prefilterThreshold = bmPrefilter_->value(); b.matchThresholdHardFactor = bmMatchHard_->value();
        b.matchThresholdWienerFactor = bmMatchWiener_->value(); b.kaiserBeta = bmBeta_->value();
        auto& w = value.wff;
        w.inputSource = static_cast<ComplexInputSource>(wffSource_->currentData().toInt());
        w.automaticNoise = wffAuto_->isChecked(); w.noiseSigma = wffSigma_->value(); w.noiseFloor = wffFloor_->value();
        w.sigmaX = wffX_->value(); w.sigmaY = wffY_->value(); w.truncate = wffTruncate_->value();
        w.windowStep = wffHop_->value(); w.fftSize = wffFft_->currentData().toInt(); w.batchWindows = wffBatch_->value();
        w.thresholdFactor = wffThreshold_->value(); w.removeLocalMean = wffMean_->isChecked();
        w.preserveDc = wffDc_->isChecked(); w.restrictFrequencies = wffBandsEnabled_->isChecked(); w.bands.clear();
        for (int row = 0; row < bands_->rowCount(); ++row) {
            ComplexFrequencyBand band;
            band.xMin = bandCell(row, 0)->value(); band.xMax = bandCell(row, 1)->value();
            band.yMin = bandCell(row, 2)->value(); band.yMax = bandCell(row, 3)->value(); w.bands.push_back(band);
        }
        return value;
    }
    void onChanged(std::function<void()> callback) { callback_ = std::move(callback); }
    void setSwtOptions(const PhaseEnhancementOptions& value)
    {
        method_->setCurrentIndex(method_->findData(int(WaveletMethod::Swt)));
        swtJoint_->setChecked(value.swtJointFrequencies);
        const int source = source_->findData(int(value.swtInputSource));
        if (wrappedPhaseInput_) {
            intensitySources_[0] = source;
        } else {
            source_->setCurrentIndex(source);
        }
        levels_->setValue(value.swtLevels);
        wavelet_->setCurrentIndex(wavelet_->findData(int(value.swtWavelet)));
        strength_->setValue(value.swtStrength);
        noiseEstimation_->setCurrentIndex(noiseEstimation_->findData(int(value.swtNoiseEstimation)));
        noiseWindow_->setValue(value.swtNoiseWindowSize);
        for (int j = 0; j < kMaximumSwtLevels; ++j) {
            weights_[j]->setValue(value.swtLayerWeights[j]);
        }
        swtEnabled_->setChecked(value.enableSwt);
    }
    void setBusy(bool busy) { busy_ = busy; updateControls(); }
    void setWrappedPhaseInput(bool enabled)
    {
        if (wrappedPhaseInput_ == enabled) return;
        const std::array<QComboBox*, 5> sources{{source_, tvSource_, bmSource_, wffSource_, dtSource_}};
        for (int i = 0; i < 5; ++i) {
            if (!sources[i]) continue;
            const QSignalBlocker blocker(sources[i]); if (enabled) intensitySources_[i] = sources[i]->currentIndex();
            sources[i]->setItemText(1, enabled ? QStringLiteral("单位圆 C/S（由 TIFF 相位构造）") : QStringLiteral("归一化 C/S（滤后还原幅度）"));
            sources[i]->setCurrentIndex(enabled ? 1 : intensitySources_[i]);
        }
        wrappedPhaseInput_ = enabled;
        updateControls();
    }
    QString description() const
    {
        const auto value = options();
        std::array<QString, 4> details;
        if (value.enableSwt && value.waveletMethod == WaveletMethod::Swt) {
            QStringList weights;
            for (int j = 0; j < value.swtLevels; ++j)
                weights.append(QString::number(value.swtLayerWeights[j]));
            const QString estimation = value.swtNoiseEstimation == SwtNoiseEstimation::Global
                ? QStringLiteral("全局HH/MAD估噪")
                : QStringLiteral("滑窗HH/MAD估噪 %1×%1").arg(value.swtNoiseWindowSize);
            const QString source = wrappedPhaseInput_ ? QStringLiteral("TIFF单位圆C/S")
                : value.swtInputSource == SwtInputSource::RawComponents
                ? QStringLiteral("原生C/S") : QStringLiteral("归一化C/S，滤后乘回输入幅度");
            details[0] = (QStringLiteral("%1 SWT %2，%3层，α=%4，层权重=%5，%6，%7")
                .arg(source, QString::fromLatin1(swtWaveletName(value.swtWavelet)))
                .arg(value.swtLevels).arg(value.swtStrength).arg(weights.join('/')).arg(estimation)
                .arg(value.swtJointFrequencies ? QStringLiteral("三频联合") : QStringLiteral("逐频滤波")));
        }
        if (value.enableSwt && value.waveletMethod == WaveletMethod::Dtcwt) {
            const auto& d=value.dtcwt; QStringList weights;
            for(int j=0;j<d.levels;++j) weights << QString::number(d.layerWeights[j]);
            details[0]=QStringLiteral("DTCWT %1，%2层，%3，α=%4，层权重=%5，%6，逐频C/S联合软阈值")
                .arg(QString::fromLatin1(dtcwtFilterBankName(d.filterBank))).arg(d.levels)
                .arg(d.inputSource==SwtInputSource::RawComponents ? QStringLiteral("原生C/S") : QStringLiteral("归一化C/S，滤后还原幅度"))
                .arg(d.strength).arg(weights.join('/'))
                .arg(d.automaticNoise ? QStringLiteral("逐层逐方向MAD，下限=%1").arg(d.noiseFloor)
                     : QStringLiteral("手动系数σ=%1").arg(d.noiseSigma));
        }
        if (value.enableTv) {
            const QString source = value.tvInputSource == TvInputSource::RawComponents
                ? QStringLiteral("原生C/S") : QStringLiteral("归一化C/S，滤后乘回TV输入幅度");
            details[1] = (QStringLiteral("%1 TV/PDHG，λ=%2，%3次，τ=σ=%4，逐频C/S联合")
                .arg(source).arg(value.tvStrength).arg(value.tvIterations).arg(value.tvStep));
        }
        if (value.enableBm3d) {
            const auto& b = value.bm3d;
            details[2] = QStringLiteral("复数 BM3D/DCT，%1，σ=%2，自动估噪%3/下限%4，块%5，参考/搜索步长%6/%7，搜索窗%8，组%9/%10，硬阈值%11，预筛%12，匹配%13/%14，β=%15")
                .arg(sourceText(b.inputSource)).arg(b.noiseSigma).arg(b.automaticNoise).arg(b.noiseFloor).arg(b.blockSize)
                .arg(b.blockStep).arg(b.searchStep).arg(b.searchWindow).arg(b.maxGroupSizeHard).arg(b.maxGroupSizeWiener)
                .arg(b.hardThreshold).arg(b.prefilterThreshold).arg(b.matchThresholdHardFactor).arg(b.matchThresholdWienerFactor).arg(b.kaiserBeta);
        }
        if (value.enableWff) {
            const auto& w = value.wff; QStringList bandText;
            for (const auto& b : w.bands) bandText << QStringLiteral("[%1,%2]×[%3,%4]").arg(b.xMin).arg(b.xMax).arg(b.yMin).arg(b.yMax);
            details[3] = QStringLiteral("复数 WFF，%1，σ=%2，自动估噪%3/下限%4，σx/y=%5/%6，截断%7，步长%8，FFT%9，批量%10，阈值%11，去均值%12/保留DC%13，频带%14")
                .arg(sourceText(w.inputSource)).arg(w.noiseSigma).arg(w.automaticNoise).arg(w.noiseFloor).arg(w.sigmaX).arg(w.sigmaY)
                .arg(w.truncate).arg(w.windowStep).arg(w.fftSize).arg(w.batchWindows).arg(w.thresholdFactor).arg(w.removeLocalMean)
                .arg(w.preserveDc).arg(w.restrictFrequencies ? bandText.join(';') : QStringLiteral("全频"));
        }
        QStringList stages; for (int i : order_) if (!details[i].isEmpty()) stages << details[i];
        return stages.isEmpty() ? QStringLiteral("关闭") : stages.join(QStringLiteral(" → "));
    }

protected:
    bool eventFilter(QObject* watched, QEvent* event) override
    {
        if ((event->type() == QEvent::FocusIn || event->type() == QEvent::FontChange) && bands_) {
            auto* widget = qobject_cast<QWidget*>(watched);
            if (widget && bands_->isAncestorOf(widget)) {
                if (event->type() == QEvent::FontChange) {
                    widget->setMinimumWidth(QFontMetrics(widget->font()).horizontalAdvance(QStringLiteral("-3.14159265")) + 36);
                    updateBandHeight();
                } else {
                    const auto index = bands_->indexAt(widget->pos());
                    if (index.isValid()) bands_->setCurrentCell(index.row(), index.column());
                }
            }
        }
        return QWidget::eventFilter(watched, event);
    }
private:
    void buildDtcwtControls()
    {
        auto* panel=new QWidget(waveletStack_); waveletStack_->addWidget(panel);
        auto* form=new QFormLayout(panel); form->setContentsMargins(0,0,0,0);
        form->setRowWrapPolicy(QFormLayout::WrapLongRows);
        const DtcwtOptions d;
        auto* help=new QLabel(QStringLiteral("逐频处理 C/S，每层六个方向；C/S 共用软阈值增益，保留最终低频。参数独立于 SWT。"),panel);
        help->setWordWrap(true); form->addRow(help);
        dtSource_=new QComboBox(panel); dtSource_->setObjectName("phaseDtcwtInputSource");
        dtSource_->addItem(QStringLiteral("原生 C/S（保留幅度）"),0);
        dtSource_->addItem(QStringLiteral("归一化 C/S（滤后还原幅度）"),1); dtSource_->setCurrentIndex(int(d.inputSource));
        form->addRow(QStringLiteral("输入来源"),dtSource_);
        dtBank_=new QComboBox(panel); dtBank_->setObjectName("phaseDtcwtFilterBank");
        for(auto bank:{DtcwtFilterBank::NearSymA_QshiftA,DtcwtFilterBank::NearSymA_QshiftB})
            dtBank_->addItem(QString::fromLatin1(dtcwtFilterBankName(bank)),int(bank));
        dtBank_->setToolTip(QStringLiteral("首层 near_sym_a；后续配对滤波器 qshift_a（10抽头）或 qshift_b（14抽头）。"));
        form->addRow(new QLabel(QStringLiteral("配对滤波器组"),panel));
        form->addRow(dtBank_);
        dtLevels_=new QSpinBox(panel); dtLevels_->setObjectName("phaseDtcwtLevels");
        dtLevels_->setRange(1,kMaximumDtcwtLevels); dtLevels_->setValue(d.levels);
        form->addRow(QStringLiteral("分解层数"),dtLevels_);
        dtStrength_=makeDouble("phaseDtcwtStrength",0,kMaximumSwtThresholdMultiplier,d.strength);
        dtStrength_->setDecimals(4); form->addRow(QStringLiteral("去噪强度 α"),dtStrength_);
        dtStrength_->setToolTip(QStringLiteral("四实分量联合阈值 = 2 × α × 层权重 × 系数噪声σ；0精确旁路。不可直接套用SWT强度。"));
        dtAuto_=new QCheckBox(QStringLiteral("逐层逐方向 MAD 自动估噪"),panel);
        dtAuto_->setObjectName("phaseDtcwtAutomaticNoise"); dtAuto_->setChecked(d.automaticNoise); form->addRow(dtAuto_);
        dtSigma_=makeDouble("phaseDtcwtNoiseSigma",0,10000,d.noiseSigma); dtSigma_->setDecimals(6);
        dtFloor_=makeDouble("phaseDtcwtNoiseFloor",0,10000,d.noiseFloor); dtFloor_->setDecimals(6);
        dtSigma_->setToolTip(QStringLiteral("小波系数每实分量的标准差；不是原图噪声或相位弧度。自动模式分别估计C/S实虚部MAD，合并为RMS。"));
        dtAuto_->setToolTip(QStringLiteral("每方向最多抽样4096个位置；真实纹理也可能影响MAD估计，必要时使用手动σ。"));
        form->addRow(QStringLiteral("手动系数噪声 σ"),dtSigma_);
        form->addRow(QStringLiteral("自动估噪下限"),dtFloor_);
        for(int j=0;j<kMaximumDtcwtLevels;++j) {
            const auto name=QStringLiteral("phaseDtcwtWeight%1").arg(j+1).toLatin1();
            dtWeights_[j]=makeDouble(name.constData(),0,kMaximumSwtLayerWeight,d.layerWeights[j]);
            dtWeights_[j]->setDecimals(6); dtWeights_[j]->setValue(d.layerWeights[j]);
            dtWeights_[j]->setToolTip(QStringLiteral("0保留本层全部细节；只使用所选层数以内的权重。"));
            form->addRow(QStringLiteral("第%1层阈值权重").arg(j+1),dtWeights_[j]);
            connect(dtWeights_[j],qOverload<double>(&QDoubleSpinBox::valueChanged),this,[this](double){changed();});
        }
        for(auto* combo:{method_,dtSource_,dtBank_})
            connect(combo,qOverload<int>(&QComboBox::currentIndexChanged),this,[this](int){updateControls();changed();});
        connect(dtLevels_,qOverload<int>(&QSpinBox::valueChanged),this,[this](int){updateControls();changed();});
        connect(dtAuto_,&QCheckBox::toggled,this,[this](bool){updateControls();changed();});
        for(auto* spin:{dtStrength_,dtSigma_,dtFloor_})
            connect(spin,qOverload<double>(&QDoubleSpinBox::valueChanged),this,[this](double){changed();});
    }
    static QString sourceText(ComplexInputSource source)
    {
        return source == ComplexInputSource::RawComponents ? QStringLiteral("原生 C/S")
            : QStringLiteral("归一化 C/S，滤后还原输入幅度");
    }
    void moveStage(int delta)
    {
        const int from = int(std::find(order_.begin(), order_.end(), selected_) - order_.begin());
        const int to = from + delta;
        if (busy_ || to < 0 || to >= 4) return;
        std::swap(order_[from], order_[to]);
        for (int i = 0; i < 4; ++i) {
            orderLayout_->removeWidget(rows_[order_[i]]); orderLayout_->insertWidget(i, rows_[order_[i]]);
            numbers_[order_[i]]->setText(QString::number(i + 1));
        }
        updateControls(); changed();
    }
    QDoubleSpinBox* bandCell(int row, int column) const
    { return static_cast<QDoubleSpinBox*>(bands_->cellWidget(row, column)); }
    void updateBandHeight()
    {
        // Reserve the complete header, editor rows and horizontal scroll bar,
        // including during synchronous propagation of a larger application font.
        const int rowHeight = QFontMetrics(bands_->font()).height() + 14;
        bands_->setFixedHeight((qMin(4, bands_->rowCount()) + 1) * rowHeight + 28);
    }
    void appendBand()
    {
        if (bands_->rowCount() >= 8) return;
        const int row = bands_->rowCount(); bands_->insertRow(row);
        for (int column = 0; column < 4; ++column) {
            auto* spin = makeDouble("phaseWffBand", -kPhaseFilterPi, kPhaseFilterPi, 0);
            spin->setDecimals(8); spin->setRange(-kPhaseFilterPi, kPhaseFilterPi);
            spin->setValue(column % 2 ? kPhaseFilterPi : -kPhaseFilterPi);
            spin->setMinimumWidth(QFontMetrics(spin->font()).horizontalAdvance(QStringLiteral("-3.14159265")) + 36);
            spin->setSingleStep(0.1); bands_->setCellWidget(row, column, spin); spin->installEventFilter(this);
            connect(spin, qOverload<double>(&QDoubleSpinBox::valueChanged), this, [this](double) { changed(); });
        }
        bands_->setCurrentCell(row, 0);
        updateBandHeight();
    }
    void buildComplexControls()
    {
        const PhaseEnhancementOptions defaults;
        const auto source = [this](QFormLayout* form, const char* name) {
            auto* combo = new QComboBox(this); combo->setObjectName(QString::fromLatin1(name));
            combo->addItem(QStringLiteral("原生 C/S（保留幅度）"), 0);
            combo->addItem(QStringLiteral("归一化 C/S（滤后还原幅度）"), 1); combo->setCurrentIndex(1);
            combo->setToolTip(QStringLiteral("处理进入当前模块时的 C+iS。归一化模式先除以逐像素幅度，滤后乘回该幅度，不再次单位化；σ为每个实分量的标准差，不是相位弧度。"));
            form->addRow(QStringLiteral("C/S 输入来源"), combo); return combo;
        };
        const auto integer = [this](QFormLayout* form, const QString& label, const char* name, int lo, int hi, int value) {
            auto* spin = new QSpinBox(this); spin->setObjectName(QString::fromLatin1(name)); spin->setRange(lo, hi); spin->setValue(value);
            form->addRow(label, spin); return spin;
        };
        const auto real = [this](QFormLayout* form, const QString& label, const char* name, double lo, double hi, double value) {
            auto* spin = makeDouble(name, lo, hi, value); spin->setDecimals(6); spin->setValue(value);
            form->addRow(label, spin); return spin;
        };
        const auto choice = [this](QFormLayout* form, const QString& label, const char* name, std::initializer_list<int> values, int value) {
            auto* combo = new QComboBox(this); combo->setObjectName(QString::fromLatin1(name));
            for (int v : values) combo->addItem(QString::number(v), v);
            combo->setCurrentIndex(combo->findData(value)); form->addRow(label, combo); return combo;
        };
        auto* form = forms_[2]; const auto& b = defaults.bm3d;
        bmEnabled_ = new QCheckBox(QStringLiteral("BM3D 复数协同滤波"), this); bmEnabled_->setObjectName("phaseBm3dEnabled");
        auto* bmHelp = new QLabel(QStringLiteral("两阶段 DCT-BM3D：C/S 共用匹配、收缩和 Wiener 增益。逐频处理。"), this);
        bmHelp->setWordWrap(true); form->addRow(bmHelp);
        bmSource_ = source(form, "phaseBm3dInputSource");
        bmAuto_ = new QCheckBox(QStringLiteral("自动 MAD 估噪"), this); bmAuto_->setObjectName("phaseBm3dAutomaticNoise"); form->addRow(bmAuto_);
        bmAuto_->setToolTip(QStringLiteral("在当前输入的 C/S 上用 3×3 二阶差分 MAD 估计每实分量噪声，最多抽样4096点；表面细节和归一化会影响估计。"));
        bmSigma_ = real(form, QStringLiteral("手动噪声 σ / 实分量"), "phaseBm3dNoiseSigma", 0, 10000, b.noiseSigma);
        bmFloor_ = real(form, QStringLiteral("自动估噪下限"), "phaseBm3dNoiseFloor", 0, 10000, b.noiseFloor);
        bmBlock_ = choice(form, QStringLiteral("块边长 / px"), "phaseBm3dBlockSize", {4,8}, b.blockSize);
        bmStep_ = integer(form, QStringLiteral("参考块步长 / px"), "phaseBm3dBlockStep", 1, b.blockSize, b.blockStep);
        bmSearchStep_ = integer(form, QStringLiteral("候选搜索步长 / px"), "phaseBm3dSearchStep", 1, 8, b.searchStep);
        bmSearch_ = integer(form, QStringLiteral("搜索窗边长 / px（奇数）"), "phaseBm3dSearchWindow", 9, 63, b.searchWindow); bmSearch_->setSingleStep(2);
        bmHardGroup_ = choice(form, QStringLiteral("硬阈值最大组大小"), "phaseBm3dHardGroup", {1,2,4,8,16}, b.maxGroupSizeHard);
        bmWienerGroup_ = choice(form, QStringLiteral("Wiener 最大组大小"), "phaseBm3dWienerGroup", {1,2,4,8,16,32}, b.maxGroupSizeWiener);
        bmHard_ = real(form, QStringLiteral("硬阈值倍率"), "phaseBm3dHardThreshold", 0, 20, b.hardThreshold);
        bmPrefilter_ = real(form, QStringLiteral("匹配预筛阈值倍率"), "phaseBm3dPrefilterThreshold", 0, 20, b.prefilterThreshold);
        bmMatchHard_ = real(form, QStringLiteral("硬阈值阶段匹配倍率"), "phaseBm3dMatchHard", 0, 1000, b.matchThresholdHardFactor);
        bmMatchWiener_ = real(form, QStringLiteral("Wiener 阶段匹配倍率"), "phaseBm3dMatchWiener", 0, 1000, b.matchThresholdWienerFactor);
        bmMatchHard_->setToolTip(QStringLiteral("相似块复数均方差上限 = 倍率 × 2σ²；越大越易纳入不同块。"));
        bmMatchWiener_->setToolTip(bmMatchHard_->toolTip());
        bmBeta_ = real(form, QStringLiteral("Kaiser 聚合窗 β"), "phaseBm3dKaiserBeta", 0, 12, b.kaiserBeta);

        form = forms_[3]; const auto& w = defaults.wff;
        wffEnabled_ = new QCheckBox(QStringLiteral("WFF 窗口傅里叶滤波"), this); wffEnabled_->setObjectName("phaseWffEnabled");
        auto* wffHelp = new QLabel(QStringLiteral("高斯滑窗复数 FFT → 模值阈值 / 频带选择 → 逆变换重叠聚合。频带为并集，无共轭镜像。"), this);
        wffHelp->setWordWrap(true); form->addRow(wffHelp);
        wffSource_ = source(form, "phaseWffInputSource");
        wffAuto_ = new QCheckBox(QStringLiteral("自动 MAD 估噪"), this); wffAuto_->setObjectName("phaseWffAutomaticNoise"); form->addRow(wffAuto_); wffAuto_->setToolTip(bmAuto_->toolTip());
        wffSigma_ = real(form, QStringLiteral("手动噪声 σ / 实分量"), "phaseWffNoiseSigma", 0, 10000, w.noiseSigma);
        wffFloor_ = real(form, QStringLiteral("自动估噪下限"), "phaseWffNoiseFloor", 0, 10000, w.noiseFloor);
        wffX_ = real(form, QStringLiteral("高斯窗 σx / px"), "phaseWffSigmaX", .25, 32, w.sigmaX);
        wffY_ = real(form, QStringLiteral("高斯窗 σy / px"), "phaseWffSigmaY", .25, 32, w.sigmaY);
        wffTruncate_ = real(form, QStringLiteral("窗截断半径 / σ"), "phaseWffTruncate", 1, 5, w.truncate);
        wffHop_ = integer(form, QStringLiteral("窗口中心步长 / px"), "phaseWffWindowStep", 1, 25, w.windowStep);
        wffFft_ = choice(form, QStringLiteral("FFT 边长（自动补足窗宽）"), "phaseWffFftSize", {16,32,64,128,256}, w.fftSize);
        wffBatch_ = integer(form, QStringLiteral("每批窗口数"), "phaseWffBatchWindows", 1, 512, w.batchWindows);
        wffBatch_->setToolTip(QStringLiteral("控制速度与显存；滤波含义不变。"));
        wffThreshold_ = real(form, QStringLiteral("频谱模值阈值倍率"), "phaseWffThreshold", 0, 100, w.thresholdFactor);
        wffThreshold_->setToolTip(QStringLiteral("L2 归一化窗：复数系数模值低于 倍率×√2×σ 时置零。"));
        wffMean_ = new QCheckBox(QStringLiteral("局部去均值后加回"), this); wffMean_->setObjectName("phaseWffRemoveMean"); wffMean_->setChecked(w.removeLocalMean); form->addRow(wffMean_);
        wffDc_ = new QCheckBox(QStringLiteral("保留直流 DC"), this); wffDc_->setObjectName("phaseWffPreserveDc"); wffDc_->setChecked(w.preserveDc); form->addRow(wffDc_);
        wffMean_->setToolTip(QStringLiteral("加回的局部均值不受频带限制；严格带通时同时关闭此项与保留 DC。")); wffDc_->setToolTip(wffMean_->toolTip());
        wffBandsEnabled_ = new QCheckBox(QStringLiteral("限制频带（rad / px，最多8个）"), this); wffBandsEnabled_->setObjectName("phaseWffRestrictFrequencies"); form->addRow(wffBandsEnabled_);
        bands_ = new QTableWidget(0, 4, this); bands_->setObjectName("phaseWffBands");
        bands_->setHorizontalHeaderLabels({QStringLiteral("ωx 下限"), QStringLiteral("ωx 上限"), QStringLiteral("ωy 下限"), QStringLiteral("ωy 上限")});
        bands_->horizontalHeader()->setMinimumSectionSize(80); bands_->horizontalHeader()->setSectionResizeMode(QHeaderView::ResizeToContents);
        bands_->verticalHeader()->setSectionResizeMode(QHeaderView::ResizeToContents);
        connect(bands_->verticalHeader(), &QHeaderView::sectionResized, this, [this](int, int, int) { updateBandHeight(); });
        bands_->setMinimumWidth(0); form->addRow(bands_); appendBand();
        auto* buttons = new QWidget(this); auto* row = new QHBoxLayout(buttons); row->setContentsMargins(0,0,0,0);
        addBand_ = new QPushButton(QStringLiteral("添加频带"), buttons); addBand_->setObjectName("phaseWffAddBand");
        removeBand_ = new QPushButton(QStringLiteral("删除所选频带"), buttons); removeBand_->setObjectName("phaseWffRemoveBand");
        row->addWidget(addBand_); row->addWidget(removeBand_); form->addRow(buttons);
        connect(addBand_, &QPushButton::clicked, this, [this]() { appendBand(); updateControls(); changed(); });
        connect(removeBand_, &QPushButton::clicked, this, [this]() {
            if (bands_->rowCount() > 1) { bands_->removeRow(qMax(0, bands_->currentRow())); updateBandHeight(); updateControls(); changed(); }
        });
        for (auto* check : {bmEnabled_, wffEnabled_, bmAuto_, wffAuto_, wffMean_, wffDc_, wffBandsEnabled_})
            connect(check, &QCheckBox::toggled, this, [this](bool) { updateControls(); changed(); });
        for (auto* combo : {bmSource_, wffSource_, bmBlock_, bmHardGroup_, bmWienerGroup_, wffFft_})
            connect(combo, qOverload<int>(&QComboBox::currentIndexChanged), this, [this](int) { updateControls(); changed(); });
        for (auto* spin : {bmStep_, bmSearchStep_, wffHop_, wffBatch_})
            connect(spin, qOverload<int>(&QSpinBox::valueChanged), this, [this](int) { changed(); });
        connect(bmSearch_, qOverload<int>(&QSpinBox::valueChanged), this, [this](int v) {
            if (!(v % 2)) { bmSearch_->setValue(v + 1); return; } changed();
        });
        for (auto* spin : {bmSigma_, bmFloor_, bmHard_, bmPrefilter_, bmMatchHard_, bmMatchWiener_, bmBeta_,
                           wffSigma_, wffFloor_, wffX_, wffY_, wffTruncate_, wffThreshold_})
            connect(spin, qOverload<double>(&QDoubleSpinBox::valueChanged), this, [this](double) { updateControls(); changed(); });
    }
    QDoubleSpinBox* makeDouble(const char* name, double minimum, double maximum, double value)
    {
        auto* spin = new QDoubleSpinBox(this);
        spin->setObjectName(QString::fromLatin1(name));
        spin->setDecimals(2);
        spin->setRange(minimum, maximum);
        spin->setSingleStep(0.1);
        spin->setValue(value);
        return spin;
    }
    void changed() { if (callback_) callback_(); }
    void updateControls()
    {
        swtEnabled_->setEnabled(!busy_);
        const bool wavelet = !busy_ && swtEnabled_->isChecked();
        const bool isDtcwt = method_->currentData().toInt()==int(WaveletMethod::Dtcwt);
        method_->setEnabled(wavelet); waveletStack_->setCurrentIndex(isDtcwt?1:0);
        const bool swt = wavelet && !isDtcwt;
        levels_->setEnabled(swt);
        swtJoint_->setEnabled(swt);
        source_->setEnabled(swt && !wrappedPhaseInput_);
        wavelet_->setEnabled(swt);
        strength_->setEnabled(swt);
        noiseEstimation_->setEnabled(swt);
        noiseWindow_->setEnabled(swt
            && noiseEstimation_->currentData().toInt() == static_cast<int>(SwtNoiseEstimation::SlidingWindow));
        for (int j = 0; j < kMaximumSwtLevels; ++j)
            weights_[j]->setEnabled(swt && j < levels_->value());
        if (!research_) return;
        const bool dt = wavelet && isDtcwt;
        dtSource_->setEnabled(dt && !wrappedPhaseInput_); dtBank_->setEnabled(dt);
        dtLevels_->setEnabled(dt); dtStrength_->setEnabled(dt); dtAuto_->setEnabled(dt);
        dtSigma_->setEnabled(dt && !dtAuto_->isChecked()); dtFloor_->setEnabled(dt && dtAuto_->isChecked());
        for(int j=0;j<kMaximumDtcwtLevels;++j) dtWeights_[j]->setEnabled(dt && j<dtLevels_->value());
        tvEnabled_->setEnabled(!busy_);
        const bool tv = !busy_ && tvEnabled_->isChecked();
        tvSource_->setEnabled(tv && !wrappedPhaseInput_);
        tvStrength_->setEnabled(tv);
        tvIterations_->setEnabled(tv);
        tvStep_->setEnabled(tv);
        bmStep_->setMaximum(bmBlock_->currentData().toInt());
        bmSearch_->setMinimum(bmBlock_->currentData().toInt() + 1);
        const double largestSigma = qMin(32.0, 127.0 / wffTruncate_->value());
        wffX_->setMaximum(largestSigma); wffY_->setMaximum(largestSigma);
        const int kw = 2 * int(std::ceil(wffX_->value() * wffTruncate_->value())) + 1;
        const int kh = 2 * int(std::ceil(wffY_->value() * wffTruncate_->value())) + 1;
        wffHop_->setMaximum(qMin(kw, kh));
        if (wffFft_->currentData().toInt() < qMax(kw, kh))
            for (int i = 0; i < wffFft_->count(); ++i) if (wffFft_->itemData(i).toInt() >= qMax(kw, kh)) { wffFft_->setCurrentIndex(i); break; }
        panels_[2]->setEnabled(!busy_ && bmEnabled_->isChecked()); panels_[3]->setEnabled(!busy_ && wffEnabled_->isChecked());
        bmSource_->setEnabled(!wrappedPhaseInput_); wffSource_->setEnabled(!wrappedPhaseInput_);
        bmSigma_->setEnabled(!bmAuto_->isChecked()); bmFloor_->setEnabled(bmAuto_->isChecked());
        wffSigma_->setEnabled(!wffAuto_->isChecked()); wffFloor_->setEnabled(wffAuto_->isChecked());
        bands_->setEnabled(wffBandsEnabled_->isChecked());
        addBand_->setEnabled(wffBandsEnabled_->isChecked() && bands_->rowCount() < 8);
        removeBand_->setEnabled(wffBandsEnabled_->isChecked() && bands_->rowCount() > 1);
        stack_->setCurrentIndex(selected_);
        for (int i = 0; i < 4; ++i) {
            checks_[i]->setEnabled(!busy_); selectors_[i]->setEnabled(!busy_); selectors_[i]->setChecked(i == selected_);
        }
        const auto position = std::find(order_.begin(), order_.end(), selected_) - order_.begin();
        up_->setEnabled(!busy_ && position > 0); down_->setEnabled(!busy_ && position < 3);
        QStringList names; const QStringList labels{isDtcwt ? QStringLiteral("DTCWT") : QStringLiteral("SWT"), QStringLiteral("TV"), QStringLiteral("BM3D"), QStringLiteral("WFF")};
        for (int i : order_) if (checks_[i]->isChecked()) names << labels[i];
        help_->setText((wrappedPhaseInput_ ? QStringLiteral("TIFF → 单位圆 C/S") : QStringLiteral("原始 C/S"))
            + (names.isEmpty() ? QString() : QStringLiteral(" → ") + names.join(QStringLiteral(" → ")))
            + QStringLiteral(" → atan2 合成相位 → 三频展开。参数改变后需重新运行。"));
    }
    QCheckBox* swtEnabled_ = nullptr;
    QComboBox *method_=nullptr,*dtSource_=nullptr,*dtBank_=nullptr;
    QStackedWidget* waveletStack_=nullptr;
    QSpinBox* dtLevels_=nullptr; QCheckBox* dtAuto_=nullptr;
    QDoubleSpinBox *dtStrength_=nullptr,*dtSigma_=nullptr,*dtFloor_=nullptr;
    std::array<QDoubleSpinBox*,kMaximumDtcwtLevels> dtWeights_{};
    QCheckBox* swtJoint_ = nullptr;
    QSpinBox* levels_ = nullptr;
    QComboBox* source_ = nullptr;
    QComboBox* wavelet_ = nullptr;
    QDoubleSpinBox* strength_ = nullptr;
    QComboBox* noiseEstimation_ = nullptr;
    QSpinBox* noiseWindow_ = nullptr;
    std::array<QDoubleSpinBox*, kMaximumSwtLevels> weights_{};
    QCheckBox* tvEnabled_ = nullptr;
    QComboBox* tvSource_ = nullptr;
    QDoubleSpinBox* tvStrength_ = nullptr;
    QSpinBox* tvIterations_ = nullptr;
    QDoubleSpinBox* tvStep_ = nullptr;
    std::function<void()> callback_;
    const bool research_;
    bool busy_ = false;
    bool wrappedPhaseInput_ = false;
    std::array<int, 5> intensitySources_{{0, 1, 1, 1, 1}};
    std::array<int, 4> order_{{0, 1, 2, 3}};
    int selected_ = 0; QVBoxLayout* orderLayout_ = nullptr; QStackedWidget* stack_ = nullptr;
    std::array<QWidget*, 4> panels_{}, rows_{}; std::array<QFormLayout*, 4> forms_{};
    std::array<QCheckBox*, 4> checks_{}; std::array<QPushButton*, 4> selectors_{}; std::array<QLabel*, 4> numbers_{};
    QPushButton *up_ = nullptr, *down_ = nullptr;
    QCheckBox *bmEnabled_ = nullptr, *wffEnabled_ = nullptr, *bmAuto_ = nullptr, *wffAuto_ = nullptr;
    QCheckBox *wffMean_ = nullptr, *wffDc_ = nullptr, *wffBandsEnabled_ = nullptr;
    QComboBox *bmSource_ = nullptr, *wffSource_ = nullptr, *bmBlock_ = nullptr, *bmHardGroup_ = nullptr, *bmWienerGroup_ = nullptr, *wffFft_ = nullptr;
    QSpinBox *bmStep_ = nullptr, *bmSearchStep_ = nullptr, *bmSearch_ = nullptr, *wffHop_ = nullptr, *wffBatch_ = nullptr;
    QDoubleSpinBox *bmSigma_ = nullptr, *bmFloor_ = nullptr, *bmHard_ = nullptr, *bmPrefilter_ = nullptr, *bmMatchHard_ = nullptr, *bmMatchWiener_ = nullptr, *bmBeta_ = nullptr;
    QDoubleSpinBox *wffSigma_ = nullptr, *wffFloor_ = nullptr, *wffX_ = nullptr, *wffY_ = nullptr, *wffTruncate_ = nullptr, *wffThreshold_ = nullptr;
    QTableWidget* bands_ = nullptr; QPushButton *addBand_ = nullptr, *removeBand_ = nullptr;
    QLabel* help_ = nullptr;
};

#endif
