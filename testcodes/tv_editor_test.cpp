#include "phaseenhancementeditor.h"
#include <QApplication>
#include <QFont>
#include <QImage>
#include <QScrollArea>
#include <QKeyEvent>
#include <iostream>
#include <stdexcept>

void require(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}
template<typename T> T* control(QWidget& editor, const char* name) {
    auto* value = editor.findChild<T*>(QString::fromLatin1(name));
    require(value != nullptr, name); return value;
}
int main(int argc, char** argv) {
    QApplication app(argc, argv);
    try {
        PhaseEnhancementEditor editor;
        editor.setAttribute(Qt::WA_DontShowOnScreen);
        int changes = 0; editor.onChanged([&changes]() { ++changes; });
        auto* swt = control<QCheckBox>(editor, "phaseSwtEnabled");
        auto* tv = control<QCheckBox>(editor, "phaseTvEnabled");
        auto* source = control<QComboBox>(editor, "phaseTvInputSource");
        auto* strength = control<QDoubleSpinBox>(editor, "phaseTvStrength");
        auto* iterations = control<QSpinBox>(editor, "phaseTvIterations");
        auto* step = control<QDoubleSpinBox>(editor, "phaseTvStep");
        require(!tv->isChecked() && !strength->isEnabled(), "TV must default to disabled");
        tv->setChecked(true);
        require(!swt->isChecked() && strength->isEnabled(), "TV-only unavailable");
        strength->setValue(0.037123); iterations->setValue(123); step->setValue(0.31);
        auto options = editor.options();
        require(options.enableTv && !options.enableSwt && options.tvStrength == 0.037123
                && options.tvIterations == 123 && options.tvStep == 0.31, "UI parameters not propagated");
        require(changes >= 4 && step->minimum() > 0 && step->maximum() <= 0.35, "callback or stable step range");
        source->setCurrentIndex(0);
        editor.setWrappedPhaseInput(true);
        require(!source->isEnabled() && editor.options().tvInputSource == TvInputSource::NormalizedComponents,
                "TIFF must use normalized TV");
        editor.setWrappedPhaseInput(false);
        require(source->isEnabled() && source->currentIndex() == 0, "raw source selection not restored");
        editor.setBusy(true);
        require(!tv->isEnabled() && !source->isEnabled() && !iterations->isEnabled() && !step->isEnabled(),
                "busy controls not disabled");
        editor.setBusy(false);
        require(tv->isEnabled() && strength->isEnabled(), "busy controls not restored");
        swt->setChecked(true);
        require(editor.description().indexOf(QStringLiteral("SWT")) < editor.description().indexOf(QStringLiteral("TV/PDHG")),
                "UI pipeline order");
        source->setCurrentIndex(1);
        auto* bm = control<QCheckBox>(editor, "phaseBm3dEnabled");
        auto* wff = control<QCheckBox>(editor, "phaseWffEnabled");
        require(!bm->isChecked() && !wff->isChecked(), "new stages default enabled");
        bm->setChecked(true); wff->setChecked(true);
        control<QPushButton>(editor, "phaseStageSelect3")->click();
        const int beforeSelect = changes;
        control<QPushButton>(editor, "phaseStageSelect3")->click();
        require(changes == beforeSelect, "parameter selection invalidates results");
        for (int i=0;i<3;++i) control<QPushButton>(editor, "phaseStageUp")->click();
        options=editor.options(); require(options.order[0]==PhaseEnhancementStage::Wff, "WFF cannot be reordered first");
        require(editor.description().startsWith(QStringLiteral("复数 WFF")), "description ignores actual order");
        control<QDoubleSpinBox>(editor,"phaseBm3dNoiseSigma")->setValue(.071234);
        control<QSpinBox>(editor,"phaseBm3dSearchStep")->setValue(2);
        control<QComboBox>(editor,"phaseBm3dBlockSize")->setCurrentIndex(0);
        control<QSpinBox>(editor,"phaseBm3dBlockStep")->setValue(2);
        control<QSpinBox>(editor,"phaseBm3dSearchWindow")->setValue(17);
        control<QComboBox>(editor,"phaseBm3dHardGroup")->setCurrentIndex(2);
        control<QComboBox>(editor,"phaseBm3dWienerGroup")->setCurrentIndex(3);
        control<QDoubleSpinBox>(editor,"phaseBm3dHardThreshold")->setValue(2.1);
        control<QDoubleSpinBox>(editor,"phaseBm3dPrefilterThreshold")->setValue(1.7);
        control<QDoubleSpinBox>(editor,"phaseBm3dMatchHard")->setValue(5.2);
        control<QDoubleSpinBox>(editor,"phaseBm3dMatchWiener")->setValue(1.3);
        control<QDoubleSpinBox>(editor,"phaseBm3dKaiserBeta")->setValue(3.2);
        control<QDoubleSpinBox>(editor,"phaseBm3dNoiseFloor")->setValue(.005);
        control<QCheckBox>(editor,"phaseBm3dAutomaticNoise")->setChecked(true);
        const auto bmOptions=editor.options().bm3d;
        require(bmOptions.blockSize==4 && bmOptions.blockStep==2 && bmOptions.searchWindow==17
            && bmOptions.maxGroupSizeHard==4 && bmOptions.maxGroupSizeWiener==8
            && bmOptions.hardThreshold==2.1 && bmOptions.prefilterThreshold==1.7
            && bmOptions.matchThresholdHardFactor==5.2 && bmOptions.matchThresholdWienerFactor==1.3
            && bmOptions.kaiserBeta==3.2 && bmOptions.automaticNoise && bmOptions.noiseFloor==.005,
            "BM3D detailed parameters not propagated");
        control<QDoubleSpinBox>(editor,"phaseWffNoiseSigma")->setValue(.04);
        control<QDoubleSpinBox>(editor,"phaseWffNoiseFloor")->setValue(.007);
        control<QDoubleSpinBox>(editor,"phaseWffSigmaY")->setValue(2.5);
        control<QDoubleSpinBox>(editor,"phaseWffThreshold")->setValue(3.1);
        control<QSpinBox>(editor,"phaseWffWindowStep")->setValue(3);
        control<QSpinBox>(editor,"phaseWffBatchWindows")->setValue(17);
        control<QCheckBox>(editor,"phaseWffAutomaticNoise")->setChecked(true);
        control<QCheckBox>(editor,"phaseWffRemoveMean")->setChecked(false);
        control<QCheckBox>(editor,"phaseWffPreserveDc")->setChecked(false);
        const auto wOptions=editor.options().wff;
        require(wOptions.automaticNoise && wOptions.noiseSigma==.04 && wOptions.noiseFloor==.007
            && wOptions.sigmaY==2.5 && wOptions.thresholdFactor==3.1 && wOptions.windowStep==3
            && wOptions.batchWindows==17 && !wOptions.removeLocalMean && !wOptions.preserveDc,
            "WFF detailed parameters not propagated");
        control<QDoubleSpinBox>(editor,"phaseWffSigmaX")->setValue(12);
        control<QDoubleSpinBox>(editor,"phaseWffTruncate")->setValue(3);
        require(editor.options().wff.fftSize>=73, "FFT does not cover enlarged Gaussian window");
        control<QDoubleSpinBox>(editor,"phaseWffSigmaX")->setValue(4);
        control<QDoubleSpinBox>(editor,"phaseWffTruncate")->setValue(5);
        control<QDoubleSpinBox>(editor,"phaseWffSigmaX")->setValue(32);
        require(editor.options().wff.sigmaX<=25.4 && editor.options().wff.fftSize==256,
            "maximum WFF window cannot fit FFT");
        control<QDoubleSpinBox>(editor,"phaseWffTruncate")->setValue(3);
        control<QDoubleSpinBox>(editor,"phaseWffSigmaX")->setValue(4);
        control<QCheckBox>(editor,"phaseWffRestrictFrequencies")->setChecked(true);
        control<QPushButton>(editor,"phaseWffAddBand")->click();
        auto* bands=control<QTableWidget>(editor,"phaseWffBands");
        static_cast<QDoubleSpinBox*>(bands->cellWidget(1,0))->setValue(.25);
        require(editor.options().wff.bands.size()==2 && editor.options().wff.bands[1].xMin==.25, "frequency bands not propagated");
        require(editor.options().bm3d.noiseSigma==.071234 && editor.options().bm3d.searchStep==2, "BM3D controls not propagated");
        for (const char* name : {"phaseBm3dInputSource", "phaseWffInputSource"}) control<QComboBox>(editor,name)->setCurrentIndex(0);
        editor.setWrappedPhaseInput(true);
        require(editor.options().bm3d.inputSource==ComplexInputSource::NormalizedComponents
            && editor.options().wff.inputSource==ComplexInputSource::NormalizedComponents, "TIFF complex sources not normalized");
        editor.setWrappedPhaseInput(false);
        require(control<QComboBox>(editor,"phaseBm3dInputSource")->currentIndex()==0
            && control<QComboBox>(editor,"phaseWffInputSource")->currentIndex()==0, "complex raw selections not restored");
        editor.setBusy(true);
        require(!bm->isEnabled() && !control<QPushButton>(editor,"phaseStageDown")->isEnabled() && !bands->isEnabled(), "busy pipeline mutable");
        editor.setBusy(false);
        std::string error; require(validatePhaseEnhancement(editor.options(), &error), error.c_str());
        // The wavelet stage has exactly one selected method; both sets of values survive switching.
        auto* method=control<QComboBox>(editor,"phaseWaveletMethod");
        control<QDoubleSpinBox>(editor,"phaseSwtStrength")->setValue(2.3);
        method->setCurrentIndex(1);
        require(hasActiveDtcwt(editor.options()) && !hasActiveSwt(editor.options()),"wavelet methods not exclusive");
        require(editor.options().dtcwt.levels==5,"DTCWT default levels");
        control<QSpinBox>(editor,"phaseDtcwtLevels")->setValue(6);
        control<QComboBox>(editor,"phaseDtcwtFilterBank")->setCurrentIndex(1);
        control<QDoubleSpinBox>(editor,"phaseDtcwtStrength")->setValue(3.125);
        control<QDoubleSpinBox>(editor,"phaseDtcwtWeight6")->setValue(.123456);
        control<QCheckBox>(editor,"phaseDtcwtAutomaticNoise")->setChecked(false);
        control<QDoubleSpinBox>(editor,"phaseDtcwtNoiseSigma")->setValue(.023456);
        require(control<QDoubleSpinBox>(editor,"phaseDtcwtNoiseSigma")->isEnabled()
            && !control<QDoubleSpinBox>(editor,"phaseDtcwtNoiseFloor")->isEnabled(),"DTCWT noise controls");
        auto d=editor.options().dtcwt;
        require(d.levels==6 && d.filterBank==DtcwtFilterBank::NearSymA_QshiftB && d.strength==3.125
            && d.layerWeights[5]==.123456 && d.noiseSigma==.023456,"DTCWT options propagation");
        method->setCurrentIndex(0);
        require(hasActiveSwt(editor.options())&&!hasActiveDtcwt(editor.options())&&editor.options().swtStrength==2.3,"SWT selection lost");
        method->setCurrentIndex(1);require(editor.options().dtcwt.strength==3.125,"DTCWT selection lost");
        auto* dtSource=control<QComboBox>(editor,"phaseDtcwtInputSource");dtSource->setCurrentIndex(0);
        editor.setWrappedPhaseInput(true);
        require(!dtSource->isEnabled()&&editor.options().dtcwt.inputSource==SwtInputSource::NormalizedComponents,"DTCWT TIFF source");
        editor.setWrappedPhaseInput(false);require(dtSource->currentIndex()==0,"DTCWT source restore");
        editor.setBusy(true);require(!method->isEnabled()&&!control<QSpinBox>(editor,"phaseDtcwtLevels")->isEnabled(),"DTCWT busy");
        editor.setBusy(false);
        require(editor.description().contains(QStringLiteral("DTCWT")),"DTCWT summary missing");
        control<QPushButton>(editor,"phaseStageSelect0")->click();
        require(validatePhaseEnhancement(editor.options(), &error), error.c_str());
        editor.resize(600, editor.sizeHint().height()); editor.show(); app.processEvents();
        editor.grab().save(QString::fromLocal8Bit(argv[1]));
        QFont large = editor.font(); large.setPointSizeF(large.pointSizeF() * 1.5); editor.setFont(large);
        editor.resize(360, qMax(editor.sizeHint().height(), editor.layout()->totalHeightForWidth(360))); app.processEvents();
        for (auto* child : editor.findChildren<QWidget*>()) {
            if (!child->isVisible() || child->isWindow() || bands->isAncestorOf(child)) continue;
            const QPoint pos = child->mapTo(&editor, QPoint());
            require(pos.x() >= 0 && pos.x() + child->width() <= editor.width(), "narrow/large-font horizontal clipping");
            require(pos.y() >= 0 && pos.y() + child->height() <= editor.height(), "narrow/large-font vertical clipping");
        }
        editor.grab().save(QString::fromLocal8Bit(argv[2]));
        tv->setFocus(); app.processEvents();
        QKeyEvent press(QEvent::KeyPress, Qt::Key_Tab, Qt::NoModifier); QApplication::sendEvent(tv, &press);
        require(editor.focusWidget() && editor.focusWidget() != tv, "TV keyboard focus trap");
        std::cout << "PASS four-stage controls, callbacks, TIFF sources, busy state, reordering, bands, FFT sizing and narrow/large-font layout\n";
        return 0;
    } catch (const std::exception& e) { std::cerr << "FAIL " << e.what() << '\n'; return 1; }
}
