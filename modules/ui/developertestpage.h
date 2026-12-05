#ifndef DEVELOPERTESTPAGE_H
#define DEVELOPERTESTPAGE_H

#include "backgroundtask.h"

#include <opencv2/core/mat.hpp>
#include <QImage>
#include <QRect>
#include <QPointer>
#include <QWidget>

#include <array>
#include <atomic>
#include <cstddef>
#include <memory>
#include <vector>

class PhaseEnhancementEditor;
class RefractiveOptimizationEditor;
class ImageView;
class ThreeFrequencyFourStepReconstructor;
class QCheckBox;
class QComboBox;
class QDoubleSpinBox;
class QGroupBox;
class QLabel;
class QLineEdit;
class QListWidget;
class QPushButton;
class QSpinBox;
class QStackedWidget;
class QTextEdit;
class QThread;
namespace cv { class Mat; }

class DeveloperTestPage : public QWidget
{
    Q_OBJECT

public:
    explicit DeveloperTestPage(QWidget* parent = nullptr);
    ~DeveloperTestPage() override;

private:
    friend struct TiffPhaseUiTest;
    bool phaseInputMode() const;
    void switchInputMode();
    friend struct ModulationBandsUiTest;
    friend struct PointResidualUiTest;
    friend struct PhaseTuningUiTest;
    friend struct ImageFftUiTest;
    enum class DisplayMapKind
    {
        ProjectorCoordinate,
        WrappedPhase,
        Scalar,
        SignedScalar,
        GrayscaleScalar,
        GrayscaleZeroBased,
        GrayscaleSigned,
        ModulationBands,
        PointCloudNormalResidual,
        PointCloudFitStatus
    };

    enum class DiagnosticMapKind
    {
        WrappedPhase,
        AverageIntensity,
        CosineComponent,
        SineComponent,
        Modulation,
        Residual,
        NormalizedResidual,
        ModulationBands
    };

    struct DisplayMap
    {
        QString name;
        QString fileBaseName;
        QString unit;
        QString detail;
        DisplayMapKind kind = DisplayMapKind::ProjectorCoordinate;
        int cameraSide = 0;
        int width = 0;
        int height = 0;
        QRect dataRegion; ///< Actual calculation ROI, fixed when this result is generated.
        std::size_t evaluatedPixelCount = 0;
        std::size_t validPixelCount = 0;
        float minimum = 0.0F;
        float maximum = 0.0F;
        bool phaseDependent = true;
        std::array<double, 2> modulationBandThresholds{};
        std::array<std::size_t, 3> modulationBandCounts{};
        std::vector<float> values;
        QImage preview;
    };

    void buildUi();
    QWidget* createPathPanel(QWidget* parent);
    QWidget* createParameterPanel(QWidget* parent);
    QWidget* createWorkflowPanel(QWidget* parent);
    QWidget* createExecutionPanel(QWidget* parent);
    QWidget* createDisplayPanel(QWidget* parent);
    void setStatus(const QString& message);
    void connectUi();
    void selectDataDirectory();
    bool loadDataDirectory(const QString& rootPath);
    bool refreshCalibrationRois(bool resetRois = false);
    void computePhaseMaps();
    void computePointResidual();
    void runAutomaticTuning();
    struct RegionInput;
    RegionInput regionInput(int cameraSide) const;
    static bool selectCalculationRegion(const RegionInput& input, QRect* region, QString* errorMessage);
    bool calculationRegion(int cameraSide, QRect* region, QString* errorMessage) const;
    void computeDiagnosticMap(DiagnosticMapKind kind);
    void finishDiagnosticMaps(std::vector<DisplayMap> maps, const QString& error, qint64 elapsed);
    void updateModeUi();
    void updateAvailableActions();
    void updateDisplayedMap();
    void showSourceImage();
    void analyzeCurrentImageFft();
    bool currentFftInput(cv::Mat* input, QString* source, QRect* region,
                         QString* note, QString* error) const;
    int storeDisplayMap(DisplayMap map);
    void clearPhaseMaps(const QString& reason = QString(), bool onlyPointResidual = false);
    void updateModulationBandControls();
    void handleRoiSelected(const QRect& roi);
    void clearCurrentRoi();
    void saveCurrentDisplayedImage();
    void saveAllMaps();
    bool saveMapFiles(const DisplayMap& map,
                      const QString& basePath,
                      QString* errorMessage) const;
    bool dualPhaseMode() const;
    int requiredImageCount() const;
    int selectedCameraSide() const;
    int selectedDirection() const;
    int selectedFrequency() const;
    int selectedPhaseStep() const;
    const QImage& selectedSourceImage() const;
    std::array<int, 3> fringePeriods(int direction) const;
    const DisplayMap* currentDisplayMap() const;
    static DisplayMap makeDisplayMap(const QString& name,
                              const QString& fileBaseName,
                              DisplayMapKind kind,
                              const QString& unit,
                              int cameraSide,
                              int fullWidth,
                              int fullHeight,
                              int originX,
                              int originY,
                              int regionWidth,
                              int regionHeight,
                              std::vector<float> values,
                              float displayUpperBound = 0.0F,
                              std::array<double, 2> modulationThresholds = {});

    QLineEdit* dataDirectoryEdit_ = nullptr;
    QLabel* dataStatusLabel_ = nullptr;
    QListWidget* imageList_ = nullptr;
    QPushButton* inputModeButton_ = nullptr;
    QPushButton* selectDataDirectoryButton_ = nullptr;
    QPushButton* phaseModeButton_ = nullptr;
    QComboBox* cameraSideCombo_ = nullptr;
    QComboBox* directionCombo_ = nullptr;
    QComboBox* frequencyCombo_ = nullptr;
    QComboBox* phaseStepCombo_ = nullptr;
    QPushButton* showSourceButton_ = nullptr;
    QComboBox* parameterModeCombo_ = nullptr;
    QStackedWidget* parameterStack_ = nullptr;
    std::array<std::array<QSpinBox*, 3>, 2> fringePeriodSpinBoxes_{};
    std::array<QCheckBox*, 2> middleOrderConsistencyCheckBoxes_{{nullptr, nullptr}};
    std::array<QCheckBox*, 2> residualCheckBoxes_{{nullptr, nullptr}};
    std::array<QDoubleSpinBox*, 2> residualSpinBoxes_{{nullptr, nullptr}};
    std::array<QDoubleSpinBox*, 2> modulationSpinBoxes_{{nullptr, nullptr}};
    std::array<QCheckBox*, 2> modulationRegionCheckBoxes_{{nullptr, nullptr}};
    QDoubleSpinBox* componentRelativeSizeSpinBox_ = nullptr;
    QGroupBox* projectorYParameterBox_ = nullptr;
    PhaseEnhancementEditor* phaseEnhancementEditor_ = nullptr;
    QGroupBox* pointResidualBox_ = nullptr;
    QLineEdit* calibrationEdit_ = nullptr;
    QPushButton* calibrationBrowseButton_ = nullptr;
    QComboBox* subpixelMethodCombo_ = nullptr;
    RefractiveOptimizationEditor* refractiveOptimizationEditor_ = nullptr;
    std::array<QDoubleSpinBox*, 2> matchingRadiusSpinBoxes_{};
    QDoubleSpinBox* epipolarRadiusSpinBox_ = nullptr;
    QSpinBox* pointWindowSpinBox_ = nullptr;
    QSpinBox* pointMinimumNeighborsSpinBox_ = nullptr;
    QDoubleSpinBox* pointSpatialSigmaSpinBox_ = nullptr;
    QCheckBox* pointRobustCheckBox_ = nullptr;
    QDoubleSpinBox* pointHuberFactorSpinBox_ = nullptr;
    QDoubleSpinBox* pointColorUpperSpinBox_ = nullptr;
    QPushButton* pointResidualButton_ = nullptr;
    QPushButton* automaticTuningButton_ = nullptr;
    std::shared_ptr<std::atomic_bool> tuningCancellation_;
    QPointer<QThread> pointWorker_;
    std::array<QDoubleSpinBox*, 2> modulationBandThresholdSpinBoxes_{{nullptr, nullptr}};
    QPushButton* modulationBandsButton_ = nullptr;
    QLabel* modulationBandLegendLabel_ = nullptr;
    QPushButton* computeButton_ = nullptr;
    QPushButton* wrappedPhaseButton_ = nullptr;
    QPushButton* averageIntensityButton_ = nullptr;
    QPushButton* cosineComponentButton_ = nullptr;
    QPushButton* sineComponentButton_ = nullptr;
    QPushButton* modulationButton_ = nullptr;
    QPushButton* residualButton_ = nullptr;
    QPushButton* normalizedResidualButton_ = nullptr;

    QComboBox* mapCombo_ = nullptr;
    QPushButton* fitButton_ = nullptr;
    QPushButton* fftButton_ = nullptr;
    QPushButton* selectRoiButton_ = nullptr;
    QPushButton* clearRoiButton_ = nullptr;
    QPushButton* saveCurrentButton_ = nullptr;
    QPushButton* saveAllButton_ = nullptr;
    ImageView* imageView_ = nullptr;
    QLabel* mapInfoLabel_ = nullptr;
    QLabel* summaryLabel_ = nullptr;
    QTextEdit* logBox_ = nullptr;

    std::array<cv::Mat, 6> leftPhases_, rightPhases_;
    std::array<cv::Rect, 6> leftPhaseRegions_, rightPhaseRegions_;
    std::array<QImage, 24> leftImages_;
    std::array<QImage, 24> rightImages_;
    std::array<QRect, 2> cameraRois_;
    std::array<QRect, 2> calibrationRois_;
    std::array<bool, 2> roiEdited_{};
    std::array<bool, 2> priorAutomaticRoi_{{true, true}};
    std::vector<DisplayMap> displayMaps_;
    std::unique_ptr<ThreeFrequencyFourStepReconstructor> reconstructor_;
    int loadedImageCount_ = 0;
    bool imagesLoaded_ = false;
    bool phaseMapsAvailable_ = false;
    bool computationRunning_ = false;
    BackgroundTask mapTask_;
    bool sourcePreviewActive_ = true;
};

#endif // DEVELOPERTESTPAGE_H
