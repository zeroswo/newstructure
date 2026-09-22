#ifndef DEVELOPERTESTPAGE_H
#define DEVELOPERTESTPAGE_H

#include <QImage>
#include <QRect>
#include <QWidget>

#include <array>
#include <cstddef>
#include <memory>
#include <vector>

class ImageView;
class ThreeFrequencyFourStepReconstructor;
class QCheckBox;
class QComboBox;
class QDoubleSpinBox;
class QGroupBox;
class QLabel;
class QLineEdit;
class QPushButton;
class QSpinBox;

class DeveloperTestPage : public QWidget
{
    Q_OBJECT

public:
    explicit DeveloperTestPage(QWidget* parent = nullptr);
    ~DeveloperTestPage() override;

private:
    enum class DisplayMapKind
    {
        ProjectorCoordinate,
        WrappedPhase,
        Scalar,
        SignedScalar,
        GrayscaleScalar,
        GrayscaleZeroBased,
        GrayscaleSigned
    };

    enum class DiagnosticMapKind
    {
        WrappedPhase,
        AverageIntensity,
        CosineComponent,
        SineComponent,
        Modulation,
        Residual,
        NormalizedResidual
    };

    struct DisplayMap
    {
        QString name;
        QString fileBaseName;
        QString unit;
        DisplayMapKind kind = DisplayMapKind::ProjectorCoordinate;
        int cameraSide = 0;
        int width = 0;
        int height = 0;
        std::size_t evaluatedPixelCount = 0;
        std::size_t validPixelCount = 0;
        float minimum = 0.0F;
        float maximum = 0.0F;
        bool phaseDependent = true;
        std::vector<float> values;
        QImage preview;
    };

    void buildUi();
    QWidget* createControlPanel(QWidget* parent);
    QWidget* createDisplayPanel(QWidget* parent);
    void connectUi();
    void selectDataDirectory();
    void selectDifferenceImage(int imageIndex);
    void computeImageDifference();
    bool loadDataDirectory(const QString& rootPath);
    void computePhaseMaps();
    void computeDiagnosticMap(DiagnosticMapKind kind);
    void updateModeUi();
    void updateAvailableActions();
    void updateDisplayedMap();
    void showSourceImage();
    int storeDisplayMap(DisplayMap map);
    void clearPhaseMaps(const QString& reason = QString());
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
    DisplayMap makeDisplayMap(const QString& name,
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
                              std::vector<float> values) const;

    QLineEdit* dataDirectoryEdit_ = nullptr;
    QLabel* dataStatusLabel_ = nullptr;
    QPushButton* selectDataDirectoryButton_ = nullptr;
    QPushButton* phaseModeButton_ = nullptr;
    QComboBox* cameraSideCombo_ = nullptr;
    QComboBox* directionCombo_ = nullptr;
    QComboBox* frequencyCombo_ = nullptr;
    QComboBox* phaseStepCombo_ = nullptr;
    QPushButton* showSourceButton_ = nullptr;
    std::array<QLineEdit*, 2> differenceImageEdits_{{nullptr, nullptr}};
    std::array<QPushButton*, 2> selectDifferenceImageButtons_{{nullptr, nullptr}};
    QPushButton* computeDifferenceButton_ = nullptr;
    std::array<std::array<QSpinBox*, 3>, 2> fringePeriodSpinBoxes_{};
    std::array<QCheckBox*, 2> middleOrderConsistencyCheckBoxes_{{nullptr, nullptr}};
    std::array<QCheckBox*, 2> residualCheckBoxes_{{nullptr, nullptr}};
    std::array<QDoubleSpinBox*, 2> residualSpinBoxes_{{nullptr, nullptr}};
    std::array<QDoubleSpinBox*, 2> modulationSpinBoxes_{{nullptr, nullptr}};
    QGroupBox* projectorYParameterBox_ = nullptr;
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
    QPushButton* selectRoiButton_ = nullptr;
    QPushButton* clearRoiButton_ = nullptr;
    QPushButton* saveCurrentButton_ = nullptr;
    QPushButton* saveAllButton_ = nullptr;
    ImageView* imageView_ = nullptr;
    QLabel* mapInfoLabel_ = nullptr;
    QLabel* summaryLabel_ = nullptr;

    std::array<QImage, 24> leftImages_;
    std::array<QImage, 24> rightImages_;
    std::array<QRect, 2> cameraRois_;
    std::vector<DisplayMap> displayMaps_;
    std::unique_ptr<ThreeFrequencyFourStepReconstructor> reconstructor_;
    int loadedImageCount_ = 0;
    bool imagesLoaded_ = false;
    bool phaseMapsAvailable_ = false;
    bool computationRunning_ = false;
    bool sourcePreviewActive_ = true;
};

#endif // DEVELOPERTESTPAGE_H
