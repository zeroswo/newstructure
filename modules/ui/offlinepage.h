#ifndef OFFLINEPAGE_H
#define OFFLINEPAGE_H

#include "backgroundtask.h"

#include <opencv2/core/mat.hpp>
#include <QImage>
#include <QRect>
#include <QVector3D>
#include <QWidget>

#include <array>
#include <memory>
#include <vector>

class PhaseEnhancementEditor;
class RefractiveOptimizationEditor;
class ImageView;
class PointCloudViewer;
class ThreeFrequencyFourStepReconstructor;
enum class SubpixelRefinementMethod;
enum class ThreeFrequencyFourStepPreset;
struct ThreeFrequencyFourStepResult;
struct ThreeFrequencyFourStepRorOptions;
struct ThreeFrequencyFourStepRorStatistics;
struct ThreeFrequencyFourStepPoint;
class QCheckBox;
class QBoxLayout;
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

class OfflinePage : public QWidget
{
    Q_OBJECT

public:
    explicit OfflinePage(QWidget* parent = nullptr);
    ~OfflinePage() override;
    bool loadDataDirectory(const QString& rootPath);

private:
    friend struct TiffPhaseUiTest;
    bool phaseInputMode() const;
    void loadReconstructionPreset(ThreeFrequencyFourStepPreset preset);
    void switchInputMode();
    void buildUi();
    QWidget* createPathPanel(QWidget* parent);
    QWidget* createParameterPanel(QWidget* parent);
    QWidget* createWorkflowPanel(QWidget* parent);
    QWidget* createExecutionPanel(QWidget* parent);
    QWidget* createImagePanel(QWidget* parent);
    void connectUi();

    void selectDataDirectory();
    void selectCalibrationFile();
    bool refreshCalibrationRois(bool resetRois = false);
    void buildCoordinateLut();
    void runReconstruction();
    void filterPointCloud();
    void showPointCloud();
    void exportPointCloud();
    void requestPointCloud(const QString& exportPath);
    void finishReconstruction(const ThreeFrequencyFourStepResult& result, bool succeeded,
                              const QString& message, qint64 elapsed, SubpixelRefinementMethod method, bool dual);
    void finishPointCloudFilter(const ThreeFrequencyFourStepRorStatistics& statistics, bool succeeded,
                               const QString& message, qint64 elapsed, const ThreeFrequencyFourStepRorOptions& options);
    int logicalPreviewIndex() const;
    void populateImageList();
    void setPreviewIndex(int index);
    void changePreviewIndex(int offset);
    void updateImagePreview();
    void updateAvailableActions();
    void handleRoiSelected(const QRect& roi);
    void clearCurrentRoi();
    void invalidateCoordinateLut();
    void invalidatePointCloud(const QString& reason);
    void appendLog(const QString& message);
    void updateMatchingModeUi();
    void updateFrequencyComboItems();
    bool dualPhaseMode() const;
    int displayedImageCount() const;
    std::array<int, 3> fringePeriods(int direction) const;

    QLineEdit* dataDirectoryEdit_ = nullptr;
    QLineEdit* calibrationFileEdit_ = nullptr;
    QPushButton* inputModeButton_ = nullptr;
    QPushButton* selectDataDirectoryButton_ = nullptr;
    QPushButton* selectCalibrationButton_ = nullptr;
    QPushButton* buildCoordinateLutButton_ = nullptr;
    QLabel* coordinateLutStatusLabel_ = nullptr;

    QListWidget* imageList_ = nullptr;
    QPushButton* matchingModeButton_ = nullptr;
    QBoxLayout* directionBoxesLayout_ = nullptr;
    std::array<std::array<QSpinBox*, 3>, 2> fringePeriodSpinBoxes_{};
    std::array<QCheckBox*, 2> middleOrderConsistencyCheckBoxes_{{nullptr, nullptr}};
    std::array<QCheckBox*, 2> heterodyneResidualCheckBoxes_{{nullptr, nullptr}};
    std::array<QDoubleSpinBox*, 2> heterodyneResidualThresholdSpinBoxes_{{nullptr, nullptr}};
    std::array<QDoubleSpinBox*, 2> modulationThresholdSpinBoxes_{{nullptr, nullptr}};
    PhaseEnhancementEditor* phaseEnhancementEditor_ = nullptr;
    QCheckBox* manualRoiCheckBox_ = nullptr;
    QCheckBox* modulationRegionCheckBox_ = nullptr;
    QCheckBox* pixelModulationCheckBox_ = nullptr;
    QDoubleSpinBox* componentRelativeSizeSpinBox_ = nullptr;
    QLabel* manualRoiStatusLabel_ = nullptr;
    QLabel* projectorYModulationLabel_ = nullptr;
    QGroupBox* projectorYParameterBox_ = nullptr;
    QDoubleSpinBox* epipolarSearchRadiusSpinBox_ = nullptr;
    std::array<QDoubleSpinBox*, 2> projectorCoordinateSearchRadiusSpinBoxes_{{nullptr, nullptr}};
    QLabel* secondCoordinateSearchRadiusLabel_ = nullptr;
    QPushButton* reconstructButton_ = nullptr;
    QComboBox* reconstructionPresetCombo_ = nullptr;
    QComboBox* parameterModeCombo_ = nullptr;
    QComboBox* subpixelMethodCombo_ = nullptr;
    RefractiveOptimizationEditor* refractiveOptimizationEditor_ = nullptr;
    QStackedWidget* parameterStack_ = nullptr;
    QDoubleSpinBox* rorHorizontalRadiusSpinBox_ = nullptr;
    QDoubleSpinBox* rorVerticalRadiusSpinBox_ = nullptr;
    QDoubleSpinBox* rorDisparityRadiusSpinBox_ = nullptr;
    QSpinBox* rorMinimumNeighborSpinBox_ = nullptr;
    QPushButton* filterPointCloudButton_ = nullptr;
    QPushButton* displayCloudButton_ = nullptr;
    QPushButton* exportPcdButton_ = nullptr;

    QComboBox* cameraSideCombo_ = nullptr;
    QComboBox* fringeDirectionCombo_ = nullptr;
    QComboBox* frequencyCombo_ = nullptr;
    QComboBox* phaseStepCombo_ = nullptr;
    QPushButton* previousImageButton_ = nullptr;
    QPushButton* nextImageButton_ = nullptr;
    QPushButton* fitImageButton_ = nullptr;
    QPushButton* selectRoiButton_ = nullptr;
    QPushButton* clearRoiButton_ = nullptr;
    ImageView* imageView_ = nullptr;
    QLabel* imageInfoLabel_ = nullptr;
    PointCloudViewer* pointCloudViewer_ = nullptr;
    QLabel* summaryLabel_ = nullptr;
    QTextEdit* logBox_ = nullptr;

    std::array<cv::Mat, 6> leftPhases_, rightPhases_;
    std::array<cv::Rect, 6> leftPhaseRegions_, rightPhaseRegions_;
    std::array<QImage, 24> leftImages_;
    std::array<QImage, 24> rightImages_;
    std::array<QImage, 24> leftGrayscaleImages_;
    std::array<QImage, 24> rightGrayscaleImages_;
    std::array<QString, 24> leftImageFileNames_;
    std::array<QString, 24> rightImageFileNames_;
    QRect leftRoi_;
    QRect rightRoi_;
    std::array<QRect, 2> calibrationRois_;
    std::array<bool, 2> roiEdited_{};
    bool priorAutomaticRoi_ = true;
    std::shared_ptr<const std::vector<ThreeFrequencyFourStepPoint>> pointCloudForExport_;
    std::size_t rawPointCount_ = 0;
    std::size_t currentPointCount_ = 0;
    std::unique_ptr<ThreeFrequencyFourStepReconstructor> reconstructor_;
    int loadedImageCount_ = 0;
    bool imagesLoaded_ = false;
    bool coordinateLutAvailable_ = false;
    /** @brief 当前坐标 LUT 由含玻璃折射组的标定建立：锁定双相位并改用折射三角化。 */
    bool glassRefractionActive_ = false;
    bool reconstructionRunning_ = false;
    BackgroundTask backgroundTask_;
};

#endif // OFFLINEPAGE_H
