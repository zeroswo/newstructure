#ifndef POINTCLOUDSTITCHPAGE_H
#define POINTCLOUDSTITCHPAGE_H

#include "backgroundtask.h"

#include <QString>
#include <QVector3D>
#include <QWidget>
#include <vector>

class QCheckBox;
class QDoubleSpinBox;
class QLabel;
class QLineEdit;
class QProgressBar;
class QPushButton;
class PointCloudViewer;
struct PointCloudStitchResult;

class PointCloudStitchPage : public QWidget
{
    Q_OBJECT

public:
    explicit PointCloudStitchPage(QWidget* parent = nullptr);
    ~PointCloudStitchPage() override;

private:
    void buildUi();
    void startStitching();
    void finishStitching(PointCloudStitchResult result, const QString& output,
                         const QString& error, bool icpRequested);
    void updateActions(bool running, bool hasResult);
    void openPreview();

    BackgroundTask task_;
    QWidget* inputs_ = nullptr;
    QLineEdit* source_ = nullptr;
    QLineEdit* poses_ = nullptr;
    QLineEdit* output_ = nullptr;
    QDoubleSpinBox* voxel_ = nullptr;
    QCheckBox* refine_ = nullptr;
    QLabel* status_ = nullptr;
    QLabel* summary_ = nullptr;
    QProgressBar* progress_ = nullptr;
    QPushButton* previewButton_ = nullptr;
    QPushButton* folderButton_ = nullptr;
    PointCloudViewer* viewer_ = nullptr;

    QString resultPath_;
    std::vector<QVector3D> preview_;
    bool viewerLoaded_ = false;
};

#endif // POINTCLOUDSTITCHPAGE_H
