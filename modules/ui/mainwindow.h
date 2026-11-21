#ifndef MAINWINDOW_H
#define MAINWINDOW_H

#include <QMainWindow>

class QPushButton;
class QFrame;
class QLabel;
class QResizeEvent;
class QStackedWidget;

class MainWindow : public QMainWindow
{
    Q_OBJECT

public:
    explicit MainWindow(QWidget* parent = nullptr);

protected:
    void resizeEvent(QResizeEvent* event) override;

private:
    void buildUi();
    QWidget* createNavigationPanel();
    QPushButton* createNavigationButton(const QString& text);
    void switchPage(int index);
    void updateNavigationLayout();

    QFrame* navigationPanel_ = nullptr;
    QLabel* navigationTitle_ = nullptr;
    QStackedWidget* pages_ = nullptr;
    QPushButton* offlineButton_ = nullptr;
    QPushButton* developerTestButton_ = nullptr;
    QPushButton* pointCloudStitchButton_ = nullptr;
};

#endif // MAINWINDOW_H
