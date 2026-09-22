#ifndef MAINWINDOW_H
#define MAINWINDOW_H

#include <QMainWindow>

class QPushButton;
class QStackedWidget;

class MainWindow : public QMainWindow
{
    Q_OBJECT

public:
    explicit MainWindow(QWidget* parent = nullptr);

private:
    void buildUi();
    QWidget* createNavigationPanel();
    QPushButton* createNavigationButton(const QString& text);
    void switchPage(int index);

    QStackedWidget* pages_ = nullptr;
    QPushButton* offlineButton_ = nullptr;
    QPushButton* developerTestButton_ = nullptr;
};

#endif // MAINWINDOW_H
