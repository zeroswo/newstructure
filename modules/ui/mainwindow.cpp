#include "mainwindow.h"

#include "developertestpage.h"
#include "offlinepage.h"

#include <QApplication>
#include <QFrame>
#include <QHBoxLayout>
#include <QLabel>
#include <QPushButton>
#include <QScreen>
#include <QStackedWidget>
#include <QStatusBar>
#include <QVBoxLayout>

MainWindow::MainWindow(QWidget* parent)
    : QMainWindow(parent)
{
    buildUi();
}

void MainWindow::buildUi()
{
    setWindowTitle(QStringLiteral("双目三频四步结构光测量与开发测试系统"));
    setMinimumSize(1280, 780);

    const QScreen* screen = QApplication::primaryScreen();
    const QRect available = screen
        ? screen->availableGeometry()
        : QRect(0, 0, 1600, 900);
    if (available.width() >= 2400 && available.height() >= 1300) {
        resize(2100, 1180);
    } else {
        resize(1600, 940);
    }

    auto* root = new QWidget(this);
    root->setObjectName(QStringLiteral("windowRoot"));
    auto* rootLayout = new QHBoxLayout(root);
    rootLayout->setContentsMargins(0, 0, 0, 0);
    rootLayout->setSpacing(0);

    rootLayout->addWidget(createNavigationPanel());

    pages_ = new QStackedWidget(root);
    pages_->addWidget(new OfflinePage(pages_));
    pages_->addWidget(new DeveloperTestPage(pages_));
    rootLayout->addWidget(pages_, 1);

    root->setStyleSheet(QStringLiteral("#windowRoot { background: #f8fafc; }"));
    setCentralWidget(root);

    statusBar()->setStyleSheet(QStringLiteral(
        "QStatusBar { min-height: 30px; font-size: 14px; color: #52606d; "
        "background: #ffffff; border-top: 1px solid #d9e2ec; }"));
    switchPage(0);
}

QWidget* MainWindow::createNavigationPanel()
{
    auto* panel = new QFrame(this);
    panel->setObjectName(QStringLiteral("navigationPanel"));
    panel->setFixedWidth(280);

    auto* layout = new QVBoxLayout(panel);
    layout->setContentsMargins(24, 28, 24, 24);
    layout->setSpacing(12);

    auto* title = new QLabel(QStringLiteral("双目三频四步\n结构光测量系统"), panel);
    title->setObjectName(QStringLiteral("appTitle"));
    title->setWordWrap(true);
    layout->addWidget(title);

    auto* subtitle = new QLabel(QStringLiteral("离线测量与算法调试"), panel);
    subtitle->setObjectName(QStringLiteral("appSubtitle"));
    layout->addWidget(subtitle);
    layout->addSpacing(28);

    offlineButton_ = createNavigationButton(QStringLiteral("离线测量"));
    developerTestButton_ = createNavigationButton(QStringLiteral("开发者测试"));
    layout->addWidget(offlineButton_);
    layout->addWidget(developerTestButton_);
    layout->addStretch();

    auto* phaseBadge = new QLabel(QStringLiteral("当前阶段\nCUDA 匹配与点云重建"), panel);
    phaseBadge->setObjectName(QStringLiteral("phaseBadge"));
    phaseBadge->setAlignment(Qt::AlignCenter);
    phaseBadge->setWordWrap(true);
    layout->addWidget(phaseBadge);

    connect(offlineButton_, &QPushButton::clicked,
            this, [this]() { switchPage(0); });
    connect(developerTestButton_, &QPushButton::clicked,
            this, [this]() { switchPage(1); });

    panel->setStyleSheet(QStringLiteral(
        "#navigationPanel { background: #1f2933; }"
        "#appTitle { color: #f8fafc; font-size: 24px; font-weight: 600; line-height: 1.35; }"
        "#appSubtitle { color: #b8c2cc; font-size: 15px; }"
        "#phaseBadge { color: #b8c2cc; background: #273849; border: 1px solid #3e4c59; "
        "border-radius: 5px; padding: 12px; font-size: 14px; }"
        "QPushButton { min-height: 48px; padding: 10px 14px; border: none; "
        "border-radius: 4px; color: #d9e2ec; background: transparent; "
        "text-align: left; font-size: 17px; }"
        "QPushButton:hover { background: #334e68; }"
        "QPushButton:checked { background: #2f80ed; color: white; }"));
    return panel;
}

QPushButton* MainWindow::createNavigationButton(const QString& text)
{
    auto* button = new QPushButton(text, this);
    button->setCheckable(true);
    button->setCursor(Qt::PointingHandCursor);
    return button;
}

void MainWindow::switchPage(int index)
{
    if (pages_ == nullptr || index < 0 || index >= pages_->count()) {
        return;
    }
    pages_->setCurrentIndex(index);
    offlineButton_->setChecked(index == 0);
    developerTestButton_->setChecked(index == 1);
    statusBar()->showMessage(index == 0
        ? QStringLiteral("离线测量：ROI · 相位/调制度判死 · 坐标矫正 · 像素匹配 · 点云重建")
        : QStringLiteral("开发者测试：原图 ROI · 绝对/包裹相位 · A/C/S/B · 残差与归一化残差"));
}
