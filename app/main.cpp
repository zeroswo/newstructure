#include "mainwindow.h"

#include <QApplication>
#include <QCoreApplication>

int main(int argc, char* argv[])
{
    QCoreApplication::setAttribute(Qt::AA_EnableHighDpiScaling);
    QCoreApplication::setAttribute(Qt::AA_UseHighDpiPixmaps);

    QApplication application(argc, argv);
    QCoreApplication::setOrganizationName(QStringLiteral("StructureLightLab"));
    QCoreApplication::setApplicationName(QStringLiteral("structure_light"));

    MainWindow window;
    window.show();
    return application.exec();
}
