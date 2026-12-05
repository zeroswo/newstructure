#ifndef MEASUREMENTPAGESTYLE_H
#define MEASUREMENTPAGESTYLE_H

#include <QString>

inline QString measurementPageStyle()
{
    return QStringLiteral(
        "#offlineContent, #developerContent, #stitchContent { background: #f8fafc; }"
        "#pageTitle { font-size: 26px; font-weight: 600; color: #1f2933; }"
        "#pageSubtitle { font-size: 15px; color: #52606d; }"
        "#summaryLabel { color: #1f2933; font-weight: 500; }"
        "QGroupBox { background: #ffffff; border: 1px solid #d9e2ec; "
        "border-radius: 5px; margin-top: 12px; font-size: 16px; "
        "font-weight: 600; color: #1f2933; }"
        "QGroupBox::title { subcontrol-origin: margin; left: 12px; padding: 0 5px; }"
        "QLabel, QCheckBox, QLineEdit, QComboBox, QSpinBox, QDoubleSpinBox, QTextEdit, QListWidget { font-size: 15px; }"
        "QLineEdit, QComboBox, QSpinBox, QDoubleSpinBox, QTextEdit, QListWidget { border: 1px solid #bcccdc; "
        "border-radius: 4px; background: #ffffff; }"
        "QLineEdit, QComboBox, QSpinBox, QDoubleSpinBox { padding: 5px 8px; }"
        "#parameterColumn QLabel, #parameterColumn QCheckBox { font-size: 16px; }"
        "#parameterColumn QComboBox, #parameterColumn QAbstractSpinBox { "
        "font-size: 17px; min-height: 30px; padding: 5px 10px; }"
        "#parameterColumn QAbstractSpinBox QLineEdit { font-size: 17px; border: 0; padding: 0; }"
        "#parameterColumn QTableWidget QAbstractSpinBox { min-height: 0; padding: 0 4px; }"
        "QListWidget { outline: 0; padding: 4px; }"
        "QListWidget::item { min-height: 32px; padding: 3px 8px; border-radius: 3px; }"
        "QListWidget::item:selected { background: #dbeafe; color: #1d4ed8; }"
        "QPushButton { min-height: 28px; padding: 6px 12px; border: 1px solid #9fb3c8; "
        "border-radius: 4px; background: #ffffff; color: #243b53; font-size: 15px; }"
        "QPushButton:hover { border-color: #2f80ed; color: #1d4ed8; background: #f0f7ff; }"
        "QPushButton:pressed { background: #dbeafe; }"
        "QPushButton:focus, QLineEdit:focus, QComboBox:focus, QSpinBox:focus, QDoubleSpinBox:focus { border-color: #2f80ed; }"
        "QPushButton:checked { border-color: #e11d48; color: #be123c; background: #fff1f2; }"
        "QPushButton:disabled { color: #9aa5b1; background: #edf1f5; border-color: #d9e2ec; }"
        "QPushButton#actionButton { text-align: left; min-height: 40px; font-weight: 500; }");

}

#endif // MEASUREMENTPAGESTYLE_H
