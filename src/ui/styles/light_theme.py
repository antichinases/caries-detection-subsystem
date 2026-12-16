from PyQt5.QtGui import QColor
from PyQt5.QtGui import QColor, QPalette
from PyQt5.QtWidgets import QApplication

# Цвета ограничивающих рамок ИИ на негатоскопе
CARIES_COLOR = QColor(212, 160, 23)        # Жёлтый — кариес эмали (Caries)
DEEP_CARIES_COLOR = QColor(211, 47, 47)    # Красный — глубокий кариес (Deep_Caries)
HIGHLIGHT_COLOR = QColor(0, 120, 215)      # Синий — выделенная в таблице рамка
CONFIRMED_TEXT_COLOR = QColor(27, 130, 56) # Зелёный — статус подтверждения


def get_detection_color(class_id: int) -> QColor:
    """Возвращает цвет рамки по идентификатору класса кариеса."""
    if class_id == 1:
        return DEEP_CARIES_COLOR
    return CARIES_COLOR

def apply_light_theme(app: QApplication) -> None:
    """Применяет стандартную светлую (белую) палитру Fusion без кастомного дизайна."""
    app.setStyle("Fusion")
    palette = QPalette()
    palette.setColor(QPalette.Window, QColor(248, 249, 250))
    palette.setColor(QPalette.WindowText, QColor(0, 0, 0))
    palette.setColor(QPalette.Base, QColor(255, 255, 255))
    palette.setColor(QPalette.AlternateBase, QColor(245, 245, 245))
    palette.setColor(QPalette.ToolTipBase, QColor(255, 255, 255))
    palette.setColor(QPalette.ToolTipText, QColor(0, 0, 0))
    palette.setColor(QPalette.Text, QColor(0, 0, 0))
    palette.setColor(QPalette.Button, QColor(245, 245, 245))
    palette.setColor(QPalette.ButtonText, QColor(0, 0, 0))
    palette.setColor(QPalette.BrightText, QColor(211, 47, 47))
    palette.setColor(QPalette.Highlight, QColor(0, 120, 215))
    palette.setColor(QPalette.HighlightedText, QColor(255, 255, 255))
    app.setPalette(palette)