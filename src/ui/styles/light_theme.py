from PyQt5.QtGui import QColor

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