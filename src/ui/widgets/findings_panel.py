from typing import Dict, List, Optional

from PyQt5.QtCore import Qt, pyqtSignal
from PyQt5.QtWidgets import (
    QAbstractItemView,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QPlainTextEdit,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from src.ui.styles.light_theme import CONFIRMED_TEXT_COLOR, DEEP_CARIES_COLOR


class FindingsPanel(QWidget):
    """Правая панель СППР: таблица найденных очагов, валидация врачом и комментарий."""

    detection_status_changed = pyqtSignal(int, bool)
    detection_selected = pyqtSignal(int)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumWidth(310)
        self._detections: List[Dict] = []
        self._conf_threshold: float = 0.0
        self._main_layout = QVBoxLayout(self)
        self._main_layout.setSpacing(8)