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
        self.summary_label = QLabel("Найдено: 0 | Подтверждено: 0 | Отклонено: 0")
        self._main_layout.addWidget(self.summary_label)
        self.table = QTableWidget(0, 5)
        self.table.setHorizontalHeaderLabels(["#", "Класс", "Увер.", "Статус", "Действия"])
        self.table.verticalHeader().setVisible(False)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SingleSelection)
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        header = self.table.horizontalHeader()
        header.setSectionResizeMode(0, QHeaderView.ResizeToContents)
        header.setSectionResizeMode(1, QHeaderView.Stretch)
        header.setSectionResizeMode(2, QHeaderView.ResizeToContents)
        header.setSectionResizeMode(3, QHeaderView.ResizeToContents)
        header.setSectionResizeMode(4, QHeaderView.ResizeToContents)
        self._main_layout.addWidget(self.table, stretch=2)

    def _update_summary(self) -> None:
        visible = self._visible_detections()
        total = len(visible)
        confirmed = sum(1 for d in visible if d.get("is_confirmed") is True)
        rejected = sum(1 for d in visible if d.get("is_confirmed") is False)
        self.summary_label.setText(
            f"Найдено: {total} | Подтверждено: {confirmed} | Отклонено: {rejected}"
        )

    def _visible_detections(self) -> List[Dict]:
        return [d for d in self._detections if float(d.get("confidence", 0.0)) >= self._conf_threshold]