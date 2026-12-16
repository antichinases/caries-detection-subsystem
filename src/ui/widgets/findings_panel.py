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
    export_pdf_requested = pyqtSignal()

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
        self.table.cellClicked.connect(self._on_row_clicked)
        header = self.table.horizontalHeader()
        header.setSectionResizeMode(0, QHeaderView.ResizeToContents)
        header.setSectionResizeMode(1, QHeaderView.Stretch)
        header.setSectionResizeMode(2, QHeaderView.ResizeToContents)
        header.setSectionResizeMode(3, QHeaderView.ResizeToContents)
        header.setSectionResizeMode(4, QHeaderView.ResizeToContents)
        self._main_layout.addWidget(self.table, stretch=2)

        self.comment_label = QLabel("Комментарий врача:")
        self.comment_edit = QPlainTextEdit()
        self.comment_edit.setPlaceholderText("Введите клинический комментарий по снимку...")
        self.comment_edit.setMaximumHeight(130)

        self._main_layout.addWidget(self.comment_label)
        self._main_layout.addWidget(self.comment_edit, stretch=1)

        self.export_pdf_btn = QPushButton("Экспорт в PDF")
        self.export_pdf_btn.clicked.connect(self.export_pdf_requested.emit)
        self._main_layout.addWidget(self.export_pdf_btn)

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

    def set_detections(self, detections: List[Dict]) -> None:
        """Загружает список детекций и заполняет таблицу находок."""
        self._detections = list(detections)
        self._render_table()

    def _render_table(self) -> None:
        visible = self._visible_detections()
        self.table.setRowCount(len(visible))

        for row, det in enumerate(visible):
            det_id = int(det["id"])

            idx_item = QTableWidgetItem(str(row + 1))
            idx_item.setData(Qt.UserRole, det_id)
            idx_item.setTextAlignment(Qt.AlignCenter)

            label_item = QTableWidgetItem(str(det["label"]))
            conf_item = QTableWidgetItem(f"{float(det['confidence']):.2f}")
            conf_item.setTextAlignment(Qt.AlignCenter)

            status_item = self._create_status_item(det.get("is_confirmed"))

            self.table.setItem(row, 0, idx_item)
            self.table.setItem(row, 1, label_item)
            self.table.setItem(row, 2, conf_item)
            self.table.setItem(row, 3, status_item)
            self.table.setCellWidget(row, 4, self._create_actions_widget(det_id))

        self._update_summary()

    def _create_status_item(self, is_confirmed: Optional[bool]) -> QTableWidgetItem:
        return QTableWidgetItem("Ожидает")

    def _create_actions_widget(self, detection_id: int) -> QWidget:
        return QWidget()

    def _create_actions_widget(self, detection_id: int) -> QWidget:
        container = QWidget()
        layout = QHBoxLayout(container)
        layout.setContentsMargins(2, 2, 2, 2)
        layout.setSpacing(4)

        confirm_btn = QPushButton("Подтв.")
        confirm_btn.setToolTip("Подтвердить очаг кариеса")
        confirm_btn.clicked.connect(lambda _, did=detection_id: self._emit_status(did, True))

        reject_btn = QPushButton("Откл.")
        reject_btn.setToolTip("Отклонить как артефакт (скрыть рамку)")
        reject_btn.clicked.connect(lambda _, did=detection_id: self._emit_status(did, False))

        layout.addWidget(confirm_btn)
        layout.addWidget(reject_btn)
        return container

    def _emit_status(self, detection_id: int, is_confirmed: bool) -> None:
        self.detection_status_changed.emit(detection_id, is_confirmed)

    def update_detection_status(self, detection_id: int, is_confirmed: Optional[bool]) -> None:
        """Обновляет статус подтверждения очага в таблице и счётчике."""
        for det in self._detections:
            if int(det["id"]) == detection_id:
                det["is_confirmed"] = is_confirmed
                break
        self._render_table()

    def _create_status_item(self, is_confirmed: Optional[bool]) -> QTableWidgetItem:
        if is_confirmed is True:
            item = QTableWidgetItem("Подтверждён")
            item.setForeground(CONFIRMED_TEXT_COLOR)
        elif is_confirmed is False:
            item = QTableWidgetItem("Артефакт")
            item.setForeground(DEEP_CARIES_COLOR)
        else:
            item = QTableWidgetItem("Ожидает")
        item.setTextAlignment(Qt.AlignCenter)
        return item

    def _on_row_clicked(self, row: int, _column: int) -> None:
        idx_item = self.table.item(row, 0)
        if idx_item is None:
            return
        det_id = idx_item.data(Qt.UserRole)
        if det_id is not None:
            self.detection_selected.emit(int(det_id))

    def set_conf_threshold(self, threshold: float) -> None:
        """Фильтрует строки таблицы по текущему порогу уверенности."""
        self._conf_threshold = float(threshold)
        self._render_table()

    def get_doctor_comment(self) -> str:
        """Возвращает текст комментария врача."""
        return self.comment_edit.toPlainText().strip()

    def set_doctor_comment(self, text: str) -> None:
        """Устанавливает текст комментария врача."""
        self.comment_edit.setPlainText(text)

    def clear(self) -> None:
        """Очищает таблицу находок, счётчик и комментарий врача."""
        self._detections.clear()
        self.table.setRowCount(0)
        self.comment_edit.clear()
        self._update_summary()