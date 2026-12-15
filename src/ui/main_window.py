from pathlib import Path
from typing import Dict, List, Optional

from PyQt5.QtCore import Qt
from PyQt5.QtGui import QCloseEvent, QKeySequence
from PyQt5.QtWidgets import (
    QAction,
    QLabel,
    QMainWindow,
    QMessageBox,
    QSplitter,
)

from src.config import ONNX_MODEL_PATH
from src.database import crud
from src.database.schemas import RadiographCreate
from src.database.session import get_db_session
from src.ml.predictor import CariesDetector
from src.preprocessing.filters import ImagePreprocessor
from src.ui.image_loader import load_radiograph_image, numpy_to_qpixmap
from src.ui.inference_worker import DetectionWorker
from src.ui.widgets import FindingsPanel, NegatoscopeWidget, PatientPanel


class MainWindow(QMainWindow):
    """Главное окно АРМ / СППР диагностики кариеса."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("СППР диагностики кариеса — АРМ врача-стоматолога")
        self.resize(1360, 820)

        self._worker: Optional[DetectionWorker] = None
        self._cached_detector: Optional[CariesDetector] = None
        self._current_radiograph_id: Optional[int] = None

        self.patient_panel = PatientPanel(self)
        self.negatoscope = NegatoscopeWidget(self)
        self.findings_panel = FindingsPanel(self)

        self.splitter = QSplitter(Qt.Horizontal, self)
        self.splitter.addWidget(self.patient_panel)
        self.splitter.addWidget(self.negatoscope)
        self.splitter.addWidget(self.findings_panel)
        self.splitter.setSizes([290, 720, 350])
        self.setCentralWidget(self.splitter)

        self._setup_menu()
        self._setup_statusbar()

    def _setup_menu(self) -> None:
        menu_bar = self.menuBar()

        file_menu = menu_bar.addMenu("Файл")
        open_action = QAction("Открыть снимок...", self)
        open_action.setShortcut(QKeySequence("Ctrl+O"))
        open_action.triggered.connect(self.patient_panel._on_load_image)

        add_patient_action = QAction("Добавить пациента...", self)
        add_patient_action.setShortcut(QKeySequence("Ctrl+N"))
        add_patient_action.triggered.connect(self.patient_panel._on_add_patient)

        exit_action = QAction("Выход", self)
        exit_action.setShortcut(QKeySequence("Ctrl+Q"))
        exit_action.triggered.connect(self.close)

        file_menu.addAction(open_action)
        file_menu.addAction(add_patient_action)
        file_menu.addSeparator()
        file_menu.addAction(exit_action)

        view_menu = menu_bar.addMenu("Вид")
        zoom_in_action = QAction("Приблизить", self)
        zoom_in_action.setShortcut(QKeySequence("Ctrl++"))
        zoom_in_action.triggered.connect(self.negatoscope.view.zoom_in)

        zoom_out_action = QAction("Отдалить", self)
        zoom_out_action.setShortcut(QKeySequence("Ctrl+-"))
        zoom_out_action.triggered.connect(self.negatoscope.view.zoom_out)

        fit_action = QAction("По размеру окна", self)
        fit_action.setShortcut(QKeySequence("Ctrl+0"))
        fit_action.triggered.connect(self.negatoscope.view.fit_to_view)

        toggle_overlay_action = QAction("Показать/скрыть разметку ИИ", self)
        toggle_overlay_action.setShortcut(QKeySequence("Ctrl+R"))
        toggle_overlay_action.triggered.connect(self.negatoscope.toggle_overlay)

        view_menu.addAction(zoom_in_action)
        view_menu.addAction(zoom_out_action)
        view_menu.addAction(fit_action)
        view_menu.addSeparator()
        view_menu.addAction(toggle_overlay_action)

        help_menu = menu_bar.addMenu("Справка")
        about_action = QAction("О программе", self)
        about_action.triggered.connect(self._show_about_dialog)
        help_menu.addAction(about_action)

    def _show_about_dialog(self) -> None:
        QMessageBox.about(
            self,
            "О программе",
            "<h3>СППР диагностики кариеса</h3>",
        )

    def _setup_statusbar(self) -> None:
        status = self.statusBar()
        model_text = (
            f"Модель: {ONNX_MODEL_PATH.name} (CPU)"
            if ONNX_MODEL_PATH.exists()
            else f"Модель: {ONNX_MODEL_PATH.name} не найдена"
        )
        self.model_status_label = QLabel(model_text)
        self.inference_time_label = QLabel("Время инференса: —")
        self.zoom_status_label = QLabel("Масштаб: 100%")

        status.addPermanentWidget(self.model_status_label)
        status.addPermanentWidget(self.inference_time_label)
        status.addPermanentWidget(self.zoom_status_label)

        self.negatoscope.zoom_changed.connect(
            lambda factor: self.zoom_status_label.setText(f"Масштаб: {int(round(factor * 100))}%")
        )