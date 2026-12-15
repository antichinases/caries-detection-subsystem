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