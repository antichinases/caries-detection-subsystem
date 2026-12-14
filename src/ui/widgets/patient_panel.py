from pathlib import Path
from typing import Dict, Optional

from PyQt5.QtCore import Qt, pyqtSignal
from PyQt5.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QSlider,
    QVBoxLayout,
    QWidget,
)
from sqlalchemy.exc import IntegrityError

from src.config import CLAHE_CLIP_LIMIT, DEFAULT_CONF_THRESHOLD
from src.database import crud
from src.database.session import get_db_session
from src.ui.widgets.patient_dialog import AddPatientDialog


class PatientPanel(QWidget):
    """Левая панель управления: пациенты, загрузка снимков, параметры анализа и история."""

    patient_selected = pyqtSignal(int)
    image_loaded = pyqtSignal(str)
    analyze_requested = pyqtSignal(dict)
    conf_threshold_changed = pyqtSignal(float)
    history_radiograph_selected = pyqtSignal(int)
    history_radiograph_deleted = pyqtSignal(int)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumWidth(260)
        self.setMaximumWidth(380)
        self._current_image_path: Optional[str] = None
        self._main_layout = QVBoxLayout(self)
        self._main_layout.setSpacing(8)