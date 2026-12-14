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
        self._build_patient_group()
        self._build_image_group()
        self._build_params_group()
        self._build_action_controls()
        self._build_history_group()
        self.refresh_patients()


    def _build_patient_group(self) -> None:
        group = QGroupBox("Пациент")
        layout = QVBoxLayout(group)

        self.search_input = QLineEdit()
        self.search_input.setPlaceholderText("Поиск по ФИО или номеру карты...")
        self.search_input.textChanged.connect(self._on_search_changed)

        self.patient_combo = QComboBox()
        self.patient_combo.currentIndexChanged.connect(self._on_patient_combo_changed)

        layout.addWidget(self.search_input)
        layout.addWidget(self.patient_combo)
        self._patient_group_layout = layout
        self._main_layout.addWidget(group)

        self.add_patient_btn = QPushButton("+ Новый пациент")
        self.add_patient_btn.clicked.connect(self._on_add_patient)
        layout.addWidget(self.add_patient_btn)

    def _on_search_changed(self, text: str) -> None:
        self.refresh_patients(query=text)

    def _on_patient_combo_changed(self, index: int) -> None:
        patient_id = self.current_patient_id()
        self.patient_selected.emit(patient_id if patient_id is not None else -1)
        self.refresh_history(patient_id)

    def current_patient_id(self) -> Optional[int]:
        """Возвращает ID выбранного в списке пациента или None."""
        data = self.patient_combo.currentData()
        return int(data) if data is not None else None

    def refresh_patients(self, query: str = "", select_id: Optional[int] = None) -> None:
        """Обновляет список пациентов из базы данных SQLite."""
        previous_id = select_id if select_id is not None else self.current_patient_id()
        with get_db_session() as db:
            patients = crud.search_patients(db, query) if query.strip() else crud.list_patients(db)

        self.patient_combo.blockSignals(True)
        self.patient_combo.clear()
        target_index = 0
        for idx, patient in enumerate(patients):
            label = f"{patient.full_name} ({patient.medical_card_number})"
            self.patient_combo.addItem(label, patient.id)
            if previous_id is not None and patient.id == previous_id:
                target_index = idx
        if patients:
            self.patient_combo.setCurrentIndex(target_index)
        self.patient_combo.blockSignals(False)
        self._on_patient_combo_changed(self.patient_combo.currentIndex())

    def _on_add_patient(self) -> None:
        """Открывает диалог создания пациента и сохраняет запись в SQLite."""
        dialog = AddPatientDialog(self)
        if dialog.exec_() != AddPatientDialog.Accepted or dialog.patient_data is None:
            return
        try:
            with get_db_session() as db:
                created = crud.create_patient(db, dialog.patient_data)
                created_id = created.id
        except IntegrityError:
            QMessageBox.warning(
                self,
                "Дубликат карты",
                "Пациент с таким номером медицинской карты уже существует.",
            )
            return

        self.search_input.clear()
        self.refresh_patients(select_id=created_id)

    def _build_image_group(self) -> None:
        group = QGroupBox("Снимок")
        layout = QVBoxLayout(group)

        self.load_image_btn = QPushButton("Загрузить снимок...")
        self.load_image_btn.clicked.connect(self._on_load_image)

        layout.addWidget(self.load_image_btn)

        self.metadata_label = QLabel("Снимок не выбран")
        self.metadata_label.setWordWrap(True)
        layout.addWidget(self.metadata_label)

        self._image_group_layout = layout
        self._main_layout.addWidget(group)

    def _on_load_image(self) -> None:
        file_path, _ = QFileDialog.getOpenFileName(
            self,
            "Выберите рентгеновский снимок",
            "",
            "Рентгеновские снимки (*.png *.jpg *.jpeg *.bmp *.dcm);;Все файлы (*)",
        )
        if not file_path:
            return
        self._current_image_path = file_path
        self.image_loaded.emit(file_path)

    def set_image_metadata(self, metadata: Dict[str, str]) -> None:
        """Обновляет текстовый блок метаданных текущего снимка."""
        fmt = metadata.get("format", "Н/Д")
        res = metadata.get("resolution", "Н/Д")
        name = metadata.get("filename", "")
        parts = [f"Файл: {name}", f"Формат: {fmt} | {res}"]
        if "modality" in metadata:
            parts.append(f"Модальность: {metadata['modality']}")
        self.metadata_label.setText("\n".join(parts))

    def _build_params_group(self) -> None:
        group = QGroupBox("Параметры анализа")
        layout = QVBoxLayout(group)

        self.clahe_checkbox = QCheckBox("Применить CLAHE")
        self.clahe_checkbox.setChecked(True)

        clip_row = QFormLayout()
        self.clip_limit_spin = QDoubleSpinBox()
        self.clip_limit_spin.setRange(0.5, 6.0)
        self.clip_limit_spin.setSingleStep(0.5)
        self.clip_limit_spin.setDecimals(1)
        self.clip_limit_spin.setValue(CLAHE_CLIP_LIMIT)
        self.clahe_checkbox.toggled.connect(self.clip_limit_spin.setEnabled)
        clip_row.addRow("clipLimit:", self.clip_limit_spin)

        layout.addWidget(self.clahe_checkbox)
        layout.addLayout(clip_row)
        self._params_group_layout = layout
        self._main_layout.addWidget(group)

        default_pct = int(round(DEFAULT_CONF_THRESHOLD * 100))
        self.conf_label = QLabel(f"Порог уверенности: {DEFAULT_CONF_THRESHOLD:.2f}")
        self.conf_slider = QSlider(Qt.Horizontal)
        self.conf_slider.setRange(20, 90)
        self.conf_slider.setValue(default_pct)
        self.conf_slider.valueChanged.connect(self._on_conf_slider_changed)

        layout.addWidget(self.conf_label)
        layout.addWidget(self.conf_slider)


    def _on_conf_slider_changed(self, value: int) -> None:
        threshold = round(value / 100.0, 2)
        self.conf_label.setText(f"Порог уверенности: {threshold:.2f}")
        self.conf_threshold_changed.emit(threshold)

    def _build_action_controls(self) -> None:
        self.analyze_btn = QPushButton("Запустить анализ")
        self.analyze_btn.clicked.connect(self._on_analyze_clicked)

        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        self.progress_bar.setTextVisible(True)
        self.progress_bar.setFormat("Готов к работе")

        self._main_layout.addWidget(self.analyze_btn)
        self._main_layout.addWidget(self.progress_bar)

    def _on_analyze_clicked(self) -> None:
        if self.current_patient_id() is None:
            QMessageBox.warning(self, "Пациент не выбран", "Сначала выберите или добавьте пациента.")
            return
        if not self._current_image_path:
            QMessageBox.warning(self, "Снимок не выбран", "Сначала загрузите рентгеновский снимок.")
            return
        self.analyze_requested.emit(self.get_analysis_params())

    def set_analyzing(self, is_running: bool) -> None:
        """Блокирует кнопку запуска на время фонового инференса."""
        self.analyze_btn.setEnabled(not is_running)
        self.load_image_btn.setEnabled(not is_running)
        if not is_running:
            self.progress_bar.setValue(0)
            self.progress_bar.setFormat("Готов к работе")

    def set_progress(self, percent: int, message: str) -> None:
        """Обновляет индикатор прогресса анализа."""
        self.progress_bar.setValue(percent)
        self.progress_bar.setFormat(f"{message} ({percent}%)")

    def _build_history_group(self) -> None:
        group = QGroupBox("История снимков")
        layout = QVBoxLayout(group)

        self.history_list = QListWidget()
        self.history_list.itemClicked.connect(self._on_history_item_clicked)
        layout.addWidget(self.history_list)

        self.delete_history_btn = QPushButton("Удалить снимок")
        self.delete_history_btn.clicked.connect(self._on_delete_history_clicked)
        layout.addWidget(self.delete_history_btn)

        self._history_group_layout = layout
        self._main_layout.addWidget(group, stretch=1)

    def refresh_history(self, patient_id: Optional[int] = None) -> None:
        """Загружает историю снимков выбранного пациента из SQLite."""
        pid = patient_id if patient_id is not None else self.current_patient_id()
        self.history_list.clear()
        if pid is None or pid < 0:
            return

        with get_db_session() as db:
            radiographs = crud.list_patient_radiographs(db, pid)

        for rad in radiographs:
            dt_str = rad.uploaded_at.strftime("%d.%m.%Y %H:%M") if rad.uploaded_at else ""
            filename = Path(rad.image_path).name
            item = QListWidgetItem(f"{dt_str} — {filename}")
            item.setData(Qt.UserRole, rad.id)
            self.history_list.addItem(item)

    def _on_history_item_clicked(self, item: QListWidgetItem) -> None:
        rad_id = item.data(Qt.UserRole)
        if rad_id is not None:
            self.history_radiograph_selected.emit(int(rad_id))

    def _on_delete_history_clicked(self) -> None:
        item = self.history_list.currentItem()
        if item is None:
            return
        rad_id = int(item.data(Qt.UserRole))
        reply = QMessageBox.question(
            self,
            "Удаление снимка",
            "Удалить выбранный снимок и все связанные с ним детекции?",
            QMessageBox.Yes | QMessageBox.No,
            QMessageBox.No,
        )
        if reply != QMessageBox.Yes:
            return

        with get_db_session() as db:
            deleted = crud.delete_radiograph(db, rad_id)
        if deleted:
            self.refresh_history()
            self.history_radiograph_deleted.emit(rad_id)

    def set_current_image_path(self, image_path: Optional[str]) -> None:
        """Устанавливает текущий путь к открытому снимку."""
        self._current_image_path = image_path

    def get_analysis_params(self) -> Dict[str, object]:
        """Возвращает текущие параметры предобработки и инференса."""
        return {
            "patient_id": self.current_patient_id(),
            "image_path": self._current_image_path,
            "apply_clahe": self.clahe_checkbox.isChecked(),
            "clip_limit": round(self.clip_limit_spin.value(), 2),
            "conf_threshold": round(self.conf_slider.value() / 100.0, 2),
        }

    def reset_image_state(self) -> None:
        """Сбрасывает выбранный снимок и метаданные."""
        self._current_image_path = None
        self.metadata_label.setText("Снимок не выбран")