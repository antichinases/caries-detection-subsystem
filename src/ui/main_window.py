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
    QFileDialog,
)

from src.config import ONNX_MODEL_PATH, REPORTS_DIR
from src.database import crud
from src.database.schemas import RadiographCreate, ReportCreate
from src.database.session import get_db_session
from src.reports.pdf_generator import PDFReportGenerator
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
        self._current_image_array = None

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
        self._connect_signals()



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

    def _connect_signals(self) -> None:
        self.patient_panel.image_loaded.connect(self._on_image_loaded)
        self.patient_panel.analyze_requested.connect(self._on_analyze_requested)
        self.patient_panel.history_radiograph_selected.connect(self._on_history_radiograph_selected)
        self.patient_panel.history_radiograph_deleted.connect(self._on_history_radiograph_deleted)
        self.findings_panel.detection_status_changed.connect(self._on_detection_status_changed)
        self.findings_panel.detection_selected.connect(self.negatoscope.highlight_detection)
        self.patient_panel.conf_threshold_changed.connect(self.negatoscope.set_conf_threshold)
        self.patient_panel.conf_threshold_changed.connect(self.findings_panel.set_conf_threshold)

    def _display_image_file(self, image_path: str, clip_limit: float) -> None:
        original_img, metadata = load_radiograph_image(image_path)
        preprocessor = ImagePreprocessor(clip_limit=clip_limit)
        clahe_img = preprocessor.apply_clahe(preprocessor.denoise(original_img))
        self._current_image_array = clahe_img

        self.patient_panel.set_image_metadata(metadata)
        self.negatoscope.set_images(
            numpy_to_qpixmap(original_img),
            numpy_to_qpixmap(clahe_img),
        )

    def _on_image_loaded(self, image_path: str) -> None:
        try:
            params = self.patient_panel.get_analysis_params()
            self._display_image_file(image_path, float(params["clip_limit"]))
            self._current_radiograph_id = None
            self.findings_panel.clear()
            self.negatoscope.set_detections([])
            self.inference_time_label.setText("Время инференса: —")
            self.statusBar().showMessage(f"Загружен снимок: {Path(image_path).name}", 4000)
        except Exception as exc:
            QMessageBox.warning(self, "Ошибка загрузки снимка", str(exc))

    def _on_analyze_requested(self, params: Dict[str, object]) -> None:
        if self._worker is not None and self._worker.isRunning():
            return

        self._pending_params = params
        self.patient_panel.set_analyzing(True)
        self._worker = DetectionWorker(
            image_path=str(params["image_path"]),
            apply_clahe=bool(params["apply_clahe"]),
            clip_limit=float(params["clip_limit"]),
            conf_threshold=float(params["conf_threshold"]),
            detector=self._cached_detector,
            parent=self,
        )
        self._worker.progress.connect(self.patient_panel.set_progress)
        self._worker.finished.connect(self._on_analysis_finished)
        self._worker.error.connect(self._on_analysis_error)
        self._worker.start()

    def _on_analysis_error(self, message: str) -> None:
        self.patient_panel.set_analyzing(False)
        self.statusBar().showMessage(message, 6000)
        QMessageBox.warning(self, "Анализ не выполнен", message)

    @staticmethod
    def _detections_to_dicts(detections) -> List[Dict]:
        return [
            {
                "id": d.id,
                "class_id": d.class_id,
                "label": d.label,
                "x1": d.x1,
                "y1": d.y1,
                "x2": d.x2,
                "y2": d.y2,
                "confidence": d.confidence,
                "is_confirmed": d.is_confirmed,
            }
            for d in detections
        ]

    def _on_analysis_finished(self, result: Dict) -> None:
        self.patient_panel.set_analyzing(False)
        self._cached_detector = result.get("detector")
        elapsed_ms = float(result["inference_time_ms"])

        params = self._pending_params
        with get_db_session() as db:
            rad = crud.create_radiograph(
                db,
                RadiographCreate(
                    patient_id=int(params["patient_id"]),
                    image_path=str(params["image_path"]),
                    clahe_applied=bool(params["apply_clahe"]),
                    clahe_clip_limit=float(params["clip_limit"]),
                    conf_threshold=float(params["conf_threshold"]),
                    inference_time_ms=elapsed_ms,
                ),
            )
            saved_detections = crud.bulk_create_detections(db, rad.id, result["detections"])
            rad_id = rad.id

        det_dicts = self._detections_to_dicts(saved_detections)
        self._current_radiograph_id = rad_id
        self._current_image_array = result["clahe_img"]
        self.negatoscope.set_images(
            numpy_to_qpixmap(result["original_img"]),
            numpy_to_qpixmap(result["clahe_img"]),
        )
        self.negatoscope.set_conf_threshold(float(params["conf_threshold"]))
        self.negatoscope.set_detections(det_dicts)
        self.findings_panel.set_conf_threshold(float(params["conf_threshold"]))
        self.findings_panel.set_detections(det_dicts)
        self.patient_panel.refresh_history()
        self.inference_time_label.setText(f"Время инференса: {elapsed_ms:.1f} мс")
        self.model_status_label.setText(f"Модель: {ONNX_MODEL_PATH.name} (CPU)")
        self.statusBar().showMessage(f"Анализ завершён: найдено очагов — {len(det_dicts)}", 5000)

    def _on_history_radiograph_selected(self, radiograph_id: int) -> None:
        with get_db_session() as db:
            rad = crud.get_radiograph(db, radiograph_id)
        if rad is None:
            return
        if not Path(rad.image_path).exists():
            QMessageBox.warning(
                self,
                "Файл не найден",
                f"Файл снимка не найден на диске:\n{rad.image_path}",
            )
            return

        self._current_radiograph_id = rad.id
        self.patient_panel.set_current_image_path(rad.image_path)
        self._display_image_file(rad.image_path, rad.clahe_clip_limit)

        det_dicts = self._detections_to_dicts(rad.detections)
        self.negatoscope.set_conf_threshold(rad.conf_threshold)
        self.negatoscope.set_detections(det_dicts)
        self.findings_panel.set_conf_threshold(rad.conf_threshold)
        self.findings_panel.set_detections(det_dicts)

        if rad.inference_time_ms is not None:
            self.inference_time_label.setText(f"Время инференса: {rad.inference_time_ms:.1f} мс")
        self.statusBar().showMessage(f"Открыт снимок #{rad.id} из истории пациента", 4000)

    def _on_history_radiograph_deleted(self, radiograph_id: int) -> None:
        if self._current_radiograph_id == radiograph_id:
            self._current_radiograph_id = None
            self.negatoscope.clear_scene()
            self.findings_panel.clear()
            self.patient_panel.reset_image_state()

    def _on_detection_status_changed(self, detection_id: int, is_confirmed: bool) -> None:
        with get_db_session() as db:
            crud.update_detection_confirmation(db, detection_id, is_confirmed)

        self.negatoscope.update_detection_status(detection_id, is_confirmed)
        self.findings_panel.update_detection_status(detection_id, is_confirmed)
        status_text = "подтверждён" if is_confirmed else "отклонён как артефакт"
        self.statusBar().showMessage(f"Очаг #{detection_id} {status_text}", 3000)

    def closeEvent(self, event: QCloseEvent) -> None:
        """Безопасно останавливает фоновый поток инференса перед закрытием приложения."""
        if self._worker is not None and self._worker.isRunning():
            self._worker.request_cancel()
            self._worker.wait(3000)
        event.accept()

    def _on_export_pdf_requested(self) -> None:
        if self._current_radiograph_id is None:
            QMessageBox.warning(
                self,
                "Нет данных для отчёта",
                "Сначала выполните анализ снимка или выберите снимок из истории пациента.",
            )
            return

        default_name = REPORTS_DIR / f"protocol_rad_{self._current_radiograph_id}.pdf"
        save_path, _ = QFileDialog.getSaveFileName(
            self,
            "Сохранить PDF-протокол",
            str(default_name),
            "PDF документы (*.pdf)",
        )
        if not save_path:
            return

        with get_db_session() as db:
            rad = crud.get_radiograph(db, self._current_radiograph_id)
            patient = crud.get_patient(db, rad.patient_id) if rad else None

        if rad is None or patient is None:
            QMessageBox.warning(self, "Ошибка", "Не удалось получить данные снимка из базы данных.")
            return

        generator = PDFReportGenerator()
        patient_info = {
            "full_name": patient.full_name,
            "medical_card_number": patient.medical_card_number,
            "birth_date": patient.birth_date.strftime("%d.%m.%Y"),
        }
        radiograph_info = {
            "filename": Path(rad.image_path).name,
            "clahe": f"Да (clipLimit={rad.clahe_clip_limit:.1f})" if rad.clahe_applied else "Нет",
            "conf_threshold": f"{rad.conf_threshold:.2f}",
        }
        comment = self.findings_panel.get_doctor_comment()
        generator.generate(
            output_path=save_path,
            patient_info=patient_info,
            radiograph_info=radiograph_info,
            detections=self._detections_to_dicts(rad.detections),
            image=self._current_image_array,
            doctor_comment=comment,
        )
        with get_db_session() as db:
            crud.create_report(
                db,
                ReportCreate(
                    radiograph_id=rad.id,
                    pdf_path=str(save_path),
                    doctor_comment=comment or None,
                ),
            )
        QMessageBox.information(self, "Отчёт сформирован", f"PDF-протокол успешно сохранён:\n{save_path}")