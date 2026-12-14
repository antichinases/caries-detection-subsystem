from pathlib import Path
import time
from typing import Optional

from PyQt5.QtCore import QThread, pyqtSignal

from src.config import CLAHE_CLIP_LIMIT, DEFAULT_CONF_THRESHOLD, ONNX_MODEL_PATH
from src.ml.predictor import CariesDetector
from src.preprocessing.filters import ImagePreprocessor
from src.ui.image_loader import load_radiograph_image


class DetectionWorker(QThread):
    """Фоновый поток для предобработки снимка и инференса YOLO11 (ONNX CPU)."""

    def __init__(
        self,
        image_path: str | Path,
        apply_clahe: bool = True,
        clip_limit: float = CLAHE_CLIP_LIMIT,
        conf_threshold: float = DEFAULT_CONF_THRESHOLD,
        model_path: Path = ONNX_MODEL_PATH,
        parent=None,
    ):
        super().__init__(parent)
        self.image_path = Path(image_path)
        self.apply_clahe = apply_clahe
        self.clip_limit = float(clip_limit)
        self.conf_threshold = float(conf_threshold)
        self.model_path = Path(model_path)

    progress = pyqtSignal(int, str)
    finished = pyqtSignal(dict)
    error = pyqtSignal(str)

    def run(self) -> None:
        """Выполняет пайплайн: загрузка -> CLAHE -> инференс ONNX."""
        try:
            original_img, metadata = load_radiograph_image(self.image_path)

            preprocessor = ImagePreprocessor(clip_limit=self.clip_limit)
            filtered = preprocessor.denoise(original_img)
            clahe_img = preprocessor.apply_clahe(filtered)
            input_img = clahe_img if self.apply_clahe else original_img

            if not self.model_path.exists():
                self.error.emit(
                    f"Файл модели не найден: {self.model_path}. "
                    "Поместите обученную модель best.onnx в папку weights/."
                )
                return

            detector = CariesDetector(model_path=self.model_path)
            start_time = time.perf_counter()
            detections = detector.predict(input_img, conf_thresh=self.conf_threshold)
            elapsed_ms = round((time.perf_counter() - start_time) * 1000.0, 2)

            self.finished.emit(
                {
                    "original_img": original_img,
                    "clahe_img": clahe_img,
                    "detections": detections,
                    "inference_time_ms": elapsed_ms,
                    "metadata": metadata,
                    "detector": detector,
                }
            )
        except Exception as exc:
            self.error.emit(f"Ошибка при анализе снимка: {exc}")