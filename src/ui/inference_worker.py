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