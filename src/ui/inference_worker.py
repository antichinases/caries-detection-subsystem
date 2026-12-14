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

    progress = pyqtSignal(int, str)
    finished = pyqtSignal(dict)
    error = pyqtSignal(str)