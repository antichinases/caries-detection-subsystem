from pathlib import Path
from typing import Dict, Tuple

import cv2
import numpy as np
import pydicom
from PyQt5.QtGui import QImage, QPixmap

SUPPORTED_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".dcm"}


def _load_standard_image(path: Path) -> Tuple[np.ndarray, Dict[str, str]]:
    """Загружает PNG/JPG/BMP в полутоновом формате с поддержкой кириллических путей."""
    raw_bytes = np.fromfile(str(path), dtype=np.uint8)
    image = cv2.imdecode(raw_bytes, cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise ValueError(f"Не удалось декодировать изображение: {path}")

    height, width = image.shape[:2]
    metadata = {
        "format": path.suffix.lstrip(".").upper(),
        "resolution": f"{width}x{height} px",
        "filename": path.name,
    }
    return image, metadata