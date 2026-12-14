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

def _normalize_to_uint8(pixels: np.ndarray) -> np.ndarray:
    """Линейно нормализует массив пикселей произвольной разрядности в uint8 (0..255)."""
    arr = pixels.astype(np.float32)
    min_val = float(np.min(arr))
    max_val = float(np.max(arr))
    if max_val <= min_val:
        return np.zeros(arr.shape, dtype=np.uint8)
    scaled = (arr - min_val) / (max_val - min_val) * 255.0
    return np.clip(scaled, 0, 255).astype(np.uint8)


def _load_dicom_image(path: Path) -> Tuple[np.ndarray, Dict[str, str]]:
    """Загружает медицинский снимок DICOM (.dcm) через pydicom."""
    ds = pydicom.dcmread(str(path))
    pixels = ds.pixel_array
    if pixels.ndim == 3:
        pixels = pixels[0]
    transformed = _apply_dicom_transforms(ds, pixels)
    image = _normalize_to_uint8(transformed)
    height, width = image.shape[:2]
    metadata = {
        "format": "DICOM",
        "resolution": f"{width}x{height} px",
        "filename": path.name,
        "modality": str(getattr(ds, "Modality", "Н/Д")),
        "study_date": str(getattr(ds, "StudyDate", "Н/Д")),
    }
    return image, metadata


def _apply_dicom_transforms(ds: pydicom.Dataset, pixels: np.ndarray) -> np.ndarray:
    """Применяет RescaleSlope/Intercept и инверсию для MONOCHROME1."""
    arr = pixels.astype(np.float32)
    slope = float(getattr(ds, "RescaleSlope", 1.0))
    intercept = float(getattr(ds, "RescaleIntercept", 0.0))
    arr = arr * slope + intercept

    photometric = str(getattr(ds, "PhotometricInterpretation", "")).upper()
    if photometric == "MONOCHROME1":
        arr = float(np.max(arr)) - arr
    return arr


def load_radiograph_image(image_path: str | Path) -> Tuple[np.ndarray, Dict[str, str]]:
    """Универсальный загрузчик рентгеновского снимка (PNG/JPG/BMP/DICOM)."""
    path = Path(image_path)
    if not path.exists():
        raise FileNotFoundError(f"Файл снимка не найден: {path}")

    if path.suffix.lower() == ".dcm":
        return _load_dicom_image(path)
    return _load_standard_image(path)


def numpy_to_qpixmap(image: np.ndarray) -> QPixmap:
    """Конвертирует массив numpy (grayscale или BGR) в QPixmap для PyQt5."""
    if image.ndim == 2:
        contiguous = np.ascontiguousarray(image)
        h, w = contiguous.shape
        q_img = QImage(contiguous.data, w, h, w, QImage.Format_Grayscale8)
        return QPixmap.fromImage(q_img.copy())

    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    contiguous = np.ascontiguousarray(rgb)
    h, w, ch = contiguous.shape
    q_img = QImage(contiguous.data, w, h, ch * w, QImage.Format_RGB888)
    return QPixmap.fromImage(q_img.copy())


def is_supported_image(image_path: str | Path) -> bool:
    """Проверяет, поддерживается ли расширение выбранного файла снимка."""
    return Path(image_path).suffix.lower() in SUPPORTED_EXTENSIONS