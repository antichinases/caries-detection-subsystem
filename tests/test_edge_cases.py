from types import SimpleNamespace
import cv2
import numpy as np
import pytest

from src.ui.image_loader import is_supported_image, load_radiograph_image
from src.ui.image_loader import _apply_dicom_transforms, _normalize_to_uint8
from src.preprocessing.filters import ImagePreprocessor
from src.ml.predictor import CariesDetector


def test_preprocessor_handles_bgr_and_missing_file(tmp_path):
    """Проверяет работу CLAHE с 3-канальным изображением и ошибку при отсутствии файла."""
    preprocessor = ImagePreprocessor(clip_limit=2.5)
    bgr_img = np.random.randint(0, 255, size=(128, 128, 3), dtype=np.uint8)
    enhanced = preprocessor.apply_clahe(bgr_img)
    assert enhanced.ndim == 2
    assert enhanced.shape == (128, 128)
    assert enhanced.dtype == np.uint8

    with pytest.raises(FileNotFoundError):
        preprocessor.load_image(tmp_path / "non_existent.png")

def test_image_loader_cyrillic_path_and_extensions(tmp_path):
    """Проверяет загрузку снимка по пути с кириллицей и валидацию расширений."""
    cyrillic_file = tmp_path / "снимок_пациента.png"
    sample = np.full((64, 96), 180, dtype=np.uint8)
    ok, buf = cv2.imencode(".png", sample)
    assert ok
    cyrillic_file.write_bytes(buf.tobytes())

    img, meta = load_radiograph_image(cyrillic_file)
    assert img.shape == (64, 96)
    assert meta["format"] == "PNG"
    assert meta["resolution"] == "96x64 px"

    assert is_supported_image("scan.dcm") is True
    assert is_supported_image("scan.PNG") is True
    assert is_supported_image("document.txt") is False

def test_dicom_normalization_and_monochrome1():
    """Проверяет нормализацию 16-bit массива, константный массив и инверсию MONOCHROME1."""
    flat = np.full((16, 16), 500, dtype=np.uint16)
    norm_flat = _normalize_to_uint8(flat)
    assert norm_flat.dtype == np.uint8
    assert int(norm_flat.max()) == 0

    fake_ds = SimpleNamespace(
        RescaleSlope=2.0,
        RescaleIntercept=-100.0,
        PhotometricInterpretation="MONOCHROME1",
    )
    pixels = np.array([[0, 100], [200, 300]], dtype=np.uint16)
    transformed = _apply_dicom_transforms(fake_ds, pixels)
    norm = _normalize_to_uint8(transformed)
    assert norm[0, 0] == 255
    assert norm[1, 1] == 0


def test_detector_missing_model_raises(tmp_path):
    """Проверяет выброс FileNotFoundError при отсутствии ONNX-модели."""
    with pytest.raises(FileNotFoundError):
        CariesDetector(model_path=tmp_path / "missing_best.onnx")


def test_detector_letterbox_preserves_target_shape():
    """Проверяет, что _letterbox всегда приводит изображение к (640, 640, 3)."""
    detector = CariesDetector.__new__(CariesDetector)
    img = np.zeros((480, 800, 3), dtype=np.uint8)
    padded, ratio, (dw, dh) = detector._letterbox(img, (640, 640))
    assert padded.shape == (640, 640, 3)
    assert 0 < ratio <= 1.0
    assert dw >= 0 and dh >= 0