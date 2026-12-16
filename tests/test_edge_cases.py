from types import SimpleNamespace
import cv2
import numpy as np
import pytest

from src.ui.image_loader import is_supported_image, load_radiograph_image
from src.preprocessing.filters import ImagePreprocessor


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