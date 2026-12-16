from types import SimpleNamespace
import cv2
import numpy as np
import pytest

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