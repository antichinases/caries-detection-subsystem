import time
import numpy as np
import pytest

from src.config import ONNX_MODEL_PATH
from src.ml.predictor import CariesDetector
from src.preprocessing.filters import ImagePreprocessor


@pytest.mark.slow
def test_clahe_preprocessing_benchmark():
    """Проверяет, что предобработка CLAHE снимка 1024x1024 укладывается в 500 мс на CPU."""
    image = np.random.randint(0, 255, size=(1024, 1024), dtype=np.uint8)
    preprocessor = ImagePreprocessor(clip_limit=2.0)

    t0 = time.perf_counter()
    filtered = preprocessor.denoise(image)
    enhanced = preprocessor.apply_clahe(filtered)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    assert enhanced.shape == image.shape
    assert elapsed_ms < 500.0


@pytest.mark.slow
def test_onnx_cpu_inference_benchmark():
    """Замеряет время одного прохода ONNX-модели на CPU (пропускается без best.onnx)."""
    if not ONNX_MODEL_PATH.exists():
        pytest.skip("Модель weights/best.onnx отсутствует локально.")

    detector = CariesDetector(model_path=ONNX_MODEL_PATH)
    image = np.random.randint(0, 255, size=(640, 640), dtype=np.uint8)

    t0 = time.perf_counter()
    detections = detector.predict(image, conf_thresh=0.50)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    assert isinstance(detections, list)
    assert elapsed_ms < 2000.0