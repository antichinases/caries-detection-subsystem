import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import onnxruntime  # noqa: F401, E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402
from PyQt5.QtWidgets import QApplication  # noqa: E402

from src.ui.image_loader import numpy_to_qpixmap  # noqa: E402
from src.ui.styles import apply_light_theme  # noqa: E402
from src.ui.widgets import FindingsPanel, NegatoscopeWidget  # noqa: E402


@pytest.fixture(scope="module")
def qapp():
    app = QApplication.instance() or QApplication([])
    apply_light_theme(app)
    return app


@pytest.mark.ui
def test_negatoscope_and_findings_smoke(qapp):
    """Проверяет создание виджетов негатоскопа и панели находок в headless-режиме."""
    negatoscope = NegatoscopeWidget()
    findings = FindingsPanel()

    img = np.full((200, 240), 150, dtype=np.uint8)
    pixmap = numpy_to_qpixmap(img)
    negatoscope.set_images(pixmap, pixmap)

    assert not pixmap.isNull()
    assert findings.table.rowCount() == 0
    negatoscope.close()
    findings.close()