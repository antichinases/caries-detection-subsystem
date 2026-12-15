from typing import Dict, List, Optional

from PyQt5.QtCore import Qt, pyqtSignal
from PyQt5.QtGui import QBrush, QColor, QFont, QPainter, QPen, QPixmap, QWheelEvent
from PyQt5.QtWidgets import (
    QButtonGroup,
    QCheckBox,
    QGraphicsPixmapItem,
    QGraphicsRectItem,
    QGraphicsScene,
    QGraphicsSimpleTextItem,
    QGraphicsView,
    QHBoxLayout,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from src.ui.styles.light_theme import HIGHLIGHT_COLOR, get_detection_color


class NegatoscopeView(QGraphicsView):
    """Интерактивный холст просмотра рентгенограмм с зумом и панорамированием."""

    zoom_changed = pyqtSignal(float)

    MIN_ZOOM = 0.1
    MAX_ZOOM = 10.0
    ZOOM_STEP = 1.15

    def __init__(self, parent=None):
        super().__init__(parent)
        self._scene = QGraphicsScene(self)
        self.setScene(self._scene)
        self._zoom_factor = 1.0
        self.setBackgroundBrush(QBrush(QColor(255, 255, 255)))
        self.setRenderHint(QPainter.Antialiasing, True)
        self.setRenderHint(QPainter.SmoothPixmapTransform, True)
        self.setTransformationAnchor(QGraphicsView.AnchorUnderMouse)
        self.setResizeAnchor(QGraphicsView.AnchorViewCenter)
        self.setDragMode(QGraphicsView.ScrollHandDrag)

    def wheelEvent(self, event: QWheelEvent) -> None:
        """Масштабирование снимка колёсиком мыши относительно позиции курсора."""
        if event.angleDelta().y() > 0:
            self._apply_zoom(self.ZOOM_STEP)
        elif event.angleDelta().y() < 0:
            self._apply_zoom(1.0 / self.ZOOM_STEP)

    def _apply_zoom(self, factor: float) -> None:
        new_zoom = self._zoom_factor * factor
        if new_zoom < self.MIN_ZOOM:
            factor = self.MIN_ZOOM / self._zoom_factor
            new_zoom = self.MIN_ZOOM
        elif new_zoom > self.MAX_ZOOM:
            factor = self.MAX_ZOOM / self._zoom_factor
            new_zoom = self.MAX_ZOOM

        if abs(factor - 1.0) < 1e-4:
            return

        self.scale(factor, factor)
        self._zoom_factor = new_zoom
        self.zoom_changed.emit(self._zoom_factor)

    def current_zoom(self) -> float:
        """Возвращает текущий коэффициент масштабирования."""
        return self._zoom_factor

    def fit_to_view(self) -> None:
        """Вписывает снимок целиком в видимую область негатоскопа."""
        rect = self._scene.itemsBoundingRect()
        if rect.isNull():
            return
        self.resetTransform()
        self.fitInView(rect, Qt.KeepAspectRatio)
        self._zoom_factor = self.transform().m11()
        self.zoom_changed.emit(self._zoom_factor)

    def zoom_in(self) -> None:
        """Увеличивает масштаб на один шаг."""
        self._apply_zoom(self.ZOOM_STEP)

    def zoom_out(self) -> None:
        """Уменьшает масштаб на один шаг."""
        self._apply_zoom(1.0 / self.ZOOM_STEP)

    def reset_zoom(self) -> None:
        """Сбрасывает масштаб к 100% (1:1)."""
        self.resetTransform()
        self._zoom_factor = 1.0
        self.zoom_changed.emit(self._zoom_factor)