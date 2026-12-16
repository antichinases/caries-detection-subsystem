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


class NegatoscopeWidget(QWidget):
    """Центральный виджет негатоскопа с панелью слоёв, масштабом и разметкой ИИ."""

    zoom_changed = pyqtSignal(float)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.view = NegatoscopeView(self)
        self.view.zoom_changed.connect(self.zoom_changed.emit)

        self.orig_btn = QPushButton("Оригинал")
        self.orig_btn.setCheckable(True)

        self.clahe_btn = QPushButton("CLAHE")
        self.clahe_btn.setCheckable(True)
        self.clahe_btn.setChecked(True)

        self._layer_group = QButtonGroup(self)
        self._layer_group.setExclusive(True)
        self._layer_group.addButton(self.orig_btn)
        self._layer_group.addButton(self.clahe_btn)

        self.overlay_checkbox = QCheckBox("Разметка ИИ")
        self.overlay_checkbox.setChecked(True)

        self.zoom_in_btn = QPushButton("+")
        self.zoom_in_btn.setFixedWidth(30)
        self.zoom_in_btn.clicked.connect(self.view.zoom_in)

        self.zoom_out_btn = QPushButton("-")
        self.zoom_out_btn.setFixedWidth(30)
        self.zoom_out_btn.clicked.connect(self.view.zoom_out)

        self.fit_btn = QPushButton("По окну")
        self.fit_btn.clicked.connect(self.view.fit_to_view)

        self.reset_zoom_btn = QPushButton("100%")
        self.reset_zoom_btn.clicked.connect(self.view.reset_zoom)

        self._original_pixmap: Optional[QPixmap] = None
        self._clahe_pixmap: Optional[QPixmap] = None
        self._pixmap_item: Optional[QGraphicsPixmapItem] = None
        self._detections: List[Dict] = []
        self._overlay_items: List = []
        self._selected_detection_id: Optional[int] = None
        self._conf_threshold: float = 0.0

        self.orig_btn.clicked.connect(lambda: self._update_displayed_layer(fit_view=False))
        self.clahe_btn.clicked.connect(lambda: self._update_displayed_layer(fit_view=False))

        self.overlay_checkbox.toggled.connect(lambda _: self._redraw_detections())

        toolbar = QHBoxLayout()
        toolbar.addWidget(self.orig_btn)
        toolbar.addWidget(self.clahe_btn)
        toolbar.addWidget(self.overlay_checkbox)
        toolbar.addStretch(1)
        toolbar.addWidget(self.zoom_in_btn)
        toolbar.addWidget(self.zoom_out_btn)
        toolbar.addWidget(self.fit_btn)
        toolbar.addWidget(self.reset_zoom_btn)

        layout = QVBoxLayout(self)
        layout.addLayout(toolbar)
        layout.addWidget(self.view)

        self.clear_scene()

    def set_images(self, original_pixmap: QPixmap, clahe_pixmap: Optional[QPixmap] = None) -> None:
        """Устанавливает слои «Оригинал» и «CLAHE» и отображает снимок на сцене."""
        self._original_pixmap = original_pixmap
        self._clahe_pixmap = clahe_pixmap or original_pixmap
        self._update_displayed_layer(fit_view=True)

    def _update_displayed_layer(self, fit_view: bool = False) -> None:
        pixmap = self._clahe_pixmap if self.clahe_btn.isChecked() else self._original_pixmap
        if pixmap is None or pixmap.isNull():
            return

        scene = self.view.scene()
        if self._pixmap_item is None:
            scene.clear()
            self._overlay_items.clear()
            self._pixmap_item = scene.addPixmap(pixmap)
            self._pixmap_item.setZValue(0)
            scene.setSceneRect(0, 0, pixmap.width(), pixmap.height())
            self._redraw_detections()
        else:
            self._pixmap_item.setPixmap(pixmap)

        if fit_view:
            self.view.fit_to_view()

    def toggle_overlay(self) -> None:
        """Переключает видимость слоя разметки ИИ (используется и горячей клавишей Ctrl+R)."""
        self.overlay_checkbox.setChecked(not self.overlay_checkbox.isChecked())

    def set_detections(self, detections: List[Dict]) -> None:
        """Обновляет список детекций и перерисовывает разметку на снимке."""
        self._detections = list(detections)
        self._selected_detection_id = None
        self._redraw_detections()

    def _clear_overlay_items(self) -> None:
        scene = self.view.scene()
        for item in self._overlay_items:
            scene.removeItem(item)
        self._overlay_items.clear()

    def _redraw_detections(self) -> None:
        self._clear_overlay_items()
        if self._pixmap_item is None or not self.overlay_checkbox.isChecked():
            return

        scene = self.view.scene()
        for det in self._detections:
            if float(det.get("confidence", 0.0)) < self._conf_threshold:
                continue

            if det.get("is_confirmed") is False:
                continue

            color = get_detection_color(int(det.get("class_id", 0)))
            is_selected = (
                self._selected_detection_id is not None
                and det.get("id") == self._selected_detection_id
            )
            pen = QPen(
                HIGHLIGHT_COLOR if is_selected else color,
                4.0 if is_selected else 2.5,
            )

            x1, y1, x2, y2 = det["x1"], det["y1"], det["x2"], det["y2"]
            rect_item = QGraphicsRectItem(x1, y1, x2 - x1, y2 - y1)
            rect_item.setPen(pen)
            rect_item.setZValue(10)
            scene.addItem(rect_item)
            self._overlay_items.append(rect_item)

            suffix = " ✓" if det.get("is_confirmed") is True else ""
            label_text = f"{det['label']} {det['confidence']:.2f}{suffix}"
            text_item = QGraphicsSimpleTextItem(label_text)
            font = QFont()
            font.setPointSize(9)
            font.setBold(True)
            text_item.setFont(font)
            text_item.setBrush(
                QBrush(
                    QColor(0, 0, 0)
                    if int(det.get("class_id", 0)) == 0
                    else QColor(255, 255, 255)
                )
            )

            text_rect = text_item.boundingRect()
            bg_y = max(0.0, y1 - text_rect.height() - 4)
            bg_item = QGraphicsRectItem(
                x1, bg_y, text_rect.width() + 8, text_rect.height() + 4
            )
            bg_item.setBrush(QBrush(color))
            bg_item.setPen(QPen(Qt.NoPen))
            bg_item.setZValue(11)
            text_item.setPos(x1 + 4, bg_y + 2)
            text_item.setZValue(12)

            scene.addItem(bg_item)
            scene.addItem(text_item)
            self._overlay_items.extend([bg_item, text_item])

    def update_detection_status(self, detection_id: int, is_confirmed: Optional[bool]) -> None:
        """Обновляет статус подтверждения очага и перерисовывает сцену."""
        for det in self._detections:
            if det.get("id") == detection_id:
                det["is_confirmed"] = is_confirmed
                break
        self._redraw_detections()

    def highlight_detection(self, detection_id: Optional[int]) -> None:
        """Подсвечивает выбранную в таблице рамку на негатоскопе."""
        self._selected_detection_id = detection_id
        self._redraw_detections()

    def set_conf_threshold(self, threshold: float) -> None:
        """Фильтрует отображаемые на негатоскопе рамки по порогу уверенности."""
        self._conf_threshold = float(threshold)
        self._redraw_detections()

    def clear_scene(self) -> None:
        """Очищает негатоскоп и выводит заглушку «Снимок не загружен»."""
        self._original_pixmap = None
        self._clahe_pixmap = None
        self._pixmap_item = None
        self._detections.clear()
        self._overlay_items.clear()
        self._selected_detection_id = None

        scene = self.view.scene()
        scene.clear()
        placeholder = scene.addSimpleText("Снимок не загружен")
        placeholder.setBrush(QBrush(QColor(130, 130, 130)))
        self.view.reset_zoom()