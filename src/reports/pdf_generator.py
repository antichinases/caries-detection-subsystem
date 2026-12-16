from datetime import datetime
from io import BytesIO
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import cv2
import numpy as np
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import Image as RLImage, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle
from src.logger import get_logger

logger = get_logger(__name__)


class PDFReportGenerator:
    """Генератор медицинских PDF-протоколов обследования на ReportLab."""

    FONT_REGULAR = "AppCyrillic"
    FONT_BOLD = "AppCyrillicBold"

    def __init__(self) -> None:
        self._font_regular, self._font_bold = self._register_cyrillic_fonts()

    def _register_cyrillic_fonts(self) -> Tuple[str, str]:
        """Регистрирует TTF-шрифт с поддержкой кириллицы (DejaVuSans или Arial)."""
        candidates = [
            (
                Path(__file__).resolve().parent / "fonts" / "DejaVuSans.ttf",
                Path(__file__).resolve().parent / "fonts" / "DejaVuSans-Bold.ttf",
            ),
            (Path("C:/Windows/Fonts/arial.ttf"), Path("C:/Windows/Fonts/arialbd.ttf")),
            (
                Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),
                Path("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"),
            ),
        ]
        for regular_path, bold_path in candidates:
            if regular_path.exists():
                if self.FONT_REGULAR not in pdfmetrics.getRegisteredFontNames():
                    pdfmetrics.registerFont(TTFont(self.FONT_REGULAR, str(regular_path)))
                if bold_path.exists():
                    if self.FONT_BOLD not in pdfmetrics.getRegisteredFontNames():
                        pdfmetrics.registerFont(TTFont(self.FONT_BOLD, str(bold_path)))
                    return self.FONT_REGULAR, self.FONT_BOLD
                return self.FONT_REGULAR, self.FONT_REGULAR

        return "Helvetica", "Helvetica-Bold"

    def _build_styles(self) -> Dict[str, ParagraphStyle]:
        base = getSampleStyleSheet()
        return {
            "title": ParagraphStyle(
                "ReportTitle",
                parent=base["Title"],
                fontName=self._font_bold,
                fontSize=15,
                leading=19,
                alignment=1,
                spaceAfter=6,
            ),
            "subtitle": ParagraphStyle(
                "ReportSubtitle",
                parent=base["Normal"],
                fontName=self._font_regular,
                fontSize=9.5,
                leading=13,
                alignment=1,
                textColor=colors.HexColor("#555555"),
                spaceAfter=10,
            ),
            "heading": ParagraphStyle(
                "SectionHeading",
                parent=base["Heading2"],
                fontName=self._font_bold,
                fontSize=11.5,
                leading=15,
                spaceBefore=8,
                spaceAfter=4,
            ),
            "body": ParagraphStyle(
                "ReportBody",
                parent=base["Normal"],
                fontName=self._font_regular,
                fontSize=10,
                leading=14,
            ),
            "disclaimer": ParagraphStyle(
                "Disclaimer",
                parent=base["Normal"],
                fontName=self._font_regular,
                fontSize=8.5,
                leading=12,
                textColor=colors.HexColor("#444444"),
            ),
        }

    def _build_header(self, styles: Dict[str, ParagraphStyle]) -> List:
        now_str = datetime.now().strftime("%d.%m.%Y %H:%M")
        return [
            Paragraph("ПРОТОКОЛ АНАЛИЗА СТОМАТОЛОГИЧЕСКОЙ РЕНТГЕНОГРАММЫ", styles["title"]),
            Paragraph(
                f"Система поддержки принятия решений (YOLO11 + CLAHE) | Сформирован: {now_str}",
                styles["subtitle"],
            ),
        ]

    def _build_patient_info(
        self,
        patient_info: Dict[str, str],
        radiograph_info: Dict[str, str],
        styles: Dict[str, ParagraphStyle],
    ) -> List:
        rows = [
            ["Пациент:", patient_info.get("full_name", "Н/Д"), "Медкарта:", patient_info.get("medical_card_number", "Н/Д")],
            ["Дата рождения:", patient_info.get("birth_date", "Н/Д"), "Снимок:", radiograph_info.get("filename", "Н/Д")],
            [
                "CLAHE:",
                radiograph_info.get("clahe", "Да"),
                "Порог уверенности:",
                radiograph_info.get("conf_threshold", "0.50"),
            ],
        ]
        table = Table(rows, colWidths=[30 * mm, 62 * mm, 36 * mm, 42 * mm])
        table.setStyle(
            TableStyle(
                [
                    ("FONTNAME", (0, 0), (-1, -1), self._font_regular),
                    ("FONTNAME", (0, 0), (0, -1), self._font_bold),
                    ("FONTNAME", (2, 0), (2, -1), self._font_bold),
                    ("FONTSIZE", (0, 0), (-1, -1), 9.5),
                    ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CCCCCC")),
                    ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#F4F6F8")),
                    ("BACKGROUND", (2, 0), (2, -1), colors.HexColor("#F4F6F8")),
                    ("PADDING", (0, 0), (-1, -1), 5),
                ]
            )
        )
        return [
            Paragraph("1. Данные пациента и параметры исследования", styles["heading"]),
            table,
            Spacer(1, 6 * mm),
        ]

    @staticmethod
    def _render_annotated_image(image: np.ndarray, detections: Iterable[Dict]) -> bytes:
        """Рисует на снимке рамки активных (не отклонённых) очагов и возвращает PNG-байты."""
        if image.ndim == 2:
            canvas = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
        else:
            canvas = image.copy()

        for det in detections:
            if det.get("is_confirmed") is False:
                continue
            x1, y1, x2, y2 = int(det["x1"]), int(det["y1"]), int(det["x2"]), int(det["y2"])
            class_id = int(det.get("class_id", 0))
            color_bgr = (47, 47, 211) if class_id == 1 else (23, 160, 212)
            cv2.rectangle(canvas, (x1, y1), (x2, y2), color_bgr, 2)

            label = f"{det.get('label', 'Caries')} {float(det.get('confidence', 0.0)):.2f}"
            cv2.putText(
                canvas,
                label,
                (x1, max(16, y1 - 6)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                color_bgr,
                2,
                cv2.LINE_AA,
            )

        ok, encoded = cv2.imencode(".png", canvas)
        if not ok:
            raise RuntimeError("Не удалось закодировать размеченный снимок в PNG для PDF.")
        return encoded.tobytes()

    def _build_image_section(
        self,
        image: Optional[np.ndarray],
        detections: Iterable[Dict],
        styles: Dict[str, ParagraphStyle],
    ) -> List:
        if image is None:
            return []

        png_bytes = self._render_annotated_image(image, detections)
        h, w = image.shape[:2]
        max_w, max_h = 165 * mm, 88 * mm
        scale = min(max_w / max(w, 1), max_h / max(h, 1))
        rl_img = RLImage(BytesIO(png_bytes), width=w * scale, height=h * scale)
        return [
            Paragraph("2. Рентгенограмма с разметкой СППР", styles["heading"]),
            rl_img,
            Spacer(1, 6 * mm),
        ]

    def _build_findings_table(
        self,
        detections: List[Dict],
        styles: Dict[str, ParagraphStyle],
    ) -> List:
        elements: List = [Paragraph("3. Обнаруженные очаги патологии", styles["heading"])]
        active = [d for d in detections if d.get("is_confirmed") is not False]
        if not active:
            elements.append(
                Paragraph("Патологических очагов кариеса не выявлено или все находки отклонены врачом.", styles["body"])
            )
            elements.append(Spacer(1, 5 * mm))
            return elements

        rows = [["№", "Класс патологии", "Уверенность", "Координаты (bbox)", "Статус врача"]]
        style_cmds = [
            ("FONTNAME", (0, 0), (-1, 0), self._font_bold),
            ("FONTNAME", (0, 1), (-1, -1), self._font_regular),
            ("FONTSIZE", (0, 0), (-1, -1), 9.5),
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#E8EDF2")),
            ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CCCCCC")),
            ("ALIGN", (0, 0), (0, -1), "CENTER"),
            ("ALIGN", (2, 0), (2, -1), "CENTER"),
            ("PADDING", (0, 0), (-1, -1), 5),
        ]

        for idx, det in enumerate(active, start=1):
            label = str(det.get("label", "Caries"))
            conf = f"{float(det.get('confidence', 0.0)):.2f}"
            bbox = f"({det['x1']}, {det['y1']}) - ({det['x2']}, {det['y2']})"
            status = "Подтверждён" if det.get("is_confirmed") is True else "Ожидает оценки"
            rows.append([str(idx), label, conf, bbox, status])

            if label == "Deep_Caries" or int(det.get("class_id", 0)) == 1:
                style_cmds.append(("BACKGROUND", (0, idx), (-1, idx), colors.HexColor("#FDECEA")))
                style_cmds.append(("FONTNAME", (1, idx), (1, idx), self._font_bold))

        table = Table(rows, colWidths=[12 * mm, 40 * mm, 26 * mm, 52 * mm, 40 * mm])
        table.setStyle(TableStyle(style_cmds))
        elements.extend([table, Spacer(1, 6 * mm)])
        return elements

    def _build_comment_and_disclaimer(
        self,
        doctor_comment: str,
        styles: Dict[str, ParagraphStyle],
    ) -> List:
        comment_text = doctor_comment.strip() or "Комментарий врача не указан."
        disclaimer_box = Table(
            [
                [
                    Paragraph(
                        "<b>Внимание:</b> Результат анализа нейросетью носит исключительно "
                        "рекомендательный характер и не заменяет клиническое заключение врача-стоматолога.",
                        styles["disclaimer"],
                    )
                ]
            ],
            colWidths=[170 * mm],
        )
        disclaimer_box.setStyle(
            TableStyle(
                [
                    ("BOX", (0, 0), (-1, -1), 0.75, colors.HexColor("#BBBBBB")),
                    ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#F9F9F9")),
                    ("PADDING", (0, 0), (-1, -1), 6),
                ]
            )
        )
        return [
            Paragraph("4. Заключение / комментарий врача", styles["heading"]),
            Paragraph(comment_text.replace("\n", "<br/>"), styles["body"]),
            Spacer(1, 6 * mm),
            disclaimer_box,
            Spacer(1, 8 * mm),
        ]

    def _build_signature(self, styles: Dict[str, ParagraphStyle]) -> List:
        date_str = datetime.now().strftime("%d.%m.%Y")
        return [
            Paragraph(
                f"Врач-стоматолог: ___________________________ / _________________ &nbsp;&nbsp;&nbsp; Дата: {date_str}",
                styles["body"],
            )
        ]

    def generate(
        self,
        output_path: str | Path,
        patient_info: Dict[str, str],
        radiograph_info: Dict[str, str],
        detections: List[Dict],
        image: Optional[np.ndarray] = None,
        doctor_comment: str = "",
    ) -> Path:
        """Формирует и сохраняет PDF-протокол обследования по указанному пути."""
        out_path = Path(output_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)

        styles = self._build_styles()
        story: List = []
        story.extend(self._build_header(styles))
        story.extend(self._build_patient_info(patient_info, radiograph_info, styles))
        story.extend(self._build_image_section(image, detections, styles))
        story.extend(self._build_findings_table(detections, styles))
        story.extend(self._build_comment_and_disclaimer(doctor_comment, styles))
        story.extend(self._build_signature(styles))

        doc = SimpleDocTemplate(
            str(out_path),
            pagesize=A4,
            leftMargin=20 * mm,
            rightMargin=20 * mm,
            topMargin=16 * mm,
            bottomMargin=16 * mm,
        )
        doc.build(story)
        logger.info("Сформирован PDF-протокол: %s", out_path)
        return out_path