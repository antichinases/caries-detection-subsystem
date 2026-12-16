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