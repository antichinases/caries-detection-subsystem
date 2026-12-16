import numpy as np

from src.reports.pdf_generator import PDFReportGenerator


def test_generate_pdf_with_cyrillic(tmp_path):
    """Проверяет создание корректного PDF-файла с кириллическими данными пациента."""
    out_pdf = tmp_path / "protocol_cyrillic.pdf"
    generator = PDFReportGenerator()
    result = generator.generate(
        output_path=out_pdf,
        patient_info={
            "full_name": "Иванов Иван Иванович",
            "medical_card_number": "МК-2026-101",
            "birth_date": "15.05.1992",
        },
        radiograph_info={
            "filename": "снимок_зубов.png",
            "clahe": "Да (clipLimit=2.0)",
            "conf_threshold": "0.50",
        },
        detections=[
            {
                "id": 1,
                "class_id": 0,
                "label": "Caries",
                "x1": 20,
                "y1": 30,
                "x2": 90,
                "y2": 100,
                "confidence": 0.81,
                "is_confirmed": True,
            }
        ],
        doctor_comment="Рекомендовано терапевтическое лечение 36 зуба.",
    )

    assert result.exists()
    raw = result.read_bytes()
    assert raw.startswith(b"%PDF")
    assert len(raw) > 1500