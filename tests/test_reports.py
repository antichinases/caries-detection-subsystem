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

def test_generate_pdf_empty_or_rejected_detections(tmp_path):
    """Проверяет генерацию PDF без очагов и когда все находки отклонены врачом."""
    generator = PDFReportGenerator()
    patient = {"full_name": "Петрова Анна", "medical_card_number": "МК-02", "birth_date": "01.01.1995"}
    rad_info = {"filename": "clean.png", "clahe": "Нет", "conf_threshold": "0.50"}

    pdf_empty = generator.generate(tmp_path / "empty.pdf", patient, rad_info, detections=[])
    assert pdf_empty.exists()
    assert pdf_empty.read_bytes().startswith(b"%PDF")

    rejected = [
        {
            "id": 2,
            "class_id": 0,
            "label": "Caries",
            "x1": 10,
            "y1": 10,
            "x2": 40,
            "y2": 40,
            "confidence": 0.55,
            "is_confirmed": False,
        }
    ]
    pdf_rejected = generator.generate(tmp_path / "rejected.pdf", patient, rad_info, detections=rejected)
    assert pdf_rejected.exists()
    assert pdf_rejected.read_bytes().startswith(b"%PDF")

def test_generate_pdf_with_annotated_image_and_deep_caries(tmp_path):
    """Проверяет вставку размеченного снимка и выделение Deep_Caries в таблице PDF."""
    synthetic_xray = np.full((256, 320), 120, dtype=np.uint8)
    detections = [
        {
            "id": 10,
            "class_id": 1,
            "label": "Deep_Caries",
            "x1": 60,
            "y1": 50,
            "x2": 180,
            "y2": 170,
            "confidence": 0.93,
            "is_confirmed": True,
        }
    ]
    out_pdf = tmp_path / "with_image.pdf"
    PDFReportGenerator().generate(
        output_path=out_pdf,
        patient_info={"full_name": "Сидоров П. П.", "medical_card_number": "МК-03", "birth_date": "10.10.1985"},
        radiograph_info={"filename": "deep.dcm", "clahe": "Да", "conf_threshold": "0.45"},
        detections=detections,
        image=synthetic_xray,
        doctor_comment="Глубокий кариес подтверждён.",
    )

    assert out_pdf.exists()
    assert out_pdf.stat().st_size > 3000