from datetime import date
import cv2
import numpy as np

from src.database import crud
from src.database.schemas import PatientCreate, RadiographCreate, ReportCreate
from src.preprocessing.filters import ImagePreprocessor
from src.reports.pdf_generator import PDFReportGenerator


def test_end_to_end_pipeline_clahe_db_pdf(db_session, tmp_path):
    """Сквозной тест: предобработка CLAHE -> сохранение в БД -> валидация -> генерация PDF."""
    img_path = tmp_path / "patient_xray.png"
    raw = np.random.randint(40, 210, size=(320, 400), dtype=np.uint8)
    ok, buf = cv2.imencode(".png", raw)
    assert ok
    img_path.write_bytes(buf.tobytes())

    enhanced = ImagePreprocessor(clip_limit=2.0).preprocess_pipeline(img_path)
    assert enhanced.shape == (320, 400)

    patient = crud.create_patient(
        db_session,
        PatientCreate(
            full_name="Смирнов Алексей Викторович",
            medical_card_number="MK-E2E-001",
            birth_date=date(1991, 7, 19),
        ),
    )
    rad = crud.create_radiograph(
        db_session,
        RadiographCreate(
            patient_id=patient.id,
            image_path=str(img_path),
            clahe_applied=True,
            clahe_clip_limit=2.0,
            conf_threshold=0.50,
            inference_time_ms=38.4,
        ),
    )
    saved_dets = crud.bulk_create_detections(
        db_session,
        rad.id,
        [
            {"box": [40, 50, 120, 140], "confidence": 0.89, "class_id": 1, "label": "Deep_Caries"},
            {"box": [200, 60, 260, 120], "confidence": 0.61, "class_id": 0, "label": "Caries"},
        ],
    )
    crud.update_detection_confirmation(db_session, saved_dets[0].id, True)
    crud.update_detection_confirmation(db_session, saved_dets[1].id, False)

    loaded_rad = crud.get_radiograph(db_session, rad.id)
    det_dicts = [
        {
            "id": d.id,
            "class_id": d.class_id,
            "label": d.label,
            "x1": d.x1,
            "y1": d.y1,
            "x2": d.x2,
            "y2": d.y2,
            "confidence": d.confidence,
            "is_confirmed": d.is_confirmed,
        }
        for d in loaded_rad.detections
    ]

    pdf_path = tmp_path / "e2e_protocol.pdf"
    PDFReportGenerator().generate(
        output_path=pdf_path,
        patient_info={
            "full_name": patient.full_name,
            "medical_card_number": patient.medical_card_number,
            "birth_date": patient.birth_date.strftime("%d.%m.%Y"),
        },
        radiograph_info={"filename": img_path.name, "clahe": "Да", "conf_threshold": "0.50"},
        detections=det_dicts,
        image=enhanced,
        doctor_comment="Глубокий кариес подтверждён, второй очаг — артефакт.",
    )
    report = crud.create_report(
        db_session,
        ReportCreate(radiograph_id=rad.id, pdf_path=str(pdf_path), doctor_comment="Готово"),
    )

    assert pdf_path.exists()
    assert pdf_path.read_bytes().startswith(b"%PDF")
    assert report.id is not None
    assert len(crud.get_reports_by_radiograph(db_session, rad.id)) == 1