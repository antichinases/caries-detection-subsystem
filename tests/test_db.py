from datetime import date
import pytest
from pydantic import ValidationError

from src.database import crud
from src.database.schemas import PatientCreate, RadiographCreate, ReportCreate


def test_create_and_search_patient(db_session):
    patient = crud.create_patient(
        db_session,
        PatientCreate(
            full_name="Иванов Иван Иванович",
            medical_card_number="MK-2026-001",
            birth_date=date(1995, 5, 14),
        ),
    )
    assert patient.id is not None

    found_by_name = crud.search_patients(db_session, "Иванов")
    found_by_card = crud.search_patients(db_session, "MK-2026")
    assert len(found_by_name) == 1
    assert found_by_card[0].id == patient.id


def test_create_and_list_radiographs(db_session):
    patient = crud.create_patient(
        db_session,
        PatientCreate(
            full_name="Петрова Анна Сергеевна",
            medical_card_number="MK-2026-002",
            birth_date=date(1990, 1, 20),
        ),
    )
    rad = crud.create_radiograph(
        db_session,
        RadiographCreate(patient_id=patient.id, image_path="data/sample_01.png"),
    )
    history = crud.list_patient_radiographs(db_session, patient.id)
    assert len(history) == 1
    assert history[0].id == rad.id

def test_bulk_detections_and_confirmation(db_session):
    patient = crud.create_patient(
        db_session,
        PatientCreate(
            full_name="Сидоров Олег",
            medical_card_number="MK-2026-003",
            birth_date=date(1988, 11, 3),
        ),
    )
    rad = crud.create_radiograph(
        db_session,
        RadiographCreate(patient_id=patient.id, image_path="data/sample_02.png"),
    )
    raw = [
        {"box": [10, 20, 80, 90], "confidence": 0.87, "class_id": 1, "label": "Deep_Caries"},
        {"box": [120, 40, 160, 85], "confidence": 0.42, "class_id": 0, "label": "Caries"},
    ]
    created = crud.bulk_create_detections(db_session, rad.id, raw)
    assert len(created) == 2
    assert created[0].is_confirmed is None

    filtered = crud.get_detections_by_radiograph(db_session, rad.id, min_confidence=0.50)
    assert len(filtered) == 1
    assert filtered[0].label == "Deep_Caries"

    updated = crud.update_detection_confirmation(db_session, created[0].id, True)
    assert updated is not None
    assert updated.is_confirmed is True

def test_cascade_delete_radiograph(db_session):
    patient = crud.create_patient(
        db_session,
        PatientCreate(
            full_name="Кузнецова Мария",
            medical_card_number="MK-2026-004",
            birth_date=date(2000, 3, 10),
        ),
    )
    rad = crud.create_radiograph(
        db_session,
        RadiographCreate(patient_id=patient.id, image_path="data/sample_03.png"),
    )
    crud.bulk_create_detections(
        db_session,
        rad.id,
        [{"box": [5, 5, 25, 25], "confidence": 0.75, "class_id": 0, "label": "Caries"}],
    )
    crud.create_report(
        db_session,
        ReportCreate(radiograph_id=rad.id, pdf_path="reports/r1.pdf", doctor_comment="ОК"),
    )

    assert crud.delete_radiograph(db_session, rad.id) is True
    assert crud.get_radiograph(db_session, rad.id) is None
    assert crud.get_detections_by_radiograph(db_session, rad.id) == []
    assert crud.get_reports_by_radiograph(db_session, rad.id) == []


def test_patient_validation_errors():
    with pytest.raises(ValidationError):
        PatientCreate(
            full_name="Тест",
            medical_card_number="BAD CARD!",
            birth_date=date(1995, 1, 1),
        )
    with pytest.raises(ValidationError):
        PatientCreate(
            full_name="Тест",
            medical_card_number="MK-999",
            birth_date=date(2099, 1, 1),
        )