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