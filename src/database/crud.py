from typing import Iterable, List, Optional

from sqlalchemy import or_, select
from sqlalchemy.orm import Session, selectinload

from src.database.models import Detection, Patient, Radiograph, Report
from src.database.schemas import PatientCreate, RadiographCreate, ReportCreate


def create_patient(db: Session, data: PatientCreate) -> Patient:
    """Создаёт нового пациента в базе данных."""
    patient = Patient(
        full_name=data.full_name,
        medical_card_number=data.medical_card_number,
        birth_date=data.birth_date,
    )
    db.add(patient)
    db.flush()
    db.refresh(patient)
    return patient