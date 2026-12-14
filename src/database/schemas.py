from datetime import date, datetime
import re
from typing import List, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class PatientBase(BaseModel):
    """Базовая схема пациента."""

    full_name: str = Field(..., min_length=2, max_length=255)
    medical_card_number: str = Field(..., min_length=2, max_length=64)
    birth_date: date


class PatientCreate(PatientBase):
    """Схема для создания пациента."""

    @field_validator("medical_card_number")
    @classmethod
    def validate_card_number(cls, value: str) -> str:
        cleaned = value.strip()
        if not re.match(r"^[A-Za-zА-Яа-я0-9\-_/]+$", cleaned):
            raise ValueError("Номер карты может содержать только буквы, цифры, '-', '_' и '/'.")
        return cleaned

    @field_validator("birth_date")
    @classmethod
    def validate_birth_date(cls, value: date) -> date:
        if value > date.today():
            raise ValueError("Дата рождения не может быть в будущем.")
        if value.year < 1900:
            raise ValueError("Дата рождения не может быть раньше 1900 года.")
        return value


class PatientRead(PatientBase):
    """Схема для чтения данных пациента из БД."""

    model_config = ConfigDict(from_attributes=True)

    id: int
    created_at: datetime


class RadiographCreate(BaseModel):
    """Схема для сохранения нового рентгеновского снимка."""

    patient_id: int = Field(..., gt=0)
    image_path: str = Field(..., min_length=1, max_length=512)
    clahe_applied: bool = True
    clahe_clip_limit: float = Field(default=2.0, ge=0.5, le=10.0)
    conf_threshold: float = Field(default=0.50, ge=0.05, le=0.99)
    inference_time_ms: Optional[float] = Field(default=None, ge=0.0)


class RadiographRead(RadiographCreate):
    """Схема для чтения снимка из БД."""

    model_config = ConfigDict(from_attributes=True)

    id: int
    uploaded_at: datetime


class DetectionCreate(BaseModel):
    """Схема для создания записи об очаге кариеса."""

    class_id: int = Field(..., ge=0)
    label: str = Field(..., min_length=1, max_length=64)
    x1: int = Field(..., ge=0)
    y1: int = Field(..., ge=0)
    x2: int = Field(..., ge=0)
    y2: int = Field(..., ge=0)
    confidence: float = Field(..., ge=0.0, le=1.0)
    is_confirmed: Optional[bool] = None

    @model_validator(mode="after")
    def validate_bbox(self) -> "DetectionCreate":
        if self.x2 <= self.x1 or self.y2 <= self.y1:
            raise ValueError("Некорректные координаты bbox: x2 > x1 и y2 > y1.")
        return self


class DetectionUpdate(BaseModel):
    """Схема для обновления статуса подтверждения очага врачом."""

    is_confirmed: Optional[bool]


class DetectionRead(DetectionCreate):
    """Схема для чтения очага кариеса из БД."""

    model_config = ConfigDict(from_attributes=True)

    id: int
    radiograph_id: int


class ReportCreate(BaseModel):
    """Схема для создания записи о PDF-отчёте."""

    radiograph_id: int = Field(..., gt=0)
    pdf_path: str = Field(..., min_length=1, max_length=512)
    doctor_comment: Optional[str] = None


class ReportRead(ReportCreate):
    """Схема для чтения отчёта из БД."""

    model_config = ConfigDict(from_attributes=True)

    id: int
    created_at: datetime


class RadiographWithDetections(RadiographRead):
    """Составная схема снимка со списком детекций и отчётов."""

    detections: List[DetectionRead] = Field(default_factory=list)
    reports: List[ReportRead] = Field(default_factory=list)