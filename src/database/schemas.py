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