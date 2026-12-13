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
    pass