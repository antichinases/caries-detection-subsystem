from datetime import date, datetime
from typing import List, Optional

from sqlalchemy import Boolean, Date, DateTime, Float, ForeignKey, Index, Integer, String, Text, func
from sqlalchemy.orm import Mapped, mapped_column, relationship

from src.database.session import Base, engine

class Patient(Base):
    """Модель пациента стоматологической клиники."""

    __tablename__ = "patients"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    full_name: Mapped[str] = mapped_column(String(255), nullable=False, index=True)
    medical_card_number: Mapped[str] = mapped_column(String(64), nullable=False, unique=True, index=True)
    birth_date: Mapped[date] = mapped_column(Date, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime, server_default=func.now(), nullable=False)

    radiographs: Mapped[List["Radiograph"]] = relationship(
        "Radiograph",
        back_populates="patient",
        cascade="all, delete-orphan",
        passive_deletes=True,
    )

    def __repr__(self) -> str:
        return f"<Patient(id={self.id}, card='{self.medical_card_number}', name='{self.full_name}')>"


class Radiograph(Base):
    """Модель рентгеновского снимка пациента."""

    __tablename__ = "radiographs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    image_path: Mapped[str] = mapped_column(String(512), nullable=False)
    clahe_applied: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    clahe_clip_limit: Mapped[float] = mapped_column(Float, default=2.0, nullable=False)
    conf_threshold: Mapped[float] = mapped_column(Float, default=0.50, nullable=False)
    inference_time_ms: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    uploaded_at: Mapped[datetime] = mapped_column(DateTime, server_default=func.now(), nullable=False)

    patient_id: Mapped[int] = mapped_column(
        Integer,
        ForeignKey("patients.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )

    patient: Mapped["Patient"] = relationship("Patient", back_populates="radiographs")

    detections: Mapped[List["Detection"]] = relationship(
        "Detection",
        back_populates="radiograph",
        cascade="all, delete-orphan",
        passive_deletes=True,
    )
    reports: Mapped[List["Report"]] = relationship(
        "Report",
        back_populates="radiograph",
        cascade="all, delete-orphan",
        passive_deletes=True,
    )

    def __repr__(self) -> str:
        return f"<Radiograph(id={self.id}, patient_id={self.patient_id}, path='{self.image_path}')>"


class Detection(Base):
    """Модель обнаруженного нейросетью очага кариеса."""

    __tablename__ = "detections"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    radiograph_id: Mapped[int] = mapped_column(
        Integer,
        ForeignKey("radiographs.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    class_id: Mapped[int] = mapped_column(Integer, nullable=False)
    label: Mapped[str] = mapped_column(String(64), nullable=False)

    x1: Mapped[int] = mapped_column(Integer, nullable=False)
    y1: Mapped[int] = mapped_column(Integer, nullable=False)
    x2: Mapped[int] = mapped_column(Integer, nullable=False)
    y2: Mapped[int] = mapped_column(Integer, nullable=False)
    confidence: Mapped[float] = mapped_column(Float, nullable=False)

    is_confirmed: Mapped[Optional[bool]] = mapped_column(Boolean, nullable=True, default=None)

    radiograph: Mapped["Radiograph"] = relationship("Radiograph", back_populates="detections")

    def __repr__(self) -> str:
        return f"<Detection(id={self.id}, label='{self.label}', conf={self.confidence}, confirmed={self.is_confirmed})>"


class Report(Base):
    """Модель сформированного PDF-протокола обследования."""

    __tablename__ = "reports"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    radiograph_id: Mapped[int] = mapped_column(
        Integer,
        ForeignKey("radiographs.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    pdf_path: Mapped[str] = mapped_column(String(512), nullable=False)
    doctor_comment: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, server_default=func.now(), nullable=False)

    radiograph: Mapped["Radiograph"] = relationship("Radiograph", back_populates="reports")

    def __repr__(self) -> str:
        return f"<Report(id={self.id}, radiograph_id={self.radiograph_id}, pdf='{self.pdf_path}')>"


Index("ix_detections_rad_conf", Detection.radiograph_id, Detection.confidence)
Index("ix_radiographs_patient_date", Radiograph.patient_id, Radiograph.uploaded_at)

def init_db() -> None:
    """Создаёт все таблицы в базе данных, если они ещё не созданы."""
    Base.metadata.create_all(bind=engine)