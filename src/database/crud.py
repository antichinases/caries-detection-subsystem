from typing import Iterable, List, Optional

from sqlalchemy import or_, select
from sqlalchemy.orm import Session, selectinload

from src.database.models import Detection, Patient, Radiograph, Report
from src.database.schemas import PatientCreate, RadiographCreate, ReportCreate
from src.logger import get_logger

logger = get_logger(__name__)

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
    logger.info("Создан пациент id=%d (карта=%s)", patient.id, patient.medical_card_number)
    return patient

def get_patient(db: Session, patient_id: int) -> Optional[Patient]:
    """Возвращает пациента по ID или None."""
    return db.get(Patient, patient_id)


def list_patients(db: Session, order_by_name: bool = True) -> List[Patient]:
    """Возвращает список всех пациентов с сортировкой по ФИО или дате создания."""
    stmt = select(Patient)
    if order_by_name:
        stmt = stmt.order_by(Patient.full_name.asc())
    else:
        stmt = stmt.order_by(Patient.created_at.desc())
    return list(db.scalars(stmt).all())

def search_patients(db: Session, query: str) -> List[Patient]:
    """Ищет пациентов по подстроке в ФИО или номере медицинской карты."""
    pattern = f"%{query.strip()}%"
    stmt = (
        select(Patient)
        .where(
            or_(
                Patient.full_name.ilike(pattern),
                Patient.medical_card_number.ilike(pattern),
            )
        )
        .order_by(Patient.full_name.asc())
    )
    return list(db.scalars(stmt).all())

def create_radiograph(db: Session, data: RadiographCreate) -> Radiograph:
    """Сохраняет метаданные рентгеновского снимка."""
    radiograph = Radiograph(
        patient_id=data.patient_id,
        image_path=data.image_path,
        clahe_applied=data.clahe_applied,
        clahe_clip_limit=data.clahe_clip_limit,
        conf_threshold=data.conf_threshold,
        inference_time_ms=data.inference_time_ms,
    )
    db.add(radiograph)
    db.flush()
    db.refresh(radiograph)
    return radiograph


def get_radiograph(db: Session, radiograph_id: int) -> Optional[Radiograph]:
    """Возвращает снимок вместе со списком детекций и отчётов."""
    stmt = (
        select(Radiograph)
        .options(selectinload(Radiograph.detections), selectinload(Radiograph.reports))
        .where(Radiograph.id == radiograph_id)
    )
    return db.scalars(stmt).first()

def list_patient_radiographs(db: Session, patient_id: int) -> List[Radiograph]:
    """Возвращает историю снимков конкретного пациента (новые сверху)."""
    stmt = (
        select(Radiograph)
        .where(Radiograph.patient_id == patient_id)
        .order_by(Radiograph.uploaded_at.desc(), Radiograph.id.desc())
    )
    return list(db.scalars(stmt).all())


def delete_radiograph(db: Session, radiograph_id: int) -> bool:
    """Удаляет снимок и все связанные с ним детекции и отчёты."""
    radiograph = db.get(Radiograph, radiograph_id)
    if radiograph is None:
        return False
    db.delete(radiograph)
    db.flush()
    return True

def bulk_create_detections(
    db: Session,
    radiograph_id: int,
    raw_detections: Iterable[dict],
) -> List[Detection]:
    """Пакетно сохраняет результаты инференса YOLO для снимка."""
    items: List[Detection] = []
    for det in raw_detections:
        x1, y1, x2, y2 = det["box"]
        items.append(
            Detection(
                radiograph_id=radiograph_id,
                class_id=int(det["class_id"]),
                label=str(det["label"]),
                x1=int(x1),
                y1=int(y1),
                x2=int(x2),
                y2=int(y2),
                confidence=float(det["confidence"]),
                is_confirmed=det.get("is_confirmed"),
            )
        )
    db.add_all(items)
    db.flush()
    for item in items:
        db.refresh(item)

    logger.info("Сохранено детекций=%d для снимка radiograph_id=%d", len(items), radiograph_id)

    return items

def get_detections_by_radiograph(
    db: Session,
    radiograph_id: int,
    min_confidence: float = 0.0,
) -> List[Detection]:
    """Возвращает детекции снимка с confidence не ниже min_confidence."""
    stmt = (
        select(Detection)
        .where(
            Detection.radiograph_id == radiograph_id,
            Detection.confidence >= min_confidence,
        )
        .order_by(Detection.confidence.desc())
    )
    return list(db.scalars(stmt).all())

def update_detection_confirmation(
    db: Session,
    detection_id: int,
    is_confirmed: Optional[bool],
) -> Optional[Detection]:
    """Обновляет статус подтверждения очага врачом (True/False/None)."""
    detection = db.get(Detection, detection_id)
    if detection is None:
        return None
    detection.is_confirmed = is_confirmed
    db.flush()
    db.refresh(detection)
    return detection

def create_report(db: Session, data: ReportCreate) -> Report:
    """Сохраняет информацию о сгенерированном PDF-протоколе."""
    report = Report(
        radiograph_id=data.radiograph_id,
        pdf_path=data.pdf_path,
        doctor_comment=data.doctor_comment,
    )
    db.add(report)
    db.flush()
    db.refresh(report)
    return report


def get_reports_by_radiograph(db: Session, radiograph_id: int) -> List[Report]:
    """Возвращает все отчёты, сформированные по снимку."""
    stmt = (
        select(Report)
        .where(Report.radiograph_id == radiograph_id)
        .order_by(Report.created_at.desc())
    )
    return list(db.scalars(stmt).all())