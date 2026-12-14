from datetime import date
from typing import Optional

from PyQt5.QtCore import QDate
from PyQt5.QtWidgets import (
    QDateEdit,
    QDialog,
    QDialogButtonBox,
    QFormLayout,
    QLineEdit,
    QMessageBox,
    QVBoxLayout,
)
from pydantic import ValidationError

from src.database.schemas import PatientCreate


class AddPatientDialog(QDialog):
    """Модальный диалог добавления нового пациента в базу данных."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Новый пациент")
        self.setMinimumWidth(360)
        self.patient_data: Optional[PatientCreate] = None

        self.full_name_input = QLineEdit()
        self.full_name_input.setPlaceholderText("Иванов Иван Иванович")

        self.card_number_input = QLineEdit()
        self.card_number_input.setPlaceholderText("МК-2026-001")

        self.birth_date_edit = QDateEdit()
        self.birth_date_edit.setCalendarPopup(True)
        self.birth_date_edit.setDisplayFormat("dd.MM.yyyy")
        self.birth_date_edit.setDate(QDate(1990, 1, 1))
        self.birth_date_edit.setMaximumDate(QDate.currentDate())

        form = QFormLayout()
        form.addRow("ФИО пациента:", self.full_name_input)
        form.addRow("Номер медкарты:", self.card_number_input)
        form.addRow("Дата рождения:", self.birth_date_edit)

        self.buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        self.buttons.accepted.connect(self.accept)
        self.buttons.rejected.connect(self.reject)

        layout = QVBoxLayout(self)
        layout.addLayout(form)
        layout.addWidget(self.buttons)

    def accept(self) -> None:
        """Валидирует поля формы через Pydantic-схему PatientCreate перед закрытием."""
        qdate = self.birth_date_edit.date()
        birth = date(qdate.year(), qdate.month(), qdate.day())
        try:
            self.patient_data = PatientCreate(
                full_name=self.full_name_input.text().strip(),
                medical_card_number=self.card_number_input.text().strip(),
                birth_date=birth,
            )
        except ValidationError as exc:
            first_error = exc.errors()[0].get("msg", "Проверьте корректность введённых данных.")
            QMessageBox.warning(self, "Ошибка валидации", first_error)
            return

        super().accept()