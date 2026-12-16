import sys

import onnxruntime
from PyQt5.QtWidgets import QApplication

from src.database import init_db
from src.ui.main_window import MainWindow
from src.ui.styles import apply_light_theme
from src.logger import get_logger

logger = get_logger("caries_app")


def main() -> int:
    """Точка входа для запуска графического интерфейса АРМ врача-стоматолога."""
    logger.info("Запуск приложения СППР диагностики кариеса.")
    init_db()
    app = QApplication(sys.argv)
    apply_light_theme(app)

    window = MainWindow()
    window.show()
    exit_code = app.exec_()
    logger.info("Завершение работы приложения (код=%d).", exit_code)
    return exit_code

if __name__ == "__main__":
    sys.exit(main())