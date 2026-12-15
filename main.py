import sys

import onnxruntime
from PyQt5.QtWidgets import QApplication

from src.database import init_db
from src.ui.main_window import MainWindow
from src.ui.styles import apply_light_theme


def main() -> int:
    """Точка входа для запуска графического интерфейса АРМ врача-стоматолога."""
    init_db()
    app = QApplication(sys.argv)
    apply_light_theme(app)

    window = MainWindow()
    window.show()
    return app.exec_()


if __name__ == "__main__":
    sys.exit(main())