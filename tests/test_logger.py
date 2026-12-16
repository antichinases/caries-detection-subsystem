import logging

from src.logger import LOG_FILE, get_logger


def test_get_logger_creates_handlers_and_is_idempotent():
    """Проверяет создание логгера без дублирования обработчиков."""
    log1 = get_logger("tests.sample_logger")
    count_before = len(log1.handlers)
    log2 = get_logger("tests.sample_logger")

    assert log1 is log2
    assert len(log2.handlers) == count_before
    assert count_before >= 2

    log1.setLevel(logging.INFO)
    log1.info("Тестовая запись лога.")
    assert LOG_FILE.exists()