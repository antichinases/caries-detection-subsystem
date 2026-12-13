from sqlalchemy import create_engine, event
from sqlalchemy.orm import DeclarativeBase, sessionmaker
from src.config import DATABASE_URL
from contextlib import contextmanager
from typing import Generator
from sqlalchemy.orm import Session

class Base(DeclarativeBase):
    """Базовый класс для всех ORM-моделей."""
    pass


engine = create_engine(
    DATABASE_URL,
    connect_args={"check_same_thread": False},
    echo=False,
)


@event.listens_for(engine, "connect")
def _set_sqlite_pragma(dbapi_connection, connection_record):
    """Включение поддержки внешних ключей в SQLite."""
    cursor = dbapi_connection.cursor()
    cursor.execute("PRAGMA foreign_keys=ON")
    cursor.close()


SessionLocal = sessionmaker(
    autocommit=False,
    autoflush=False,
    bind=engine,
    expire_on_commit=False,
)

@contextmanager
def get_db_session() -> Generator[Session, None, None]:
    """Контекстный менеджер для безопасной работы с сессией БД."""
    session = SessionLocal()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()