import sqlite3
from pathlib import Path

from .config import settings


DB_PATH = Path(settings.run_root) / "training-lock.sqlite3"


def _connect():
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(DB_PATH, timeout=30)
    connection.execute("""
        CREATE TABLE IF NOT EXISTS training_lock (
            lock_id INTEGER PRIMARY KEY CHECK (lock_id = 1),
            run_id TEXT NOT NULL
        )
    """)
    return connection


def acquire(run_id: str) -> str | None:
    """Acquire the single trainer lock; return the current owner if busy."""
    with _connect() as connection:
        connection.execute("BEGIN IMMEDIATE")
        row = connection.execute(
            "SELECT run_id FROM training_lock WHERE lock_id = 1"
        ).fetchone()

        if row:
            connection.rollback()
            return row[0]

        connection.execute(
            "INSERT INTO training_lock (lock_id, run_id) VALUES (1, ?)",
            (run_id,),
        )
        connection.commit()
        return None


def owner() -> str | None:
    with _connect() as connection:
        row = connection.execute(
            "SELECT run_id FROM training_lock WHERE lock_id = 1"
        ).fetchone()
        return row[0] if row else None


def release(run_id: str) -> None:
    """Only the lock owner may release the lock."""
    with _connect() as connection:
        connection.execute(
            "DELETE FROM training_lock WHERE lock_id = 1 AND run_id = ?",
            (run_id,),
        )