"""Acceso a SQLite con el módulo estándar `sqlite3` (sin ORM, a propósito)."""

import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS documents (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    title      TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS chunks (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    document_id INTEGER NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    text        TEXT NOT NULL,
    embedding   TEXT NOT NULL  -- lista de floats guardada como JSON
);

CREATE TABLE IF NOT EXISTS queries (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    question   TEXT NOT NULL,
    answer     TEXT NOT NULL,
    created_at TEXT NOT NULL
);
"""


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class Database:
    def __init__(self, path: str):
        self.path = path
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as conn:
            conn.executescript(SCHEMA)

    @contextmanager
    def _connect(self):
        """Abre una conexión por operación: segura con los hilos de FastAPI.

        Hace commit si todo va bien y rollback si hay un error.
        """
        conn = sqlite3.connect(self.path)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    # ---- documentos y fragmentos -------------------------------------------

    def add_document(self, title: str, chunks: list[tuple[str, list[float]]]) -> int:
        """Guarda un documento y sus fragmentos (texto + embedding) en una transacción."""
        with self._connect() as conn:
            cursor = conn.execute(
                "INSERT INTO documents (title, created_at) VALUES (?, ?)",
                (title, _now()),
            )
            document_id = cursor.lastrowid
            conn.executemany(
                "INSERT INTO chunks (document_id, text, embedding) VALUES (?, ?, ?)",
                [(document_id, text, json.dumps(emb)) for text, emb in chunks],
            )
        return document_id

    def get_document(self, document_id: int) -> dict | None:
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT d.id, d.title, d.created_at, COUNT(c.id) AS num_chunks
                FROM documents d LEFT JOIN chunks c ON c.document_id = d.id
                WHERE d.id = ?
                GROUP BY d.id
                """,
                (document_id,),
            ).fetchone()
        return dict(row) if row else None

    def list_documents(self) -> list[dict]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT d.id, d.title, d.created_at, COUNT(c.id) AS num_chunks
                FROM documents d LEFT JOIN chunks c ON c.document_id = d.id
                GROUP BY d.id
                ORDER BY d.id
                """
            ).fetchall()
        return [dict(row) for row in rows]

    def get_all_chunks(self) -> list[dict]:
        """Devuelve todos los fragmentos con su embedding ya convertido a lista."""
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT c.id, c.text, c.embedding, d.title
                FROM chunks c JOIN documents d ON d.id = c.document_id
                ORDER BY c.id
                """
            ).fetchall()
        return [
            {"id": r["id"], "text": r["text"], "title": r["title"],
             "embedding": json.loads(r["embedding"])}
            for r in rows
        ]

    # ---- historial de preguntas ----------------------------------------------

    def save_query(self, question: str, answer: str) -> None:
        with self._connect() as conn:
            conn.execute(
                "INSERT INTO queries (question, answer, created_at) VALUES (?, ?, ?)",
                (question, answer, _now()),
            )

    def list_queries(self, limit: int = 20) -> list[dict]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT id, question, answer, created_at FROM queries ORDER BY id DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [dict(row) for row in rows]
