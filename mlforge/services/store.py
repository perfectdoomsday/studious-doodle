from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from typing import Any, Iterator

from mlforge.core.config import settings


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


@contextmanager
def connect() -> Iterator[sqlite3.Connection]:
    settings.ensure_directories()
    conn = sqlite3.connect(settings.database_path, timeout=30)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


def init_db() -> None:
    with connect() as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS datasets (
                id TEXT PRIMARY KEY,
                filename TEXT NOT NULL,
                path TEXT NOT NULL,
                checksum TEXT NOT NULL,
                rows INTEGER NOT NULL,
                columns_count INTEGER NOT NULL,
                created_at TEXT NOT NULL,
                metadata_json TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS projects (
                id TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                dataset_id TEXT NOT NULL,
                task_type TEXT NOT NULL,
                target_column TEXT NOT NULL,
                features_json TEXT NOT NULL,
                config_json TEXT NOT NULL,
                created_at TEXT NOT NULL,
                FOREIGN KEY(dataset_id) REFERENCES datasets(id)
            );
            CREATE TABLE IF NOT EXISTS jobs (
                id TEXT PRIMARY KEY,
                project_id TEXT NOT NULL,
                status TEXT NOT NULL,
                message TEXT NOT NULL,
                result_json TEXT,
                error TEXT,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                FOREIGN KEY(project_id) REFERENCES projects(id)
            );
            CREATE TABLE IF NOT EXISTS experiments (
                id TEXT PRIMARY KEY,
                project_id TEXT NOT NULL,
                job_id TEXT NOT NULL,
                model_id TEXT,
                status TEXT NOT NULL,
                metrics_json TEXT,
                summary_json TEXT,
                created_at TEXT NOT NULL,
                FOREIGN KEY(project_id) REFERENCES projects(id)
            );
            CREATE TABLE IF NOT EXISTS models (
                id TEXT PRIMARY KEY,
                project_id TEXT NOT NULL,
                name TEXT NOT NULL,
                task_type TEXT NOT NULL,
                path TEXT NOT NULL,
                status TEXT NOT NULL,
                metrics_json TEXT NOT NULL,
                metadata_json TEXT NOT NULL,
                created_at TEXT NOT NULL,
                promoted_at TEXT
            );
            """
        )


def insert(table: str, values: dict[str, Any]) -> None:
    columns = list(values)
    placeholders = ",".join("?" for _ in columns)
    sql = f"INSERT INTO {table} ({','.join(columns)}) VALUES ({placeholders})"
    with connect() as conn:
        conn.execute(sql, [values[column] for column in columns])


def update(table: str, record_id: str, values: dict[str, Any]) -> None:
    assignments = ",".join(f"{column} = ?" for column in values)
    with connect() as conn:
        conn.execute(
            f"UPDATE {table} SET {assignments} WHERE id = ?",
            [*values.values(), record_id],
        )


def get_one(table: str, record_id: str) -> dict[str, Any] | None:
    with connect() as conn:
        row = conn.execute(f"SELECT * FROM {table} WHERE id = ?", (record_id,)).fetchone()
    return dict(row) if row else None


def list_rows(table: str, limit: int = 100) -> list[dict[str, Any]]:
    with connect() as conn:
        rows = conn.execute(
            f"SELECT * FROM {table} ORDER BY created_at DESC LIMIT ?", (limit,)
        ).fetchall()
    return [dict(row) for row in rows]


def parse_json(value: str | None, default: Any = None) -> Any:
    if value is None:
        return default
    return json.loads(value)


def create_job(job_id: str, project_id: str) -> None:
    now = utc_now()
    insert(
        "jobs",
        {
            "id": job_id,
            "project_id": project_id,
            "status": "queued",
            "message": "Training job queued",
            "result_json": None,
            "error": None,
            "created_at": now,
            "updated_at": now,
        },
    )


def set_job(job_id: str, status: str, message: str, result: Any = None, error: str | None = None) -> None:
    update(
        "jobs",
        job_id,
        {
            "status": status,
            "message": message,
            "result_json": json.dumps(result, default=str) if result is not None else None,
            "error": error,
            "updated_at": utc_now(),
        },
    )
