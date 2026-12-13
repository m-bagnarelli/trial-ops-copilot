"""SQLite access helpers for the simulated CTMS."""

from __future__ import annotations

import sqlite3
from importlib import resources
from pathlib import Path


def connect(path: Path | str) -> sqlite3.Connection:
    """Open the CTMS database with foreign keys enforced and dict-like rows."""
    if str(path) != ":memory:":
        Path(path).parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


def init_schema(conn: sqlite3.Connection) -> None:
    sql = resources.files("trial_ops_copilot.ctms").joinpath("schema.sql").read_text()
    conn.executescript(sql)
