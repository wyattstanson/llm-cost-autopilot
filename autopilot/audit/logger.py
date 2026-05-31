"""SQLite audit log — async writer, sync reader.

Every routed request produces one `RequestRecord` row. The schema is append-
only: we never UPDATE or DELETE rows, which keeps the cost history immutable
and makes the dashboard queries trivially correct.

Writer is async (aiosqlite) so it doesn't block the FastAPI event loop in
Phase 5. Readers are sync (sqlite3) because the Streamlit dashboard and the
metrics engine are not async.
"""
from __future__ import annotations

import sqlite3
from contextlib import asynccontextmanager, contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import AsyncIterator, Iterator

import aiosqlite


DDL = """\
CREATE TABLE IF NOT EXISTS requests (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    ts              TEXT    NOT NULL,          -- ISO-8601 UTC
    prompt_hash     TEXT    NOT NULL,          -- sha256[:16] (no PII stored)
    prompt_preview  TEXT    NOT NULL,          -- first 120 chars
    predicted_tier  TEXT    NOT NULL,          -- simple | moderate | complex
    confidence      REAL    NOT NULL,
    primary_model   TEXT    NOT NULL,
    final_model     TEXT    NOT NULL,          -- may differ if escalated
    escalated       INTEGER NOT NULL,          -- 0 | 1
    n_attempts      INTEGER NOT NULL,
    quality_score   REAL,                      -- NULL if not verified
    primary_cost    REAL    NOT NULL,          -- USD
    total_cost      REAL    NOT NULL,          -- incl. judge + escalation
    baseline_cost   REAL    NOT NULL,          -- what GPT-4o would have cost
    savings         REAL    NOT NULL,          -- baseline_cost - total_cost
    latency_ms      REAL    NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_requests_ts    ON requests(ts);
CREATE INDEX IF NOT EXISTS idx_requests_model ON requests(final_model);
CREATE INDEX IF NOT EXISTS idx_requests_tier  ON requests(predicted_tier);
"""



@dataclass(frozen=True, slots=True)
class RequestRecord:
    """One row in the requests table."""

    ts: str                    # ISO-8601 UTC
    prompt_hash: str           # sha256[:16]
    prompt_preview: str        # first 120 chars
    predicted_tier: str
    confidence: float
    primary_model: str
    final_model: str
    escalated: bool
    n_attempts: int
    quality_score: float | None
    primary_cost: float
    total_cost: float
    baseline_cost: float
    savings: float
    latency_ms: float

    @staticmethod
    def now_utc() -> str:
        return datetime.now(timezone.utc).isoformat(timespec="milliseconds")

    def as_tuple(self) -> tuple:
        return (
            self.ts, self.prompt_hash, self.prompt_preview,
            self.predicted_tier, self.confidence,
            self.primary_model, self.final_model,
            int(self.escalated), self.n_attempts, self.quality_score,
            self.primary_cost, self.total_cost,
            self.baseline_cost, self.savings, self.latency_ms,
        )


_INSERT = """\
INSERT INTO requests
    (ts, prompt_hash, prompt_preview, predicted_tier, confidence,
     primary_model, final_model, escalated, n_attempts, quality_score,
     primary_cost, total_cost, baseline_cost, savings, latency_ms)
VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
"""




@asynccontextmanager
async def _async_conn(path: Path) -> AsyncIterator[aiosqlite.Connection]:
    async with aiosqlite.connect(path) as db:
        db.row_factory = aiosqlite.Row
        await db.executescript(DDL)
        await db.commit()
        yield db


async def log_request_async(record: RequestRecord, db_path: str | Path) -> None:
    """Append one request record. Creates the DB + schema if missing."""
    path = Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    async with _async_conn(path) as db:
        await db.execute(_INSERT, record.as_tuple())
        await db.commit()




@contextmanager
def _sync_conn(path: Path) -> Iterator[sqlite3.Connection]:
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    try:
        conn.executescript(DDL)
        conn.commit()
        yield conn
    finally:
        conn.close()


def read_all(db_path: str | Path) -> list[sqlite3.Row]:
    """All rows, oldest first."""
    with _sync_conn(Path(db_path)) as conn:
        return conn.execute(
            "SELECT * FROM requests ORDER BY ts ASC"
        ).fetchall()


def read_recent(db_path: str | Path, days: int = 30) -> list[sqlite3.Row]:
    """Rows from the last N days."""
    with _sync_conn(Path(db_path)) as conn:
        return conn.execute(
            "SELECT * FROM requests WHERE ts >= datetime('now', ?) ORDER BY ts ASC",
            (f"-{days} days",),
        ).fetchall()
