import json
import logging
import sqlite3
from contextlib import closing
from pathlib import Path
from app.core.config import get_settings

logger = logging.getLogger(__name__)
settings = get_settings()

CREATE_TABLE_SQL = """
CREATE TABLE IF NOT EXISTS query_audit (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at   TEXT    NOT NULL DEFAULT CURRENT_TIMESTAMP,
    question     TEXT    NOT NULL,
    route        TEXT,
    source_used  TEXT,
    kb_grade     TEXT,
    web_grade    TEXT,
    retry_count  INTEGER NOT NULL DEFAULT 0,
    final_query  TEXT,
    answer       TEXT,
    trace        TEXT    NOT NULL DEFAULT '[]',
    citations    TEXT    NOT NULL DEFAULT '[]',
    latency_ms   INTEGER,
    error        TEXT
)
"""

CREATE_INDEX_SQL = """
CREATE INDEX IF NOT EXISTS idx_query_audit_created_at ON query_audit (created_at DESC)
"""

INSERT_SQL = """
INSERT INTO query_audit
    (question, route, source_used, kb_grade, web_grade, retry_count,
     final_query, answer, trace, citations, latency_ms, error)
VALUES
    (:question, :route, :source_used, :kb_grade, :web_grade, :retry_count,
     :final_query, :answer, :trace, :citations, :latency_ms, :error)
"""


def _connect() -> sqlite3.Connection:
    Path(settings.audit_db_path).parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(settings.audit_db_path)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    return conn


def init_db() -> None:
    with closing(_connect()) as conn, conn:
        conn.execute(CREATE_TABLE_SQL)
        conn.execute(CREATE_INDEX_SQL)


def log_query(question: str, result: dict, latency_ms: int, error: str | None = None) -> None:
    try:
        with closing(_connect()) as conn, conn:
            conn.execute(INSERT_SQL, {
                "question": question,
                "route": result.get("route"),
                "source_used": result.get("source_used"),
                "kb_grade": result.get("kb_grade"),
                "web_grade": result.get("web_grade"),
                "retry_count": result.get("retry_count", 0),
                "final_query": result.get("current_query"),
                "answer": result.get("answer"),
                "trace": json.dumps(result.get("trace", []), ensure_ascii=False),
                "citations": json.dumps(result.get("citations", []), ensure_ascii=False),
                "latency_ms": latency_ms,
                "error": error,
            })
    except Exception:
        logger.exception("Audit logging failed")


def recent_queries(limit: int = 20) -> list[dict]:
    with closing(_connect()) as conn:
        rows = conn.execute(
            """SELECT id, created_at, question, route, source_used, retry_count, latency_ms
               FROM query_audit ORDER BY created_at DESC, id DESC LIMIT ?""",
            (limit,),
        ).fetchall()
        return [dict(r) for r in rows]


def usage_stats() -> list[dict]:
    with closing(_connect()) as conn:
        rows = conn.execute(
            """SELECT source_used,
                      COUNT(*)                       AS questions,
                      CAST(AVG(latency_ms) AS INTEGER) AS avg_ms,
                      SUM(retry_count)               AS total_retries
               FROM query_audit
               GROUP BY source_used
               ORDER BY questions DESC"""
        ).fetchall()
        return [dict(r) for r in rows]