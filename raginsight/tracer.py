"""Trace storage in SQLite. Each query run = one row holding the full JSON trace."""
import json
import sqlite3
import uuid
from datetime import datetime, timezone


class Tracer:
    def __init__(self, path: str = "traces.db"):
        self.conn = sqlite3.connect(path)
        self.conn.execute("""
            CREATE TABLE IF NOT EXISTS traces (
                trace_id   TEXT PRIMARY KEY,
                query_id   TEXT,
                run_name   TEXT,
                index_name TEXT,
                created_at TEXT,
                data       TEXT
            )""")
        self.conn.commit()

    def save(self, trace: dict) -> str:
        trace.setdefault("trace_id", uuid.uuid4().hex[:12])
        trace.setdefault("created_at", datetime.now(timezone.utc).isoformat())
        self.conn.execute(
            "INSERT OR REPLACE INTO traces VALUES (?, ?, ?, ?, ?, ?)",
            (trace["trace_id"], trace.get("query_id"), trace.get("run_name"),
             trace["index_name"], trace["created_at"], json.dumps(trace)),
        )
        self.conn.commit()
        return trace["trace_id"]

    def get(self, trace_id: str) -> dict | None:
        row = self.conn.execute("SELECT data FROM traces WHERE trace_id = ?", (trace_id,)).fetchone()
        return json.loads(row[0]) if row else None

    def by_run(self, run_name: str) -> list[dict]:
        rows = self.conn.execute(
            "SELECT data FROM traces WHERE run_name = ? ORDER BY created_at", (run_name,)
        ).fetchall()
        return [json.loads(r[0]) for r in rows]
