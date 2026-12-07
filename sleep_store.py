import os
import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Dict, List, Optional

DATABASE_PATH = Path(os.getenv("DB_PATH", "data/monitor.db"))
DATABASE_PATH.parent.mkdir(parents=True, exist_ok=True)


def _get_conn() -> sqlite3.Connection:
    conn = sqlite3.connect(DATABASE_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db() -> None:
    """Initialize SQLite database with events and summaries tables."""
    with _get_conn() as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS events (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT NOT NULL,
                sleep_state TEXT NOT NULL,
                posture TEXT NOT NULL,
                face_covered INTEGER NOT NULL,
                climbing_crib INTEGER NOT NULL,
                alert_level TEXT NOT NULL,
                alert_type TEXT NOT NULL,
                reason TEXT NOT NULL
            )
            """
        )
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_events_timestamp ON events(timestamp DESC)"
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS summaries (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT NOT NULL,
                event_count INTEGER,
                alert_count INTEGER,
                summary TEXT
            )
            """
        )
        conn.commit()


def log_event(analysis: Dict, timestamp: Optional[str] = None) -> int:
    """Log a vision analysis dictionary to the database and return row ID."""
    ts = timestamp or datetime.now(timezone.utc).isoformat()
    with _get_conn() as conn:
        cursor = conn.execute(
            """
            INSERT INTO events (
                timestamp, sleep_state, posture, face_covered,
                climbing_crib, alert_level, alert_type, reason
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                ts,
                analysis.get("sleep_state", "unknown"),
                analysis.get("posture", "unknown"),
                int(bool(analysis.get("face_covered", False))),
                int(bool(analysis.get("climbing_crib", False))),
                analysis.get("alert_level", "none"),
                analysis.get("alert_type", "none"),
                analysis.get("reason", ""),
            ),
        )
        conn.commit()
        return cursor.lastrowid


def _row_to_dict(row: sqlite3.Row) -> Dict:
    item = dict(row)
    item["face_covered"] = bool(item["face_covered"])
    item["climbing_crib"] = bool(item["climbing_crib"])
    return item


def get_latest_event() -> Optional[Dict]:
    """Return the most recent event, or None if empty."""
    with _get_conn() as conn:
        row = conn.execute("SELECT * FROM events ORDER BY id DESC LIMIT 1").fetchone()
        return _row_to_dict(row) if row else None


def get_recent_events(limit: int = 30) -> List[Dict]:
    """Return the most recent N events newest-first."""
    with _get_conn() as conn:
        rows = conn.execute(
            "SELECT * FROM events ORDER BY id DESC LIMIT ?",
            (limit,),
        ).fetchall()
        return [_row_to_dict(r) for r in rows]


def get_events_since(hours: float = 12.0) -> List[Dict]:
    """Return chronological events within the lookback window."""
    cutoff = (datetime.now(timezone.utc) - timedelta(hours=hours)).isoformat()
    with _get_conn() as conn:
        rows = conn.execute(
            "SELECT * FROM events WHERE timestamp >= ? ORDER BY timestamp ASC",
            (cutoff,),
        ).fetchall()
        return [_row_to_dict(r) for r in rows]


def compute_sleep_metrics(hours: float = 12.0, sample_interval_sec: int = 10) -> Dict:
    """Aggregate sleep duration, wake-ups, and alerts for Qwen3.5-9B."""
    events = get_events_since(hours=hours)
    asleep_frames = sum(1 for e in events if e["sleep_state"] == "asleep")
    awake_frames = sum(
        1 for e in events if e["sleep_state"] in ("awake", "fussing_or_crying")
    )
    urgent_alerts = [e for e in events if e["alert_level"] == "urgent"]
    state_changes = [e for e in events if e["alert_level"] == "info"]

    return {
        "window_hours": hours,
        "total_samples": len(events),
        "estimated_asleep_minutes": round((asleep_frames * sample_interval_sec) / 60, 1),
        "estimated_awake_minutes": round((awake_frames * sample_interval_sec) / 60, 1),
        "urgent_alert_count": len(urgent_alerts),
        "state_change_count": len(state_changes),
        "events": events,
    }


def save_summary(summary_text: str, metrics: Dict) -> None:
    """Persist a generated summary to the summaries table."""
    with _get_conn() as conn:
        conn.execute(
            """
            INSERT INTO summaries (timestamp, event_count, alert_count, summary)
            VALUES (?, ?, ?, ?)
            """,
            (
                datetime.now(timezone.utc).isoformat(),
                metrics.get("total_samples", 0),
                metrics.get("urgent_alert_count", 0),
                summary_text,
            ),
        )
        conn.commit()