"""Append-only local persistence for the news observatory."""
from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sqlite3
from typing import Any, Iterator, Mapping


DEFAULT_NEWS_DB = Path(__file__).resolve().parent / "data" / "news.sqlite3"


def news_db_path() -> Path:
    configured = Path(os.environ.get("QUANTLAB_NEWS_DB", str(DEFAULT_NEWS_DB)))
    return configured if configured.is_absolute() else Path(__file__).resolve().parent / configured


@contextmanager
def _connection() -> Iterator[sqlite3.Connection]:
    path = news_db_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(path, timeout=10)
    connection.row_factory = sqlite3.Row
    try:
        yield connection
        connection.commit()
    except BaseException:
        connection.rollback()
        raise
    finally:
        connection.close()


def initialize() -> None:
    with _connection() as connection:
        connection.executescript(
            """
            CREATE TABLE IF NOT EXISTS news_items (
                news_id TEXT PRIMARY KEY,
                external_id TEXT,
                source_key TEXT NOT NULL,
                source_name TEXT NOT NULL,
                source_kind TEXT NOT NULL,
                source_url TEXT NOT NULL,
                title TEXT NOT NULL,
                url TEXT NOT NULL UNIQUE,
                default_symbol TEXT,
                related_symbols_json TEXT NOT NULL,
                published_at_utc TEXT,
                published_precision TEXT NOT NULL,
                first_observed_at_utc TEXT NOT NULL,
                category TEXT NOT NULL,
                summary TEXT NOT NULL,
                temporal_status TEXT NOT NULL,
                temporal_warning TEXT NOT NULL,
                temporal_json TEXT NOT NULL,
                analysis_json TEXT,
                content_hash TEXT NOT NULL,
                created_at_utc TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_news_observed ON news_items(first_observed_at_utc DESC);
            CREATE INDEX IF NOT EXISTS idx_news_published ON news_items(published_at_utc DESC);
            CREATE INDEX IF NOT EXISTS idx_news_source ON news_items(source_key);
            """
        )


def _json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, default=str)


def _from_row(row: sqlite3.Row) -> dict[str, Any]:
    result = dict(row)
    result["related_symbols"] = json.loads(result.pop("related_symbols_json") or "[]")
    result["temporal"] = json.loads(result.pop("temporal_json") or "{}")
    result["analysis"] = json.loads(result.pop("analysis_json") or "null")
    result["mode"] = "RESEARCH_ONLY"
    return result


def save_news(record: Mapping[str, Any]) -> tuple[dict[str, Any], bool]:
    initialize()
    created_at = datetime.now(timezone.utc).isoformat()
    with _connection() as connection:
        try:
            connection.execute(
                """INSERT INTO news_items(
                    news_id, external_id, source_key, source_name, source_kind, source_url,
                    title, url, default_symbol, related_symbols_json, published_at_utc,
                    published_precision, first_observed_at_utc, category, summary,
                    temporal_status, temporal_warning, temporal_json, analysis_json,
                    content_hash, created_at_utc
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    record["news_id"], record.get("external_id"), record["source_key"], record["source_name"],
                    record["source_kind"], record["source_url"], record["title"], record["url"],
                    record.get("default_symbol"), _json(record.get("related_symbols", [])),
                    record.get("published_at_utc"), record.get("published_precision", "unknown"),
                    record["first_observed_at_utc"], record.get("category", "unclassified"),
                    record.get("summary", ""), record["temporal_status"], record["temporal_warning"],
                    _json(record.get("temporal", {})), _json(record.get("analysis")),
                    record["content_hash"], created_at,
                ),
            )
            row = connection.execute("SELECT * FROM news_items WHERE news_id = ?", (record["news_id"],)).fetchone()
            return _from_row(row), True
        except sqlite3.IntegrityError:
            row = connection.execute("SELECT * FROM news_items WHERE url = ?", (record["url"],)).fetchone()
            if row is None:
                raise
            return _from_row(row), False


def get_news(news_id: str) -> dict[str, Any] | None:
    initialize()
    with _connection() as connection:
        row = connection.execute("SELECT * FROM news_items WHERE news_id = ?", (news_id,)).fetchone()
    return _from_row(row) if row else None


def list_news(limit: int = 50, symbol: str | None = None, source_key: str | None = None) -> list[dict[str, Any]]:
    initialize()
    with _connection() as connection:
        rows = connection.execute(
            "SELECT * FROM news_items WHERE (? IS NULL OR source_key = ?) ORDER BY first_observed_at_utc DESC, published_at_utc DESC LIMIT ?",
            (source_key, source_key, max(1, min(int(limit), 100))),
        ).fetchall()
    items = [_from_row(row) for row in rows]
    if symbol:
        items = [item for item in items if symbol.upper() in item["related_symbols"]]
    return items


def news_stats() -> dict[str, Any]:
    initialize()
    with _connection() as connection:
        total = connection.execute("SELECT COUNT(*) FROM news_items").fetchone()[0]
        pending_temporal = connection.execute(
            "SELECT COUNT(*) FROM news_items WHERE temporal_status <> 'point_in_time_safe'"
        ).fetchone()[0]
        sources = connection.execute("SELECT source_key, COUNT(*) AS count FROM news_items GROUP BY source_key ORDER BY source_key").fetchall()
    return {
        "total": int(total),
        "temporal_warnings": int(pending_temporal),
        "by_source": {str(row["source_key"]): int(row["count"]) for row in sources},
        "point_in_time_safe": False,
    }
