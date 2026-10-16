"""Append-only memory for the second, textual agent.

This table lives in the existing news database and is additive.  It does not
touch the ML evaluation database, model artefacts, forecasts, or the first
agent's memory.  Analysis fields are immutable; a later outcome is stored as a
separate extension only after its observation timestamp is valid.
"""
from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timezone
from hashlib import sha256
import json
import sqlite3
from typing import Any, Iterator

from news_store import _connection as news_connection
from news_store import initialize as initialize_news


class NewsAnalysisConflictError(RuntimeError):
    pass


def _json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), default=str)


def _hash(value: Any) -> str:
    return sha256(_json(value).encode("utf-8")).hexdigest()


def initialize() -> None:
    initialize_news()
    with news_connection() as connection:
        connection.executescript(
            """
            CREATE TABLE IF NOT EXISTS news_agent_analyses (
                analysis_id TEXT PRIMARY KEY,
                agent_id TEXT NOT NULL,
                model_id TEXT NOT NULL,
                model_version TEXT NOT NULL,
                implementation TEXT NOT NULL,
                symbol TEXT,
                mode TEXT NOT NULL,
                decision_timestamp_utc TEXT NOT NULL,
                created_at_utc TEXT NOT NULL,
                news_ids_json TEXT NOT NULL,
                source_keys_json TEXT NOT NULL,
                sentiment_json TEXT NOT NULL,
                relevance TEXT NOT NULL,
                uncertainty TEXT NOT NULL,
                explanation TEXT NOT NULL,
                temporal_status TEXT NOT NULL,
                abstained INTEGER NOT NULL,
                result_json TEXT NOT NULL,
                outcome_json TEXT,
                content_hash TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_news_agent_created ON news_agent_analyses(created_at_utc DESC);
            CREATE INDEX IF NOT EXISTS idx_news_agent_symbol ON news_agent_analyses(symbol, created_at_utc DESC);
            """
        )


def save_analysis(result: dict[str, Any]) -> tuple[dict[str, Any], bool]:
    initialize()
    analysis_id = str(result["analysis_id"])
    content_hash = _hash({key: value for key, value in result.items() if key not in {"outcome", "created_at_utc"}})
    with news_connection() as connection:
        try:
            news_ids = result.get("data_used", {}).get("news_ids", [])
            source_keys = sorted({str(item.get("source_key")) for item in result.get("news_considered", []) if item.get("source_key")})
            connection.execute(
                """INSERT INTO news_agent_analyses(
                    analysis_id, agent_id, model_id, model_version, implementation,
                    symbol, mode, decision_timestamp_utc, created_at_utc,
                    news_ids_json, source_keys_json, sentiment_json, relevance,
                    uncertainty, explanation, temporal_status, abstained,
                    result_json, outcome_json, content_hash
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    analysis_id, result["agent_id"], result["model_id"], result["model_version"],
                    result["implementation"], result.get("symbol"), result["mode"],
                    result["decision_timestamp_utc"], result["created_at_utc"], _json(news_ids),
                    _json(source_keys), _json(result["sentiment"]), result["relevance"],
                    result["uncertainty"], result["explanation"], result["temporal_integrity"]["status"],
                    int(bool(result["abstained"])), _json(result), None, content_hash,
                ),
            )
            return dict(result), True
        except sqlite3.IntegrityError:
            row = connection.execute("SELECT result_json, content_hash FROM news_agent_analyses WHERE analysis_id = ?", (analysis_id,)).fetchone()
            if row is None:
                raise
            if row["content_hash"] != content_hash:
                raise NewsAnalysisConflictError("El análisis existente con este ID no coincide; no se sobrescribió.")
            return json.loads(row["result_json"]), False


def _result_from_row(row: sqlite3.Row) -> dict[str, Any]:
    result = json.loads(row["result_json"])
    result["persisted_at_utc"] = row["created_at_utc"]
    result["outcome"] = json.loads(row["outcome_json"]) if row["outcome_json"] else result.get("outcome")
    return result


def get_analysis(analysis_id: str) -> dict[str, Any] | None:
    initialize()
    with news_connection() as connection:
        row = connection.execute("SELECT * FROM news_agent_analyses WHERE analysis_id = ?", (analysis_id,)).fetchone()
    return _result_from_row(row) if row else None


def list_analyses(*, limit: int = 50, symbol: str | None = None) -> list[dict[str, Any]]:
    initialize()
    with news_connection() as connection:
        rows = connection.execute(
            "SELECT * FROM news_agent_analyses WHERE (? IS NULL OR symbol = ?) ORDER BY created_at_utc DESC LIMIT ?",
            (symbol.upper() if symbol else None, symbol.upper() if symbol else None, max(1, min(int(limit), 100))),
        ).fetchall()
    return [_result_from_row(row) for row in rows]


def stats() -> dict[str, Any]:
    initialize()
    with news_connection() as connection:
        total = int(connection.execute("SELECT COUNT(*) FROM news_agent_analyses").fetchone()[0])
        abstained = int(connection.execute("SELECT COUNT(*) FROM news_agent_analyses WHERE abstained = 1").fetchone()[0])
        by_agent = connection.execute("SELECT agent_id, COUNT(*) AS count FROM news_agent_analyses GROUP BY agent_id").fetchall()
    return {"total": total, "abstained": abstained, "by_agent": {row["agent_id"]: int(row["count"]) for row in by_agent}}


def save_outcome(analysis_id: str, outcome: dict[str, Any]) -> dict[str, Any]:
    initialize()
    with news_connection() as connection:
        row = connection.execute("SELECT * FROM news_agent_analyses WHERE analysis_id = ?", (analysis_id,)).fetchone()
        if row is None:
            raise KeyError("analysis_not_found")
        decision = datetime.fromisoformat(str(row["decision_timestamp_utc"]).replace("Z", "+00:00"))
        observed_raw = str(outcome.get("observed_at_utc", "")).replace("Z", "+00:00")
        try:
            observed = datetime.fromisoformat(observed_raw)
        except ValueError as exc:
            raise ValueError("observed_at_utc no es válido.") from exc
        if observed.tzinfo is None:
            observed = observed.replace(tzinfo=timezone.utc)
        if decision.tzinfo is None:
            decision = decision.replace(tzinfo=timezone.utc)
        if observed.astimezone(timezone.utc) <= decision.astimezone(timezone.utc):
            raise ValueError("El resultado posterior debe observarse después de la decisión.")
        if row["outcome_json"]:
            existing = json.loads(row["outcome_json"])
            if existing != outcome:
                raise NewsAnalysisConflictError("El resultado posterior es inmutable y ya existe otro valor.")
            return _result_from_row(row)
        connection.execute("UPDATE news_agent_analyses SET outcome_json = ? WHERE analysis_id = ?", (_json(outcome), analysis_id))
        updated = connection.execute("SELECT * FROM news_agent_analyses WHERE analysis_id = ?", (analysis_id,)).fetchone()
    return _result_from_row(updated)
