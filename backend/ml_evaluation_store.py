"""Persistencia append-only de evaluaciones y pronósticos prospectivos ML."""
from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sqlite3
from typing import Any, Iterator, Mapping
from uuid import UUID, uuid4


DEFAULT_EVALUATIONS_DB = Path(__file__).resolve().parent / "data" / "ml-evaluations.sqlite3"


class ForecastConflictError(ValueError):
    """A target session already has a different immutable forecast."""


def evaluation_db_path() -> Path:
    configured = Path(os.environ.get("QUANTLAB_ML_EVALUATIONS_DB", str(DEFAULT_EVALUATIONS_DB)))
    return configured if configured.is_absolute() else Path(__file__).resolve().parent / configured


@contextmanager
def _connection() -> Iterator[sqlite3.Connection]:
    path = evaluation_db_path()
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
            CREATE TABLE IF NOT EXISTS agent_evaluations (
                evaluation_id TEXT PRIMARY KEY,
                created_at_utc TEXT NOT NULL,
                model_id TEXT NOT NULL,
                model_version TEXT NOT NULL,
                dataset_id TEXT NOT NULL,
                dataset_sha256 TEXT NOT NULL,
                symbol TEXT NOT NULL,
                evaluation_period TEXT NOT NULL,
                result_json TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS agent_forecasts (
                forecast_id TEXT PRIMARY KEY,
                created_at_utc TEXT NOT NULL,
                model_id TEXT NOT NULL,
                model_version TEXT NOT NULL,
                dataset_id TEXT NOT NULL,
                dataset_sha256 TEXT NOT NULL,
                symbol TEXT NOT NULL,
                observation_date TEXT NOT NULL,
                predicted_action TEXT NOT NULL,
                confidence REAL NOT NULL,
                payload_json TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS prospective_cycles (
                cycle_id TEXT PRIMARY KEY,
                started_at_utc TEXT NOT NULL,
                completed_at_utc TEXT,
                duration_ms REAL,
                status TEXT NOT NULL,
                latest_session TEXT,
                provider_latest_date TEXT,
                quotes_updated INTEGER NOT NULL DEFAULT 0,
                forecasts_generated INTEGER NOT NULL DEFAULT 0,
                forecasts_evaluated INTEGER NOT NULL DEFAULT 0,
                pending_forecasts INTEGER NOT NULL DEFAULT 0,
                error_count INTEGER NOT NULL DEFAULT 0,
                error_summary TEXT NOT NULL DEFAULT '[]',
                result_json TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_agent_evaluations_created
                ON agent_evaluations(created_at_utc DESC);
            CREATE INDEX IF NOT EXISTS idx_agent_forecasts_created
                ON agent_forecasts(created_at_utc DESC);
            CREATE INDEX IF NOT EXISTS idx_prospective_cycles_started
                ON prospective_cycles(started_at_utc DESC);
            """
        )
        # Additive migration for databases created by v0.3.1. Existing rows
        # and their original JSON payloads are never rewritten.
        columns = {
            str(row[1]) for row in connection.execute("PRAGMA table_info(agent_forecasts)").fetchall()
        }
        additions = {
            "target_date": "TEXT",
            "status": "TEXT NOT NULL DEFAULT 'pending'",
            "evaluated_at_utc": "TEXT",
            "actual_label": "TEXT",
            "actual_forward_return": "REAL",
            "correct": "INTEGER",
            "evaluation_json": "TEXT",
        }
        for name, definition in additions.items():
            if name not in columns:
                connection.execute(f"ALTER TABLE agent_forecasts ADD COLUMN {name} {definition}")
        connection.execute(
            """CREATE UNIQUE INDEX IF NOT EXISTS uq_agent_forecasts_target
               ON agent_forecasts(model_id, symbol, target_date)
               WHERE target_date IS NOT NULL AND target_date <> ''"""
        )


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _json(payload: Mapping[str, Any]) -> str:
    return json.dumps(dict(payload), ensure_ascii=False, sort_keys=True, default=str)


def _forecast_from_row(row: sqlite3.Row) -> dict[str, Any]:
    payload = json.loads(row["payload_json"])
    # Evaluation state is layered over the immutable prediction document.
    payload["forecast_id"] = row["forecast_id"]
    payload["created_at_utc"] = row["created_at_utc"]
    payload["target_date"] = row["target_date"] or payload.get("target_date")
    payload["status"] = row["status"] or payload.get("status", "pending")
    if row["evaluated_at_utc"]:
        payload["evaluation"] = json.loads(row["evaluation_json"] or "{}")
    return payload


def _record_summary(row: sqlite3.Row) -> dict[str, Any]:
    result = json.loads(row["result_json"])
    return {
        "evaluation_id": row["evaluation_id"],
        "created_at_utc": row["created_at_utc"],
        "model_id": row["model_id"],
        "model_version": row["model_version"],
        "dataset_id": row["dataset_id"],
        "dataset_sha256": row["dataset_sha256"],
        "symbol": row["symbol"],
        "evaluation_period": row["evaluation_period"],
        "metrics": result.get("metrics", {}),
        "predictive_metrics": result.get("predictive_metrics", {}),
        "financial_diagnostics": result.get("financial_diagnostics", {}),
        "evaluation_policy": result.get("evaluation_policy", {}),
    }


def save_evaluation(result: Mapping[str, Any]) -> dict[str, Any]:
    initialize()
    evaluation_id = str(uuid4())
    created_at = _now()
    payload = dict(result)
    payload["evaluation_id"] = evaluation_id
    payload["persisted_at_utc"] = created_at
    with _connection() as connection:
        connection.execute(
            """INSERT INTO agent_evaluations
               (evaluation_id, created_at_utc, model_id, model_version, dataset_id,
                dataset_sha256, symbol, evaluation_period, result_json)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                evaluation_id,
                created_at,
                str(payload.get("model_id", "")),
                str(payload.get("model_version", "")),
                str(payload.get("provenance", {}).get("dataset_id", "")),
                str(payload.get("provenance", {}).get("sha256", "")),
                str(payload.get("symbol", "")),
                str(payload.get("evaluation_period", "")),
                _json(payload),
            ),
        )
    return payload


def list_evaluations(limit: int = 100) -> list[dict[str, Any]]:
    initialize()
    safe_limit = max(1, min(int(limit), 500))
    with _connection() as connection:
        rows = connection.execute(
            """SELECT * FROM agent_evaluations
               WHERE model_id <> '' AND symbol <> '' AND evaluation_period <> ''
               ORDER BY created_at_utc DESC LIMIT ?""", (safe_limit,)
        ).fetchall()
    return [_record_summary(row) for row in rows]


def get_evaluation(evaluation_id: str) -> dict[str, Any] | None:
    try:
        UUID(evaluation_id)
    except (ValueError, AttributeError):
        return None
    initialize()
    with _connection() as connection:
        row = connection.execute(
            "SELECT result_json FROM agent_evaluations WHERE evaluation_id = ?", (evaluation_id,)
        ).fetchone()
    return json.loads(row["result_json"]) if row else None


def save_forecast_with_status(payload: Mapping[str, Any]) -> tuple[dict[str, Any], bool]:
    """Insert an immutable forecast and report whether this call created it."""

    initialize()
    result = dict(payload)
    model_id = str(result.get("model_id", ""))
    symbol = str(result.get("symbol", ""))
    target_date = str(result.get("target_date") or "")
    if target_date:
        with _connection() as connection:
            existing = connection.execute(
                """SELECT * FROM agent_forecasts
                   WHERE model_id = ? AND symbol = ? AND target_date = ?""",
                (model_id, symbol, target_date),
            ).fetchone()
        if existing:
            previous = _forecast_from_row(existing)
            immutable_fields = (
                "model_id", "model_version", "dataset_id", "dataset_sha256", "symbol",
                "observation_date", "target_date", "predicted_action", "probabilities",
                "features", "original_prediction", "risk_action", "risk_reason",
            )
            if all(previous.get(field) == result.get(field) for field in immutable_fields):
                return previous, False
            raise ForecastConflictError(
                f"Ya existe un pronóstico inmutable para {symbol} y {target_date}."
            )

    forecast_id = str(uuid4())
    created_at = _now()
    result["forecast_id"] = forecast_id
    result["created_at_utc"] = created_at
    result.setdefault("generated_at_utc", created_at)
    result.setdefault("last_session_used", result.get("observed_through", result.get("observation_date")))
    result.setdefault("status", "pending")
    with _connection() as connection:
        try:
            connection.execute(
                """INSERT INTO agent_forecasts
                   (forecast_id, created_at_utc, model_id, model_version, dataset_id,
                    dataset_sha256, symbol, observation_date, predicted_action, confidence,
                    payload_json, target_date, status)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    forecast_id,
                    created_at,
                    model_id,
                    str(result.get("model_version", "")),
                    str(result.get("dataset_id", "")),
                    str(result.get("dataset_sha256", "")),
                    symbol,
                    str(result.get("observation_date", "")),
                    str(result.get("predicted_action", "")),
                    float(result.get("confidence", 0.0)),
                    _json(result),
                    target_date or None,
                    str(result["status"]),
                ),
            )
        except sqlite3.IntegrityError as exc:
            if target_date:
                raise ForecastConflictError(
                    f"Ya existe un pronóstico para {symbol} y {target_date}."
                ) from exc
            raise
    return result, True


def save_forecast(payload: Mapping[str, Any]) -> dict[str, Any]:
    """Insert an immutable forecast or return it on an idempotent retry."""

    result, _created = save_forecast_with_status(payload)
    return result


def list_forecasts(limit: int = 100, status: str | None = None) -> list[dict[str, Any]]:
    initialize()
    safe_limit = max(1, min(int(limit), 500))
    with _connection() as connection:
        if status:
            rows = connection.execute(
                "SELECT * FROM agent_forecasts WHERE status = ? ORDER BY created_at_utc DESC LIMIT ?",
                (status, safe_limit),
            ).fetchall()
        else:
            rows = connection.execute(
                "SELECT * FROM agent_forecasts ORDER BY created_at_utc DESC LIMIT ?", (safe_limit,)
            ).fetchall()
    return [_forecast_from_row(row) for row in rows]


def get_forecast(forecast_id: str) -> dict[str, Any] | None:
    try:
        UUID(forecast_id)
    except (ValueError, AttributeError):
        return None
    initialize()
    with _connection() as connection:
        row = connection.execute(
            "SELECT * FROM agent_forecasts WHERE forecast_id = ?", (forecast_id,)
        ).fetchone()
    return _forecast_from_row(row) if row else None


def evaluate_forecast(forecast_id: str, evaluation: Mapping[str, Any]) -> dict[str, Any]:
    """Attach one outcome without modifying the original prediction document."""

    initialize()
    evaluated_at = str(evaluation.get("evaluated_at_utc") or _now())
    evaluation_payload = dict(evaluation)
    evaluation_payload["evaluated_at_utc"] = evaluated_at
    with _connection() as connection:
        row = connection.execute(
            "SELECT * FROM agent_forecasts WHERE forecast_id = ?", (forecast_id,)
        ).fetchone()
        if not row:
            raise ValueError("Pronóstico ML no encontrado.")
        if row["status"] == "evaluated":
            existing = json.loads(row["evaluation_json"] or "{}")
            if existing == evaluation_payload:
                return _forecast_from_row(row)
            raise ForecastConflictError("La evaluación de un pronóstico es inmutable.")
        connection.execute(
            """UPDATE agent_forecasts
               SET status = 'evaluated', evaluated_at_utc = ?, actual_label = ?,
                   actual_forward_return = ?, correct = ?, evaluation_json = ?
               WHERE forecast_id = ? AND status = 'pending'""",
            (
                evaluated_at,
                str(evaluation_payload.get("actual_label", "")),
                evaluation_payload.get("actual_forward_return"),
                int(bool(evaluation_payload.get("correct"))),
                _json(evaluation_payload),
                forecast_id,
            ),
        )
        updated = connection.execute(
            "SELECT * FROM agent_forecasts WHERE forecast_id = ?", (forecast_id,)
        ).fetchone()
    return _forecast_from_row(updated)


def forecast_metrics() -> dict[str, Any]:
    """Cumulative predictive and virtual financial metrics."""

    records = list_forecasts(500)
    evaluated = [item for item in records if item.get("status") == "evaluated"]
    pending = len([item for item in records if item.get("status") == "pending"])

    def summary(items: list[dict[str, Any]]) -> dict[str, Any]:
        correct = [item for item in items if item.get("evaluation", {}).get("correct") is True]
        return {
            "rows": len(items),
            "correct": len(correct),
            "accuracy": len(correct) / len(items) if items else None,
            "financial_return_pct": (
                sum(float(item.get("evaluation", {}).get("financial_result", {}).get("return_pct", 0.0)) for item in items)
                if items else None
            ),
        }

    return {
        "evaluated": len(evaluated),
        "pending": pending,
        "overall": summary(evaluated),
        "by_symbol": {
            symbol: summary([item for item in evaluated if item.get("symbol") == symbol])
            for symbol in ("AAPL", "MSFT", "NVDA")
        },
    }


def _cycle_from_row(row: sqlite3.Row) -> dict[str, Any]:
    """Return one immutable cycle record without exposing configuration values."""

    result = json.loads(row["result_json"])
    result.update(
        {
            "cycle_id": row["cycle_id"],
            "started_at_utc": row["started_at_utc"],
            "completed_at_utc": row["completed_at_utc"],
            "duration_ms": row["duration_ms"],
            "status": row["status"],
            "latest_session": row["latest_session"],
            "provider_latest_date": row["provider_latest_date"],
            "quotes_updated": bool(row["quotes_updated"]),
            "forecasts_generated": row["forecasts_generated"],
            "forecasts_evaluated": row["forecasts_evaluated"],
            "pending_forecasts": row["pending_forecasts"],
            "error_count": row["error_count"],
            "errors": json.loads(row["error_summary"] or "[]"),
        }
    )
    return result


def save_cycle(result: Mapping[str, Any]) -> dict[str, Any]:
    """Persist one cycle summary append-only and return the stored document."""

    initialize()
    payload = dict(result)
    cycle_id = str(payload.get("cycle_id") or uuid4())
    started_at = str(payload.get("started_at_utc") or _now())
    completed_at = payload.get("completed_at_utc")
    duration_ms = payload.get("duration_ms")
    provider = payload.get("provider") if isinstance(payload.get("provider"), Mapping) else {}
    errors = payload.get("errors") if isinstance(payload.get("errors"), list) else []
    stored = dict(payload)
    stored.update(
        {
            "cycle_id": cycle_id,
            "started_at_utc": started_at,
            "completed_at_utc": str(completed_at) if completed_at is not None else None,
            "duration_ms": float(duration_ms) if duration_ms is not None else None,
            "errors": errors,
        }
    )
    with _connection() as connection:
        connection.execute(
            """INSERT OR IGNORE INTO prospective_cycles
               (cycle_id, started_at_utc, completed_at_utc, duration_ms, status,
                latest_session, provider_latest_date, quotes_updated,
                forecasts_generated, forecasts_evaluated, pending_forecasts,
                error_count, error_summary, result_json)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                cycle_id,
                started_at,
                stored["completed_at_utc"],
                stored["duration_ms"],
                str(stored.get("status", "completed")),
                str(stored.get("latest_session") or "") or None,
                str(stored.get("provider_latest_date") or provider.get("provider_latest_date") or "") or None,
                int(bool(stored.get("quotes_updated", provider.get("new_session_available", False)))),
                int(stored.get("forecasts_generated", len(stored.get("generated", [])))),
                int(stored.get("forecasts_evaluated", stored.get("evaluated", 0))),
                int(stored.get("pending_forecasts", stored.get("waiting", 0))),
                len(errors),
                json.dumps(errors, ensure_ascii=False, default=str),
                _json(stored),
            ),
        )
        row = connection.execute(
            "SELECT * FROM prospective_cycles WHERE cycle_id = ?", (cycle_id,)
        ).fetchone()
    return _cycle_from_row(row)


def list_cycles(limit: int = 50) -> list[dict[str, Any]]:
    initialize()
    safe_limit = max(1, min(int(limit), 500))
    with _connection() as connection:
        rows = connection.execute(
            "SELECT * FROM prospective_cycles ORDER BY started_at_utc DESC LIMIT ?",
            (safe_limit,),
        ).fetchall()
    return [_cycle_from_row(row) for row in rows]


def latest_cycle() -> dict[str, Any] | None:
    cycles = list_cycles(1)
    return cycles[0] if cycles else None
