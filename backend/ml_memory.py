"""Persistent experience memory and model-version registry for QuantLab AI.

The store is deliberately separate from ``ml-evaluations.sqlite3``.  Forecast
documents remain the source of truth and are never rewritten; this module only
projects their immutable decision fields and later evaluation outcome into a
memory suitable for diagnostics and controlled candidate training.
"""
from __future__ import annotations

from collections import Counter
from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sqlite3
from typing import Any, Iterator, Mapping
from uuid import uuid4

from ml_store import artifact_path


DEFAULT_MEMORY_DB = Path(__file__).resolve().parent / "data" / "ml-memory.sqlite3"


class MemoryConflictError(ValueError):
    """An existing experience's immutable decision fields changed."""


def memory_db_path() -> Path:
    configured = Path(os.environ.get("QUANTLAB_ML_MEMORY_DB", str(DEFAULT_MEMORY_DB)))
    return configured if configured.is_absolute() else Path(__file__).resolve().parent / configured


@contextmanager
def _connection() -> Iterator[sqlite3.Connection]:
    path = memory_db_path()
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


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), default=str)


def _digest(value: Mapping[str, Any]) -> str:
    return hashlib.sha256(_json(value).encode("utf-8")).hexdigest()


def initialize() -> None:
    """Create only additive memory tables; existing project databases are untouched."""

    with _connection() as connection:
        connection.executescript(
            """
            CREATE TABLE IF NOT EXISTS agent_experiences (
                experience_id TEXT PRIMARY KEY,
                forecast_id TEXT NOT NULL UNIQUE,
                agent_name TEXT NOT NULL,
                model_id TEXT NOT NULL,
                model_version TEXT NOT NULL,
                symbol TEXT NOT NULL,
                decision_at_utc TEXT NOT NULL,
                information_date TEXT NOT NULL,
                target_date TEXT,
                features_json TEXT NOT NULL,
                original_prediction TEXT NOT NULL,
                risk_decision TEXT,
                final_decision TEXT,
                status TEXT NOT NULL,
                actual_label TEXT,
                actual_forward_return REAL,
                correct INTEGER,
                financial_result_json TEXT NOT NULL,
                transaction_costs_json TEXT NOT NULL,
                dataset_id TEXT NOT NULL,
                dataset_sha256 TEXT NOT NULL,
                point_in_time_safe INTEGER NOT NULL,
                point_in_time_status TEXT,
                evaluation_period TEXT,
                test_previously_examined INTEGER NOT NULL DEFAULT 0,
                immutable_digest TEXT NOT NULL,
                created_at_utc TEXT NOT NULL,
                evaluated_at_utc TEXT
            );
            CREATE INDEX IF NOT EXISTS idx_experience_status ON agent_experiences(status);
            CREATE INDEX IF NOT EXISTS idx_experience_symbol ON agent_experiences(symbol);
            CREATE INDEX IF NOT EXISTS idx_experience_decision ON agent_experiences(decision_at_utc DESC);

            CREATE TABLE IF NOT EXISTS model_versions (
                model_id TEXT PRIMARY KEY,
                role TEXT NOT NULL,
                lifecycle TEXT NOT NULL,
                symbol TEXT NOT NULL,
                model_version TEXT NOT NULL,
                artifact_path TEXT NOT NULL,
                artifact_sha256 TEXT NOT NULL,
                metadata_sha256 TEXT NOT NULL,
                dataset_id TEXT NOT NULL,
                dataset_sha256 TEXT NOT NULL,
                training_period_json TEXT NOT NULL,
                validation_metrics_json TEXT NOT NULL,
                test_metrics_json TEXT NOT NULL,
                random_state INTEGER,
                parent_model_id TEXT,
                registered_at_utc TEXT NOT NULL,
                notes TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_model_versions_role ON model_versions(role, symbol);
            CREATE INDEX IF NOT EXISTS idx_model_versions_lifecycle ON model_versions(lifecycle);

            CREATE TABLE IF NOT EXISTS model_comparisons (
                comparison_id TEXT PRIMARY KEY,
                champion_model_id TEXT NOT NULL,
                challenger_model_id TEXT NOT NULL,
                symbol TEXT NOT NULL,
                evaluation_period TEXT NOT NULL,
                champion_result_json TEXT NOT NULL,
                challenger_result_json TEXT NOT NULL,
                selection_safe INTEGER NOT NULL,
                created_at_utc TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_model_comparisons_created ON model_comparisons(created_at_utc DESC);

            CREATE TABLE IF NOT EXISTS manual_model_selections (
                symbol TEXT PRIMARY KEY,
                model_id TEXT NOT NULL,
                selected_at_utc TEXT NOT NULL,
                selected_by TEXT NOT NULL,
                reason TEXT NOT NULL,
                content_sha256 TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS manual_model_selection_events (
                selection_id TEXT PRIMARY KEY,
                symbol TEXT NOT NULL,
                model_id TEXT NOT NULL,
                selected_at_utc TEXT NOT NULL,
                selected_by TEXT NOT NULL,
                reason TEXT NOT NULL,
                content_sha256 TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_manual_model_selection_events_symbol
                ON manual_model_selection_events(symbol, selected_at_utc DESC);
            """
        )


def _experience_from_forecast(forecast: Mapping[str, Any]) -> dict[str, Any]:
    evaluation = forecast.get("evaluation") if isinstance(forecast.get("evaluation"), Mapping) else {}
    financial = evaluation.get("financial_result") if isinstance(evaluation.get("financial_result"), Mapping) else {}
    evaluation_policy = forecast.get("evaluation_policy") if isinstance(forecast.get("evaluation_policy"), Mapping) else {}
    features = forecast.get("features") if isinstance(forecast.get("features"), Mapping) else {}
    information_date = str(forecast.get("observed_through") or forecast.get("observation_date") or "")
    status = str(forecast.get("status") or "pending")
    immutable = {
        "forecast_id": str(forecast.get("forecast_id") or ""),
        "agent_name": str(forecast.get("agent") or "ML_AGENT_V1"),
        "model_id": str(forecast.get("model_id") or ""),
        "model_version": str(forecast.get("model_version") or ""),
        "symbol": str(forecast.get("symbol") or ""),
        "decision_at_utc": str(forecast.get("created_at_utc") or forecast.get("generated_at_utc") or ""),
        "information_date": information_date,
        "target_date": str(forecast.get("target_date") or forecast.get("outcome_date") or "") or None,
        "features": dict(features),
        "original_prediction": str(forecast.get("original_prediction") or forecast.get("predicted_action") or ""),
        "risk_decision": str(forecast.get("risk_action") or "") or None,
        "final_decision": str(forecast.get("decision_action") or forecast.get("risk_action") or forecast.get("predicted_action") or "") or None,
        "dataset_id": str(forecast.get("dataset_id") or ""),
        "dataset_sha256": str(forecast.get("dataset_sha256") or ""),
        "point_in_time_safe": bool(forecast.get("point_in_time_safe", False)),
        "point_in_time_status": str(forecast.get("point_in_time_status") or "") or None,
        "evaluation_period": str(forecast.get("evaluation_period") or evaluation_policy.get("evaluation_period") or "") or None,
        "test_previously_examined": bool(forecast.get("test_previously_examined", evaluation_policy.get("test_previously_examined", False))),
    }
    return {
        **immutable,
        "status": status,
        "actual_label": str(evaluation.get("actual_label") or forecast.get("actual_label") or "") or None,
        "actual_forward_return": evaluation.get("actual_forward_return", forecast.get("actual_forward_return")),
        "correct": evaluation.get("correct", forecast.get("correct")),
        "financial_result": dict(financial),
        "transaction_costs": {
            "fees": financial.get("fees", 0.0),
            "slippage_pct": financial.get("slippage_pct"),
            "dividends_received": financial.get("dividends_received", 0.0),
        },
        "immutable_digest": _digest(immutable),
        "evaluated_at_utc": str(evaluation.get("evaluated_at_utc") or forecast.get("evaluated_at_utc") or "") or None,
    }


def _from_row(row: sqlite3.Row) -> dict[str, Any]:
    result = dict(row)
    for column, target in (
        ("features_json", "features"),
        ("financial_result_json", "financial_result"),
        ("transaction_costs_json", "transaction_costs"),
    ):
        result[target] = json.loads(result.pop(column) or "{}")
    result["point_in_time_safe"] = bool(result["point_in_time_safe"])
    result["test_previously_examined"] = bool(result["test_previously_examined"])
    if result["correct"] is not None:
        result["correct"] = bool(result["correct"])
    result["mode"] = "PAPER_ONLY"
    return result


def _insert_experience(connection: sqlite3.Connection, record: Mapping[str, Any]) -> dict[str, Any]:
    experience_id = str(record.get("experience_id") or uuid4())
    created_at = str(record.get("created_at_utc") or _now())
    connection.execute(
        """INSERT INTO agent_experiences(
            experience_id, forecast_id, agent_name, model_id, model_version, symbol,
            decision_at_utc, information_date, target_date, features_json,
            original_prediction, risk_decision, final_decision, status, actual_label,
            actual_forward_return, correct, financial_result_json, transaction_costs_json,
            dataset_id, dataset_sha256, point_in_time_safe, point_in_time_status,
            evaluation_period, test_previously_examined, immutable_digest,
            created_at_utc, evaluated_at_utc
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
        (
            experience_id, record["forecast_id"], record["agent_name"], record["model_id"],
            record["model_version"], record["symbol"], record["decision_at_utc"],
            record["information_date"], record.get("target_date"), _json(record["features"]),
            record["original_prediction"], record.get("risk_decision"), record.get("final_decision"),
            record["status"], record.get("actual_label"), record.get("actual_forward_return"),
            None if record.get("correct") is None else int(bool(record["correct"])),
            _json(record.get("financial_result", {})), _json(record.get("transaction_costs", {})),
            record["dataset_id"], record["dataset_sha256"], int(bool(record["point_in_time_safe"])),
            record.get("point_in_time_status"), record.get("evaluation_period"),
            int(bool(record.get("test_previously_examined", False))), record["immutable_digest"],
            created_at, record.get("evaluated_at_utc"),
        ),
    )
    return _from_row(connection.execute("SELECT * FROM agent_experiences WHERE experience_id = ?", (experience_id,)).fetchone())


def save_experience(record: Mapping[str, Any]) -> dict[str, Any]:
    """Store a validated experience fixture or projection without overwriting it."""

    initialize()
    required = ("forecast_id", "agent_name", "model_id", "model_version", "symbol", "decision_at_utc", "information_date", "original_prediction", "dataset_id", "dataset_sha256", "immutable_digest")
    if any(not str(record.get(key, "")).strip() for key in required):
        raise ValueError("La experiencia no contiene los campos inmutables requeridos.")
    with _connection() as connection:
        existing = connection.execute("SELECT * FROM agent_experiences WHERE forecast_id = ?", (record["forecast_id"],)).fetchone()
        if existing:
            current = _from_row(existing)
            if current["immutable_digest"] != record["immutable_digest"]:
                raise MemoryConflictError("La decisión original de la experiencia cambió.")
            return current
        return _insert_experience(connection, record)


def sync_forecasts(limit: int = 500) -> dict[str, int]:
    """Project the existing forecast registry into memory; only outcomes may change."""

    from ml_evaluation_store import list_forecasts

    initialize()
    inserted = updated = unchanged = 0
    forecasts = list_forecasts(limit)
    with _connection() as connection:
        for forecast in forecasts:
            record = _experience_from_forecast(forecast)
            existing = connection.execute("SELECT * FROM agent_experiences WHERE forecast_id = ?", (record["forecast_id"],)).fetchone()
            if not existing:
                _insert_experience(connection, record)
                inserted += 1
                continue
            current = _from_row(existing)
            if current["immutable_digest"] != record["immutable_digest"]:
                raise MemoryConflictError(f"La experiencia {record['forecast_id']} no coincide con su pronóstico original.")
            if current["status"] == "pending" and record["status"] == "evaluated":
                connection.execute(
                    """UPDATE agent_experiences SET status = ?, actual_label = ?,
                       actual_forward_return = ?, correct = ?, financial_result_json = ?,
                       transaction_costs_json = ?, evaluated_at_utc = ? WHERE forecast_id = ?""",
                    (
                        record["status"], record.get("actual_label"), record.get("actual_forward_return"),
                        None if record.get("correct") is None else int(bool(record["correct"])),
                        _json(record.get("financial_result", {})), _json(record.get("transaction_costs", {})),
                        record.get("evaluated_at_utc"), record["forecast_id"],
                    ),
                )
                updated += 1
            else:
                unchanged += 1
    return {"inserted": inserted, "updated": updated, "unchanged": unchanged, "total": len(forecasts)}


def list_experiences(limit: int = 500, *, status: str | None = None, symbol: str | None = None) -> list[dict[str, Any]]:
    initialize()
    safe_limit = max(1, min(int(limit), 1000))
    clauses: list[str] = []
    values: list[Any] = []
    if status:
        clauses.append("status = ?")
        values.append(status)
    if symbol:
        clauses.append("symbol = ?")
        values.append(symbol.upper())
    where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    with _connection() as connection:
        rows = connection.execute(
            f"SELECT * FROM agent_experiences {where} ORDER BY decision_at_utc DESC LIMIT ?",
            (*values, safe_limit),
        ).fetchall()
    return [_from_row(row) for row in rows]


def get_experience(experience_id: str) -> dict[str, Any] | None:
    initialize()
    with _connection() as connection:
        row = connection.execute("SELECT * FROM agent_experiences WHERE experience_id = ?", (experience_id,)).fetchone()
    return _from_row(row) if row else None


def memory_stats() -> dict[str, Any]:
    experiences = list_experiences(1000)
    status = Counter(item["status"] for item in experiences)
    symbols = Counter(item["symbol"] for item in experiences)
    return {
        "total": len(experiences),
        "pending": status.get("pending", 0),
        "evaluated": status.get("evaluated", 0),
        "by_symbol": dict(sorted(symbols.items())),
        "point_in_time_safe": all(item["point_in_time_safe"] for item in experiences) if experiences else False,
    }


def diagnose_experiences(*, symbol: str | None = None) -> dict[str, Any]:
    experiences = list_experiences(1000, symbol=symbol)
    evaluated = [item for item in experiences if item["status"] == "evaluated" and item.get("actual_label")]
    predictions = Counter(item["original_prediction"] for item in experiences)
    actual = Counter(item["actual_label"] for item in evaluated)
    error_patterns = Counter(
        f"{item['symbol']} · predijo {item['original_prediction']} · real {item['actual_label']}"
        for item in evaluated
        if item.get("correct") is False
    )
    classification_errors = [item for item in evaluated if item.get("correct") is False]
    correct_negative = [
        item for item in evaluated
        if item.get("correct") is True and float(item.get("financial_result", {}).get("return_pct", 0.0) or 0.0) < 0
    ]
    fees = sum(float(item.get("transaction_costs", {}).get("fees", 0.0) or 0.0) for item in evaluated)
    returns = sum(float(item.get("financial_result", {}).get("return_pct", 0.0) or 0.0) for item in evaluated)
    return {
        "total": len(experiences),
        "pending": len(experiences) - len(evaluated),
        "evaluated": len(evaluated),
        "accuracy": len([item for item in evaluated if item.get("correct") is True]) / len(evaluated) if evaluated else None,
        "prediction_distribution": {label: predictions.get(label, 0) for label in ("BUY", "SELL", "HOLD")},
        "actual_distribution": {label: actual.get(label, 0) for label in ("BUY", "SELL", "HOLD")},
        "classification_errors": len(classification_errors),
        "recurrent_errors": [{"pattern": pattern, "count": count} for pattern, count in error_patterns.most_common(10)],
        "outcome_types": {
            "classification_error": len(classification_errors),
            "correct_prediction_negative_financial": len(correct_negative),
            "correct_prediction_non_negative_financial": len(evaluated) - len(classification_errors) - len(correct_negative),
            "pending": len(experiences) - len(evaluated),
        },
        "financial": {"sum_return_pct": returns, "fees_total": fees},
        "bias_warning": "HOLD está ausente o subrepresentado." if predictions.get("HOLD", 0) < max(1, len(experiences) // 10) else None,
        "limitation": "Una clasificación correcta puede terminar con retorno negativo; no se atribuye causalidad a una sola experiencia.",
    }


def _metadata_digest(metadata: Mapping[str, Any]) -> str:
    return _digest(dict(metadata))


def _file_digest(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def register_model_version(metadata: Mapping[str, Any], *, role: str, lifecycle: str, artifact: Path, notes: str = "") -> dict[str, Any]:
    initialize()
    model_id = str(metadata.get("model_id") or "")
    if not model_id or role not in {"CHAMPION", "CHALLENGER"}:
        raise ValueError("Versión de modelo inválida.")
    if not artifact.is_file():
        raise FileNotFoundError("No existe el artefacto de la versión de modelo.")
    record = {
        "model_id": model_id,
        "role": role,
        "lifecycle": lifecycle,
        "symbol": str(metadata.get("symbol") or ""),
        "model_version": str(metadata.get("model_version") or ""),
        "artifact_path": str(artifact),
        "artifact_sha256": _file_digest(artifact),
        "metadata_sha256": _metadata_digest(metadata),
        "dataset_id": str(metadata.get("dataset_id") or ""),
        "dataset_sha256": str(metadata.get("dataset_sha256") or ""),
        "training_period": metadata.get("training_period", metadata.get("periods", {})),
        "validation_metrics": metadata.get("validation", {}),
        "test_metrics": metadata.get("test", {}),
        "random_state": metadata.get("random_state"),
        "parent_model_id": metadata.get("parent_model_id"),
        "registered_at_utc": str(metadata.get("registered_at_utc") or _now()),
        "notes": notes or str(metadata.get("notes") or ""),
    }
    with _connection() as connection:
        existing = connection.execute("SELECT * FROM model_versions WHERE model_id = ?", (model_id,)).fetchone()
        if existing:
            current = _model_from_row(existing)
            if current["artifact_sha256"] != record["artifact_sha256"] or current["metadata_sha256"] != record["metadata_sha256"]:
                raise MemoryConflictError("El artefacto o metadatos de una versión registrada cambiaron.")
            return current
        connection.execute(
            """INSERT INTO model_versions(
                model_id, role, lifecycle, symbol, model_version, artifact_path,
                artifact_sha256, metadata_sha256, dataset_id, dataset_sha256,
                training_period_json, validation_metrics_json, test_metrics_json,
                random_state, parent_model_id, registered_at_utc, notes
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                record["model_id"], record["role"], record["lifecycle"], record["symbol"], record["model_version"],
                record["artifact_path"], record["artifact_sha256"], record["metadata_sha256"], record["dataset_id"],
                record["dataset_sha256"], _json(record["training_period"]), _json(record["validation_metrics"]),
                _json(record["test_metrics"]), record["random_state"], record["parent_model_id"],
                record["registered_at_utc"], record["notes"],
            ),
        )
        return _model_from_row(connection.execute("SELECT * FROM model_versions WHERE model_id = ?", (model_id,)).fetchone())


def sync_model_registry() -> dict[str, int]:
    from ml_agent import available_models

    inserted = unchanged = 0
    for metadata in available_models():
        try:
            artifact = artifact_path(str(metadata["model_id"]))
            before = get_model_version(str(metadata["model_id"]))
            register_model_version(metadata, role="CHAMPION", lifecycle="ACTIVE", artifact=artifact, notes="Modelo existente; esta sincronización no cambia el ciclo prospectivo.")
            inserted += 1 if before is None else 0
            unchanged += 0 if before is None else 1
        except (KeyError, OSError, ValueError):
            continue
    return {"inserted": inserted, "unchanged": unchanged}


def _model_from_row(row: sqlite3.Row) -> dict[str, Any]:
    result = dict(row)
    result["training_period"] = json.loads(result.pop("training_period_json") or "{}")
    result["validation_metrics"] = json.loads(result.pop("validation_metrics_json") or "{}")
    result["test_metrics"] = json.loads(result.pop("test_metrics_json") or "{}")
    return result


def get_model_version(model_id: str) -> dict[str, Any] | None:
    initialize()
    with _connection() as connection:
        row = connection.execute("SELECT * FROM model_versions WHERE model_id = ?", (model_id,)).fetchone()
    return _model_from_row(row) if row else None


def list_model_versions(*, role: str | None = None, symbol: str | None = None, limit: int = 200) -> list[dict[str, Any]]:
    initialize()
    clauses: list[str] = []
    values: list[Any] = []
    if role:
        clauses.append("role = ?")
        values.append(role)
    if symbol:
        clauses.append("symbol = ?")
        values.append(symbol.upper())
    where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    with _connection() as connection:
        rows = connection.execute(
            f"SELECT * FROM model_versions {where} ORDER BY registered_at_utc DESC LIMIT ?",
            (*values, max(1, min(int(limit), 500))),
        ).fetchall()
    return [_model_from_row(row) for row in rows]


def get_manual_model_selection(symbol: str) -> dict[str, Any] | None:
    initialize()
    with _connection() as connection:
        row = connection.execute(
            "SELECT * FROM manual_model_selections WHERE symbol = ?",
            (str(symbol).upper(),),
        ).fetchone()
    return dict(row) if row else None


def list_manual_model_selections() -> list[dict[str, Any]]:
    initialize()
    with _connection() as connection:
        rows = connection.execute(
            "SELECT * FROM manual_model_selections ORDER BY symbol"
        ).fetchall()
    return [dict(row) for row in rows]


def select_manual_model(
    *, symbol: str, model_id: str, selected_by: str = "manual_user", reason: str = ""
) -> dict[str, Any]:
    """Persist an explicit Champion selection without changing model artifacts."""

    initialize()
    symbol = str(symbol).upper()
    model_id = str(model_id)
    if not symbol or not model_id:
        raise ValueError("Símbolo y model_id son obligatorios.")
    model = get_model_version(model_id)
    if model is None or str(model.get("symbol", "")).upper() != symbol:
        raise ValueError("El modelo seleccionado no existe para el símbolo indicado.")
    if str(model.get("role")) != "CHAMPION" or str(model.get("lifecycle")) != "ACTIVE":
        raise ValueError("Solo se puede seleccionar un Champion ACTIVE.")
    now = _now()
    payload = {
        "symbol": symbol,
        "model_id": model_id,
        "selected_at_utc": now,
        "selected_by": str(selected_by or "manual_user")[:120],
        "reason": str(reason or "")[:500],
    }
    content_sha256 = _digest(payload)
    selection_id = str(uuid4())
    with _connection() as connection:
        connection.execute(
            """INSERT INTO manual_model_selection_events(
                selection_id, symbol, model_id, selected_at_utc, selected_by, reason, content_sha256
            ) VALUES (?, ?, ?, ?, ?, ?, ?)""",
            (selection_id, symbol, model_id, now, payload["selected_by"], payload["reason"], content_sha256),
        )
        connection.execute(
            """INSERT INTO manual_model_selections(
                symbol, model_id, selected_at_utc, selected_by, reason, content_sha256
            ) VALUES (?, ?, ?, ?, ?, ?)
            ON CONFLICT(symbol) DO UPDATE SET
                model_id=excluded.model_id,
                selected_at_utc=excluded.selected_at_utc,
                selected_by=excluded.selected_by,
                reason=excluded.reason,
                content_sha256=excluded.content_sha256""",
            (symbol, model_id, now, payload["selected_by"], payload["reason"], content_sha256),
        )
    return {**payload, "selection_id": selection_id, "content_sha256": content_sha256}


def update_model_lifecycle(model_id: str, lifecycle: str) -> dict[str, Any]:
    if lifecycle not in {"ACTIVE", "SHADOW", "PROMOTED_PENDING_DEPLOYMENT", "ROLLED_BACK"}:
        raise ValueError("Estado de versión no permitido.")
    initialize()
    with _connection() as connection:
        row = connection.execute("SELECT * FROM model_versions WHERE model_id = ?", (model_id,)).fetchone()
        if not row:
            raise ValueError("Versión de modelo no encontrada.")
        connection.execute("UPDATE model_versions SET lifecycle = ? WHERE model_id = ?", (lifecycle, model_id))
        return _model_from_row(connection.execute("SELECT * FROM model_versions WHERE model_id = ?", (model_id,)).fetchone())


def save_model_comparison(payload: Mapping[str, Any]) -> dict[str, Any]:
    initialize()
    comparison_id = str(payload.get("comparison_id") or uuid4())
    with _connection() as connection:
        connection.execute(
            """INSERT INTO model_comparisons(
                comparison_id, champion_model_id, challenger_model_id, symbol,
                evaluation_period, champion_result_json, challenger_result_json,
                selection_safe, created_at_utc
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                comparison_id, payload["champion_model_id"], payload["challenger_model_id"], payload["symbol"],
                payload["evaluation_period"], _json(payload["champion_result"]), _json(payload["challenger_result"]),
                int(bool(payload.get("selection_safe", False))), str(payload.get("created_at_utc") or _now()),
            ),
        )
        row = connection.execute("SELECT * FROM model_comparisons WHERE comparison_id = ?", (comparison_id,)).fetchone()
    result = dict(row)
    result["champion_result"] = json.loads(result.pop("champion_result_json"))
    result["challenger_result"] = json.loads(result.pop("challenger_result_json"))
    result["selection_safe"] = bool(result["selection_safe"])
    return result


def list_model_comparisons(limit: int = 50) -> list[dict[str, Any]]:
    initialize()
    with _connection() as connection:
        rows = connection.execute("SELECT * FROM model_comparisons ORDER BY created_at_utc DESC LIMIT ?", (max(1, min(int(limit), 200)),)).fetchall()
    results = []
    for row in rows:
        result = dict(row)
        result["champion_result"] = json.loads(result.pop("champion_result_json"))
        result["challenger_result"] = json.loads(result.pop("challenger_result_json"))
        result["selection_safe"] = bool(result["selection_safe"])
        results.append(result)
    return results
