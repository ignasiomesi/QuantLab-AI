"""Persistencia append-only del tercer agente de condiciones de mercado.

El agente de regímenes usa una base SQLite separada. Esto evita migrar o
modificar las bases históricas de la simulación, del primer agente ML o del
observatorio de noticias. Los análisis son inmutables e idempotentes por
``analysis_id``; una futura evaluación puede añadirse como un registro
independiente sin sobrescribir la evidencia original.
"""
from __future__ import annotations

from contextlib import contextmanager
from hashlib import sha256
import json
import os
from pathlib import Path
import sqlite3
from typing import Any, Iterator


DEFAULT_REGIME_DB = Path(__file__).resolve().parent / "data" / "market-regime.sqlite3"


class RegimeAnalysisConflictError(RuntimeError):
    """El mismo identificador no puede representar dos análisis distintos."""


def regime_db_path() -> Path:
    configured = Path(os.environ.get("QUANTLAB_REGIME_DB", str(DEFAULT_REGIME_DB)))
    return configured if configured.is_absolute() else Path(__file__).resolve().parent / configured


@contextmanager
def _connection() -> Iterator[sqlite3.Connection]:
    path = regime_db_path()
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


def _json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), default=str)


def _hash(value: Any) -> str:
    return sha256(_json(value).encode("utf-8")).hexdigest()


def initialize() -> None:
    with _connection() as connection:
        connection.executescript(
            """
            CREATE TABLE IF NOT EXISTS market_regime_analyses (
                analysis_id TEXT PRIMARY KEY,
                agent_id TEXT NOT NULL,
                model_id TEXT NOT NULL,
                model_version TEXT NOT NULL,
                symbol TEXT NOT NULL,
                decision_timestamp_utc TEXT NOT NULL,
                observed_session TEXT NOT NULL,
                dataset_id TEXT NOT NULL,
                dataset_sha256 TEXT NOT NULL,
                regime_label TEXT,
                uncertainty TEXT NOT NULL,
                abstained INTEGER NOT NULL,
                result_json TEXT NOT NULL,
                content_hash TEXT NOT NULL,
                created_at_utc TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_market_regime_created
                ON market_regime_analyses(created_at_utc DESC);
            CREATE INDEX IF NOT EXISTS idx_market_regime_symbol
                ON market_regime_analyses(symbol, created_at_utc DESC);
            """
        )


def save_analysis(result: dict[str, Any]) -> tuple[dict[str, Any], bool]:
    """Guarda un análisis o devuelve el registro idéntico ya existente."""

    initialize()
    analysis_id = str(result["analysis_id"])
    content_hash = _hash({key: value for key, value in result.items() if key != "created_at_utc"})
    with _connection() as connection:
        try:
            connection.execute(
                """INSERT INTO market_regime_analyses(
                    analysis_id, agent_id, model_id, model_version, symbol,
                    decision_timestamp_utc, observed_session, dataset_id,
                    dataset_sha256, regime_label, uncertainty, abstained,
                    result_json, content_hash, created_at_utc
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    analysis_id,
                    result["agent_id"],
                    result["model_id"],
                    result["model_version"],
                    result["symbol"],
                    result["decision_timestamp_utc"],
                    result["observed_session"],
                    result["dataset"]["dataset_id"],
                    result["dataset"]["sha256"],
                    (result.get("regime") or {}).get("label"),
                    result["uncertainty"],
                    int(bool(result["abstained"])),
                    _json(result),
                    content_hash,
                    result["created_at_utc"],
                ),
            )
            return dict(result), True
        except sqlite3.IntegrityError:
            row = connection.execute(
                "SELECT result_json, content_hash FROM market_regime_analyses WHERE analysis_id = ?",
                (analysis_id,),
            ).fetchone()
            if row is None:
                raise
            if row["content_hash"] != content_hash:
                raise RegimeAnalysisConflictError(
                    "El análisis de régimen existente con este ID no coincide; no se sobrescribió."
                )
            return json.loads(row["result_json"]), False


def _from_row(row: sqlite3.Row) -> dict[str, Any]:
    result = json.loads(row["result_json"])
    result["persisted_at_utc"] = row["created_at_utc"]
    return result


def get_analysis(analysis_id: str) -> dict[str, Any] | None:
    initialize()
    with _connection() as connection:
        row = connection.execute(
            "SELECT * FROM market_regime_analyses WHERE analysis_id = ?",
            (analysis_id,),
        ).fetchone()
    return _from_row(row) if row else None


def list_analyses(*, limit: int = 50, symbol: str | None = None) -> list[dict[str, Any]]:
    initialize()
    normalized = symbol.upper() if symbol else None
    with _connection() as connection:
        rows = connection.execute(
            """SELECT * FROM market_regime_analyses
               WHERE (? IS NULL OR symbol = ?)
               ORDER BY created_at_utc DESC LIMIT ?""",
            (normalized, normalized, max(1, min(int(limit), 100))),
        ).fetchall()
    return [_from_row(row) for row in rows]


def stats() -> dict[str, Any]:
    initialize()
    with _connection() as connection:
        total = int(connection.execute("SELECT COUNT(*) FROM market_regime_analyses").fetchone()[0])
        abstained = int(connection.execute("SELECT COUNT(*) FROM market_regime_analyses WHERE abstained = 1").fetchone()[0])
        by_symbol = connection.execute(
            "SELECT symbol, COUNT(*) AS count FROM market_regime_analyses GROUP BY symbol ORDER BY symbol"
        ).fetchall()
    return {
        "total": total,
        "abstained": abstained,
        "by_symbol": {str(row["symbol"]): int(row["count"]) for row in by_symbol},
    }
