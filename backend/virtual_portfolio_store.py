"""Persistencia aditiva para carteras virtuales multiagente.

Este almacén es independiente de las bases históricas y de la cartera demo
existente. Las decisiones originales permanecen en sus almacenes actuales;
las órdenes y operaciones de este módulo solo contienen capital virtual.
"""
from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sqlite3
from typing import Any, Iterator, Mapping


DEFAULT_PORTFOLIO_DB = Path(__file__).resolve().parent / "data" / "virtual-portfolios.sqlite3"


class PortfolioConflictError(ValueError):
    """El registro inmutable ya existe con otro contenido."""


def portfolio_db_path() -> Path:
    configured = Path(os.environ.get("QUANTLAB_VIRTUAL_PORTFOLIO_DB", str(DEFAULT_PORTFOLIO_DB)))
    return configured if configured.is_absolute() else Path(__file__).resolve().parent / configured


@contextmanager
def connection(*, immediate: bool = False) -> Iterator[sqlite3.Connection]:
    path = portfolio_db_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(path, timeout=15, isolation_level=None)
    con.row_factory = sqlite3.Row
    con.execute("PRAGMA foreign_keys = ON")
    con.execute("PRAGMA busy_timeout = 15000")
    try:
        con.execute("BEGIN IMMEDIATE" if immediate else "BEGIN")
        yield con
        con.commit()
    except BaseException:
        con.rollback()
        raise
    finally:
        con.close()


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def json_text(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), default=str)


def digest(value: Mapping[str, Any]) -> str:
    return hashlib.sha256(json_text(dict(value)).encode("utf-8")).hexdigest()


def initialize() -> None:
    """Create only new tables; never alters or drops an existing project table."""

    with connection(immediate=True) as con:
        con.executescript(
            """
            CREATE TABLE IF NOT EXISTS virtual_portfolios (
                portfolio_id TEXT PRIMARY KEY,
                display_name TEXT NOT NULL,
                portfolio_type TEXT NOT NULL,
                policy_version TEXT NOT NULL,
                decision_source TEXT NOT NULL,
                status TEXT NOT NULL,
                initial_cash TEXT NOT NULL,
                cash TEXT NOT NULL,
                fee TEXT NOT NULL,
                slippage_rate TEXT NOT NULL,
                max_asset_fraction TEXT NOT NULL,
                universe_size INTEGER NOT NULL,
                activated_at_utc TEXT,
                paused_at_utc TEXT,
                last_mark_session TEXT,
                configuration_json TEXT NOT NULL,
                created_at_utc TEXT NOT NULL,
                updated_at_utc TEXT NOT NULL,
                configuration_sha256 TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS virtual_positions (
                portfolio_id TEXT NOT NULL,
                symbol TEXT NOT NULL,
                quantity TEXT NOT NULL,
                cost_basis TEXT NOT NULL,
                dividends_received TEXT NOT NULL,
                updated_at_utc TEXT NOT NULL,
                PRIMARY KEY (portfolio_id, symbol),
                FOREIGN KEY(portfolio_id) REFERENCES virtual_portfolios(portfolio_id)
            );
            CREATE TABLE IF NOT EXISTS virtual_orders (
                order_id TEXT PRIMARY KEY,
                portfolio_id TEXT NOT NULL,
                decision_id TEXT NOT NULL,
                decision_source TEXT NOT NULL,
                symbol TEXT NOT NULL,
                action TEXT NOT NULL,
                observation_session TEXT,
                target_session TEXT NOT NULL,
                created_at_utc TEXT NOT NULL,
                status TEXT NOT NULL,
                rejection_code TEXT,
                rejection_reason TEXT,
                reference_price TEXT,
                execution_price TEXT,
                quantity TEXT,
                fee TEXT NOT NULL,
                slippage_cost TEXT NOT NULL,
                cash_delta TEXT,
                position_delta TEXT,
                model_id TEXT,
                model_version TEXT,
                dataset_id TEXT,
                dataset_sha256 TEXT,
                risk_json TEXT NOT NULL,
                decision_json TEXT NOT NULL,
                idempotency_key TEXT NOT NULL UNIQUE,
                content_sha256 TEXT NOT NULL,
                FOREIGN KEY(portfolio_id) REFERENCES virtual_portfolios(portfolio_id)
            );
            CREATE INDEX IF NOT EXISTS idx_virtual_orders_portfolio_status
                ON virtual_orders(portfolio_id, status, target_session);
            CREATE INDEX IF NOT EXISTS idx_virtual_orders_decision
                ON virtual_orders(decision_id, portfolio_id);
            CREATE TABLE IF NOT EXISTS virtual_operations (
                operation_id TEXT PRIMARY KEY,
                order_id TEXT NOT NULL UNIQUE,
                portfolio_id TEXT NOT NULL,
                session TEXT NOT NULL,
                recorded_at_utc TEXT NOT NULL,
                symbol TEXT NOT NULL,
                side TEXT NOT NULL,
                quantity TEXT NOT NULL,
                reference_price TEXT NOT NULL,
                execution_price TEXT NOT NULL,
                fee TEXT NOT NULL,
                slippage_cost TEXT NOT NULL,
                cash_delta TEXT NOT NULL,
                position_delta TEXT NOT NULL,
                decision_id TEXT NOT NULL,
                decision_source TEXT NOT NULL,
                dataset_id TEXT,
                dataset_sha256 TEXT,
                provenance_json TEXT NOT NULL,
                content_sha256 TEXT NOT NULL,
                FOREIGN KEY(order_id) REFERENCES virtual_orders(order_id),
                FOREIGN KEY(portfolio_id) REFERENCES virtual_portfolios(portfolio_id)
            );
            CREATE INDEX IF NOT EXISTS idx_virtual_operations_portfolio
                ON virtual_operations(portfolio_id, session, recorded_at_utc);
            CREATE TABLE IF NOT EXISTS virtual_order_events (
                event_id TEXT PRIMARY KEY,
                order_id TEXT NOT NULL,
                portfolio_id TEXT NOT NULL,
                event_type TEXT NOT NULL,
                event_at_utc TEXT NOT NULL,
                reason TEXT,
                payload_json TEXT NOT NULL,
                content_sha256 TEXT NOT NULL,
                FOREIGN KEY(order_id) REFERENCES virtual_orders(order_id),
                FOREIGN KEY(portfolio_id) REFERENCES virtual_portfolios(portfolio_id)
            );
            CREATE TABLE IF NOT EXISTS virtual_dividend_entitlements (
                portfolio_id TEXT NOT NULL,
                event_id TEXT NOT NULL,
                symbol TEXT NOT NULL,
                ex_date TEXT NOT NULL,
                pay_date TEXT NOT NULL,
                quantity TEXT NOT NULL,
                cash_amount TEXT NOT NULL,
                paid INTEGER NOT NULL DEFAULT 0,
                paid_at_utc TEXT,
                PRIMARY KEY (portfolio_id, event_id),
                FOREIGN KEY(portfolio_id) REFERENCES virtual_portfolios(portfolio_id)
            );
            CREATE TABLE IF NOT EXISTS virtual_applied_actions (
                portfolio_id TEXT NOT NULL,
                event_id TEXT NOT NULL,
                stage TEXT NOT NULL,
                applied_at_utc TEXT NOT NULL,
                payload_json TEXT NOT NULL,
                content_sha256 TEXT NOT NULL,
                PRIMARY KEY (portfolio_id, event_id, stage),
                FOREIGN KEY(portfolio_id) REFERENCES virtual_portfolios(portfolio_id)
            );
            CREATE TABLE IF NOT EXISTS virtual_equity_snapshots (
                snapshot_id TEXT PRIMARY KEY,
                portfolio_id TEXT NOT NULL,
                session TEXT NOT NULL,
                observed_at_utc TEXT NOT NULL,
                cash TEXT NOT NULL,
                positions_value TEXT NOT NULL,
                equity TEXT NOT NULL,
                realized_pnl TEXT NOT NULL,
                unrealized_pnl TEXT NOT NULL,
                total_fees TEXT NOT NULL,
                dividend_income TEXT NOT NULL,
                max_drawdown_value TEXT NOT NULL,
                max_drawdown_pct TEXT NOT NULL,
                peak_equity TEXT NOT NULL,
                dataset_id TEXT,
                dataset_sha256 TEXT,
                content_sha256 TEXT NOT NULL,
                UNIQUE(portfolio_id, session, dataset_sha256),
                FOREIGN KEY(portfolio_id) REFERENCES virtual_portfolios(portfolio_id)
            );
            CREATE INDEX IF NOT EXISTS idx_virtual_snapshots_portfolio
                ON virtual_equity_snapshots(portfolio_id, session);
            CREATE TABLE IF NOT EXISTS virtual_automation_cycles (
                cycle_id TEXT PRIMARY KEY,
                started_at_utc TEXT NOT NULL,
                completed_at_utc TEXT,
                duration_seconds REAL,
                status TEXT NOT NULL,
                latest_session TEXT,
                target_session TEXT,
                provider_json TEXT NOT NULL,
                portfolios_json TEXT NOT NULL,
                errors_json TEXT NOT NULL,
                result_json TEXT NOT NULL,
                content_sha256 TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_virtual_automation_cycles_started
                ON virtual_automation_cycles(started_at_utc DESC);
            """
        )


def _decode_portfolio(row: sqlite3.Row | None) -> dict[str, Any] | None:
    if row is None:
        return None
    result = dict(row)
    result["configuration"] = json.loads(result.pop("configuration_json") or "{}")
    return result


def _decode_order(row: sqlite3.Row | None) -> dict[str, Any] | None:
    if row is None:
        return None
    result = dict(row)
    result["risk"] = json.loads(result.pop("risk_json") or "{}")
    result["decision"] = json.loads(result.pop("decision_json") or "{}")
    return result


def get_portfolio(portfolio_id: str) -> dict[str, Any] | None:
    initialize()
    with connection() as con:
        row = con.execute("SELECT * FROM virtual_portfolios WHERE portfolio_id = ?", (portfolio_id,)).fetchone()
    return _decode_portfolio(row)


def list_portfolios() -> list[dict[str, Any]]:
    initialize()
    with connection() as con:
        rows = con.execute("SELECT * FROM virtual_portfolios ORDER BY portfolio_id").fetchall()
    return [_decode_portfolio(row) for row in rows if row is not None]


def get_order(order_id: str) -> dict[str, Any] | None:
    initialize()
    with connection() as con:
        row = con.execute("SELECT * FROM virtual_orders WHERE order_id = ?", (order_id,)).fetchone()
    return _decode_order(row)


def list_orders(portfolio_id: str, *, limit: int = 100) -> list[dict[str, Any]]:
    initialize()
    safe_limit = max(1, min(int(limit), 500))
    with connection() as con:
        rows = con.execute(
            "SELECT * FROM virtual_orders WHERE portfolio_id = ? ORDER BY created_at_utc DESC LIMIT ?",
            (portfolio_id, safe_limit),
        ).fetchall()
    return [_decode_order(row) for row in rows if row is not None]


def list_operations(portfolio_id: str, *, limit: int = 200) -> list[dict[str, Any]]:
    initialize()
    safe_limit = max(1, min(int(limit), 1000))
    with connection() as con:
        rows = con.execute(
            "SELECT * FROM virtual_operations WHERE portfolio_id = ? ORDER BY session DESC, recorded_at_utc DESC LIMIT ?",
            (portfolio_id, safe_limit),
        ).fetchall()
    return [dict(row) for row in rows]


def list_snapshots(portfolio_id: str, *, limit: int = 500) -> list[dict[str, Any]]:
    initialize()
    safe_limit = max(1, min(int(limit), 2000))
    with connection() as con:
        rows = con.execute(
            "SELECT * FROM virtual_equity_snapshots WHERE portfolio_id = ? ORDER BY session ASC LIMIT ?",
            (portfolio_id, safe_limit),
        ).fetchall()
    return [dict(row) for row in rows]


def list_positions(portfolio_id: str) -> list[dict[str, Any]]:
    initialize()
    with connection() as con:
        rows = con.execute(
            "SELECT * FROM virtual_positions WHERE portfolio_id = ? ORDER BY symbol", (portfolio_id,)
        ).fetchall()
    return [dict(row) for row in rows]


def stats() -> dict[str, int]:
    initialize()
    with connection() as con:
        return {
            "portfolios": int(con.execute("SELECT COUNT(*) FROM virtual_portfolios").fetchone()[0]),
            "orders": int(con.execute("SELECT COUNT(*) FROM virtual_orders").fetchone()[0]),
            "pending_orders": int(con.execute("SELECT COUNT(*) FROM virtual_orders WHERE status = 'pending'").fetchone()[0]),
            "filled_operations": int(con.execute("SELECT COUNT(*) FROM virtual_operations").fetchone()[0]),
        }


def save_automation_cycle(payload: Mapping[str, Any]) -> dict[str, Any]:
    """Persist an immutable summary of one virtual-portfolio automation cycle."""

    initialize()
    result = dict(payload)
    cycle_id = str(result.get("cycle_id") or "")
    if not cycle_id:
        raise ValueError("El ciclo de carteras requiere cycle_id.")
    content = {key: value for key, value in result.items() if key not in {"cycle_id", "completed_at_utc", "duration_seconds"}}
    content_hash = digest(content)
    result["content_sha256"] = content_hash
    with connection(immediate=True) as con:
        existing = con.execute(
            "SELECT * FROM virtual_automation_cycles WHERE cycle_id = ?", (cycle_id,)
        ).fetchone()
        if existing:
            if str(existing["content_sha256"]) != content_hash:
                raise PortfolioConflictError("El ciclo de carteras es inmutable y ya existe con otro contenido.")
            return _decode_automation_cycle(existing)
        con.execute(
            """INSERT INTO virtual_automation_cycles(
                cycle_id, started_at_utc, completed_at_utc, duration_seconds,
                status, latest_session, target_session, provider_json,
                portfolios_json, errors_json, result_json, content_sha256
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                cycle_id,
                str(result.get("started_at_utc") or _now()),
                result.get("completed_at_utc"),
                result.get("duration_seconds"),
                str(result.get("status") or "unknown"),
                result.get("latest_session"),
                result.get("target_session"),
                json_text(result.get("provider") or {}),
                json_text(result.get("portfolios") or {}),
                json_text(result.get("errors") or []),
                json_text(result.get("result") or {}),
                content_hash,
            ),
        )
    return result


def _decode_automation_cycle(row: sqlite3.Row) -> dict[str, Any]:
    result = dict(row)
    result["provider"] = json.loads(result.pop("provider_json") or "{}")
    result["portfolios"] = json.loads(result.pop("portfolios_json") or "{}")
    result["errors"] = json.loads(result.pop("errors_json") or "[]")
    result["result"] = json.loads(result.pop("result_json") or "{}")
    return result


def list_automation_cycles(*, limit: int = 20) -> list[dict[str, Any]]:
    initialize()
    safe_limit = max(1, min(int(limit), 100))
    with connection() as con:
        rows = con.execute(
            "SELECT * FROM virtual_automation_cycles ORDER BY started_at_utc DESC LIMIT ?",
            (safe_limit,),
        ).fetchall()
    return [_decode_automation_cycle(row) for row in rows]


def automation_cycle_stats() -> dict[str, int]:
    initialize()
    with connection() as con:
        return {
            "cycles": int(con.execute("SELECT COUNT(*) FROM virtual_automation_cycles").fetchone()[0]),
            "completed": int(con.execute("SELECT COUNT(*) FROM virtual_automation_cycles WHERE status = 'completed'").fetchone()[0]),
            "failures": int(con.execute("SELECT COUNT(*) FROM virtual_automation_cycles WHERE status IN ('error', 'retryable_failure', 'blocked')").fetchone()[0]),
        }
