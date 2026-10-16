"""Persistencia no destructiva y separada para experimentos del laboratorio."""
from __future__ import annotations

from contextlib import contextmanager
import json
import os
from pathlib import Path
import sqlite3

from config import load_backend_env

load_backend_env()

LAB_DB_PATH = Path(os.environ.get("QUANTLAB_LAB_DB", Path(__file__).resolve().parent / "quantlab-lab.sqlite3"))


@contextmanager
def connection():
    LAB_DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(LAB_DB_PATH, timeout=10)
    con.row_factory = sqlite3.Row
    try:
        yield con
        con.commit()
    except BaseException:
        con.rollback()
        raise
    finally:
        con.close()


def initialize() -> None:
    """Crea únicamente tablas nuevas; nunca elimina ni reinicia datos."""

    with connection() as con:
        con.executescript(
            """
            CREATE TABLE IF NOT EXISTS experiments (
                experiment_id TEXT PRIMARY KEY,
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                dataset TEXT NOT NULL,
                strategy TEXT NOT NULL,
                symbol TEXT NOT NULL,
                start_date TEXT NOT NULL,
                end_date TEXT NOT NULL,
                initial_cash REAL NOT NULL,
                result_json TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS experiment_trades (
                experiment_id TEXT NOT NULL,
                trade_id INTEGER NOT NULL,
                date TEXT NOT NULL,
                symbol TEXT NOT NULL,
                side TEXT NOT NULL,
                quantity REAL NOT NULL,
                price REAL NOT NULL,
                fee REAL NOT NULL,
                reason TEXT NOT NULL,
                PRIMARY KEY (experiment_id, trade_id),
                FOREIGN KEY (experiment_id) REFERENCES experiments(experiment_id)
            );
            CREATE TABLE IF NOT EXISTS experiment_decisions (
                experiment_id TEXT NOT NULL,
                decision_id INTEGER NOT NULL,
                date TEXT NOT NULL,
                symbol TEXT NOT NULL,
                action TEXT NOT NULL,
                signal_action TEXT NOT NULL,
                reason TEXT NOT NULL,
                observed_through TEXT NOT NULL,
                signal_index INTEGER NOT NULL,
                indicators_json TEXT NOT NULL,
                PRIMARY KEY (experiment_id, decision_id),
                FOREIGN KEY (experiment_id) REFERENCES experiments(experiment_id)
            );
            CREATE TABLE IF NOT EXISTS experiment_snapshots (
                experiment_id TEXT NOT NULL,
                day_index INTEGER NOT NULL,
                date TEXT NOT NULL,
                equity REAL NOT NULL,
                cash REAL NOT NULL,
                PRIMARY KEY (experiment_id, day_index),
                FOREIGN KEY (experiment_id) REFERENCES experiments(experiment_id)
            );
            """
        )


def save_experiment(result: dict[str, object]) -> str:
    initialize()
    experiment_id = str(result["experiment_id"])
    trades = result.get("trades", [])
    decisions = result.get("decisions", [])
    history = result.get("history", [])
    with connection() as con:
        con.execute(
            """
            INSERT INTO experiments
              (experiment_id, dataset, strategy, symbol, start_date, end_date, initial_cash, result_json)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                experiment_id,
                result["dataset"],
                result["strategy"],
                result["symbol"],
                result["start_date"],
                result["end_date"],
                result["initial_cash"],
                json.dumps(result, ensure_ascii=False, allow_nan=False),
            ),
        )
        con.executemany(
            """
            INSERT INTO experiment_trades
              (experiment_id, trade_id, date, symbol, side, quantity, price, fee, reason)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            [
                (experiment_id, t["id"], t["date"], t["symbol"], t["side"], t["quantity"], t["price"], t["fee"], t["reason"])
                for t in trades
            ],
        )
        con.executemany(
            """
            INSERT INTO experiment_decisions
              (experiment_id, decision_id, date, symbol, action, signal_action, reason,
               observed_through, signal_index, indicators_json)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            [
                (
                    experiment_id,
                    d["id"],
                    d["date"],
                    d["symbol"],
                    d["action"],
                    d["signal_action"],
                    d["reason"],
                    d["observed_through"],
                    d["signal_index"],
                    json.dumps(d.get("indicators", {}), ensure_ascii=False, allow_nan=False),
                )
                for d in decisions
            ],
        )
        con.executemany(
            """
            INSERT INTO experiment_snapshots (experiment_id, day_index, date, equity, cash)
            VALUES (?, ?, ?, ?, ?)
            """,
            [(experiment_id, s["day_index"], s["date"], s["equity"], s["cash"]) for s in history],
        )
    return experiment_id


def get_experiment(experiment_id: str) -> dict[str, object] | None:
    initialize()
    with connection() as con:
        row = con.execute("SELECT result_json FROM experiments WHERE experiment_id = ?", (experiment_id,)).fetchone()
    if row is None:
        return None
    return json.loads(row["result_json"])


def list_experiments(limit: int = 50) -> list[dict[str, object]]:
    initialize()
    with connection() as con:
        rows = con.execute(
            "SELECT experiment_id, created_at, dataset, strategy, symbol, start_date, end_date, initial_cash "
            "FROM experiments ORDER BY created_at DESC LIMIT ?",
            (max(1, min(limit, 200)),),
        ).fetchall()
    return [dict(row) for row in rows]
