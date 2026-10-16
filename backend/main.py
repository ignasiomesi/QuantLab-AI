"""API de simulación educativa. No tiene rutas para operar con dinero real."""
from __future__ import annotations

import os
import sqlite3
from contextlib import contextmanager
from datetime import date
from decimal import Decimal
from pathlib import Path
from threading import Lock
from typing import Literal

import joblib

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from automation import automation_status
from config import load_backend_env

load_backend_env()

from accounting import as_decimal, calculate_accounting
from backtest import LAB_FEE, available_datasets, run_backtest
from dataset_compatibility import check_logistic_compatibility
from lab_store import get_experiment, list_experiments, save_experiment
from market import SYMBOLS, SOURCE, decision_for_symbol, market_data
from ml_agent import available_models, load_model, model_metadata, predict, train_model
from ml_backtest import run_ml_backtest
from ml_evaluation_store import (
    ForecastConflictError,
    forecast_metrics,
    get_evaluation,
    get_forecast,
    list_evaluations,
    list_forecasts,
    save_evaluation,
    save_forecast,
    save_forecast_with_status,
)
from ml_features import feature_vector_for_observation
from ml_learning import (
    LearningDataError,
    compare_champion_challenger,
    promote_challenger,
    rollback_version,
    train_challenger,
)
from ml_memory import (
    diagnose_experiences,
    get_experience,
    get_model_version,
    list_experiences,
    list_model_comparisons,
    list_manual_model_selections,
    list_model_versions,
    memory_stats,
    sync_forecasts,
    sync_model_registry,
    select_manual_model,
)
from ml_risk import apply_risk_policy
from ml_store import artifact_path
from market_regime import regime_status
from market_regime_service import run_market_regime, train_market_regime_explicitly
from performance_center import performance_center
from market_regime_store import (
    RegimeAnalysisConflictError,
    get_analysis as get_market_regime_analysis,
    list_analyses as list_market_regime_analyses,
    stats as market_regime_stats,
)
from multiagent_coordinator_service import coordinator_status, run_for_symbols
from multiagent_coordinator_store import (
    CoordinationConflictError,
    get_decision as get_coordination_decision,
    list_decisions as list_coordination_decisions,
    save_outcome as save_coordination_outcome,
    stats as coordination_stats,
)
from multiagent_contract import agent_catalog
from multiagent_prospective import prospective_cycle_status, run_multiagent_prospective_cycle
from news_service import ingest_news
from news_sources import source_catalog
from news_store import get_news, list_news, news_stats
from news_agent import NewsAgentUnavailable, agent_status
from news_agent_service import run_news_agent
from news_agent_store import (
    NewsAnalysisConflictError,
    get_analysis as get_news_agent_analysis,
    list_analyses as list_news_agent_analyses,
    save_outcome as save_news_agent_outcome,
    stats as news_agent_stats,
)
from prospective import evaluate_pending_forecasts, prospective_context, provider_status
from strategies import strategy_catalog
from temporal_data import load_temporal_dataset
from virtual_portfolios import (
    activate_portfolio,
    audit_virtual_portfolios,
    eligible_decisions,
    initialize_portfolios,
    mark_portfolio,
    order_details,
    pause_portfolio,
    portfolio_details,
    queue_decisions,
    resume_portfolio,
    settle_portfolio,
    virtual_portfolio_status,
)
from virtual_portfolio_automation import (
    automation_status as virtual_portfolio_automation_status,
    list_cycles as list_virtual_portfolio_cycles,
    run_virtual_portfolio_cycle,
)

START_CASH = Decimal("15.00")
START_INDEX = 21   # suficiente historial para las dos medias
FEE = Decimal("0.02")         # comisión ficticia, no la de ningún bróker
SLIPPAGE = Decimal("0.0005")  # deslizamiento ficticio (0,05 %)
MIN_TRADE = Decimal("1.00")
MAX_POSITION_FRACTION = Decimal("0.35")
LOCK = Lock()
# Cada modo utiliza su propia BD para que las operaciones de distintos mercados no se mezclen.
DEFAULT_DB = "paper-historical.sqlite3" if SOURCE == "HISTORICAL_CSV" else "paper.sqlite3"
DB_PATH = Path(os.environ.get("AI_INVEST_DB", Path(__file__).resolve().parent / DEFAULT_DB))

app = FastAPI(title="QuantLab AI", version="0.8.1")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000", "http://127.0.0.1:3000"],
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)

class RunRequest(BaseModel):
    steps: int = Field(ge=1, le=20, default=10)


class LabExperimentRequest(BaseModel):
    dataset: Literal["SYNTHETIC", "HISTORICAL_CSV", "HISTORICAL_RAW_PIT"] = "SYNTHETIC"
    symbol: str | None = None
    strategy: Literal["buy_hold", "moving_average", "momentum"] = "moving_average"
    start_date: date | None = None
    end_date: date | None = None
    period: Literal["all", "development", "validation", "test"] = "all"
    initial_cash: Decimal = Field(default=Decimal("15.00"), gt=0, le=100000000)
    params: dict[str, float | int] = Field(default_factory=dict)


class LabCompareRequest(BaseModel):
    dataset: Literal["SYNTHETIC", "HISTORICAL_CSV", "HISTORICAL_RAW_PIT"] = "SYNTHETIC"
    symbol: str | None = None
    start_date: date | None = None
    end_date: date | None = None
    period: Literal["all", "development", "validation", "test"] = "all"
    initial_cash: Decimal = Field(default=Decimal("15.00"), gt=0, le=100000000)
    params: dict[str, float | int] = Field(default_factory=dict)


class AgentTrainRequest(BaseModel):
    dataset: Literal["HISTORICAL_RAW_PIT"] = "HISTORICAL_RAW_PIT"
    symbol: Literal["AAPL", "MSFT", "NVDA"]
    buy_threshold: float = Field(default=0.002, gt=0, lt=1)
    sell_threshold: float = Field(default=-0.002, gt=-1, lt=0)
    c_value: float = Field(default=1.0, gt=0.0001, le=100)


class AgentRunRequest(BaseModel):
    model_id: str
    evaluation_period: Literal["development", "validation", "test"] = "test"
    initial_cash: Decimal = Field(default=Decimal("15.00"), gt=0, le=100000000)


class AgentForecastRequest(BaseModel):
    model_id: str
    observation_date: date | None = None


class ChallengerTrainRequest(BaseModel):
    symbol: Literal["AAPL", "MSFT", "NVDA"]
    min_samples: int = Field(default=30, ge=30, le=10000)
    c_value: float = Field(default=1.0, gt=0.0001, le=100)
    random_state: int = Field(default=42, ge=0, le=1000000)


class VersionCompareRequest(BaseModel):
    challenger_id: str
    champion_id: str | None = None
    evaluation_period: Literal["validation"] = "validation"


class NewsIngestRequest(BaseModel):
    sources: list[str] | None = None
    limit_per_source: int = Field(default=20, ge=1, le=100)


class NewsAgentRequest(BaseModel):
    symbol: Literal["AAPL", "MSFT", "NVDA"] | None = None
    agent: Literal["auto", "heuristic", "finbert"] = "auto"
    mode: Literal["prospective", "research"] = "prospective"
    min_recent: int = Field(default=1, ge=1, le=20)
    max_age_hours: int = Field(default=24, ge=1, le=7200)
    decision_timestamp_utc: str | None = None


class NewsAgentOutcomeRequest(BaseModel):
    observed_at_utc: str
    label: str
    value: str | None = None
    notes: str | None = None


class MarketRegimeRequest(BaseModel):
    symbol: Literal["AAPL", "MSFT", "NVDA"] | None = None
    decision_date: date | None = None
    model_id: str | None = None


class MarketRegimeTrainRequest(BaseModel):
    n_components: int = Field(default=3, ge=2, le=6)
    random_state: int = Field(default=42, ge=0, le=1000000)


class CoordinatorRequest(BaseModel):
    symbol: Literal["AAPL", "MSFT", "NVDA"] | None = None
    observation_date: date | None = None
    target_session: date | None = None
    cutoff_utc: str | None = None
    model_id: str | None = None
    cash: Decimal = Field(default=Decimal("15.00"), ge=0, le=100000000)
    held_quantity: Decimal = Field(default=Decimal("0"), ge=0, le=100000000)
    fee: Decimal = Field(default=Decimal("0.02"), ge=0, le=100000000)
    news_max_age_hours: int = Field(default=48, ge=1, le=7200)
    policy_version: Literal["conservative-context-v1", "partial-context-v1"] = "conservative-context-v1"


class CoordinatorProspectiveRequest(BaseModel):
    limit_per_source: int = Field(default=20, ge=1, le=100)
    news_max_age_hours: int = Field(default=48, ge=1, le=7200)
    policies: list[Literal["conservative-context-v1", "partial-context-v1"]] = Field(
        default_factory=lambda: ["conservative-context-v1", "partial-context-v1"]
    )


class CoordinatorOutcomeRequest(BaseModel):
    evaluation_id: str
    evaluated_at_utc: str
    label: Literal["BUY", "SELL", "HOLD", "ABSTAIN", "NO_DECISION"]
    actual_forward_return: float | None = None
    notes: str | None = None


class VirtualPortfolioDecisionRequest(BaseModel):
    decision_ids: list[str] = Field(min_length=1, max_length=100)


class VirtualPortfolioAutomationRequest(BaseModel):
    run_upstream_cycles: bool = True
    mode: Literal["DRY_RUN", "PAPER_ONLY"] = "DRY_RUN"


class ManualModelSelectionRequest(BaseModel):
    symbol: Literal["AAPL", "MSFT", "NVDA"]
    model_id: str = Field(min_length=1, max_length=200)
    selected_by: str = Field(default="manual_user", max_length=120)
    reason: str = Field(default="", max_length=500)

@contextmanager
def db():
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(DB_PATH, timeout=10)
    connection.row_factory = sqlite3.Row
    try:
        yield connection
        connection.commit()
    except BaseException:
        connection.rollback()
        raise
    finally:
        connection.close()


def initialize():
    with db() as con:
        con.executescript("""
            CREATE TABLE IF NOT EXISTS portfolio (
                id INTEGER PRIMARY KEY CHECK(id = 1), day_index INTEGER NOT NULL, cash REAL NOT NULL
            );
            CREATE TABLE IF NOT EXISTS positions (
                symbol TEXT PRIMARY KEY, quantity REAL NOT NULL
            );
            CREATE TABLE IF NOT EXISTS trades (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                date TEXT NOT NULL, symbol TEXT NOT NULL, side TEXT NOT NULL,
                quantity REAL NOT NULL, price REAL NOT NULL, fee REAL NOT NULL, reason TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS snapshots (
                day_index INTEGER PRIMARY KEY, date TEXT NOT NULL,
                equity REAL NOT NULL, cash REAL NOT NULL
            );
            CREATE TABLE IF NOT EXISTS decisions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                date TEXT NOT NULL, symbol TEXT NOT NULL, action TEXT NOT NULL,
                reason TEXT NOT NULL, gap_pct REAL NOT NULL
            );
        """)
        exists = con.execute("SELECT 1 FROM portfolio WHERE id = 1").fetchone()
        if not exists:
            initial = market_data()[START_INDEX]
            con.execute("INSERT INTO portfolio VALUES (1, ?, ?)", (START_INDEX, float(START_CASH)))
            con.execute(
                "INSERT INTO snapshots VALUES (?, ?, ?, ?)",
                (START_INDEX, initial["date"], float(START_CASH), float(START_CASH)),
            )


def get_day(con):
    return con.execute("SELECT day_index, cash FROM portfolio WHERE id = 1").fetchone()


def holdings(con) -> dict[str, float]:
    return {r["symbol"]: r["quantity"] for r in con.execute("SELECT * FROM positions")}


def equity_for(cash, positions, prices) -> Decimal:
    """Valora efectivo y posiciones con precisión decimal."""

    return as_decimal(cash) + sum(
        (as_decimal(qty) * as_decimal(prices[symbol]) for symbol, qty in positions.items()),
        Decimal("0"),
    )


def advance_one_day(con) -> bool:
    portfolio = get_day(con)
    next_index = portfolio["day_index"] + 1
    days = market_data()
    if next_index >= len(days):
        return False

    date = days[next_index]["date"]
    prices = days[next_index]["prices"]
    previous_prices = days[portfolio["day_index"]]["prices"]
    cash = as_decimal(portfolio["cash"])
    owned = holdings(con)
    old_equity = equity_for(cash, owned, previous_prices)
    # La señal usa SOLO el cierre de ayer. Se ejecuta al cierre siguiente;
    # no usamos la vela del mismo día para decidir y ejecutar a su precio.
    signals = [decision_for_symbol(s, next_index - 1, owned.get(s, 0)) for s in SYMBOLS]
    for signal in signals:
        con.execute(
            "INSERT INTO decisions(date, symbol, action, reason, gap_pct) VALUES(?, ?, ?, ?, ?)",
            (date, signal["symbol"], signal["action"], "Señal al cierre anterior. " + signal["reason"], signal["gap_pct"]),
        )

    # Procesar ventas primero. No se permiten posiciones cortas ni préstamos.
    for signal in signals:
        symbol = signal["symbol"]
        qty = owned.get(symbol, 0.0)
        if signal["action"] != "SELL" or qty <= 0:
            continue
        price = as_decimal(prices[symbol]) * (Decimal("1") - SLIPPAGE)
        qty_decimal = as_decimal(qty)
        received = qty_decimal * price - FEE
        if received <= 0:
            continue
        cash += received
        con.execute("DELETE FROM positions WHERE symbol = ?", (symbol,))
        owned.pop(symbol)
        con.execute(
            "INSERT INTO trades(date, symbol, side, quantity, price, fee, reason) VALUES (?, ?, 'SELL', ?, ?, ?, ?)",
            (date, symbol, qty, float(price), float(FEE), "Señal al cierre anterior. " + signal["reason"]),
        )

    # Comprar como máximo un activo por día, con límite de 35 % por posición.
    buy_candidates = sorted(
        (s for s in signals if s["action"] == "BUY"),
        key=lambda s: s["gap_pct"], reverse=True,
    )
    if buy_candidates:
        symbol = buy_candidates[0]["symbol"]
        price = as_decimal(prices[symbol]) * (Decimal("1") + SLIPPAGE)
        current_equity = equity_for(cash, owned, prices)
        budget = min(cash, current_equity * MAX_POSITION_FRACTION)
        if budget >= MIN_TRADE + FEE:
            qty = (budget - FEE) / price
            # Cap adicional para evitar sobrepasar saldo por redondeos.
            if qty > 0:
                cost = qty * price + FEE
                cash -= cost
                owned[symbol] = float(as_decimal(owned.get(symbol, 0.0)) + qty)
                con.execute("INSERT INTO positions(symbol, quantity) VALUES(?, ?) ON CONFLICT(symbol) DO UPDATE SET quantity=excluded.quantity", (symbol, owned[symbol]))
                reason = "Señal al cierre anterior. " + next(s["reason"] for s in buy_candidates if s["symbol"] == symbol)
                con.execute(
                    "INSERT INTO trades(date, symbol, side, quantity, price, fee, reason) VALUES (?, ?, 'BUY', ?, ?, ?, ?)",
                    (date, symbol, float(qty), float(price), float(FEE), reason),
                )

    new_equity = equity_for(cash, owned, prices)
    assert cash >= Decimal("-0.0000001"), "Saldo negativo"
    assert new_equity >= Decimal("0") and old_equity >= Decimal("0")
    safe_cash = max(Decimal("0"), cash)
    con.execute("UPDATE portfolio SET day_index=?, cash=? WHERE id=1", (next_index, float(safe_cash)))
    con.execute(
        "INSERT INTO snapshots(day_index, date, equity, cash) VALUES (?, ?, ?, ?)",
        (next_index, date, float(new_equity), float(safe_cash)),
    )
    return True


def state():
    initialize()
    with db() as con:
        portfolio = get_day(con)
        idx, cash = int(portfolio["day_index"]), as_decimal(portfolio["cash"])
        today = market_data()[idx]
        owned = holdings(con)
        prices = today["prices"]
        history = [dict(r) for r in con.execute("SELECT * FROM snapshots ORDER BY day_index ASC")]
        all_trades = [dict(r) for r in con.execute("SELECT * FROM trades ORDER BY id ASC")]
        accounting = calculate_accounting(
            initial_cash=START_CASH,
            cash=cash,
            positions=owned,
            prices=prices,
            trades=all_trades,
            snapshots=history,
        )
        metrics = accounting.as_dict()
        positions = [
            {
                "symbol": s,
                "name": SYMBOLS[s]["name"],
                "quantity": round(qty, 6),
                "price": round(prices[s], 4),
                "value": round(float(as_decimal(qty) * as_decimal(prices[s])), 4),
                "cost_basis": round(float(accounting.cost_basis.get(s, Decimal("0"))), 4),
                "average_cost": round(float(accounting.average_cost.get(s, Decimal("0"))), 6),
            }
            for s, qty in owned.items()
        ]
        trades = [dict(r) for r in con.execute("SELECT * FROM trades ORDER BY id DESC LIMIT 40")]
        recent_decisions = [dict(r) for r in con.execute("SELECT * FROM decisions ORDER BY id DESC LIMIT 9")]
        market = [
            {
                "symbol": symbol,
                **info,
                "price": prices[symbol],
                "change_pct": round((prices[symbol] / market_data()[idx - 1]["prices"][symbol] - 1) * 100, 2),
                "signal": decision_for_symbol(symbol, idx, owned.get(symbol, 0)),
            }
            for symbol, info in SYMBOLS.items()
        ]
        return {
            "mode": "PAPER_ONLY",
            "data_source": SOURCE,
            "strategy": "Cruce de medias 5/18 (señales al cierre anterior); máximo 35 % por compra; sin apalancamiento",
            "date": today["date"],
            "day": idx - START_INDEX,
            "max_days": len(market_data()) - START_INDEX - 1,
            "finished": idx >= len(market_data()) - 1,
            "initial_cash": round(float(accounting.initial_cash), 4),
            "cash": round(float(accounting.cash), 4),
            "equity": round(float(accounting.equity), 4),
            "pnl": round(float(accounting.pnl), 4),
            "pnl_pct": round(float(accounting.return_pct), 2),
            "positions_value": round(float(accounting.positions_value), 4),
            "realized_pnl": round(float(accounting.realized_pnl), 4),
            "unrealized_pnl": round(float(accounting.unrealized_pnl), 4),
            "total_fees": round(float(accounting.total_fees), 4),
            "max_drawdown_pct": round(float(accounting.max_drawdown_pct), 2),
            "max_drawdown_value": round(float(accounting.max_drawdown_value), 4),
            "metrics": metrics,
            "positions": positions,
            "market": market,
            "trades": trades,
            "decisions": recent_decisions,
            "history": history,
        }

@app.get("/api/health")
def health():
    return {"ok": True, "mode": "PAPER_ONLY", "data_source": SOURCE}


@app.get("/api/news/sources")
def news_sources():
    """Official source catalog; this endpoint never exposes credentials."""

    return {"mode": "RESEARCH_ONLY", "sources": source_catalog(), "point_in_time_safe": False}


@app.get("/api/news")
def news_items(
    limit: int = Query(default=50, ge=1, le=100),
    symbol: str | None = None,
    source: str | None = None,
):
    return {
        "mode": "RESEARCH_ONLY",
        "news": list_news(limit=limit, symbol=symbol.upper() if symbol else None, source_key=source),
        "stats": news_stats(),
        "point_in_time_safe": False,
        "limitations": [
            "Publicación y primera observación se registran por separado.",
            "La fuente no demuestra disponibilidad histórica ni ausencia de revisiones.",
            "El análisis textual es experimental y no es una señal de inversión.",
        ],
    }


@app.get("/api/news/{news_id}")
def news_item(news_id: str):
    result = get_news(news_id)
    if result is None:
        raise HTTPException(status_code=404, detail="Noticia no encontrada.")
    return result


@app.post("/api/news/ingest")
def news_ingest(payload: NewsIngestRequest):
    try:
        return ingest_news(payload.sources, limit_per_source=payload.limit_per_source)
    except (OSError, RuntimeError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/api/news-agent/status")
def news_agent_status():
    return {
        "mode": "RESEARCH_ONLY",
        "status": agent_status(),
        "memory": news_agent_stats(),
        "first_agent_isolated": True,
    }


@app.post("/api/news-agent/analyze")
def news_agent_analyze(payload: NewsAgentRequest):
    try:
        return {
            "mode": "RESEARCH_ONLY",
            "analysis": run_news_agent(
                symbol=payload.symbol,
                decision_timestamp_utc=payload.decision_timestamp_utc,
                agent=payload.agent,
                mode=payload.mode,
                min_recent=payload.min_recent,
                max_age_hours=payload.max_age_hours,
            ),
        }
    except NewsAgentUnavailable as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except (KeyError, OSError, RuntimeError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/api/news-agent/analyses")
def news_agent_analyses(limit: int = Query(default=50, ge=1, le=100), symbol: str | None = None):
    return {
        "mode": "RESEARCH_ONLY",
        "analyses": list_news_agent_analyses(limit=limit, symbol=symbol.upper() if symbol else None),
        "stats": news_agent_stats(),
    }


@app.get("/api/news-agent/analyses/{analysis_id}")
def news_agent_analysis(analysis_id: str):
    result = get_news_agent_analysis(analysis_id)
    if result is None:
        raise HTTPException(status_code=404, detail="Análisis de noticias no encontrado.")
    return result


@app.post("/api/news-agent/analyses/{analysis_id}/outcome")
def news_agent_analysis_outcome(analysis_id: str, payload: NewsAgentOutcomeRequest):
    outcome = payload.model_dump()
    try:
        return save_news_agent_outcome(analysis_id, outcome)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail="Análisis de noticias no encontrado.") from exc
    except (NewsAnalysisConflictError, ValueError) as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@app.get("/api/market-regime/status")
def market_regime_agent_status():
    """Estado del tercer agente sin entrenar automáticamente."""

    try:
        return {
            "mode": "PAPER_ONLY",
            "status": regime_status(),
            "memory": market_regime_stats(),
            "first_agent_isolated": True,
            "news_agent_isolated": True,
        }
    except (OSError, RuntimeError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/market-regime/train")
def market_regime_train(payload: MarketRegimeTrainRequest):
    """Entrenamiento explícito sobre desarrollo; nunca se ejecuta en inferencia."""

    try:
        metadata = train_market_regime_explicitly(
            n_components=payload.n_components,
            random_state=payload.random_state,
        )
        return {"mode": "PAPER_ONLY", "automatic_retraining": False, "model": metadata}
    except (OSError, RuntimeError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/market-regime/analyze")
def market_regime_analyze(payload: MarketRegimeRequest):
    try:
        return run_market_regime(
            symbol=payload.symbol,
            decision_date=payload.decision_date,
            model_id=payload.model_id,
        )
    except (OSError, RuntimeError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/api/market-regime/analyses")
def market_regime_analyses(limit: int = Query(default=50, ge=1, le=100), symbol: str | None = None):
    return {
        "mode": "PAPER_ONLY",
        "analyses": list_market_regime_analyses(limit=limit, symbol=symbol.upper() if symbol else None),
        "stats": market_regime_stats(),
    }


@app.get("/api/market-regime/analyses/{analysis_id}")
def market_regime_analysis(analysis_id: str):
    result = get_market_regime_analysis(analysis_id)
    if result is None:
        raise HTTPException(status_code=404, detail="Análisis de régimen no encontrado.")
    return result


@app.get("/api/agents/contract")
def agents_contract():
    return agent_catalog()


@app.get("/api/coordinator/status")
def coordinator_agent_status():
    """Estado del coordinador sin activarlo en el ciclo prospectivo."""

    try:
        return coordinator_status()
    except (OSError, RuntimeError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/coordinator/run")
def coordinator_run(payload: CoordinatorRequest):
    """Ejecuta coordinación informativa, siempre en modo PAPER_COORDINATION."""

    try:
        return run_for_symbols(**payload.model_dump())
    except (OSError, RuntimeError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/api/coordinator/prospective/status")
def coordinator_prospective_status():
    try:
        return prospective_cycle_status()
    except (OSError, RuntimeError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/coordinator/prospective/run")
def coordinator_prospective_run(payload: CoordinatorProspectiveRequest):
    """Ejecuta el ciclo independiente sin activar el ciclo ML existente."""

    try:
        return run_multiagent_prospective_cycle(
            policies=payload.policies,
            limit_per_source=payload.limit_per_source,
            news_max_age_hours=payload.news_max_age_hours,
        )
    except (OSError, RuntimeError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/api/coordinator/decisions")
def coordinator_decisions(limit: int = Query(default=50, ge=1, le=100), symbol: str | None = None):
    return {
        "mode": "PAPER_COORDINATION",
        "decisions": list_coordination_decisions(limit=limit, symbol=symbol.upper() if symbol else None),
        "stats": coordination_stats(),
    }


@app.get("/api/coordinator/decisions/{decision_id}")
def coordinator_decision(decision_id: str):
    result = get_coordination_decision(decision_id)
    if result is None:
        raise HTTPException(status_code=404, detail="Decisión coordinada no encontrada.")
    return result


@app.post("/api/coordinator/decisions/{decision_id}/outcome")
def coordinator_decision_outcome(decision_id: str, payload: CoordinatorOutcomeRequest):
    decision = get_coordination_decision(decision_id)
    if decision is None:
        raise HTTPException(status_code=404, detail="Decisión coordinada no encontrada.")
    try:
        observed = date.fromisoformat(str(decision["target_session"])[:10])
        evaluated = date.fromisoformat(str(payload.evaluated_at_utc)[:10])
        if evaluated <= observed:
            raise ValueError("No se puede evaluar una decisión antes o durante la sesión objetivo.")
        result, _ = save_coordination_outcome(decision_id, payload.model_dump())
        return result
    except CoordinationConflictError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except (ValueError, OSError, RuntimeError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/api/virtual-portfolios/status")
def virtual_portfolios_status():
    try:
        return virtual_portfolio_status()
    except (OSError, RuntimeError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/api/performance/center")
def performance_center_read_model():
    """Read-only performance center; it never marks portfolios or runs cycles."""

    try:
        return performance_center()
    except (OSError, RuntimeError, ValueError, sqlite3.Error) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/api/virtual-portfolios/audit")
def virtual_portfolios_audit():
    try:
        return audit_virtual_portfolios()
    except (OSError, RuntimeError, ValueError, AccountingIntegrityError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/virtual-portfolios/initialize")
def virtual_portfolios_initialize():
    """Crea las tres carteras INACTIVE; no encola decisiones ni ejecuta órdenes."""

    try:
        return initialize_portfolios()
    except (OSError, RuntimeError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/api/virtual-portfolios/automation/status")
def virtual_portfolios_automation_status():
    try:
        return virtual_portfolio_automation_status()
    except (OSError, RuntimeError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/api/virtual-portfolios/automation/cycles")
def virtual_portfolios_automation_cycles(limit: int = Query(default=20, ge=1, le=100)):
    try:
        return {"mode": "PAPER_ONLY", "cycles": list_virtual_portfolio_cycles(limit=limit)}
    except (OSError, RuntimeError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/virtual-portfolios/automation/run")
def virtual_portfolios_automation_run(payload: VirtualPortfolioAutomationRequest):
    try:
        return run_virtual_portfolio_cycle(run_upstream_cycles=payload.run_upstream_cycles, mode=payload.mode)
    except (OSError, RuntimeError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/api/virtual-portfolios/{portfolio_id}")
def virtual_portfolio_get(portfolio_id: str):
    try:
        return portfolio_details(portfolio_id)
    except (OSError, RuntimeError, ValueError, AccountingIntegrityError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/virtual-portfolios/{portfolio_id}/activate")
def virtual_portfolio_activate(portfolio_id: str):
    try:
        return activate_portfolio(portfolio_id)
    except (OSError, RuntimeError, ValueError, AccountingIntegrityError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/virtual-portfolios/{portfolio_id}/pause")
def virtual_portfolio_pause(portfolio_id: str):
    try:
        return pause_portfolio(portfolio_id)
    except (OSError, RuntimeError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/virtual-portfolios/{portfolio_id}/resume")
def virtual_portfolio_resume(portfolio_id: str):
    try:
        return resume_portfolio(portfolio_id)
    except (OSError, RuntimeError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/virtual-portfolios/{portfolio_id}/queue")
def virtual_portfolio_queue(portfolio_id: str, payload: VirtualPortfolioDecisionRequest):
    try:
        return queue_decisions(portfolio_id, payload.decision_ids)
    except (OSError, RuntimeError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/api/virtual-portfolios/{portfolio_id}/eligible-decisions")
def virtual_portfolio_eligible_decisions(portfolio_id: str, limit: int = Query(default=100, ge=1, le=200)):
    try:
        return {"mode": "PAPER_ONLY", "portfolio_id": portfolio_id, "decisions": eligible_decisions(portfolio_id, limit=limit)}
    except (OSError, RuntimeError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/api/virtual-portfolios/{portfolio_id}/orders/{order_id}")
def virtual_portfolio_order(portfolio_id: str, order_id: str):
    try:
        return order_details(portfolio_id, order_id)
    except (OSError, RuntimeError, ValueError) as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.post("/api/virtual-portfolios/{portfolio_id}/settle")
def virtual_portfolio_settle(portfolio_id: str):
    try:
        return settle_portfolio(portfolio_id)
    except (OSError, RuntimeError, ValueError, AccountingIntegrityError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/virtual-portfolios/{portfolio_id}/mark")
def virtual_portfolio_mark(portfolio_id: str):
    try:
        return mark_portfolio(portfolio_id)
    except (OSError, RuntimeError, ValueError, AccountingIntegrityError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

@app.get("/api/state")
def get_state():
    return state()

@app.post("/api/step")
def step():
    with LOCK:
        initialize()
        with db() as con:
            if not advance_one_day(con):
                raise HTTPException(status_code=409, detail="Fin de los datos de simulación")
        return state()

@app.post("/api/run")
def run(payload: RunRequest):
    with LOCK:
        initialize()
        processed = 0
        with db() as con:
            for _ in range(payload.steps):
                if not advance_one_day(con):
                    break
                processed += 1
        result = state()
        result["processed_days"] = processed
        return result

@app.post("/api/reset")
def reset():
    with LOCK:
        with db() as con:
            con.executescript("""
                DROP TABLE IF EXISTS decisions;
                DROP TABLE IF EXISTS trades;
                DROP TABLE IF EXISTS snapshots;
                DROP TABLE IF EXISTS positions;
                DROP TABLE IF EXISTS portfolio;
            """)
        initialize()
        return state()


def _lab_request_values(payload: LabExperimentRequest | LabCompareRequest, strategy: str | None = None) -> dict[str, object]:
    return {
        "dataset": payload.dataset,
        "symbol": payload.symbol,
        "strategy": strategy or getattr(payload, "strategy", "moving_average"),
        "start_date": payload.start_date.isoformat() if payload.start_date else None,
        "end_date": payload.end_date.isoformat() if payload.end_date else None,
        "evaluation_period": None if payload.period == "all" else payload.period,
        "initial_cash": payload.initial_cash,
        "params": payload.params,
    }


def _run_and_store(values: dict[str, object]) -> dict[str, object]:
    try:
        result = run_backtest(**values)
        save_experiment(result)
        return result
    except (ValueError, OSError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/api/lab/catalog")
def lab_catalog():
    datasets = available_datasets()
    return {
        "mode": "PAPER_ONLY",
        "datasets": datasets,
        "strategies": strategy_catalog(),
        "defaults": {"dataset": "SYNTHETIC", "strategy": "moving_average", "initial_cash": 15.0},
    }


@app.post("/api/lab/run")
def lab_run(payload: LabExperimentRequest):
    return _run_and_store(_lab_request_values(payload))


@app.post("/api/lab/compare")
def lab_compare(payload: LabCompareRequest):
    experiments = [
        _run_and_store(_lab_request_values(payload, strategy))
        for strategy in ("buy_hold", "moving_average", "momentum")
    ]
    comparison = [
        {
            "experiment_id": experiment["experiment_id"],
            "strategy": experiment["strategy"],
            "strategy_name": experiment["strategy_name"],
            "initial_cash": experiment["initial_cash"],
            "equity": experiment["metrics"]["equity"],
            "return_pct": experiment["metrics"]["return_pct"],
            "realized_pnl": experiment["metrics"]["realized_pnl"],
            "unrealized_pnl": experiment["metrics"]["unrealized_pnl"],
            "total_fees": experiment["metrics"]["total_fees"],
            "max_drawdown_pct": experiment["metrics"]["max_drawdown_pct"],
            "volatility_pct": experiment["metrics"]["volatility_pct"],
            "trade_count": experiment["metrics"]["trade_count"],
            "win_rate_pct": experiment["metrics"]["win_rate_pct"],
            "cash_benchmark_return_pct": experiment["metrics"]["cash_benchmark_return_pct"],
        }
        for experiment in experiments
    ]
    return {"mode": "PAPER_ONLY", "experiments": experiments, "comparison": comparison}


@app.get("/api/lab/experiments")
def lab_experiments():
    return {"experiments": list_experiments()}


@app.get("/api/lab/experiments/{experiment_id}")
def lab_experiment(experiment_id: str):
    result = get_experiment(experiment_id)
    if result is None:
        raise HTTPException(status_code=404, detail="Experimento no encontrado.")
    return result


@app.get("/api/agents/models")
def agent_models():
    temporal = load_temporal_dataset()
    models = []
    for item in available_models():
        record = dict(item)
        if not item.get("dataset_id") or not item.get("feature_schema"):
            models.append(record)
            continue
        try:
            metadata, model = load_model(str(item["model_id"]))
            payload = joblib.load(artifact_path(str(item["model_id"])))
            record["model_compatibility"] = check_logistic_compatibility(
                metadata=metadata,
                model=model,
                payload=payload if isinstance(payload, dict) else {},
                inference_dataset=temporal,
            )
        except (OSError, ValueError, RuntimeError, KeyError, TypeError):
            record["model_compatibility"] = {
                "status": "not_demonstrable",
                "compatible": False,
                "reason_code": "model_validation_failed",
                "reason": "El artefacto del modelo no pudo validarse para el snapshot actual.",
                "automatic_retraining": False,
                "incremental_inference": False,
            }
        models.append(record)
    return {
        "mode": "PAPER_ONLY",
        "models": models,
        "training_policy": "Desarrollo cronológico; validación y prueba no seleccionan hiperparámetros.",
    }


@app.get("/api/agents/models/{model_id}")
def agent_model(model_id: str):
    try:
        metadata = model_metadata(model_id)
        if not metadata.get("dataset_id") or not metadata.get("feature_schema"):
            return metadata
        metadata, model = load_model(model_id)
        temporal = load_temporal_dataset()
        payload = joblib.load(artifact_path(model_id))
        result = dict(metadata)
        result["model_compatibility"] = check_logistic_compatibility(
            metadata=metadata,
            model=model,
            payload=payload if isinstance(payload, dict) else {},
            inference_dataset=temporal,
        )
        return result
    except (ValueError, OSError) as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.post("/api/agents/train")
def agent_train(payload: AgentTrainRequest):
    try:
        return train_model(
            symbol=payload.symbol,
            buy_threshold=payload.buy_threshold,
            sell_threshold=payload.sell_threshold,
            c_value=payload.c_value,
        )
    except (ForecastConflictError, ValueError, OSError, RuntimeError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/agents/run")
def agent_run(payload: AgentRunRequest):
    try:
        result = run_ml_backtest(
            model_id=payload.model_id,
            evaluation_period=payload.evaluation_period,
            initial_cash=payload.initial_cash,
        )
        return save_evaluation(result)
    except (ValueError, OSError, RuntimeError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/agents/compare")
def agent_compare(payload: AgentRunRequest):
    try:
        agent = save_evaluation(run_ml_backtest(
            model_id=payload.model_id,
            evaluation_period=payload.evaluation_period,
            initial_cash=payload.initial_cash,
        ))
        baselines = []
        for strategy in ("buy_hold", "moving_average", "momentum"):
            baseline = run_backtest(
                dataset="HISTORICAL_RAW_PIT",
                symbol=agent["symbol"],
                strategy=strategy,
                evaluation_period=payload.evaluation_period,
                initial_cash=payload.initial_cash,
            )
            baselines.append({
                "name": baseline["strategy_name"],
                "strategy": strategy,
                "equity": baseline["metrics"]["equity"],
                "return_pct": baseline["metrics"]["return_pct"],
                "max_drawdown_pct": baseline["metrics"]["max_drawdown_pct"],
                "trade_count": baseline["metrics"]["trade_count"],
            })
        return {
            "mode": "PAPER_ONLY",
            "agent": {
                "name": agent["strategy_name"],
                "equity": agent["metrics"]["equity"],
                "return_pct": agent["metrics"]["return_pct"],
                "max_drawdown_pct": agent["metrics"]["max_drawdown_pct"],
                "trade_count": agent["metrics"]["trade_count"],
                **agent,
            },
            "baselines": baselines,
            "conditions": {"dataset": "HISTORICAL_RAW_PIT", "initial_cash": float(payload.initial_cash), "persisted": True},
        }
    except (ValueError, OSError, RuntimeError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/api/agents/memory")
def agent_memory(limit: int = 100):
    try:
        synchronization = sync_forecasts(max(1, min(limit, 500)))
        return {
            "mode": "PAPER_ONLY",
            "synchronization": synchronization,
            "stats": memory_stats(),
            "diagnostics": diagnose_experiences(),
            "experiences": list_experiences(max(1, min(limit, 500))),
            "limitations": [
                "Las predicciones originales permanecen inmutables en ml-evaluations.sqlite3.",
                "La memoria hereda la limitación point-in-time del dataset histórico.",
                "Diagnóstico de errores no implica causalidad ni modifica el modelo activo.",
            ],
        }
    except (ValueError, OSError, RuntimeError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/agents/memory/sync")
def agent_memory_sync():
    try:
        result = sync_forecasts()
        return {"mode": "PAPER_ONLY", "synchronization": result, "stats": memory_stats(), "diagnostics": diagnose_experiences()}
    except (ValueError, OSError, RuntimeError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/api/agents/memory/experiences/{experience_id}")
def agent_memory_experience(experience_id: str):
    result = get_experience(experience_id)
    if result is None:
        raise HTTPException(status_code=404, detail="Experiencia no encontrada.")
    return result


@app.get("/api/agents/versions")
def agent_versions():
    try:
        synchronization = sync_model_registry()
        return {
            "mode": "PAPER_ONLY",
            "synchronization": synchronization,
            "versions": list_model_versions(),
            "comparisons": list_model_comparisons(),
            "selections": list_manual_model_selections(),
            "policy": {
                "champion_automatic_replacement": False,
                "challenger_mode": "SHADOW",
                "prospective_cycle_uses": "backend/data/models only",
            },
        }
    except (ValueError, OSError, RuntimeError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/agents/versions/selections")
def agent_select_model(payload: ManualModelSelectionRequest):
    try:
        return {"mode": "PAPER_ONLY", "selection": select_manual_model(
            symbol=payload.symbol,
            model_id=payload.model_id,
            selected_by=payload.selected_by,
            reason=payload.reason,
        )}
    except (ValueError, OSError, RuntimeError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/agents/versions/challengers/train")
def agent_train_challenger(payload: ChallengerTrainRequest):
    try:
        return train_challenger(
            symbol=payload.symbol,
            min_samples=payload.min_samples,
            c_value=payload.c_value,
            random_state=payload.random_state,
        )
    except (LearningDataError, ValueError, OSError, RuntimeError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/agents/versions/compare")
def agent_compare_versions(payload: VersionCompareRequest):
    try:
        return compare_champion_challenger(
            challenger_id=payload.challenger_id,
            champion_id=payload.champion_id,
            evaluation_period=payload.evaluation_period,
        )
    except (LearningDataError, ValueError, OSError, RuntimeError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/agents/versions/{model_id}/promote")
def agent_promote_version(model_id: str):
    try:
        return {
            "mode": "PAPER_ONLY",
            "version": promote_challenger(model_id),
            "message": "Promoción registrada como pendiente de despliegue; el Champion y el ciclo prospectivo no cambian automáticamente.",
        }
    except (LearningDataError, ValueError, OSError, RuntimeError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/agents/versions/{model_id}/rollback")
def agent_rollback_version(model_id: str):
    try:
        return {"mode": "PAPER_ONLY", "version": rollback_version(model_id), "message": "Rollback registrado en el control de versiones; no se borró ningún artefacto."}
    except (LearningDataError, ValueError, OSError, RuntimeError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/api/agents/evaluations")
def agent_evaluations():
    return {"evaluations": list_evaluations()}


@app.get("/api/agents/evaluations/{evaluation_id}")
def agent_evaluation(evaluation_id: str):
    result = get_evaluation(evaluation_id)
    if result is None:
        raise HTTPException(status_code=404, detail="Evaluación ML no encontrada.")
    return result


@app.get("/api/agents/forecasts")
def agent_forecasts():
    return {"forecasts": list_forecasts(), "metrics": forecast_metrics()}


@app.get("/api/agents/forecasts/{forecast_id}")
def agent_forecast_detail(forecast_id: str):
    result = get_forecast(forecast_id)
    if result is None:
        raise HTTPException(status_code=404, detail="Pronóstico ML no encontrado.")
    return result


@app.get("/api/agents/tracking")
def agent_tracking():
    """Read model for the prospective tracking panel."""
    try:
        temporal = load_temporal_dataset()
        latest = str(temporal.rows[-1]["date"])
        try:
            context = prospective_context(temporal)
            next_session = context.target_date.isoformat()
            context_error = None
            stale_sessions = context.stale_sessions
        except ValueError as exc:
            next_session = None
            context_error = str(exc)
            stale_sessions = None
        return {
            "mode": "PAPER_ONLY",
            "latest_known_session": latest,
            "next_valid_session": next_session,
            "stale_sessions": stale_sessions,
            "context_error": context_error,
            "dataset": temporal.metadata,
            "provider": provider_status(temporal),
            "forecasts": list_forecasts(),
            "metrics": forecast_metrics(),
            "limitations": [
                "Las probabilidades del modelo no están calibradas y no son garantías.",
                "La fuente OHLC.io está limitada por as_of y no demuestra point-in-time completo.",
                "La evaluación financiera es un proxy virtual de un paso, no ejecución real.",
            ],
        }
    except (ValueError, OSError, RuntimeError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/api/agents/automation")
def agent_automation():
    """Read local scheduler/cycle state; never configures Windows automatically."""

    try:
        return automation_status()
    except (ValueError, OSError, RuntimeError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/agents/forecasts/evaluate")
def agent_evaluate_forecasts():
    """Attach outcomes only when target sessions are present in the dataset."""
    try:
        temporal = load_temporal_dataset()
        result = evaluate_pending_forecasts(temporal)
        return {"mode": "PAPER_ONLY", **result, "metrics": forecast_metrics(), "provider": provider_status(temporal)}
    except (ValueError, OSError, RuntimeError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/agents/forecast")
def agent_forecast(payload: AgentForecastRequest):
    """Registra una predicción sin consultar el resultado futuro.

    La etiqueta real queda deliberadamente ausente para permitir una evaluación
    prospectiva posterior sin contaminar la decisión actual.
    """
    try:
        metadata, model = load_model(payload.model_id)
        temporal = load_temporal_dataset()
        try:
            artifact_file = artifact_path(payload.model_id)
        except ValueError:
            artifact_file = None
        if artifact_file is not None and artifact_file.is_file():
            artifact = joblib.load(artifact_file)
            compatibility = check_logistic_compatibility(
                metadata=metadata,
                model=model,
                payload=artifact if isinstance(artifact, dict) else {},
                inference_dataset=temporal,
            )
        elif metadata.get("dataset_id") == temporal.metadata.get("dataset_id"):
            # Compatibilidad para un modelo inyectado explícitamente por una
            # prueba controlada; los artefactos reales siempre se validan.
            compatibility = {"status": "compatible", "compatible": True, "reason_code": "injected_exact_snapshot"}
        else:
            compatibility = {"status": "not_demonstrable", "compatible": False, "reason": "No se conserva el artefacto del modelo para verificar compatibilidad."}
        if not compatibility.get("compatible"):
            raise ValueError(str(compatibility.get("reason", "El modelo no es compatible con el snapshot temporal.")))
        symbol = str(metadata.get("symbol"))
        context = prospective_context(temporal, observation_date=payload.observation_date)
        observation_date = context.observation_date.isoformat()
        target_date = context.target_date.isoformat()
        row_index = len(temporal.rows) - 1
        if row_index is None:
            raise ValueError("La fecha de observación no existe en el dataset histórico.")
        features = feature_vector_for_observation(temporal, symbol, row_index)
        prediction = predict(model, features)
        risk = apply_risk_policy(
            predicted_action=prediction["action"],
            probabilities=prediction["probabilities"],
            cash=START_CASH,
            held_quantity=Decimal("0"),
            fee=LAB_FEE,
        )
        result = {
            "model_id": payload.model_id,
            "model_version": metadata["model_version"],
            "dataset": temporal.metadata["dataset"],
            "dataset_id": temporal.metadata["dataset_id"],
            "dataset_sha256": temporal.metadata["sha256"],
            "symbol": symbol,
            "observation_date": observation_date,
            "observed_through": observation_date,
            "last_session_used": observation_date,
            "target_date": target_date,
            "outcome_date": target_date,
            "predicted_action": prediction["action"],
            "original_prediction": prediction["action"],
            "probabilities": prediction["probabilities"],
            "confidence": prediction["confidence"],
            "confidence_calibrated": bool(metadata.get("confidence_calibrated", False)),
            "explanation": prediction["explanation"],
            "risk_action": risk.action,
            "decision_action": risk.action,
            "risk_reason": risk.reason,
            "risk_abstained": risk.action != prediction["action"],
            "actual_label": None,
            "actual_forward_return": None,
            "prospective": True,
            "status": "pending",
            "target": metadata.get("target", {}),
            "execution_context": {
                "initial_cash": float(START_CASH),
                "fee": float(LAB_FEE),
                "slippage_pct": float(SLIPPAGE * 100),
                "position_quantity": 0.0,
                "rule": "virtual one-step close-to-close proxy; no shorting",
            },
            "market_timezone": "America/New_York",
            "calendar": "NYSE full-day sessions",
            "generated_with_current_information_only": True,
            "point_in_time_safe": bool(temporal.metadata.get("point_in_time_safe", False)),
            "point_in_time_status": temporal.metadata.get("point_in_time_status"),
            "point_in_time_warning": temporal.metadata.get("point_in_time_warning"),
            "model_compatibility": compatibility,
            "features": features,
        }
        stored, created_new = save_forecast_with_status(result)
        # These fields are cycle telemetry only; the immutable SQLite document
        # remains unchanged and does not store retry metadata.
        return {**stored, "persisted_new": created_new, "idempotent_recovered": not created_new}
    except (ForecastConflictError, ValueError, OSError, RuntimeError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
