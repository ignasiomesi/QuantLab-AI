"""Prospective forecast lifecycle and one-step virtual outcome evaluation."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, time, timedelta, timezone
from decimal import Decimal
import os
from typing import Any
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from backtest import LAB_FEE, LAB_SLIPPAGE
from market_calendar import is_nyse_session, next_nyse_session, sessions_between
from ml_evaluation_store import evaluate_forecast, list_forecasts
from ml_features import build_feature_samples
from temporal_data import TemporalDataset


DEFAULT_MAX_STALE_SESSIONS = 2


class ProspectiveContextError(ValueError):
    """The available data cannot support a new prospective prediction."""


@dataclass(frozen=True)
class ProspectiveContext:
    observation_date: date
    target_date: date
    stale_sessions: int
    current_new_york_date: date


def current_new_york_date() -> date:
    return current_new_york_datetime().date()


def current_new_york_datetime() -> datetime:
    now_utc = datetime.now(timezone.utc)
    try:
        return now_utc.astimezone(ZoneInfo("America/New_York"))
    except ZoneInfoNotFoundError:
        # Some Windows Python distributions omit tzdata. These are the US
        # equity DST transition rules (07:00 UTC in March, 06:00 UTC in Nov).
        start = _nth_sunday(now_utc.year, 3, 2).replace(hour=7, tzinfo=timezone.utc)
        end = _nth_sunday(now_utc.year, 11, 1).replace(hour=6, tzinfo=timezone.utc)
        offset = timedelta(hours=-4 if start <= now_utc < end else -5)
        return now_utc + offset


def _nth_sunday(year: int, month: int, n: int) -> datetime:
    current = datetime(year, month, 1)
    days = (6 - current.weekday()) % 7 + (n - 1) * 7
    return current + timedelta(days=days)


def latest_session(dataset: TemporalDataset) -> date:
    if not dataset.rows:
        raise ProspectiveContextError("El dataset no contiene sesiones.")
    return date.fromisoformat(str(dataset.rows[-1]["date"]))


def prospective_context(
    dataset: TemporalDataset,
    *,
    observation_date: date | None = None,
    now_date: date | None = None,
    max_stale_sessions: int = DEFAULT_MAX_STALE_SESSIONS,
) -> ProspectiveContext:
    """Validate that only the latest known close can generate a new forecast."""

    observed = latest_session(dataset)
    requested = observation_date or observed
    if requested != observed:
        raise ProspectiveContextError(
            "Solo se puede pronosticar desde la última sesión conocida; las sesiones anteriores ya tienen resultado conocido."
        )
    if not is_nyse_session(observed):
        raise ProspectiveContextError("La última observación no corresponde a una sesión NYSE válida.")
    target = next_nyse_session(observed)
    if any(str(row["date"]) == target.isoformat() for row in dataset.rows):
        raise ProspectiveContextError("La sesión objetivo ya existe en el dataset; no se registrará como prospectiva.")
    now_local = current_new_york_datetime()
    current = now_date or now_local.date()
    target_is_today_before_open = target == current and now_date is None and now_local.time() < time(9, 30)
    if target < current or (target == current and not target_is_today_before_open):
        raise ProspectiveContextError(
            "La sesión objetivo ya transcurrió o está abierta según America/New_York; actualiza el dataset antes de pronosticar."
        )
    stale = sessions_between(observed, current)
    if stale > max_stale_sessions:
        raise ProspectiveContextError(
            f"Datos históricos obsoletos: faltan al menos {stale} sesiones NYSE desde {observed.isoformat()}."
        )
    return ProspectiveContext(observed, target, stale, current)


def provider_status(dataset: TemporalDataset) -> dict[str, Any]:
    """Expose safe refresh state without ever returning the API key."""

    configured = bool(os.environ.get("OHLC_API_KEY"))
    return {
        "provider": dataset.metadata.get("provider", "OHLC.io"),
        "configured": configured,
        "automatic_refresh": False,
        "refresh_mode": "manual_versioned_import",
        "message": (
            "Use scripts/import_ohlc_point_in_time.py to request a new immutable package; "
            "HTTP 401/403/429 and network failures are surfaced without fallback data."
        ),
    }


def _row(dataset: TemporalDataset, day: str) -> dict[str, object]:
    for item in dataset.rows:
        if str(item["date"]) == day:
            return item
    raise ValueError(f"No existe la sesión {day} en el dataset de evaluación.")


def _virtual_one_step_result(
    dataset: TemporalDataset,
    *,
    symbol: str,
    observation_date: str,
    target_date: str,
    action: str,
    initial_cash: Decimal = Decimal("15.00"),
) -> dict[str, Any]:
    """A transparent one-step paper result using close-to-close raw prices.

    Entry and exit are marked at the two daily closes with slippage and one fee
    per side. Corporate splits change quantity; cash dividends are only added
    when their pay date is on or before the target session.
    """

    start_price = Decimal(str(_row(dataset, observation_date)["prices"][symbol]))
    target_price = Decimal(str(_row(dataset, target_date)["prices"][symbol]))
    if action != "BUY":
        return {
            "rule": "BUY at observation close, SELL at target close; no shorting",
            "executed_action": "NO_POSITION",
            "initial_cash": float(initial_cash),
            "ending_cash": float(initial_cash),
            "fees": 0.0,
            "slippage_pct": float(LAB_SLIPPAGE * 100),
            "return_pct": 0.0,
        }

    entry = start_price * (Decimal("1") + LAB_SLIPPAGE)
    quantity = (initial_cash - LAB_FEE) / entry
    if quantity <= 0:
        return {"rule": "insufficient virtual cash", "executed_action": "BLOCKED", "return_pct": 0.0}
    dividends = Decimal("0")
    for event in dataset.events:
        if event.get("symbol") != symbol:
            continue
        if not str(event.get("ex_date")) > observation_date or str(event.get("ex_date")) > target_date:
            continue
        if event.get("action_type") == "split":
            quantity *= Decimal(str(event["split_to"])) / Decimal(str(event["split_from"]))
        elif event.get("action_type") == "cash_dividend" and str(event.get("pay_date")) <= target_date:
            dividends += quantity * Decimal(str(event["cash_amount"]))
    exit_price = target_price * (Decimal("1") - LAB_SLIPPAGE)
    ending = quantity * exit_price - LAB_FEE + dividends
    return {
        "rule": "BUY at observation close, SELL at target close; split quantity adjusted; paid dividends included",
        "executed_action": "BUY_SELL_PROXY",
        "initial_cash": float(initial_cash),
        "ending_cash": float(ending),
        "fees": float(LAB_FEE * 2),
        "dividends_received": float(dividends),
        "slippage_pct": float(LAB_SLIPPAGE * 100),
        "return_pct": float((ending / initial_cash - Decimal("1")) * 100),
    }


def evaluate_pending_forecasts(dataset: TemporalDataset) -> dict[str, Any]:
    """Evaluate only pending forecasts whose target session is now present."""

    evaluated: list[dict[str, Any]] = []
    waiting: list[str] = []
    skipped: list[dict[str, str]] = []
    known_dates = {str(row["date"]) for row in dataset.rows}
    for forecast in list_forecasts(500, status="pending"):
        target = str(forecast.get("target_date") or forecast.get("outcome_date") or "")
        if not target or target not in known_dates:
            waiting.append(str(forecast.get("forecast_id", "")))
            continue
        observation = str(forecast.get("observation_date", ""))
        symbol = str(forecast.get("symbol", ""))
        try:
            samples = build_feature_samples(
                dataset,
                symbol,
                buy_threshold=float(forecast.get("target", {}).get("buy_threshold", 0.002)),
                sell_threshold=float(forecast.get("target", {}).get("sell_threshold", -0.002)),
            )
            sample = next((item for item in samples if item.date == observation and item.target_date == target), None)
            if sample is None:
                raise ValueError("No existe una muestra causal para la sesión objetivo.")
            financial = _virtual_one_step_result(
                dataset,
                symbol=symbol,
                observation_date=observation,
                target_date=target,
                action=str(forecast.get("risk_action", forecast.get("predicted_action", "HOLD"))),
            )
            outcome = {
                "actual_label": sample.target_label,
                "actual_forward_return": sample.target_return,
                "correct": str(forecast.get("predicted_action")) == sample.target_label,
                "financial_result": financial,
                "evaluation_dataset_id": dataset.metadata.get("dataset_id"),
                "evaluation_dataset_sha256": dataset.metadata.get("sha256"),
                "dataset_changed_since_forecast": forecast.get("dataset_id") != dataset.metadata.get("dataset_id"),
                "limitation": "La fuente OHLC está limitada por as_of; esto no demuestra point-in-time completo.",
            }
            evaluated.append(evaluate_forecast(str(forecast["forecast_id"]), outcome))
        except (KeyError, TypeError, ValueError) as exc:
            skipped.append({"forecast_id": str(forecast.get("forecast_id", "")), "reason": str(exc)})
    return {"evaluated": evaluated, "waiting": waiting, "skipped": skipped}
