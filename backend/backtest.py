"""Motor aislado de experimentos reproducibles para QuantLab AI."""
from __future__ import annotations

from datetime import date
from decimal import Decimal
import hashlib
import json
import math
import os
from pathlib import Path
from statistics import pstdev
from typing import Mapping
from uuid import uuid4

from accounting import calculate_accounting
from historical import describe_dataset, load_prices
from market import HISTORICAL_SYMBOLS, SYNTHETIC_SYMBOLS, synthetic_market_data
from strategies import make_strategy, strategy_catalog
from temporal_data import TEMPORAL_DATASET_KEY, load_temporal_dataset, temporal_dataset_info

LAB_FEE = Decimal("0.02")
LAB_SLIPPAGE = Decimal("0.0005")
DEFAULT_INITIAL_CASH = Decimal("15.00")
DATASET_KEYS = ("SYNTHETIC", "HISTORICAL_CSV", TEMPORAL_DATASET_KEY)
EVALUATION_PERIOD_KEYS = ("development", "validation", "test")


def evaluation_periods(rows: list[dict]) -> list[dict[str, object]]:
    """Devuelve una partición cronológica fija para evaluación OOS.

    La primera fila solo sirve como contexto para que la primera ejecución
    tenga una observación previa. Las ventanas no se solapan y sus fechas se
    derivan únicamente del dataset, nunca de sus rentabilidades.
    """

    if len(rows) < 7:
        raise ValueError("Se requieren al menos 7 sesiones para dividir el dataset.")

    first_index = 1
    usable = len(rows) - first_index
    development_count = max(2, round(usable * 0.60))
    validation_count = max(2, round(usable * 0.20))
    if development_count + validation_count >= usable:
        development_count = max(2, usable - 4)
        validation_count = 2
    test_count = usable - development_count - validation_count
    if test_count < 2:
        raise ValueError("No hay suficientes sesiones para crear la prueba final.")

    counts = (development_count, validation_count, test_count)
    labels = {
        "development": ("Desarrollo", "Periodo para explorar estrategias y parámetros."),
        "validation": ("Validación", "Periodo para seleccionar configuraciones sin usar la prueba final."),
        "test": ("Prueba final", "Periodo reservado para la evaluación final fuera de muestra."),
    }
    periods: list[dict[str, object]] = []
    cursor = first_index
    for key, count in zip(EVALUATION_PERIOD_KEYS, counts):
        end_index = cursor + count - 1
        name, description = labels[key]
        periods.append({
            "key": key,
            "name": name,
            "description": description,
            "start_date": rows[cursor]["date"],
            "end_date": rows[end_index]["date"],
            "start_index": cursor,
            "end_index": end_index,
        })
        cursor = end_index + 1
    return periods


def _period_definition(rows: list[dict], evaluation_period: str) -> dict[str, object]:
    for period in evaluation_periods(rows):
        if period["key"] == evaluation_period:
            return period
    allowed = ", ".join(EVALUATION_PERIOD_KEYS)
    raise ValueError(f"Periodo de evaluación desconocido: {evaluation_period}. Usa: {allowed}.")


def _synthetic_metadata(rows: list[dict]) -> dict[str, object]:
    canonical = json.dumps(rows, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return {
        "dataset": "SYNTHETIC",
        "available": True,
        "path": "generated:market.synthetic_market_data",
        "provider": "QuantLab AI deterministic generator",
        "source": "local deterministic seed 42",
        "downloaded_at_utc": None,
        "first_date": rows[0]["date"],
        "last_date": rows[-1]["date"],
        "observations": len(rows),
        "symbols": list(SYNTHETIC_SYMBOLS),
        "sha256": hashlib.sha256(canonical).hexdigest(),
        "price_basis": "synthetic close-like values",
        "corporate_actions": "not applicable",
        "notes": "No son cotizaciones reales ni datos de mercado.",
        "stale": False,
        "stale_days": 0,
        "evaluation_periods": evaluation_periods(rows),
    }


def _historical_path() -> Path:
    return Path(os.environ.get("AI_INVEST_PRICE_CSV", Path(__file__).parent / "data" / "prices.csv"))


def available_datasets() -> list[dict[str, object]]:
    rows = synthetic_market_data()
    historical_path = _historical_path()
    historical: dict[str, object] = {
        "key": "HISTORICAL_CSV",
        "name": "CSV histórico verificado",
        "available": False,
        "symbols": list(HISTORICAL_SYMBOLS),
        "notes": "Importa un CSV autorizado en backend/data/prices.csv para habilitarlo.",
    }
    if historical_path.is_file():
        try:
            historical = {"key": "HISTORICAL_CSV", "name": "CSV histórico verificado", **describe_dataset(historical_path)}
        except ValueError as exc:
            historical["notes"] = str(exc)
    if historical.get("available"):
        historical["evaluation_periods"] = evaluation_periods(load_prices(historical_path))
    temporal = {"key": TEMPORAL_DATASET_KEY, "name": "Histórico raw + eventos corporativos", **temporal_dataset_info()}
    if temporal.get("available"):
        temporal_dataset = load_temporal_dataset()
        temporal["evaluation_periods"] = evaluation_periods(temporal_dataset.rows)
    return [
        {"key": "SYNTHETIC", "name": "Datos sintéticos reproducibles", **_synthetic_metadata(rows)},
        historical,
        temporal,
    ]


def load_dataset(key: str) -> tuple[list[dict], dict[str, object], Mapping[str, dict[str, str]]]:
    normalized = key.upper()
    if normalized == "SYNTHETIC":
        rows = synthetic_market_data()
        return rows, _synthetic_metadata(rows), SYNTHETIC_SYMBOLS
    if normalized == "HISTORICAL_CSV":
        path = _historical_path()
        rows = load_prices(path)
        metadata = describe_dataset(path)
        metadata["evaluation_periods"] = evaluation_periods(rows)
        return rows, metadata, HISTORICAL_SYMBOLS
    if normalized == TEMPORAL_DATASET_KEY:
        temporal = load_temporal_dataset()
        metadata = dict(temporal.metadata)
        metadata["evaluation_periods"] = evaluation_periods(temporal.rows)
        return temporal.rows, metadata, temporal.symbols
    raise ValueError(f"Dataset desconocido: {key}.")


def _period_indices(
    rows: list[dict],
    start_date: str | None,
    end_date: str | None,
    evaluation_period: str | None = None,
) -> tuple[int, int]:
    if evaluation_period:
        period = _period_definition(rows, evaluation_period)
        return int(period["start_index"]), int(period["end_index"])

    first = 21 if start_date is None else 0
    last = len(rows) - 1
    if start_date:
        parsed_start = date.fromisoformat(start_date)
        matches = [i for i, row in enumerate(rows) if date.fromisoformat(row["date"]) >= parsed_start]
        if not matches:
            raise ValueError("start_date está fuera del dataset.")
        first = matches[0]
    if end_date:
        parsed_end = date.fromisoformat(end_date)
        matches = [i for i, row in enumerate(rows) if date.fromisoformat(row["date"]) <= parsed_end]
        if not matches:
            raise ValueError("end_date está fuera del dataset.")
        last = matches[-1]
    if first < 1:
        first = 1
    if last <= first:
        raise ValueError("El periodo debe contener al menos dos sesiones.")
    return first, last


def _annualized_volatility(history: list[dict]) -> float:
    equities = [float(point["equity"]) for point in history]
    returns = [(current / previous) - 1 for previous, current in zip(equities, equities[1:]) if previous > 0]
    return pstdev(returns) * math.sqrt(252) * 100 if len(returns) > 1 else 0.0


def _float(value: Decimal) -> float:
    return round(float(value), 10)


def _run_temporal_backtest(
    *,
    symbol: str | None,
    strategy: str,
    start_date: str | None,
    end_date: str | None,
    initial_cash: object,
    params: Mapping[str, object] | None,
    evaluation_period: str | None,
) -> dict[str, object]:
    """Ejecuta sobre raw OHLCV aplicando eventos corporativos separados."""

    temporal = load_temporal_dataset()
    selected_symbol = symbol or next(iter(temporal.symbols))
    if selected_symbol not in temporal.symbols:
        raise ValueError(f"Símbolo no disponible para {TEMPORAL_DATASET_KEY}: {selected_symbol}.")
    initial = Decimal(str(initial_cash))
    if initial <= 0:
        raise ValueError("El capital inicial debe ser positivo.")
    start_index, end_index = _period_indices(temporal.rows, start_date, end_date, evaluation_period)
    normalized_params = dict(params or {})
    strategy_instance = make_strategy(strategy, normalized_params)
    prices_decimal = [row["prices"][selected_symbol] for row in temporal.rows]
    prices_float = [float(price) for price in prices_decimal]
    period_start = temporal.rows[start_index]["date"]
    period_end = temporal.rows[end_index]["date"]
    actions = [
        event for event in temporal.events
        if event["symbol"] == selected_symbol
        and period_start <= str(event["ex_date"]) <= period_end
        and (event["action_type"] != "cash_dividend" or str(event["pay_date"]) <= period_end)
    ]
    actions_by_ex: dict[str, list[dict[str, object]]] = {}
    actions_by_pay: dict[str, list[dict[str, object]]] = {}
    for event in actions:
        actions_by_ex.setdefault(str(event["ex_date"]), []).append(event)
        if event["action_type"] == "cash_dividend":
            actions_by_pay.setdefault(str(event["pay_date"]), []).append(event)

    cash = initial
    quantity = Decimal("0")
    entitlements: dict[str, Decimal] = {}
    trades: list[dict[str, object]] = []
    decisions: list[dict[str, object]] = []
    history: list[dict[str, object]] = [{
        "day_index": 0,
        "date": period_start,
        "equity": _float(initial),
        "cash": _float(initial),
    }]
    trade_id = 0

    for current_index in range(start_index, end_index + 1):
        current_date = temporal.rows[current_index]["date"]
        for event in actions_by_ex.get(current_date, []):
            if event["action_type"] == "split" and quantity > 0:
                quantity *= Decimal(str(event["split_to"])) / Decimal(str(event["split_from"]))
            elif event["action_type"] == "cash_dividend":
                entitlements[str(event["id"])] = quantity
        for event in actions_by_pay.get(current_date, []):
            cash += entitlements.get(str(event["id"]), Decimal("0")) * Decimal(str(event["cash_amount"]))

        if current_index == start_index:
            continue

        signal_index = current_index - 1
        signal = strategy_instance.signal(
            prices_float,
            signal_index,
            current_index,
            float(quantity),
            start_index,
        )
        action = signal.action
        reason = signal.reason
        forced_exit = current_index == end_index and quantity > 0 and action != "SELL"
        if forced_exit:
            action = "SELL"
            reason = "Cierre de periodo. " + reason
        decision = {
            "id": current_index - start_index,
            "date": current_date,
            "symbol": selected_symbol,
            "action": action,
            "signal_action": signal.action,
            "reason": reason,
            "observed_through": temporal.rows[signal_index]["date"],
            "signal_index": signal_index - start_index,
            "indicators": signal.indicators,
        }
        decisions.append(decision)

        raw_price = Decimal(str(prices_decimal[current_index]))
        if action == "SELL" and quantity > 0:
            execution_price = raw_price * (Decimal("1") - LAB_SLIPPAGE)
            cash += quantity * execution_price - LAB_FEE
            trade_id += 1
            trades.append({
                "id": trade_id, "date": current_date, "symbol": selected_symbol, "side": "SELL",
                "quantity": _float(quantity), "price": _float(execution_price), "fee": _float(LAB_FEE), "reason": reason,
            })
            quantity = Decimal("0")
        elif action == "BUY" and quantity <= 0 and cash > LAB_FEE:
            execution_price = raw_price * (Decimal("1") + LAB_SLIPPAGE)
            quantity = (cash - LAB_FEE) / execution_price
            cash -= quantity * execution_price + LAB_FEE
            trade_id += 1
            trades.append({
                "id": trade_id, "date": current_date, "symbol": selected_symbol, "side": "BUY",
                "quantity": _float(quantity), "price": _float(execution_price), "fee": _float(LAB_FEE), "reason": reason,
            })

        equity = cash + quantity * raw_price
        history.append({
            "day_index": current_index - start_index,
            "date": current_date,
            "equity": _float(equity),
            "cash": _float(cash),
        })

    accounting = calculate_accounting(
        initial_cash=initial,
        cash=cash,
        positions={selected_symbol: quantity} if quantity > 0 else {},
        prices={selected_symbol: prices_decimal[end_index]},
        trades=trades,
        snapshots=history,
        corporate_actions=actions,
    )
    metrics = accounting.as_dict()
    metrics.update({
        "trade_count": len(trades),
        "number_of_trades": len(trades),
        "volatility_pct": round(_annualized_volatility(history), 10),
        "observations": end_index - start_index + 1,
        "history_points": len(history),
        "annualization_factor": 252,
        "cash_benchmark_equity": _float(initial),
        "cash_benchmark_return_pct": 0.0,
        "strategy_return_pct": float(accounting.return_pct),
    })
    definition = next(item for item in strategy_catalog() if item["key"] == strategy)
    return {
        "experiment_id": str(uuid4()),
        "status": "completed",
        "mode": "PAPER_ONLY",
        "dataset": TEMPORAL_DATASET_KEY,
        "data_source": TEMPORAL_DATASET_KEY,
        "provenance": temporal.metadata,
        "symbol": selected_symbol,
        "strategy": strategy,
        "strategy_name": definition["name"],
        "strategy_version": definition["version"],
        "strategy_description": definition["description"],
        "parameters": normalized_params,
        "start_date": period_start,
        "end_date": period_end,
        "evaluation_period": evaluation_period,
        "initial_cash": _float(initial),
        "fee": _float(LAB_FEE),
        "slippage_pct": float(LAB_SLIPPAGE * 100),
        "metrics": metrics,
        "history": history,
        "trades": trades,
        "decisions": decisions,
        "corporate_actions": actions,
        "cash_benchmark": [{"date": point["date"], "equity": _float(initial)} for point in history],
    }


def run_backtest(
    *,
    dataset: str = "SYNTHETIC",
    symbol: str | None = None,
    strategy: str = "moving_average",
    start_date: str | None = None,
    end_date: str | None = None,
    initial_cash: object = DEFAULT_INITIAL_CASH,
    params: Mapping[str, object] | None = None,
    evaluation_period: str | None = None,
) -> dict[str, object]:
    if dataset.upper() == TEMPORAL_DATASET_KEY:
        return _run_temporal_backtest(
            symbol=symbol,
            strategy=strategy,
            start_date=start_date,
            end_date=end_date,
            initial_cash=initial_cash,
            params=params,
            evaluation_period=evaluation_period,
        )
    rows, provenance, symbols = load_dataset(dataset)
    selected_symbol = symbol or next(iter(symbols))
    if selected_symbol not in symbols:
        raise ValueError(f"Símbolo no disponible para {dataset}: {selected_symbol}.")
    initial = Decimal(str(initial_cash))
    if initial <= 0:
        raise ValueError("El capital inicial debe ser positivo.")
    start_index, end_index = _period_indices(rows, start_date, end_date, evaluation_period)
    normalized_params = dict(params or {})
    strategy_instance = make_strategy(strategy, normalized_params)
    prices = [float(row["prices"][selected_symbol]) for row in rows]
    cash = initial
    quantity = Decimal("0")
    trades: list[dict[str, object]] = []
    decisions: list[dict[str, object]] = []
    history: list[dict[str, object]] = [{
        "day_index": 0,
        "date": rows[start_index]["date"],
        "equity": _float(initial),
        "cash": _float(initial),
    }]
    trade_id = 0

    for execution_index in range(start_index + 1, end_index + 1):
        signal_index = execution_index - 1
        signal = strategy_instance.signal(
            prices,
            signal_index,
            execution_index,
            float(quantity),
            start_index,
        )
        action = signal.action
        reason = signal.reason
        forced_exit = execution_index == end_index and quantity > 0 and action != "SELL"
        if forced_exit:
            action = "SELL"
            reason = "Cierre de periodo. " + reason
        decision = {
            "id": execution_index - start_index,
            "date": rows[execution_index]["date"],
            "symbol": selected_symbol,
            "action": action,
            "signal_action": signal.action,
            "reason": reason,
            "observed_through": rows[signal_index]["date"],
            "signal_index": signal_index - start_index,
            "indicators": signal.indicators,
        }
        decisions.append(decision)

        raw_price = Decimal(str(prices[execution_index]))
        if action == "SELL" and quantity > 0:
            execution_price = raw_price * (Decimal("1") - LAB_SLIPPAGE)
            cash += quantity * execution_price - LAB_FEE
            trade_id += 1
            trades.append({
                "id": trade_id,
                "date": rows[execution_index]["date"],
                "symbol": selected_symbol,
                "side": "SELL",
                "quantity": _float(quantity),
                "price": _float(execution_price),
                "fee": _float(LAB_FEE),
                "reason": reason,
            })
            quantity = Decimal("0")
        elif action == "BUY" and quantity <= 0 and cash > LAB_FEE:
            execution_price = raw_price * (Decimal("1") + LAB_SLIPPAGE)
            quantity = (cash - LAB_FEE) / execution_price
            cash -= quantity * execution_price + LAB_FEE
            trade_id += 1
            trades.append({
                "id": trade_id,
                "date": rows[execution_index]["date"],
                "symbol": selected_symbol,
                "side": "BUY",
                "quantity": _float(quantity),
                "price": _float(execution_price),
                "fee": _float(LAB_FEE),
                "reason": reason,
            })

        equity = cash + quantity * raw_price
        history.append({
            "day_index": execution_index - start_index,
            "date": rows[execution_index]["date"],
            "equity": _float(equity),
            "cash": _float(cash),
        })

    accounting = calculate_accounting(
        initial_cash=initial,
        cash=cash,
        positions={selected_symbol: quantity} if quantity > 0 else {},
        prices={selected_symbol: Decimal(str(prices[end_index]))},
        trades=trades,
        snapshots=history,
    )
    metrics = accounting.as_dict()
    metrics.update({
        "trade_count": len(trades),
        "number_of_trades": len(trades),
        "volatility_pct": round(_annualized_volatility(history), 10),
        "observations": end_index - start_index + 1,
        "history_points": len(history),
        "annualization_factor": 252,
        "cash_benchmark_equity": _float(initial),
        "cash_benchmark_return_pct": 0.0,
        "strategy_return_pct": float(accounting.return_pct),
    })
    definition = next(item for item in strategy_catalog() if item["key"] == strategy)
    return {
        "experiment_id": str(uuid4()),
        "status": "completed",
        "mode": "PAPER_ONLY",
        "dataset": dataset.upper(),
        "data_source": dataset.upper(),
        "provenance": provenance,
        "symbol": selected_symbol,
        "strategy": strategy,
        "strategy_name": definition["name"],
        "strategy_version": definition["version"],
        "strategy_description": definition["description"],
        "parameters": normalized_params,
        "start_date": rows[start_index]["date"],
        "end_date": rows[end_index]["date"],
        "evaluation_period": evaluation_period,
        "initial_cash": _float(initial),
        "fee": _float(LAB_FEE),
        "slippage_pct": float(LAB_SLIPPAGE * 100),
        "metrics": metrics,
        "history": history,
        "trades": trades,
        "decisions": decisions,
        "cash_benchmark": [{"date": point["date"], "equity": _float(initial)} for point in history],
    }
