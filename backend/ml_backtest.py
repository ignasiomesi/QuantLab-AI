"""Backtesting del agente ML sobre precios RAW y acciones corporativas."""
from __future__ import annotations

from decimal import Decimal
import math
from statistics import pstdev
from typing import Any
from uuid import uuid4

import joblib

from accounting import calculate_accounting
from backtest import EVALUATION_PERIOD_KEYS, LAB_FEE, LAB_SLIPPAGE, evaluation_periods
from dataset_compatibility import check_logistic_compatibility
from ml_agent import load_model, predict
from ml_evaluation import build_evaluation_diagnostics
from ml_features import FeatureSample, build_feature_samples, feature_vector_for_observation
from ml_risk import apply_risk_policy
from ml_store import artifact_path
from temporal_data import TEMPORAL_DATASET_KEY, load_temporal_dataset


def _period_definition(rows: list[dict[str, object]], key: str) -> dict[str, object]:
    for period in evaluation_periods(rows):
        if period["key"] == key:
            return period
    allowed = ", ".join(EVALUATION_PERIOD_KEYS)
    raise ValueError(f"Periodo ML desconocido: {key}. Usa: {allowed}.")


def _annualized_volatility(history: list[dict[str, object]]) -> float:
    equities = [float(point["equity"]) for point in history]
    returns = [(current / previous) - 1 for previous, current in zip(equities, equities[1:]) if previous > 0]
    return pstdev(returns) * math.sqrt(252) * 100 if len(returns) > 1 else 0.0


def _float(value: Decimal) -> float:
    return round(float(value), 10)


def run_ml_backtest(
    *,
    model_id: str,
    evaluation_period: str = "test",
    initial_cash: object = Decimal("15.00"),
    metadata_override: dict[str, object] | None = None,
    model_override: object | None = None,
) -> dict[str, object]:
    if metadata_override is None or model_override is None:
        metadata, model = load_model(model_id)
    else:
        metadata, model = metadata_override, model_override
    temporal = load_temporal_dataset()
    if metadata.get("dataset") != TEMPORAL_DATASET_KEY:
        raise ValueError("El modelo no pertenece al dataset RAW soportado.")
    if metadata_override is None or model_override is None:
        artifact = artifact_path(str(metadata["model_id"]))
        if artifact.is_file():
            payload = joblib.load(artifact)
            compatibility = check_logistic_compatibility(
                metadata=metadata,
                model=model,
                payload=payload if isinstance(payload, dict) else {},
                inference_dataset=temporal,
            )
        elif metadata.get("dataset_id") == temporal.metadata.get("dataset_id"):
            # Controlled callers may inject a fitted model through a monkeypatch
            # while preserving the legacy exact-dataset contract.
            compatibility = {"status": "compatible", "compatible": True, "reason_code": "injected_exact_snapshot"}
        else:
            compatibility = {"status": "not_demonstrable", "compatible": False, "reason": "No se conserva el artefacto del modelo para verificar compatibilidad."}
        if not compatibility.get("compatible"):
            raise ValueError(str(compatibility.get("reason", "El modelo no es compatible con el snapshot de inferencia.")))
    symbol = str(metadata.get("symbol"))
    if symbol not in temporal.symbols:
        raise ValueError("El símbolo del modelo no está disponible en el dataset actual.")
    period = _period_definition(temporal.rows, evaluation_period)
    start_index = int(period["start_index"])
    end_index = int(period["end_index"])
    initial = Decimal(str(initial_cash))
    if initial <= 0:
        raise ValueError("El capital inicial debe ser positivo.")

    samples = build_feature_samples(
        temporal,
        symbol,
        buy_threshold=float(metadata["target"]["buy_threshold"]),
        sell_threshold=float(metadata["target"]["sell_threshold"]),
    )
    samples_by_date = {sample.date: sample for sample in samples}
    actions = [
        event for event in temporal.events
        if event["symbol"] == symbol
        and str(period["start_date"]) <= str(event["ex_date"]) <= str(period["end_date"])
        and (event["action_type"] != "cash_dividend" or str(event["pay_date"]) <= str(period["end_date"]))
    ]
    actions_by_ex: dict[str, list[dict[str, object]]] = {}
    actions_by_pay: dict[str, list[dict[str, object]]] = {}
    for event in actions:
        actions_by_ex.setdefault(str(event["ex_date"]), []).append(event)
        if event["action_type"] == "cash_dividend":
            actions_by_pay.setdefault(str(event["pay_date"]), []).append(event)

    prices = [row["prices"][symbol] for row in temporal.rows]
    cash = initial
    quantity = Decimal("0")
    entitlements: dict[str, Decimal] = {}
    trades: list[dict[str, object]] = []
    decisions: list[dict[str, object]] = []
    history: list[dict[str, object]] = [{
        "day_index": 0,
        "date": temporal.rows[start_index]["date"],
        "equity": _float(initial),
        "cash": _float(initial),
    }]
    trade_id = 0

    for current_index in range(start_index, end_index + 1):
        current_date = str(temporal.rows[current_index]["date"])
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
        observed_date = str(temporal.rows[signal_index]["date"])
        sample = samples_by_date.get(observed_date)
        if sample is None:
            prediction = {
                "action": "HOLD",
                "probabilities": {"BUY": 0.0, "SELL": 0.0, "HOLD": 1.0},
                "confidence": 1.0,
                "explanation": [],
            }
            risk = apply_risk_policy(
                predicted_action="HOLD",
                probabilities=prediction["probabilities"],
                cash=cash,
                held_quantity=quantity,
                fee=LAB_FEE,
            )
            unavailable_reason = "Aún no hay suficiente historial para las características ML."
        else:
            features = feature_vector_for_observation(temporal, symbol, signal_index)
            prediction = predict(model, features)
            risk = apply_risk_policy(
                predicted_action=prediction["action"],
                probabilities=prediction["probabilities"],
                cash=cash,
                held_quantity=quantity,
                fee=LAB_FEE,
            )
            unavailable_reason = ""

        risk_action = risk.action
        action = risk_action
        reason = unavailable_reason or risk.reason
        forced_exit = current_index == end_index and quantity > 0 and action != "SELL"
        if forced_exit:
            action = "SELL"
            reason = "Cierre de periodo. " + reason
        decision = {
            "id": current_index - start_index,
            "date": current_date,
            "symbol": symbol,
            "action": action,
            "signal_action": risk_action,
            "predicted_action": prediction["action"],
            "confidence": prediction["confidence"],
            "confidence_calibrated": metadata.get("confidence_calibrated", False),
            "probabilities": prediction["probabilities"],
            "reason": reason,
            "observed_through": observed_date,
            "signal_index": signal_index - start_index,
            "features": sample.features if sample else {},
            "explanation": prediction["explanation"],
            "actual_forward_return": sample.target_return if sample else None,
            "actual_label": sample.target_label if sample else None,
        }
        decisions.append(decision)

        raw_price = Decimal(str(prices[current_index]))
        if action == "SELL" and quantity > 0:
            execution_price = raw_price * (Decimal("1") - LAB_SLIPPAGE)
            cash += quantity * execution_price - LAB_FEE
            trade_id += 1
            trades.append({
                "id": trade_id, "date": current_date, "symbol": symbol, "side": "SELL",
                "quantity": _float(quantity), "price": _float(execution_price), "raw_price": _float(raw_price),
                "fee": _float(LAB_FEE), "reason": reason,
            })
            quantity = Decimal("0")
        elif action == "BUY" and quantity <= 0 and cash > LAB_FEE:
            execution_price = raw_price * (Decimal("1") + LAB_SLIPPAGE)
            quantity = (cash - LAB_FEE) / execution_price
            cash -= quantity * execution_price + LAB_FEE
            trade_id += 1
            trades.append({
                "id": trade_id, "date": current_date, "symbol": symbol, "side": "BUY",
                "quantity": _float(quantity), "price": _float(execution_price), "raw_price": _float(raw_price),
                "fee": _float(LAB_FEE), "reason": reason,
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
        positions={symbol: quantity} if quantity > 0 else {},
        prices={symbol: prices[end_index]},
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
    diagnostics = build_evaluation_diagnostics(
        decisions=decisions,
        trades=trades,
        history=history,
        initial_cash=_float(initial),
        slippage_pct=float(LAB_SLIPPAGE * 100),
    )
    metrics["predictive"] = diagnostics["predictive"]
    return {
        "experiment_id": str(uuid4()),
        "status": "completed",
        "mode": "PAPER_ONLY",
        "agent": "ML_AGENT_V1",
        "model_id": model_id,
        "model_version": metadata["model_version"],
        "dataset": TEMPORAL_DATASET_KEY,
        "data_source": TEMPORAL_DATASET_KEY,
        "provenance": temporal.metadata,
        "symbol": symbol,
        "strategy": "ml_agent",
        "strategy_name": "Agente ML v1",
        "strategy_version": metadata["model_version"],
        "strategy_description": "Regresión logística regularizada con características causales y gestión de riesgo virtual.",
        "parameters": metadata["hyperparameters"],
        "start_date": period["start_date"],
        "end_date": period["end_date"],
        "evaluation_period": evaluation_period,
        "initial_cash": _float(initial),
        "fee": _float(LAB_FEE),
        "slippage_pct": float(LAB_SLIPPAGE * 100),
        "metrics": metrics,
        "predictive_metrics": diagnostics["predictive"],
        "financial_diagnostics": diagnostics["financial"],
        "evaluation_diagnostics": diagnostics,
        "evaluation_policy": {
            "trained_on_period": "development",
            "hyperparameters_selected_on": "development",
            "evaluation_period": evaluation_period,
            "test_previously_examined": evaluation_period == "test",
            "used_for_training": False,
            "used_for_selection": False,
            "prospective": False,
            "point_in_time_safe": bool(temporal.metadata.get("point_in_time_safe", False)),
            "point_in_time_status": temporal.metadata.get("point_in_time_status"),
        },
        "model_metadata": metadata,
        "history": history,
        "trades": trades,
        "decisions": decisions,
        "corporate_actions": actions,
        "cash_benchmark": [{"date": point["date"], "equity": _float(initial)} for point in history],
    }
